//! Read this machine and this model, then print what the resource planner
//! decides. Nothing here is a mock: the RAM, the core count, the file size and
//! the tensor inventory all come from the machine it runs on.
//!
//! `cargo run -p jynuu-llm --bin plan_probe -- <model.gguf> [resident-GiB]`
//!
//! The residency figure comes from the MoE planner (`planner::plan`), which
//! decides how much of the file must stay in RAM and how much the OS pages from
//! disk. The resource planner is then charged that figure, not the file size.

use std::path::PathBuf;

use jynuu_llm::hardware::{self, HardwareProfile};
use jynuu_llm::planner;
use jynuu_llm::resource_planner::{
    call_split, facts_for, plan, select, under_pressure, Candidate, Demand, HardwareSnapshot,
    Pressure,
};

fn gib(mb: u64) -> f64 {
    mb as f64 / 1024.0
}

fn main() {
    let path: PathBuf = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_string())
        .into();

    let (total, free, cores) = HardwareProfile::measure().unwrap_or((0, 0, 0));
    let hw = HardwareSnapshot::from_probe(total, free, cores);

    let bytes = jynuu_core::model_bytes(&path);
    let profile = jynuu_core::profile::profile_for(&path);
    let mut facts = facts_for(&profile.label, bytes, &profile);

    // An MoE keeps only its non-expert tensors resident and pages the rest from
    // disk. The app's own MoE planner says how much that is; the resource planner
    // must be charged that figure, not the whole file.
    let inventory = jynuu_core::tensors::read_inventory(&path);
    let mut planner_resident_mb = None;
    if let Some(inventory) = &inventory {
        match planner::plan(
            inventory,
            free,
            None,
            32_768,
            hardware::kv_mb,
            hardware::MIN_CONTEXT,
        ) {
            Ok(moe_plan) => {
                planner_resident_mb = Some(moe_plan.resident_mb);
                if moe_plan.resident_mb > 0 {
                    facts = facts.clone().with_residency(
                        moe_plan.resident_mb * 1024 * 1024,
                        moe_plan.stream_from_disk,
                    );
                }
            }
            Err(no_plan) => println!(
                "MoE planner declined: needs {} MiB, {} MiB free",
                no_plan.needed_ram_mb, no_plan.free_ram_mb
            ),
        }
    }

    // An explicit override is useful when the real file does not show the
    // demotion the way the installed model does.
    if let Some(resident_gib) = std::env::args().nth(2).and_then(|arg| arg.parse::<f64>().ok()) {
        facts = facts.with_residency((resident_gib * 1024.0 * 1024.0 * 1024.0) as u64, true);
        println!("resident weights overridden to {resident_gib} GiB\n");
    }

    println!("== machine ==");
    println!("total RAM      : {:.1} GiB", gib(total));
    println!("free RAM       : {:.1} GiB", gib(free));
    println!("physical cores : {cores}");
    println!("VRAM           : not probed (no GPU probe in the app)");
    println!("reserve held   : {} MiB", hw.reserve_mb());

    println!("\n== model ==");
    println!("file           : {}", path.display());
    println!("label          : {}", profile.label);
    println!("arch           : {}", profile.arch);
    println!("tier           : {}", profile.tier.as_str());
    println!("all shards     : {:.2} GiB", gib(bytes.div_ceil(1024 * 1024)));
    println!("resident       : {:.2} GiB", gib(facts.weights_mb()));
    println!("paged from disk: {:.2} GiB", gib(facts.paged_mb()));
    match planner_resident_mb {
        Some(mb) => println!("MoE planner    : resident_mb = {mb}"),
        None => println!("MoE planner    : no plan, or no inventory (dense or unreadable)"),
    }
    println!("layers         : {:?}", profile.block_count);
    println!("trained context: {:?}", profile.context_trained);
    let (shape, confidence) = (facts.shape, "estimated (header has no kv heads)");
    if let Some(shape) = shape {
        println!(
            "KV per token   : {} bytes ({confidence})",
            shape.bytes_per_token()
        );
    }

    println!("\n== old path: hardware::fit_context ==");
    match hardware::fit_context(free, bytes) {
        Ok(context) => println!(
            "context {context} (KV {} MiB at the fixed 49,152 B/token)",
            hardware::kv_mb(context)
        ),
        Err(shortfall) => println!("refused: {}", shortfall.message(&path)),
    }

    println!("\n== planner: one plan per task ==");
    for (category, asked) in [
        ("chat", 8_192u32),
        ("code-fix", 16_384),
        ("document-report", 32_768),
        ("long-running", 65_536),
        ("200k-context", 204_800),
    ] {
        let demand = Demand::new(category, asked);
        match plan(&facts, &hw, &demand) {
            Ok(plan) => {
                println!("\n{category} (asked {asked}):");
                println!("  {}", plan.describe());
                println!(
                    "  weights {} MiB + KV {} MiB + reserve {} MiB = {} MiB of {} MiB free",
                    facts.weights_mb(),
                    plan.estimated_ram_mb.saturating_sub(facts.weights_mb()),
                    hw.reserve_mb(),
                    plan.estimated_ram_mb + hw.reserve_mb(),
                    free
                );
                for note in &plan.notes {
                    println!("  note: {note}");
                }
            }
            Err(shortfall) => println!("\n{category}: refused - {}", shortfall.message(&path)),
        }
    }

    println!("\n== pressure: what happens when free RAM drops ==");
    let demand = Demand::new("code-fix", 16_384);
    if let Ok(plan) = plan(&facts, &hw, &demand) {
        for drop_gib in [0u64, 4, 8, 12, 16] {
            let now = free.saturating_sub(drop_gib * 1024);
            match under_pressure(&plan, &facts, now, hw.reserve_mb()) {
                Pressure::Fine => println!("  {drop_gib:>2} GiB less free ({:.1} GiB): fine at {}", gib(now), plan.context_size),
                Pressure::Shrink { context } => println!("  {drop_gib:>2} GiB less free ({:.1} GiB): shrink {} -> {context}", gib(now), plan.context_size),
                Pressure::Stop { short_mb } => println!("  {drop_gib:>2} GiB less free ({:.1} GiB): stop, short {short_mb} MiB", gib(now)),
            }
        }
    }

    println!("\n== call split ==");
    for cap in [4usize, 8, 16] {
        let split = call_split(&Demand::new("code-fix", 16_384), cap);
        println!(
            "  cap {cap:>2}: understand {} decide {} recover {} verify {} answer {} = {}",
            split.understanding, split.decide, split.recovery, split.verify, split.answer, split.total()
        );
    }

    println!("\n== selection with only this model installed ==");
    let candidates = vec![Candidate { id: facts.label.clone(), facts: facts.clone(), capability: None }];
    match select(&candidates, &hw, &Demand::new("code-fix", 16_384)) {
        Ok(selection) => println!("  {} - {}", selection.id, selection.reason),
        Err(refused) => println!("  refused: {refused:?}"),
    }
}
