//! Deciding where a model's tensors live, and what the engine is started with.
//!
//! This replaces the *input* to [`crate::hardware::fit_context`], not the gate
//! itself. The old gate sized a model by `model_bytes` and refused anything
//! that did not fit in RAM - which on an 8 GB card with 32 GB of RAM refuses a
//! model that runs at 38 tok/s, because it has no way to say "the experts live
//! in RAM and the attention lives on the card".
//!
//! # What is actually true about this model class
//!
//! Measured from the files, not from a model card (`jynuu_core::tensors`):
//!
//! | file | experts | attention | embedding table |
//! |---|---|---|---|
//! | Qwen4 35B A3B shard 1 | **87.7%** | 5.5% | — |
//! | Qwen4 35B A3B shard 2 | — | — | **100%** (one tensor, 10.99 GiB) |
//!
//! One consequence drives everything below. The routed experts are the
//! overwhelming bulk of an MoE's weights and are touched sparsely (8 of 256 per
//! token), so they are what may be demoted to RAM. A dense model has none, so
//! "nothing to demote" is an ordinary answer the planner has to give rather
//! than an error.
//!
//! # What was measured, so the thresholds are not invented
//!
//! On this machine (RTX 4060, 8 GiB VRAM, 31.7 GiB RAM), the Qwen UD-Q4_K_M:
//!
//! | plan | tok/s | VRAM |
//! |---|---|---|
//! | pure CPU (`-ngl 0`) | 13.02 | — |
//! | naive GPU (`-ngl 99`) | **5.68** | 7891 MiB |
//! | experts to RAM + mmap | 31.14 | 3147 MiB |
//! | + MoE cache | 32.81 | 7245 MiB |
//! | + MTP drafting | **38.27** | 7883 MiB |
//!
//! The naive GPU run is the trap: 32.77 GiB of weights against 8 GiB of VRAM
//! means every token re-fetches overflow across PCIe. Demoting the experts is
//! not a compromise here, it is the only way the model runs well at all.
//!
//! # What the planner will not do
//!
//! It will not drop the refusal. A plan that does not fit is still refused,
//! with both numbers named, exactly as before. What changed is that the numbers
//! now describe the *plan* rather than the file.

use jynuu_core::tensors::TensorInventory;

/// The most layers worth handing to the GPU when everything fits. Matches the
/// engine's own "all of them" sentinel.
pub const ALL_LAYERS: i32 = 99;

/// What the planner decided, in the shape the engine's command line needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionPlan {
    /// `-ngl`. `0` keeps everything on the host.
    pub gpu_layers: i32,
    /// `--n-cpu-moe`: how many layers' experts stay in RAM. `0` when the model
    /// has no experts, or when all of them fit on the card.
    pub cpu_moe_layers: u32,
    /// `--moe-cache-mib`: VRAM held for experts that overflowed. `0` disables.
    pub moe_cache_mib: u64,
    /// MiB of weights that must be resident in RAM for this plan. The rest is
    /// paged from disk by the OS (mmap). `0` means "not stated".
    ///
    /// This is the figure a resource gate must charge, not the file size: on the
    /// Qwen UD-Q4_K_M it is 2.75 GiB of dense tensors plus 38% of the demoted
    /// experts, about 10 GiB against 32.77 GiB of files.
    pub resident_mb: u64,
    /// `--load-mode mmap --lazy-mode on`: let the OS page cold tensors from
    /// disk instead of holding the whole file resident.
    pub stream_from_disk: bool,
    /// `--spec-type draft-mtp`: draft with the model's own head. Only ever set
    /// when the file carries one.
    pub draft_mtp: bool,
    /// The context this plan can hold, already rounded to a whole block.
    pub context: u32,
}

impl ExecutionPlan {
    /// The whole model on the CPU, nothing demoted, nothing drafted. What a
    /// dense model on a card that cannot hold it gets, and what a machine with
    /// no GPU at all gets.
    pub fn cpu_only(context: u32) -> Self {
        Self {
            gpu_layers: 0,
            cpu_moe_layers: 0,
            moe_cache_mib: 0,
            stream_from_disk: true,
            draft_mtp: false,
            context,
            resident_mb: 0,
        }
    }

    /// State how much of the plan must stay in RAM. A caller that reads the
    /// plan to decide fit uses this instead of the file size.
    pub fn with_resident(mut self, resident_mb: u64) -> Self {
        self.resident_mb = resident_mb;
        self
    }
}

/// Why no plan fits. Carries both numbers so the message can name them, the
/// way [`crate::hardware::Shortfall`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoPlan {
    /// What the cheapest plan this machine could run would need, in MiB of RAM.
    /// Zero means "this planner has no opinion" - it is the dense case, and the
    /// caller's own gate decides.
    pub needed_ram_mb: u64,
    /// What is actually free.
    pub free_ram_mb: u64,
}

impl NoPlan {
    /// The message a user reads instead of a machine that has stopped
    /// responding. Names the file and both numbers, and says what to do.
    pub fn message(&self, model: &std::path::Path) -> String {
        let name = model
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| model.display().to_string());
        format!(
            "{name} needs about {:.1} GiB of free RAM to run on this machine and only \
             {:.1} GiB is available. Close other applications and try again, or load a \
             smaller model.",
            self.needed_ram_mb as f64 / 1024.0,
            self.free_ram_mb as f64 / 1024.0,
        )
    }
}

/// VRAM that must stay free for the compute buffer and the driver's own
/// overhead. Measured: the winning plan sat at 7883 MiB of 8188 MiB, so this is
/// not generous - going over means the driver starts spilling, which is the
/// failure this whole module exists to avoid.
///
/// Deliberately constant. A larger reserve at large contexts was tried and
/// **measured worse**: scaling it with the KV cache (1280 MiB at 32k) took the
/// expert cache from 2859 MiB to 2091 and the engine from 28.9 / 30.7 / 30.4
/// tok/s to 9.5 / 15.8 / 22.4 / 26.0 / 27.5 / 21.6. The cache is worth more
/// than the spare VRAM it costs, at every context measured.
pub const VRAM_HEADROOM_MIB: u64 = 512;

/// The largest expert cache worth asking for. Past this the KV cache is what
/// the context needs, and a bigger cache buys a smaller context.
pub const MOE_CACHE_CAP_MIB: u64 = 4_096;

/// The share of demoted expert bytes that is *committed* rather than merely
/// resident, and so cannot be reclaimed under pressure.
///
/// Two measurements, and the difference between them is the whole point. With
/// all 40 layers demoted, after 566 tokens the engine held a **working set of
/// 16.96 GB** but only **10.58 GB of private memory**. The gap is page cache:
/// the weights are mmap'd, so Windows can evict them and page them back. Only
/// the private part is a real commitment against the machine.
///
/// 10.58 GB less the 2.75 GiB dense part leaves ~7.4 GiB of the 19.7 GiB
/// demoted - 38%. Charging the working set would refuse a model that runs;
/// charging nothing would oversell a small machine.
pub const EXPERT_PRIVATE_SHARE: (u64, u64) = (38, 100);

/// Plan an execution for this inventory on this machine.
///
/// **MoE only for now.** A file with no expert tensors is not planned here: the
/// dense case wants a different loader, and until that exists the caller keeps
/// the old gate for it. `plan` answers `Err(NoPlan)` for such a file rather
/// than inventing a split that has nothing to split.
///
/// `free_vram_mib` is `None` on a machine with no card, which is a real answer
/// and not an error: the plan is then CPU-only.
///
/// Pure, so every branch is a test rather than a hope: the caller reads the
/// machine, this decides, and the launch path only writes the flags down.
pub fn plan(
    inventory: &TensorInventory,
    free_ram_mb: u64,
    free_vram_mib: Option<u64>,
    requested_context: u32,
    kv_mb_at: impl Fn(u32) -> u64,
    min_context: u32,
) -> Result<ExecutionPlan, NoPlan> {
    let mb = |bytes: u64| bytes / (1024 * 1024);
    let floor_kv_mb = kv_mb_at(min_context);

    // What has to be resident whatever the plan: the tensors every token
    // touches. The embedding table is not in this sum - it is a lookup, not a
    // matrix product, so it streams from disk - and that is the difference
    // between a model this machine runs and one the old gate refused.
    let dense_mb = mb(inventory.attention.bytes + inventory.other.bytes + inventory.mtp.bytes);
    let table_mb = mb(inventory.embedding_table.bytes);

    // A dense model has no experts, and this planner has nothing to say about
    // it. `needed_ram_mb` is deliberately zero: the caller's own gate decides,
    // and a number here would be read as an answer this module does not have.
    if !inventory.is_moe() {
        return Err(NoPlan { needed_ram_mb: 0, free_ram_mb });
    }

    // The smallest thing that can possibly run: the dense part resident and the
    // smallest context, with the experts and the table streamed. This is the
    // floor a refusal is measured against, and it is far below `total_bytes` -
    // which is why the old gate refused a model that runs here.
    //
    // The experts are *pageable*, not resident, and that is the measured fact
    // this floor rests on: with all 40 layers demoted the engine's working set
    // was 4.61 GB before generation and 16.96 GB after 566 tokens, against
    // 19.7 GiB of expert weights. The OS pages them in as routing touches them.
    let floor_ram = dense_mb + floor_kv_mb;
    if free_ram_mb < floor_ram {
        return Err(NoPlan { needed_ram_mb: floor_ram, free_ram_mb });
    }

    // A card is only worth using when it can hold the dense part with headroom.
    // Handing it layers it cannot keep means every token re-fetches across
    // PCIe: measured 5.68 tok/s, slower than the CPU's 13.02.
    let gpu_usable = free_vram_mib.map(|vram| vram.saturating_sub(VRAM_HEADROOM_MIB));
    let gpu_holds_dense = gpu_usable.is_some_and(|usable| dense_mb + floor_kv_mb <= usable);

    if !gpu_holds_dense {
        let context = fit_context_to(
            free_ram_mb.saturating_sub(dense_mb),
            requested_context,
            &kv_mb_at,
            min_context,
        );
        return Ok(ExecutionPlan::cpu_only(context).with_resident(dense_mb));
    }
    let usable_vram = gpu_usable.expect("checked by gpu_holds_dense");

    // How many layers' experts go to the card. **All of them or none**, on
    // purpose: a partial split measured 8.0 / 9.97 / 10.88 tok/s at 34 layers
    // demoted, against 28.28 / 42.79 / 42.32 with all 40. A layer that is half
    // on the card and half on the host makes every token cross PCIe for the
    // tensors that did not fit, which is the 5.68 tok/s failure mode again -
    // just spread across layers instead of within one.
    //
    // So the question is not "how many layers fit" but "do they all fit", and
    // the MoE cache is what makes the all-demoted case fast enough to prefer.
    let vram_for_experts = usable_vram.saturating_sub(dense_mb + floor_kv_mb);
    let all_experts_fit = all_layers_fit(inventory, vram_for_experts);
    let cpu_moe_layers = if all_experts_fit { 0 } else { inventory.expert_layers() };

    // The demoted experts are paged, not held, so RAM has to cover the dense
    // part and the context; the experts are the OS's problem to page. Refusing
    // here on their full size is exactly the mistake the old gate made.
    let demoted_mb = mb(expert_bytes_of_first(inventory, cpu_moe_layers));
    let everything_resident = cpu_moe_layers == 0 && table_mb == 0;

    // The context comes before the cache, because its KV cache is charged
    // against the card before the expert cache is.
    let private_experts_mb = demoted_mb * EXPERT_PRIVATE_SHARE.0 / EXPERT_PRIVATE_SHARE.1;
    let context = fit_context_to(
        free_ram_mb.saturating_sub(dense_mb + private_experts_mb),
        requested_context,
        &kv_mb_at,
        min_context,
    );

    // VRAM, in the order the engine spends it: the dense tensors every token
    // touches, then the KV cache for the context this plan just chose, then
    // whatever is left for demoted experts.
    //
    // This ordering is the fix for a measured regression. Giving the cache a
    // flat half of free VRAM without charging the KV cache produced a 32k plan
    // asking for 2461 MiB of cache where 4096 fit, and it ran at **22 tok/s**
    // against the 38 of the configuration that had the whole 4096. The context
    // is not free: at 32k it holds ~1.4 GiB of the card that the experts wanted.
    let kv_vram_mb = kv_mb_at(context);
    // Experts that stay on the card: the head's block, which `expert_layers`
    // deliberately leaves out of the demotion. They are as resident as the
    // attention, so the cache has to be sized after them.
    let resident_expert_mb = mb(inventory.expert.bytes).saturating_sub(demoted_mb);
    let vram_for_cache =
        usable_vram.saturating_sub(dense_mb + kv_vram_mb + resident_expert_mb);
    let moe_cache_mib = if cpu_moe_layers == 0 {
        0
    } else {
        vram_for_cache
            .min(MOE_CACHE_CAP_MIB)
            .min(demoted_mb.max(1))
    };

    // MTP drafting: 32.81 → 38.27 tok/s, accepting 73% of drafts. It needs the
    // head in the file, and it only pays once the model is split - on a pure
    // CPU run it measured *slower* (11.18 against 13.02).
    let draft_mtp = inventory.mtp.tensors > 0 && cpu_moe_layers > 0;

    Ok(ExecutionPlan {
        gpu_layers: ALL_LAYERS,
        cpu_moe_layers,
        moe_cache_mib,
        stream_from_disk: !everything_resident,
        draft_mtp,
        context,
        // Only the dense part and the committed share of the demoted experts
        // are a real claim on RAM. The expert cache lives on the card, and the
        // rest of the experts are page cache the OS can evict.
        resident_mb: dense_mb + private_experts_mb,
    })
}

/// The expert bytes of the first `count` layers, which is what `--n-cpu-moe`
/// leaves on the host.
fn expert_bytes_of_first(inventory: &TensorInventory, count: u32) -> u64 {
    inventory
        .expert_bytes_by_block
        .iter()
        .take(count as usize)
        .map(|(_, bytes)| *bytes)
        .sum()
}

/// Whether every layer's experts fit in `budget_mb` of VRAM, counted in whole
/// layers from the file's own per-block sizes.
fn all_layers_fit(inventory: &TensorInventory, budget_mb: u64) -> bool {
    let mut spent = 0u64;
    for (_, bytes) in &inventory.expert_bytes_by_block {
        spent += bytes / (1024 * 1024);
    }
    spent <= budget_mb
}

/// The context `budget_mb` of RAM can hold, never above what was asked for.
fn fit_context_to(
    budget_mb: u64,
    requested: u32,
    kv_mb_at: &impl Fn(u32) -> u64,
    min_context: u32,
) -> u32 {
    let reserve = crate::hardware::RESERVE_MB;
    let spendable = budget_mb.saturating_sub(reserve) * crate::hardware::KV_SHARE.0
        / crate::hardware::KV_SHARE.1;
    // Walk down in whole blocks rather than solving: the KV cost is a ceiling
    // division, and a closed form would disagree with the engine's own number.
    let mut context = requested.max(min_context);
    while context > min_context && kv_mb_at(context) > spendable {
        context -= crate::hardware::CONTEXT_QUANTUM;
    }
    context
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::tensors::ClassBytes;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024;

    /// A KV cache of 49152 bytes per token, the measured figure for this app.
    fn kv_mb(context: u32) -> u64 {
        (context as u64 * 49_152).div_ceil(MIB)
    }

    /// The Qwen shape, at the measured proportions: 87.7% experts, 5.5%
    /// attention, a 10.99 GiB embedding table, and an MTP head.
    ///
    /// The experts are spread evenly over 41 expert-bearing blocks, because
    /// that is what the file does: `blk.40` carries the `.nextn.` MTP head *and*
    /// its own routed experts. That overlap is the whole point of the fixture -
    /// a head block with no experts would not exercise the rule that keeps the
    /// head's experts on the card.
    fn qwen() -> TensorInventory {
        let per_layer = 19_744 * MIB / 41;
        TensorInventory {
            expert: ClassBytes { bytes: 19_744 * MIB, tensors: 123 },
            attention: ClassBytes { bytes: 1_241 * MIB, tensors: 263 },
            embedding_table: ClassBytes { bytes: 10_987 * MIB, tensors: 1 },
            mtp: ClassBytes { bytes: 8 * MIB, tensors: 26 },
            other: ClassBytes { bytes: 1_503 * MIB, tensors: 498 },
            total_bytes: 33_483 * MIB,
            tensor_count: 911,
            derived_types: vec![8, 12, 13, 14, 23],
            tabulated_types: vec![0, 1, 30],
            blocks_seen: (0..=40).collect(),
            expert_bytes_by_block: (0..41).map(|block| (block, per_layer)).collect(),
            mtp_block: Some(40),
        }
    }

    /// A dense model: no experts, so nothing to demote.
    fn dense_27b() -> TensorInventory {
        TensorInventory {
            expert: ClassBytes::default(),
            attention: ClassBytes { bytes: 3_061 * MIB, tensors: 256 },
            embedding_table: ClassBytes::default(),
            mtp: ClassBytes::default(),
            other: ClassBytes { bytes: 11_453 * MIB, tensors: 335 },
            total_bytes: 14_514 * MIB,
            tensor_count: 591,
            derived_types: vec![],
            tabulated_types: vec![],
            blocks_seen: (0..=63).collect(),
            expert_bytes_by_block: Vec::new(),
            mtp_block: None,
        }
    }

    /// The machine this was all measured on: 8 GiB of VRAM, 17 GiB free RAM.
    const VRAM_8G: Option<u64> = Some(7_106);
    const RAM_17G: u64 = 17 * GIB;

    /// The case the whole module exists for. The old gate refused this model
    /// because 32.77 GiB of weights do not fit in 17 GiB of RAM; the plan that
    /// actually ran at 38 tok/s demotes every layer's experts and streams the
    /// rest.
    #[test]
    fn the_measured_machine_gets_the_plan_that_ran_at_38_tokens_per_second() {
        let plan = plan(&qwen(), RAM_17G, VRAM_8G, 8_192, kv_mb, 4_096)
            .expect("this machine runs this model");
        assert_eq!(plan.gpu_layers, ALL_LAYERS, "attention goes to the card");
        // Every layer, not a partial split: 34 layers measured 8.0 tok/s
        // against 42.79 for all 40. Forty, not forty-one: `blk.40` is the MTP
        // head and carries no experts, and `--n-cpu-moe` names a prefix.
        assert_eq!(plan.cpu_moe_layers, 40, "every layer's experts stay in RAM");
        assert!(plan.moe_cache_mib > 0, "the cache is what made it 38 tok/s");
        assert!(plan.stream_from_disk, "the embedding table is a third of the model");
        assert!(plan.draft_mtp, "the file carries an MTP head");
        assert_eq!(plan.context, 8_192, "the requested context still fits");
    }

    /// The trap: all layers on the card with 32.77 GiB of weights behind 8 GiB
    /// of VRAM measured 5.68 tok/s, slower than the CPU. The planner must never
    /// produce that.
    #[test]
    fn a_card_too_small_for_the_dense_part_is_not_used() {
        // 1 GiB of VRAM cannot hold 2.7 GiB of attention and norms.
        let plan = plan(&qwen(), RAM_17G, Some(1_024), 8_192, kv_mb, 4_096)
            .expect("the CPU can still hold it");
        assert_eq!(plan.gpu_layers, 0, "a card that cannot hold the dense part is no use");
        assert_eq!(plan.cpu_moe_layers, 0);
        assert!(!plan.draft_mtp, "MTP measured slower on a pure CPU run");
    }

    /// A dense model is not this planner's business. It must say so rather than
    /// invent a split that has nothing to split - a separate loader owns that
    /// case, and until it exists the caller's old gate still decides.
    #[test]
    fn a_dense_model_is_declined_rather_than_guessed_at() {
        let refused = plan(&dense_27b(), RAM_17G, VRAM_8G, 32_768, kv_mb, 4_096)
            .expect_err("a dense model is not planned here");
        assert_eq!(
            refused.needed_ram_mb, 0,
            "no number: the caller's own gate decides, and this must not look like an answer"
        );
    }

    /// The refusal survives. A plan that does not fit is still refused, with
    /// both numbers - the gate was never the problem, its input was.
    ///
    /// What is refused here is a machine that cannot hold even the dense part
    /// and the smallest context. 4 GiB of RAM against 2.7 GiB of attention and
    /// norms plus 192 MiB of KV.
    #[test]
    fn a_machine_that_cannot_hold_it_at_all_is_still_refused() {
        let refused = plan(&qwen(), 2 * GIB, None, 8_192, kv_mb, 4_096)
            .expect_err("2 GiB of RAM cannot hold the dense part and a context");
        assert!(refused.needed_ram_mb > refused.free_ram_mb);
        assert_eq!(refused.free_ram_mb, 2 * GIB);
    }

    /// A machine with no card is a machine, not an error.
    #[test]
    fn a_machine_without_a_gpu_gets_a_cpu_plan() {
        let plan = plan(&qwen(), RAM_17G, None, 8_192, kv_mb, 4_096)
            .expect("a CPU can run it");
        assert_eq!(plan.gpu_layers, 0);
        assert!(plan.stream_from_disk);
        // Only the dense part is charged: the experts stream, so a gate that
        // reads this figure sees a model that fits.
        assert_eq!(plan.resident_mb, 2_752, "attention + other + MTP, in MiB");
    }

    /// The gate reads `resident_mb`, not the file size. This is the difference
    /// between refusing a 32.77 GiB model on 17 GiB of RAM and running it.
    #[test]
    fn a_demoted_moe_reports_what_must_stay_resident() {
        let plan = plan(&qwen(), RAM_17G, VRAM_8G, 8_192, kv_mb, 4_096).expect("it fits");
        let per_layer = 19_744 * MIB / 41;
        let demoted_mb = per_layer * 40 / MIB;
        let expected = 1_241 + 1_503 + 8 + demoted_mb * EXPERT_PRIVATE_SHARE.0 / EXPERT_PRIVATE_SHARE.1;
        assert_eq!(plan.resident_mb, expected);
        assert!(
            plan.resident_mb < 33_483 / 3,
            "a third of the file is a claim on RAM, not the whole of it: {} MiB",
            plan.resident_mb
        );
    }

    /// A card with room for everything should not be told to demote anything.
    /// Not reachable on the 8 GB target, but the rule has to hold: a card that
    /// holds the experts gains nothing from sending them to the host.
    #[test]
    fn a_card_that_holds_the_experts_keeps_them() {
        let plan = plan(&qwen(), 64 * GIB, Some(48 * GIB), 32_768, kv_mb, 4_096)
            .expect("a 48 GiB card holds it");
        assert_eq!(plan.cpu_moe_layers, 0, "nothing needs demoting");
        assert_eq!(plan.moe_cache_mib, 0, "a cache for experts already on the card is waste");
        // The embedding table is still a third of the model and still a lookup,
        // so streaming it is right even when the experts are resident.
        assert!(plan.stream_from_disk, "the n-gram table is still paged from disk");
    }

    /// The context is a ceiling the machine may narrow, never a target it
    /// raises.
    #[test]
    fn a_tight_machine_narrows_the_context_rather_than_paging() {
        let plan = plan(&qwen(), 18 * GIB, VRAM_8G, 262_144, kv_mb, 4_096)
            .expect("it fits at a smaller context");
        assert!(plan.context < 262_144, "262k of KV does not fit next to the experts");
        assert!(plan.context >= 4_096, "but it must stay usable, got {}", plan.context);
        assert_eq!(plan.context % 4_096, 0, "rounded to a whole block");
    }

    /// Asking for less than the floor still yields the floor: a context below
    /// the minimum is a conversation that cannot hold its own prompt.
    #[test]
    fn the_context_never_falls_below_the_floor() {
        let plan = plan(&qwen(), RAM_17G, VRAM_8G, 512, kv_mb, 4_096).expect("it fits");
        assert!(plan.context >= 4_096);
    }

    /// An MoE file whose block count cannot be read must still be planned, not
    /// refused: it is a file whose architecture this walk could not see.
    #[test]
    fn an_unreadable_block_count_still_plans() {
        let mut inventory = qwen();
        inventory.blocks_seen.clear();
        let plan = plan(&inventory, RAM_17G, VRAM_8G, 8_192, kv_mb, 4_096).expect("it plans");
        assert!(plan.gpu_layers > 0 || plan.cpu_moe_layers > 0);
    }

    /// The KV cache is spent before the expert cache is, because the first is
    /// what the context costs and the second is only what makes demoted experts
    /// faster.
    ///
    /// Measured the hard way. Giving the cache a flat half of free VRAM and
    /// never charging the KV cache produced a 32k plan asking for 2461 MiB
    /// where 4096 fit, and the engine ran at **22 tok/s** against the 38 of the
    /// configuration that had the whole 4096. The context is not free.
    #[test]
    fn a_larger_context_buys_less_expert_cache() {
        let small = plan(&qwen(), RAM_17G, VRAM_8G, 8_192, kv_mb, 4_096).expect("it fits");
        let large = plan(&qwen(), RAM_17G, VRAM_8G, 32_768, kv_mb, 4_096).expect("it fits");
        assert_eq!(large.context, 32_768, "the requested context still fits in RAM");
        assert!(
            large.moe_cache_mib < small.moe_cache_mib,
            "32k of KV must cost cache: {} MiB against {} MiB",
            large.moe_cache_mib,
            small.moe_cache_mib
        );
        assert!(large.moe_cache_mib > 0, "but it must not cost all of it");
    }

    /// A card with room to spare must fill the cache to its cap rather than
    /// leaving VRAM idle: the measured 4096 MiB was worth 32.81 against 31.14
    /// for none at all.
    ///
    /// A 4k context, because on an 8 GB card that is where 4096 still fits once
    /// the head's experts are charged against the card.
    #[test]
    fn a_roomy_card_fills_the_cache_to_its_cap() {
        let plan = plan(&qwen(), RAM_17G, Some(8_180), 4_096, kv_mb, 4_096).expect("it fits");
        assert_eq!(plan.moe_cache_mib, MOE_CACHE_CAP_MIB);
    }

    /// The MTP head's block carries experts of its own, and they stay on the
    /// card. Measured: demoting 41 blocks instead of 40 cost **5 tok/s**
    /// (37.0 / 37.5 / 40.1 against 31.6 / 32.9) on the same file, the same
    /// prompt and the same cache. Every *draft* needs those experts, so sending
    /// them to the host turns each draft into a round trip and gives back
    /// exactly the gain `--spec-type draft-mtp` was bought for.
    #[test]
    fn the_mtp_heads_experts_stay_on_the_card() {
        let inventory = qwen();
        assert_eq!(
            inventory.expert_layers(),
            40,
            "41 blocks carry experts, but the head's block is not demoted"
        );
        let plan = plan(&inventory, RAM_17G, VRAM_8G, 8_192, kv_mb, 4_096).expect("it fits");
        assert_eq!(plan.cpu_moe_layers, 40);
        assert!(plan.draft_mtp, "the head is still used to draft");
    }

    /// The demotion is monotonic: more VRAM never means fewer experts in RAM.
    #[test]
    fn more_vram_never_demotes_more_experts() {
        let mut previous = u32::MAX;
        for vram in [4_096u64, 7_106, 12_000, 24_000, 48_000] {
            let plan = plan(&qwen(), 64 * GIB, Some(vram), 8_192, kv_mb, 4_096)
                .expect("all of these fit");
            assert!(
                plan.cpu_moe_layers <= previous,
                "{vram} MiB of VRAM demoted {} layers, more than the smaller card's {previous}",
                plan.cpu_moe_layers
            );
            previous = plan.cpu_moe_layers;
        }
    }
}
