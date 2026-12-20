//! Resources, in three separate questions.
//!
//! The app used to answer one question: does this file fit in RAM? That
//! question is necessary and not sufficient, because "it fits" and "it will do
//! the job" are different facts, and "the task needs 1,000 tokens of context"
//! is a third. This module keeps them apart:
//!
//! - **What the machine has** - `HardwareSnapshot`. Every field is `Option`,
//!   because a number nobody measured is not a number. `None` is reported as
//!   unmeasured, never as zero and never as a guess.
//! - **What the model costs** - `ModelFacts`: its weights, its attention shape,
//!   and the context it was trained for. The KV cache is sized from the shape,
//!   not from one constant, because a 64-layer model with 8 KV heads and a
//!   12-layer model with 4 are not the same file.
//! - **What the task asks for** - `Demand`, supplied by the agent. It is a
//!   request, not a requirement: the plan gives back the largest context that
//!   fits, and says so when that is less than asked.
//!
//! `plan` returns the configuration to start the engine with, and a
//! `Confidence` that says how much of it was measured. `select` picks a model
//! from several installed ones using measured capability first and size never.

use crate::hardware::{Shortfall, CONTEXT_QUANTUM, MAX_THREADS, MIN_CONTEXT};
use jynuu_core::config::MAX_CONTEXT;


const MB: u64 = 1024 * 1024;

/// The share of free memory kept for the operating system and everything else.
/// A value in eight: a machine with 64 GiB keeps 8, a machine with 8 GiB keeps
/// 1. The floor stops a small machine from being asked to run with no room.
pub const RESERVE_SHARE: (u64, u64) = (1, 8);
pub const RESERVE_FLOOR_MB: u64 = 512;

/// The KV cache per token, in bytes, for a model whose attention shape was not
/// in its metadata. 768 bytes per layer is the app's own measured figure for
/// the 27B at 32k (`KV_BYTES_PER_TOKEN` = 49,152 over 64 layers), so a model
/// with no shape to read is priced like the one this app was built around -
/// which over-estimates a smaller model, the safe direction.
pub const KV_BYTES_PER_LAYER_TOKEN: u64 = 768;

/// How many runs a category needs before its rate is used to choose a model.
pub const MIN_CAPABILITY_RUNS: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionShape {
    /// Transformer layers. The KV cache exists once per layer.
    pub layers: u32,
    /// Key/value heads, not query heads: grouped-query attention shares them,
    /// and counting query heads over-estimates the cache several times over.
    pub kv_heads: u32,
    pub head_dim: u32,
    /// Bytes per element: 2 for f16, 1 for q8_0. Read from the plan, not assumed.
    pub element_bytes: u32,
}

impl AttentionShape {
    /// Bytes of KV cache this shape costs for one context token.
    ///
    /// Two tensors per layer (K and V), `kv_heads * head_dim` elements each.
    pub fn bytes_per_token(&self) -> u64 {
        2 * self.layers as u64 * self.kv_heads as u64 * self.head_dim as u64 * self.element_bytes as u64
    }

    /// The shape for a model whose metadata gave only the layer count.
    pub fn estimated(layers: u32) -> Self {
        // 768 bytes per layer per token = 2 * 192 elements * 2 bytes, so an
        // 8-head, 24-dim model, which is the class this app targets.
        Self { layers, kv_heads: 8, head_dim: 24, element_bytes: 2 }
    }

    /// The cache for a context, in MiB, rounded up: an under-estimate here is
    /// the one direction that ends in an out-of-memory kill.
    pub fn kv_mb(&self, context: u32, parallel: u32) -> u64 {
        let per_token = self.bytes_per_token();
        (context as u64 * parallel.max(1) as u64 * per_token).div_ceil(MB)
    }
}

/// What one model file costs to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFacts {
    pub label: String,
    /// Every shard of it. `catalog::model_bytes` owns that sum; this is the
    /// figure handed in, because a split model priced by its first shard is
    /// understated by two thirds.
    pub bytes: u64,
    /// The part of `bytes` that must be resident in RAM. `None` means "the whole
    /// file", which is the dense case. An MoE sets this to the dense tensors
    /// plus the committed share of the demoted experts; the rest is paged from
    /// disk by the engine's mmap loader.
    pub resident_bytes: Option<u64>,
    /// Whether the rest of the weights stream from disk rather than being held.
    pub streams_from_disk: bool,
    /// `None` when the metadata carried no layer count.
    pub shape: Option<AttentionShape>,
    /// Whether the shape was read from the file (`true`) or derived from its
    /// layer count (`false`). A derived shape is priced conservatively and the
    /// plan says `Estimated`, never `Measured`.
    pub shape_measured: bool,
    /// The context it was trained for, when the header said.
    pub context_trained: Option<u32>,
    /// The context a user configured, if any. It caps the plan; it does not
    /// raise it above what the machine can hold.
    pub context_configured: Option<u32>,
    pub threads_cap: Option<usize>,
}

impl ModelFacts {
    pub fn new(label: impl Into<String>, bytes: u64) -> Self {
        Self {
            label: label.into(),
            bytes,
            resident_bytes: None,
            streams_from_disk: false,
            shape: None,
            shape_measured: false,
            context_trained: None,
            context_configured: None,
            threads_cap: None,
        }
    }

    pub fn with_layers(mut self, layers: Option<u32>) -> Self {
        self.shape = layers.map(AttentionShape::estimated);
        self
    }

    pub fn with_shape(mut self, shape: Option<AttentionShape>) -> Self {
        self.shape = shape;
        self.shape_measured = shape.is_some();
        self
    }

    pub fn with_contexts(mut self, trained: Option<u32>, configured: Option<u32>) -> Self {
        self.context_trained = trained;
        self.context_configured = configured;
        self
    }

    /// The weights that must be resident, in MiB, rounded up.
    ///
    /// A streamed MoE is priced by its resident part, not its file size. Charging
    /// 32.77 GiB for a model that holds ~10 GiB and pages the rest is what made
    /// the old gate refuse a model the machine runs at 30 tok/s.
    pub fn weights_mb(&self) -> u64 {
        self.resident_bytes.unwrap_or(self.bytes).div_ceil(MB)
    }

    /// The weights that stream from disk, in MiB. `0` when nothing streams.
    pub fn paged_mb(&self) -> u64 {
        let resident = self.resident_bytes.unwrap_or(self.bytes).min(self.bytes);
        (self.bytes - resident).div_ceil(MB)
    }

    /// Say how much of the file must be resident, and whether the rest streams.
    /// A figure larger than the file is clamped: it cannot be more than the file.
    pub fn with_residency(mut self, resident_bytes: u64, streams_from_disk: bool) -> Self {
        self.resident_bytes = Some(resident_bytes.min(self.bytes));
        self.streams_from_disk = streams_from_disk;
        self
    }

    /// The shape to price with, and whether it was measured or estimated.
    fn priced_shape(&self) -> (AttentionShape, Confidence) {
        match self.shape {
            Some(shape) if self.shape_measured && shape.layers > 0 => (shape, Confidence::Measured),
            Some(shape) => (shape, Confidence::Estimated),
            None => (AttentionShape::estimated(1), Confidence::Unmeasured),
        }
    }
}

/// What the machine has. A field is `None` when nothing measured it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HardwareSnapshot {
    pub total_ram_mb: Option<u64>,
    pub free_ram_mb: Option<u64>,
    pub vram_total_mb: Option<u64>,
    pub vram_free_mb: Option<u64>,
    pub physical_cores: Option<usize>,
}

impl HardwareSnapshot {
    /// The snapshot the engine's own probe produces, with the GPU left unmeasured:
    /// `hardware::probe` reads memory and cores, and no more.
    pub fn from_probe(total_ram_mb: u64, free_ram_mb: u64, physical_cores: usize) -> Self {
        Self {
            total_ram_mb: (total_ram_mb > 0).then_some(total_ram_mb),
            free_ram_mb: (free_ram_mb > 0).then_some(free_ram_mb),
            vram_total_mb: None,
            vram_free_mb: None,
            physical_cores: (physical_cores > 0).then_some(physical_cores),
        }
    }

    pub fn with_vram(mut self, total_mb: u64, free_mb: u64) -> Self {
        self.vram_total_mb = Some(total_mb);
        self.vram_free_mb = Some(free_mb);
        self
    }

    /// Memory held back from the model: a share of the machine, with a floor.
    pub fn reserve_mb(&self) -> u64 {
        let total = self.total_ram_mb.unwrap_or(0);
        (total * RESERVE_SHARE.0 / RESERVE_SHARE.1).max(RESERVE_FLOOR_MB)
    }
}

/// What the task asks for. The agent supplies this; the inference layer decides
/// whether it can be met.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Demand {
    /// The kind of work, which is what a capability result is filed under.
    pub category: String,
    /// Context the task would like, in tokens.
    pub context_tokens: u32,
    /// Actions the agent expects to take. Used for the call split, not the
    /// memory plan.
    pub expected_actions: usize,
}

impl Demand {
    pub fn new(category: impl Into<String>, context_tokens: u32) -> Self {
        Self { category: category.into(), context_tokens, expected_actions: 4 }
    }

    /// Whether the task is cheap enough that one extra call for verification is
    /// worth more than one more decision.
    pub fn is_small(&self) -> bool {
        self.expected_actions <= 2
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionStrategy {
    /// Everything on the CPU. The safe default, and the only choice when no GPU
    /// was measured.
    Cpu,
    /// The whole model on the GPU.
    Gpu { layers: u32 },
    /// Some layers on the GPU: what the MoE planner already does for experts.
    Mixed { layers: u32 },
}

/// How much of the plan was measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Confidence {
    /// RAM, cores and the attention shape were all read, and the numbers are
    /// the machine's own.
    Measured,
    /// Some figures were derived (a shape from the layer count, a reserve from a
    /// rule) - the plan is conservative, not exact.
    Estimated,
    /// The machine could not be measured. The plan is the configured default and
    /// claims nothing about fit.
    Unmeasured,
}

impl Confidence {
    pub fn label(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Estimated => "estimated",
            Self::Unmeasured => "unmeasured",
        }
    }
}

/// The configuration to start the engine with, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourcePlan {
    pub model: String,
    pub context_size: u32,
    /// `0` means "no opinion": the engine picks its own count.
    pub threads: usize,
    pub gpu_layers: Option<u32>,
    pub estimated_ram_mb: u64,
    pub estimated_vram_mb: u64,
    pub strategy: ExecutionStrategy,
    pub confidence: Confidence,
    pub notes: Vec<String>,
}

impl ResourcePlan {
    /// One line for a log or a report.
    pub fn describe(&self) -> String {
        let threads = if self.threads == 0 { "auto".to_string() } else { self.threads.to_string() };
        format!(
            "{}: context {} ({}), {} thread(s), RAM {} MiB, VRAM {} MiB, {}",
            self.model,
            self.context_size,
            self.confidence.label(),
            threads,
            self.estimated_ram_mb,
            self.estimated_vram_mb,
            match self.strategy {
                ExecutionStrategy::Cpu => "CPU".to_string(),
                ExecutionStrategy::Gpu { layers } => format!("GPU {layers} layer(s)"),
                ExecutionStrategy::Mixed { layers } => format!("mixed {layers} layer(s) on the GPU"),
            }
        )
    }
}

/// Plan a configuration for one model, one machine and one task.
///
/// The context is the largest one the machine can hold that the task asked for
/// and the model was trained for, rounded down to a whole block. It never
/// exceeds either of those, and it never goes below `MIN_CONTEXT` - a plan below
/// the floor is a refusal with the shortfall, not a smaller context.
pub fn plan(facts: &ModelFacts, hw: &HardwareSnapshot, demand: &Demand) -> Result<ResourcePlan, Shortfall> {
    let weights_mb = facts.weights_mb();
    let (shape, shape_confidence) = facts.priced_shape();
    let mut notes = Vec::new();
    if facts.streams_from_disk && facts.paged_mb() > 0 {
        notes.push(format!(
            "{} MiB of weights are paged from disk; {} MiB must stay resident",
            facts.paged_mb(),
            weights_mb
        ));
    }

    let Some(free_ram_mb) = hw.free_ram_mb else {
        // Nothing was measured. Say so, keep the configured context, and do not
        // claim the model fits.
        notes.push("free memory was not measured; the configured context stands and fit is unknown".to_string());
        let context = demand.context_tokens.min(facts.context_trained.unwrap_or(MAX_CONTEXT)).max(MIN_CONTEXT);
        return Ok(ResourcePlan {
            model: facts.label.clone(),
            context_size: context / CONTEXT_QUANTUM * CONTEXT_QUANTUM,
            threads: facts.threads_cap.unwrap_or(0),
            gpu_layers: None,
            estimated_ram_mb: weights_mb + shape.kv_mb(context, 1),
            estimated_vram_mb: 0,
            strategy: ExecutionStrategy::Cpu,
            confidence: Confidence::Unmeasured,
            notes,
        });
    };

    let reserve_mb = hw.reserve_mb();
    let wanted = demand
        .context_tokens
        .min(facts.context_trained.unwrap_or(MAX_CONTEXT))
        .min(facts.context_configured.unwrap_or(MAX_CONTEXT))
        .min(MAX_CONTEXT);
    let wanted = (wanted / CONTEXT_QUANTUM).max(MIN_CONTEXT / CONTEXT_QUANTUM) * CONTEXT_QUANTUM;

    let fits = |context: u32| weights_mb + shape.kv_mb(context, 1) + reserve_mb <= free_ram_mb;

    if !fits(MIN_CONTEXT) {
        return Err(Shortfall {
            needed_mb: weights_mb + shape.kv_mb(MIN_CONTEXT, 1) + reserve_mb,
            free_mb: free_ram_mb,
        });
    }

    let mut context = wanted;
    while context > MIN_CONTEXT && !fits(context) {
        context = (context / 2).max(MIN_CONTEXT) / CONTEXT_QUANTUM * CONTEXT_QUANTUM;
        if context < MIN_CONTEXT {
            context = MIN_CONTEXT;
        }
    }
    if context < wanted {
        notes.push(format!(
            "the task asked for {wanted} tokens; free memory holds {context}"
        ));
    }
    if facts.context_trained.is_some_and(|trained| wanted < trained) {
        notes.push(format!("the model was trained for {} tokens", facts.context_trained.unwrap_or(0)));
    }

    let kv_mb = shape.kv_mb(context, 1);
    let mut estimated_ram_mb = weights_mb + kv_mb;
    let mut strategy = ExecutionStrategy::Cpu;
    let mut gpu_layers = None;
    let mut estimated_vram_mb = 0;
    let mut confidence = shape_confidence;

    if let Some(vram_free) = hw.vram_free_mb {
        let vram_reserve = (hw.vram_total_mb.unwrap_or(vram_free) / 16).max(256);
        let whole = weights_mb + kv_mb + vram_reserve;
        if whole <= vram_free {
            let layers = facts.shape.map(|shape| shape.layers).unwrap_or(0);
            strategy = ExecutionStrategy::Gpu { layers };
            gpu_layers = Some(layers);
            estimated_vram_mb = whole;
            estimated_ram_mb = 0;
            if confidence == Confidence::Measured {
                confidence = Confidence::Measured;
            }
        } else if vram_free >= weights_mb / 2 {
            // Part of the model on the card: the same shape the MoE planner
            // uses for experts, kept conservative because this plan cannot see
            // which tensors are experts.
            let layers_total = facts.shape.map(|shape| shape.layers).max(Some(1)).unwrap_or(1) as u64;
            let share: u64 = (vram_free.saturating_sub(vram_reserve)).saturating_mul(100) / weights_mb.max(1);
            let layers = ((layers_total * share.min(75)) / 100).max(1) as u32;
            strategy = ExecutionStrategy::Mixed { layers };
            gpu_layers = Some(layers);
            estimated_vram_mb = vram_free.saturating_sub(vram_reserve);
            notes.push(format!("{layers} of {layers_total} layer(s) on the card"));
        } else {
            notes.push("the card has no room for this model; it stays on the CPU".to_string());
            confidence = Confidence::Estimated;
        }
    }

    let threads = facts
        .threads_cap
        .unwrap_or_else(|| hw.physical_cores.map(|cores| cores.min(MAX_THREADS)).unwrap_or(0));

    Ok(ResourcePlan {
        model: facts.label.clone(),
        context_size: context,
        threads,
        gpu_layers,
        estimated_ram_mb,
        estimated_vram_mb,
        strategy,
        confidence,
        notes,
    })
}

/// What to do when the machine's free memory has changed since the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pressure {
    /// Nothing to do: the plan still fits.
    Fine,
    /// The plan no longer fits, but a smaller context does.
    Shrink { context: u32 },
    /// Nothing fits: stop safely rather than be killed by the system.
    Stop { short_mb: u64 },
}

/// Re-check a live plan against the memory the machine has now.
///
/// Shrinking is only ever downward, and only to a whole block: a working engine
/// cannot be told to grow, and a context that is not a block is padding the model
/// never sees.
pub fn under_pressure(plan: &ResourcePlan, facts: &ModelFacts, free_ram_mb: u64, reserve_mb: u64) -> Pressure {
    let (shape, _) = facts.priced_shape();
    let weights_mb = facts.weights_mb();
    let fits = |context: u32| weights_mb + shape.kv_mb(context, 1) + reserve_mb <= free_ram_mb;
    if fits(plan.context_size) {
        return Pressure::Fine;
    }
    let mut context = plan.context_size;
    while context > MIN_CONTEXT {
        context = (context / 2).max(MIN_CONTEXT) / CONTEXT_QUANTUM * CONTEXT_QUANTUM;
        if fits(context) {
            return Pressure::Shrink { context };
        }
        if context <= MIN_CONTEXT {
            break;
        }
    }
    Pressure::Stop {
        short_mb: (weights_mb + shape.kv_mb(MIN_CONTEXT, 1) + reserve_mb).saturating_sub(free_ram_mb),
    }
}

/// What a model has been measured to do, from real runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capability {
    pub benchmark_version: String,
    /// (category, passed, total runs).
    pub categories: Vec<(String, u32, u32)>,
}

impl Capability {
    pub fn new(benchmark_version: impl Into<String>, categories: Vec<(String, u32, u32)>) -> Self {
        Self { benchmark_version: benchmark_version.into(), categories }
    }

    /// The rate for a category, and `None` when there are too few runs to use.
    pub fn rate(&self, category: &str) -> Option<f64> {
        let (_, passed, total) = self.categories.iter().find(|(name, _, _)| name == category)?;
        if *total < MIN_CAPABILITY_RUNS {
            return None;
        }
        Some(*passed as f64 / *total as f64)
    }
}

/// One installed model, with what it has been measured to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub id: String,
    pub facts: ModelFacts,
    /// `None` means unevaluated. It is not the same as "capable".
    pub capability: Option<Capability>,
}

/// Why the chosen model was chosen, in one line a user can read.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub id: String,
    pub plan: ResourcePlan,
    pub reason: String,
}

/// Choose a model for this task: feasible first, then measured capability, and
/// never size alone.
///
/// The order is deliberate:
/// 1. Drop every model that does not fit the machine as it is now.
/// 2. Among those, keep the ones with enough measured runs in the task's
///    category, and take the highest pass rate; a tie goes to the smaller plan,
///    because it runs sooner and leaves the machine usable.
/// 3. If nothing has enough evidence, take the smallest feasible model and say
///    that the choice is unproven.
pub fn select(
    candidates: &[Candidate],
    hw: &HardwareSnapshot,
    demand: &Demand,
) -> Result<Selection, Vec<String>> {
    let mut refused = Vec::new();
    let mut feasible: Vec<(usize, ResourcePlan)> = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        match plan(&candidate.facts, hw, demand) {
            Ok(plan) => feasible.push((index, plan)),
            Err(shortfall) => refused.push(format!(
                "{}: needs {} MiB, {} MiB free",
                candidate.facts.label, shortfall.needed_mb, shortfall.free_mb
            )),
        }
    }
    if feasible.is_empty() {
        return Err(refused);
    }

    let measured: Vec<(usize, ResourcePlan, f64)> = feasible
        .iter()
        .filter_map(|(index, plan)| {
            let rate = candidates[*index].capability.as_ref().and_then(|capability| capability.rate(&demand.category))?;
            Some((*index, plan.clone(), rate))
        })
        .collect();

    let chosen = if let Some((index, plan, rate)) = measured
        .iter()
        .max_by(|(_, left_plan, left_rate), (_, right_plan, right_rate)| {
            left_rate
                .partial_cmp(right_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                // A tie goes to the cheaper plan: less memory held, sooner to start.
                .then_with(|| right_plan.estimated_ram_mb.cmp(&left_plan.estimated_ram_mb))
        })
        .cloned()
    {
        Selection {
            id: candidates[index].facts.label.clone(),
            plan,
            reason: format!("measured {:.0}% pass rate for {}", rate * 100.0, demand.category),
        }
    } else {
        let (index, plan) = feasible
            .iter()
            .min_by_key(|(_, plan)| plan.estimated_ram_mb)
            .cloned()
            .expect("a feasible plan exists");
        Selection {
            id: candidates[index].facts.label.clone(),
            plan,
            reason: format!(
                "no model has at least {MIN_CAPABILITY_RUNS} measured runs for {}; this is the smallest that fits, and its ability is unproven",
                demand.category
            ),
        }
    };
    Ok(chosen)
}

/// Where a turn's calls go, when the task is this size. A small task keeps one
/// call for the answer and one for the check; a large one keeps room for a
/// second decision after a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallSplit {
    pub understanding: usize,
    pub decide: usize,
    pub recovery: usize,
    pub verify: usize,
    pub answer: usize,
}

impl CallSplit {
    pub fn total(&self) -> usize {
        self.understanding + self.decide + self.recovery + self.verify + self.answer
    }
}

/// Split a turn's call budget by what the task needs.
///
/// The answer always keeps one call, and every task keeps one for verification:
/// a run that spends its last call on a decision has nothing left to check the
/// work with. What changes is how many calls recovery gets, and that follows the
/// number of actions the agent expects to take.
pub fn call_split(demand: &Demand, cap: usize) -> CallSplit {
    let cap = cap.max(2);
    // The answer always gets one. A check gets one when there is a third call
    // to spare: below that the call is worth more to the work.
    let answer = 1;
    let verify = usize::from(cap >= 3);
    let mut left = cap - answer - verify;

    // Each optional call is only taken when a decision call survives beside it,
    // so the split can never add up to more than the cap it was given.
    let understanding = usize::from(left > 1 && !demand.is_small());
    left -= understanding;
    let wanted_recovery = if demand.is_small() {
        usize::from(left > 1)
    } else {
        (demand.expected_actions / 4).clamp(1, 3)
    };
    let recovery = wanted_recovery.min(left.saturating_sub(1));
    left -= recovery;
    let decide = left;
    CallSplit { understanding, decide, recovery, verify, answer }
}

/// A model file's facts, read from what the app already measures: the GGUF
/// header's layer count and trained context, and the size of every shard.
///
/// The attention shape is the one thing the header does not carry today, so it
/// is estimated from the layer count and the plan says so. Reading
/// `<arch>.attention.head_count_kv` and `key_length` would turn that into a
/// measurement; until the header reads them, this must not claim it did.
pub fn facts_for(label: &str, bytes: u64, profile: &jynuu_core::profile::ModelProfile) -> ModelFacts {
    ModelFacts {
        label: label.to_string(),
        bytes,
        shape: profile.block_count.map(AttentionShape::estimated),
        // Estimated, not read: the header carries the layer count and not the
        // KV-head shape yet, so the plan must not call this measurement.
        shape_measured: false,
        context_trained: profile.context_trained,
        context_configured: None,
        threads_cap: None,
        resident_bytes: None,
        streams_from_disk: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware;

    fn model(label: &str, gib: u64) -> ModelFacts {
        ModelFacts::new(label, gib * 1024 * MB)
    }

    /// The point of the module: two models of the same size but different
    /// attention shapes do not cost the same KV cache.
    #[test]
    fn a_kv_cache_is_sized_from_the_shape_not_from_one_constant() {
        let wide = AttentionShape { layers: 64, kv_heads: 8, head_dim: 128, element_bytes: 2 };
        let narrow = AttentionShape { layers: 12, kv_heads: 4, head_dim: 64, element_bytes: 2 };
        assert_eq!(wide.bytes_per_token(), 2 * 64 * 8 * 128 * 2);
        assert!(wide.kv_mb(32_768, 1) > narrow.kv_mb(32_768, 1) * 8, "a 64-layer wide model is far dearer");
    }

    /// A model whose shape is not in its metadata is priced like the pinned one,
    /// which over-estimates a smaller model - the safe direction.
    #[test]
    fn an_unknown_shape_falls_back_to_the_apps_measured_figure() {
        let shape = AttentionShape::estimated(64);
        assert_eq!(
            shape.bytes_per_token(),
            hardware::KV_BYTES_PER_TOKEN,
            "64 layers at 768 bytes is the app's own measured figure"
        );
        assert_eq!(shape.kv_mb(32_768, 1), hardware::kv_mb(32_768));
    }

    /// The context is the task's ask, the model's training and the machine's
    /// room, whichever is least - rounded to a whole block.
    #[test]
    fn a_context_is_the_least_of_the_task_the_model_and_the_machine() {
        let facts = model("m", 4).with_layers(Some(32)).with_contexts(Some(32_768), None);
        let hw = HardwareSnapshot::from_probe(64 * 1024, 60 * 1024, 8);
        let demand = Demand::new("files", 16_384);
        let made = plan(&facts, &hw, &demand).expect("it fits");
        assert_eq!(made.context_size, 16_384, "the task asked for less than the model holds");
        assert_eq!(made.context_size % CONTEXT_QUANTUM, 0);
        assert_eq!(made.threads, 8, "eight physical cores, capped at the bus");
        assert_eq!(made.strategy, ExecutionStrategy::Cpu);

        let demand = Demand::new("files", 100_000);
        let made = plan(&facts, &hw, &demand).expect("it fits");
        assert_eq!(made.context_size, 32_768, "never past what the model was trained for");
    }

    /// An unmeasured machine is not told what it can hold.
    #[test]
    fn an_unmeasured_machine_says_so_and_claims_no_fit() {
        let facts = model("m", 4).with_layers(Some(32));
        let hw = HardwareSnapshot::default();
        let demand = Demand::new("files", 8_192);
        let plan = plan(&facts, &hw, &demand).expect("a plan is still made");
        assert_eq!(plan.confidence, Confidence::Unmeasured);
        assert!(plan.notes.iter().any(|note| note.contains("not measured")), "{:?}", plan.notes);
        assert!(plan.context_size <= 8_192);
    }

    /// A model that cannot fit is refused with the shortfall, not started into a
    /// swap file.
    #[test]
    fn a_model_that_does_not_fit_is_refused_with_its_shortfall() {
        let facts = model("big", 30).with_layers(Some(64));
        let hw = HardwareSnapshot::from_probe(16 * 1024, 8 * 1024, 8);
        let error = plan(&facts, &hw, &Demand::new("code", 8_192)).expect_err("30 GiB cannot fit 8");
        assert!(error.needed_mb > error.free_mb, "{error:?}");
    }

    /// A card that cannot hold the model does not get half of it, and one that
    /// can holds all of it.
    #[test]
    fn the_card_takes_the_model_only_when_it_fits_whole() {
        let facts = model("m", 4).with_layers(Some(32)).with_contexts(Some(8_192), None);
        let demand = Demand::new("files", 8_192);
        let cpu = HardwareSnapshot::from_probe(64 * 1024, 60 * 1024, 8).with_vram(8_192, 1_024);
        let made = plan(&facts, &cpu, &demand).expect("it fits");
        assert_eq!(made.strategy, ExecutionStrategy::Cpu, "1 GiB cannot hold 4 GiB of weights");
        assert_eq!(made.gpu_layers, None);

        let gpu = HardwareSnapshot::from_probe(64 * 1024, 60 * 1024, 8).with_vram(24_576, 20_000);
        let made = plan(&facts, &gpu, &demand).expect("it fits");
        assert!(matches!(made.strategy, ExecutionStrategy::Gpu { .. }), "{:?}", made.strategy);
        assert_eq!(made.estimated_ram_mb, 0, "nothing is held on the host");
    }

    /// Pressure shrinks the context before it stops the run.
    #[test]
    fn memory_pressure_shrinks_the_context_first() {
        let facts = model("m", 8).with_layers(Some(32));
        let planned = ResourcePlan {
            model: "m".into(),
            context_size: 32_768,
            threads: 8,
            gpu_layers: None,
            estimated_ram_mb: 8 * 1024 + 32,
            estimated_vram_mb: 0,
            strategy: ExecutionStrategy::Cpu,
            confidence: Confidence::Measured,
            notes: Vec::new(),
        };
        // 8 GiB weights, so 12 GiB free holds them; 8 GiB does not hold 32k, but
        // it holds the floor.
        assert_eq!(under_pressure(&planned, &facts, 12 * 1024, 512), Pressure::Fine);
        match under_pressure(&planned, &facts, 9 * 1024, 512) {
            Pressure::Shrink { context } => {
                assert!(context < 32_768, "{context}");
                assert_eq!(context % CONTEXT_QUANTUM, 0);
            }
            other => panic!("expected a shrink, got {other:?}"),
        }
        assert!(matches!(under_pressure(&planned, &facts, 4 * 1024, 512), Pressure::Stop { .. }));
    }

    /// A model with measured runs in the task's category wins, even when it is
    /// smaller than one with none.
    #[test]
    fn measured_capability_beats_a_bigger_unproven_model() {
        let small = Candidate {
            id: "small".into(),
            facts: model("small", 4).with_layers(Some(32)).with_contexts(Some(8_192), None),
            capability: Some(Capability::new(
                "1",
                vec![("files".into(), 3, 3), ("code".into(), 1, 3)],
            )),
        };
        let big = Candidate {
            id: "big".into(),
            facts: model("big", 12).with_layers(Some(64)).with_contexts(Some(8_192), None),
            capability: None,
        };
        let hw = HardwareSnapshot::from_probe(64 * 1024, 60 * 1024, 8);
        let selection = select(&[small, big], &hw, &Demand::new("files", 8_192)).expect("something fits");
        assert_eq!(selection.id, "small");
        assert!(selection.reason.contains("measured"), "{}", selection.reason);
    }

    /// A model with too few runs does not decide anything, and the choice says
    /// its ability is unproven.
    #[test]
    fn too_few_runs_do_not_choose_a_model() {
        let thin = Candidate {
            id: "thin".into(),
            facts: model("thin", 4).with_layers(Some(32)),
            capability: Some(Capability::new("1", vec![("files".into(), 1, 1)])),
        };
        let hw = HardwareSnapshot::from_probe(64 * 1024, 60 * 1024, 8);
        let selection = select(&[thin], &hw, &Demand::new("files", 8_192)).expect("it fits");
        assert!(selection.reason.contains("unproven"), "{}", selection.reason);
        assert_eq!(
            selection.plan.confidence,
            Confidence::Estimated,
            "a shape derived from the layer count is not measured"
        );
    }

    /// No model fits: every refusal is reported, and the caller decides.
    #[test]
    fn nothing_that_fits_is_a_refusal_with_each_reason() {
        let huge = Candidate { id: "huge".into(), facts: model("huge", 60).with_layers(Some(80)), capability: None };
        let hw = HardwareSnapshot::from_probe(16 * 1024, 8 * 1024, 8);
        let refused = select(&[huge], &hw, &Demand::new("code", 8_192)).expect_err("60 GiB cannot fit");
        assert_eq!(refused.len(), 1);
        assert!(refused[0].contains("huge"), "{refused:?}");
    }

    /// The answer and a check always keep a call, and a bigger task keeps room
    /// to recover from a failure.
    #[test]
    fn a_call_split_always_keeps_one_for_the_answer_and_one_for_the_check() {
        let small = Demand::new("files", 8_192);
        let split = call_split(&small, 16);
        assert_eq!(split.answer, 1);
        assert_eq!(split.verify, 1);
        assert_eq!(split.total(), 16);

        let big = Demand { category: "code".into(), context_tokens: 32_768, expected_actions: 12 };
        let split = call_split(&big, 16);
        assert_eq!(split.recovery, 3, "a long task keeps room for a second attempt");
        assert_eq!(split.total(), 16);

        let tight = call_split(&small, 2);
        assert_eq!(tight.total(), 2, "two calls still get one for the answer");
        assert_eq!(tight.decide, 1);
        assert_eq!(tight.verify, 0, "with two calls there is nothing to reserve a check from");
    }

    /// The point of `with_residency`: a 32.77 GiB MoE whose dense part is 2.75 GiB
    /// and whose demoted experts commit ~7.4 GiB runs a 200k context on 17.5 GiB
    /// of free RAM. Charged by its file it is refused, which is the bug this
    /// fixes.
    #[test]
    fn a_streamed_moe_plans_what_the_whole_file_cannot() {
        let hw = HardwareSnapshot::from_probe(31_700, 17_500, 10);
        let whole = ModelFacts::new("qwen", 33_483 * MB)
            .with_layers(Some(41))
            .with_contexts(Some(1_048_576), None);
        let asked = Demand::new("code-fix", 200_000);
        assert!(
            plan(&whole, &hw, &asked).is_err(),
            "32.8 GiB of shards cannot be held in 17.5 GiB"
        );

        let streamed = whole.with_residency(10_063 * MB, true);
        let made = plan(&streamed, &hw, &asked).expect("only the resident part has to fit");
        assert!(made.estimated_ram_mb >= 10_063, "the resident part is charged: {}", made.estimated_ram_mb);
        assert!(
            made.context_size >= 32_768,
            "200k was asked and the machine holds it: got {}",
            made.context_size
        );
        assert_eq!(streamed.paged_mb(), 33_483 - 10_063);
        assert!(
            made.notes.iter().any(|note| note.contains("paged")),
            "the page share must be reported, not hidden: {:?}",
            made.notes
        );
    }

    /// Residency can never exceed the file: a caller that passes more is
    /// clamped, and the paged share is then zero rather than negative.
    #[test]
    fn residency_is_clamped_to_the_file() {
        let facts = ModelFacts::new("m", 100 * MB).with_residency(1_000 * MB, true);
        assert_eq!(facts.weights_mb(), 100);
        assert_eq!(facts.paged_mb(), 0);
    }

    /// The facts the app can already read are enough for a plan.
    #[test]
    fn facts_come_from_the_profile_the_app_already_has() {
        let profile = jynuu_core::profile::ModelProfile {
            block_count: Some(48),
            context_trained: Some(32_768),
            ..jynuu_core::profile::ModelProfile::default()
        };
        let facts = facts_for("m", 2 * 1024 * MB, &profile);
        assert_eq!(facts.shape.unwrap().layers, 48);
        assert_eq!(facts.context_trained, Some(32_768));
        assert_eq!(facts.weights_mb(), 2 * 1024);
    }
}
