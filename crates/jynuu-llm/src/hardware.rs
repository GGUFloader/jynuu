//! Fitting the engine to the machine it runs on.
//!
//! The catalogue model is a large process at a 32k context. On a 16 GiB desktop
//! that is most of the machine, and asking for 32k anyway does not make the app
//! slow - it makes the machine unusable: Windows pages the KV cache out, decode
//! drops to a crawl, and every other window stalls behind the page fault. The
//! fix is not a smaller constant, because the same binary has to be right on a
//! 64 GiB workstation too. It is to read the machine at launch and size the
//! context to the RAM that is actually free, which is what this module does.
//!
//! Three numbers come out of it, and all three are the engine's command line:
//!
//! - `-c`: the context, fitted to free RAM rather than fixed at 32k.
//! - `-t` / `-tb`: the physical core count, capped where more threads stop
//!   paying, instead of llama.cpp's guess.
//! - a refusal, when the weights do not fit at all. Starting a run that spends
//!   its life in the page file is worse than saying so.

use std::path::Path;

/// The smallest context worth starting an engine for. Below this the system
/// prompt and one turn of history do not fit, so the engine would be running
/// to answer a question it cannot hold.
pub const MIN_CONTEXT: u32 = 4_096;

/// Contexts are rounded down to this. llama.cpp sizes a KV cache in whole
/// blocks, so an odd number is padding the model never sees.
pub const CONTEXT_QUANTUM: u32 = 4_096;

/// RAM the context must leave alone once the weights are resident: this app,
/// the OS, and whatever the user has open behind it.
pub const RESERVE_MB: u64 = 1_024;

/// Of the RAM left after the weights and the reserve, the share a KV cache may
/// claim. The rest is headroom for the compute buffer, which grows with the
/// batch, and for the fact that `available_memory` is a snapshot taken before
/// the engine allocated anything.
pub const KV_SHARE: (u64, u64) = (6, 10);

/// KV bytes per context token for the shipped model, from the measured 1.5 GiB
/// at 32k. It over-estimates for the smaller tiers - a 12B holds about half
/// this - which is the safe direction: the context comes out smaller than the
/// machine could take, never larger.
pub const KV_BYTES_PER_TOKEN: u64 = 49_152;

/// Where adding threads stops paying.
///
/// Decode is bound by memory bandwidth, not by arithmetic: past the point where
/// the bus is saturated, each extra thread adds a barrier per token and buys
/// nothing. On a hybrid part the efficiency cores are slower than the bus, so
/// counting them is counting against the run. Eight is where the shipped
/// model saturates on the class of machine this app targets.
pub const MAX_THREADS: usize = 8;

const MB: u64 = 1024 * 1024;

/// How much RAM a context of this size costs.
pub fn kv_mb(context: u32) -> u64 {
    (context as u64 * KV_BYTES_PER_TOKEN + MB - 1) / MB
}

/// What the machine is short of, when the model does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shortfall {
    /// Weights plus the smallest context worth running.
    pub needed_mb: u64,
    pub free_mb: u64,
}

impl Shortfall {
    /// The message a user reads instead of a machine that has stopped
    /// responding. It names the file, both numbers, and the two ways out.
    pub fn message(&self, model: &Path) -> String {
        let name = model
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| model.display().to_string());
        format!(
            "{name} needs about {:.1} GiB of free RAM and only {:.1} GiB is available. \
             Close other applications and try again, or load a smaller model.",
            self.needed_mb as f64 / 1024.0,
            self.free_mb as f64 / 1024.0,
        )
    }
}

/// The context this machine can hold, or why it holds none.
///
/// Pure, so the arithmetic is a test rather than a hope: every caller passes
/// the numbers it would have read, and the launch path is the only thing that
/// reads a real machine.
pub fn fit_context(free_ram_mb: u64, model_bytes: u64) -> Result<u32, Shortfall> {
    let weights_mb = model_bytes / MB;
    let needed_mb = weights_mb + kv_mb(MIN_CONTEXT);
    if free_ram_mb < needed_mb {
        return Err(Shortfall {
            needed_mb,
            free_mb: free_ram_mb,
        });
    }
    // What is left after the weights, then after the reserve, is what a cache
    // may spend - and only the share of it, because the compute buffer and the
    // engine's own allocations are not in this sum.
    let spendable_mb = (free_ram_mb - weights_mb)
        .saturating_sub(RESERVE_MB)
        .saturating_mul(KV_SHARE.0)
        / KV_SHARE.1;
    let tokens = spendable_mb.saturating_mul(MB) / KV_BYTES_PER_TOKEN;
    let clamped = tokens.min(jynuu_core::config::MAX_CONTEXT as u64) as u32;
    // Floor first, then round: a budget of zero still has to yield the minimum
    // the caller was told it would get.
    Ok(clamped.max(MIN_CONTEXT) / CONTEXT_QUANTUM * CONTEXT_QUANTUM)
}

/// The thread count to derive from a machine with this many physical cores.
///
/// Zero means "unknown", and the caller passes no `-t` at all rather than
/// inventing a count: an engine told to run on one thread when it could see
/// sixteen is slower than an engine left to decide.
pub fn threads_for(physical_cores: usize) -> usize {
    physical_cores.min(MAX_THREADS)
}

/// What this machine is, and what it can hold of this model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareProfile {
    pub total_ram_mb: u64,
    pub free_ram_mb: u64,
    pub physical_cores: usize,
    /// `0` means no opinion; see `threads_for`.
    pub threads: usize,
    /// The context free RAM allows. The configured context is applied on top,
    /// and the smaller of the two is what the engine is started with.
    pub context: u32,
}

impl HardwareProfile {
    /// Total RAM, free RAM and physical core count, in MiB and cores. `None`
    /// on a machine that cannot be measured, which is not a machine that
    /// cannot run.
    pub fn measure() -> Option<(u64, u64, usize)> {
        measure()
    }

    /// Assemble a profile from numbers that were already read. Pure, so the
    /// wiring between the three decisions is testable without a machine.
    pub fn build(
        total_ram_mb: u64,
        free_ram_mb: u64,
        physical_cores: usize,
        model_bytes: u64,
    ) -> Result<Self, Shortfall> {
        Ok(Self {
            total_ram_mb,
            free_ram_mb,
            physical_cores,
            threads: threads_for(physical_cores),
            context: fit_context(free_ram_mb, model_bytes)?,
        })
    }

    /// Read the machine, then fit this model to it.
    pub fn for_model(model: &Path) -> Result<Self, Shortfall> {
        // Every shard, not the file the engine opens: a split model measured by
        // its first shard would be fitted as a third of its size, and the
        // refusal below is the only thing standing between a machine and the
        // page file.
        let bytes = jynuu_core::model_bytes(model);
        match measure() {
            Some((total_ram_mb, free_ram_mb, physical_cores)) => {
                Self::build(total_ram_mb, free_ram_mb, physical_cores, bytes)
            }
            // A machine that cannot be measured is not a machine that cannot
            // run. With no numbers there is nothing to fit, so the configured
            // context stands and the engine picks its own thread count - the
            // behaviour of every build before this module existed.
            None => Ok(Self {
                total_ram_mb: 0,
                free_ram_mb: 0,
                physical_cores: 0,
                threads: 0,
                context: jynuu_core::config::MAX_CONTEXT,
            }),
        }
    }

    /// Read the machine for its shape, with a context the caller already fitted.
    ///
    /// [`Self::for_model`] sizes a model by its whole file, and for an MoE whose
    /// experts are demoted to the host that is the wrong number: the 35B is
    /// 32.77 GiB on disk and runs in 17 GiB of RAM because 87.7% of it is
    /// pageable expert weights. So when an execution plan exists it has already
    /// answered the fitting question, and what is still wanted from the machine
    /// is its thread count and the RAM figures the log line prints.
    pub fn for_machine(context: u32) -> Self {
        match measure() {
            Some((total_ram_mb, free_ram_mb, physical_cores)) => Self {
                total_ram_mb,
                free_ram_mb,
                physical_cores,
                threads: threads_for(physical_cores),
                context,
            },
            None => Self {
                total_ram_mb: 0,
                free_ram_mb: 0,
                physical_cores: 0,
                threads: 0,
                context,
            },
        }
    }

    /// One line for the log: what was read and what it decided.
    pub fn describe(&self) -> String {
        format!(
            "{:.1} GiB RAM ({:.1} GiB free), {} physical core(s), {} thread(s), context {}",
            self.total_ram_mb as f64 / 1024.0,
            self.free_ram_mb as f64 / 1024.0,
            self.physical_cores,
            self.threads,
            self.context,
        )
    }
}

/// Total RAM, free RAM and physical core count, in megabytes where the caller
/// wants megabytes.
fn measure() -> Option<(u64, u64, usize)> {
    let mut system = sysinfo::System::new().ok()?;
    system.refresh_memory();
    let total = system.total_memory() / MB;
    let free = system.available_memory() / MB;
    let cores = sysinfo::System::physical_core_count().unwrap_or(0);
    if total == 0 {
        return None;
    }
    Some((total, free, cores))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024;

    /// A weights blob of about 7.2 GiB: a stand-in size for the fit arithmetic.
    const WEIGHTS_BYTES: u64 = 7_400 * MB;

    /// The fit is a ceiling, not a setting: on a machine with room to spare it
    /// must not narrow what the app asks for.
    #[test]
    fn a_generous_machine_does_not_narrow_the_configured_context() {
        let context = fit_context(20 * GIB, WEIGHTS_BYTES).expect("it fits");
        assert!(
            context >= jynuu_core::config::DEFAULT_CONTEXT,
            "20 GiB free must still allow the default 32k, got {context}"
        );
    }

    /// The case this module exists for: a 16 GiB desktop with the browser open
    /// has ~8 GiB free, and 32k of KV on top of 7.2 GiB of weights does not
    /// fit in it.
    #[test]
    fn a_tight_machine_gets_a_smaller_context_instead_of_a_page_file() {
        let context = fit_context(8 * GIB, WEIGHTS_BYTES).expect("it still fits");
        assert!(
            context < jynuu_core::config::DEFAULT_CONTEXT,
            "8 GiB free cannot hold the default 32k on top of the weights"
        );
        assert!(context >= MIN_CONTEXT, "but it must stay usable: {context}");
        assert_eq!(context % CONTEXT_QUANTUM, 0, "rounded to a whole block");
    }

    #[test]
    fn a_model_that_does_not_fit_is_refused_with_the_shortfall() {
        let shortfall = fit_context(4 * GIB, WEIGHTS_BYTES).expect_err("4 GiB cannot hold it");
        assert!(shortfall.needed_mb > shortfall.free_mb);
        assert_eq!(shortfall.free_mb, 4 * GIB);
        assert!(
            shortfall.needed_mb >= WEIGHTS_BYTES / MB,
            "the weights alone are the floor of what is needed"
        );

        let message = shortfall.message(Path::new("C:/models/qwen.gguf"));
        assert!(message.contains("qwen.gguf"), "{message}");
        assert!(message.contains("GiB"), "the numbers are named: {message}");
        assert!(message.contains("smaller model"), "and so is the way out");
    }

    #[test]
    fn more_free_ram_never_buys_less_context() {
        let mut previous = 0;
        for free_gib in 8..=24 {
            let context = fit_context(free_gib * GIB, WEIGHTS_BYTES).expect("it fits");
            assert!(
                context >= previous,
                "{free_gib} GiB gave {context}, less than the {previous} the smaller machine got"
            );
            previous = context;
        }
    }

    #[test]
    fn a_context_is_always_a_whole_block_above_the_floor() {
        for free_mb in [7_600, 8_000, 9_123, 12_345, 16_000, 65_536] {
            let context = fit_context(free_mb, WEIGHTS_BYTES).expect("it fits");
            assert_eq!(context % CONTEXT_QUANTUM, 0, "{free_mb} MB gave {context}");
            assert!(context >= MIN_CONTEXT, "{free_mb} MB gave {context}");
        }
    }

    /// The smallest machine that fits at all must get the floor, not zero.
    #[test]
    fn the_tightest_machine_that_fits_still_gets_the_floor() {
        let weights_mb = WEIGHTS_BYTES / MB;
        let exact = weights_mb + kv_mb(MIN_CONTEXT);
        assert_eq!(fit_context(exact, WEIGHTS_BYTES), Ok(MIN_CONTEXT));
        assert!(fit_context(exact - 1, WEIGHTS_BYTES).is_err());
    }

    #[test]
    fn threads_stop_at_the_point_the_bus_saturates() {
        assert_eq!(threads_for(4), 4);
        assert_eq!(threads_for(8), 8);
        assert_eq!(threads_for(16), MAX_THREADS, "logical cores are not cores");
        assert_eq!(
            threads_for(0),
            0,
            "an unmeasurable machine must not be told to run on one thread"
        );
    }

    #[test]
    fn a_profile_is_the_three_decisions_wired_together() {
        let profile = HardwareProfile::build(16 * GIB, 8 * GIB, 10, WEIGHTS_BYTES).expect("it fits");
        assert_eq!(profile.threads, MAX_THREADS);
        assert_eq!(profile.context, fit_context(8 * GIB, WEIGHTS_BYTES).unwrap());
        assert!(profile.describe().contains("10 physical core(s)"));
        assert!(profile.describe().contains(&profile.context.to_string()));
    }
}
