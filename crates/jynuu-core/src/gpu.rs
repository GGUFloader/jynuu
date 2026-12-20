//! GPU readings. `None` when this machine cannot supply one - never `0`,
//! because a meter drawn at zero asserts the card is free.

use std::process::Command;

#[derive(Debug, Clone, Copy)]
pub struct Vram {
    pub used_gb: f64,
    pub total_gb: f64,
}

/// Which vendor's accelerator this machine has, as far as can be told cheaply.
///
/// NVIDIA is the one vendor with a stable query command (`nvidia-smi`, already
/// used for VRAM). AMD on Linux is read from the DRM driver sysfs; on Windows
/// from the driver DLLs AMD installs into System32. `Other`/`None` both mean
/// "no vendor-specific runtime", so the general Vulkan build is the right try.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Other,
    None,
}

/// The accelerator vendor present on this machine.
pub fn vendor() -> GpuVendor {
    if nvidia_vram().is_some() {
        return GpuVendor::Nvidia;
    }
    if amd_present() {
        return GpuVendor::Amd;
    }
    GpuVendor::None
}

#[cfg(target_os = "linux")]
fn amd_present() -> bool {
    // Every AMD GPU exposes vendor 0x1002 on its DRM card. Connector entries
    // carry a dash (`card0-DP-1`) and have no device link, so skip them.
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            return false;
        }
        std::fs::read_to_string(entry.path().join("device/vendor"))
            .map(|vendor| vendor.trim().eq_ignore_ascii_case("0x1002"))
            .unwrap_or(false)
    })
}

#[cfg(windows)]
fn amd_present() -> bool {
    // The AMD display/HIP driver DLLs live in System32 beside the driver. One
    // of them being present is enough to prefer the ROCm runtime folder.
    let root = std::env::var_os("SystemRoot")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("C:\\Windows"));
    let system32 = root.join("System32");
    ["amdhip64.dll", "amdvlk64.dll", "aticfx64.dll", "amdxc64.dll"]
        .iter()
        .any(|dll| system32.join(dll).is_file())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn amd_present() -> bool {
    false
}

/// Read NVIDIA VRAM through `nvidia-smi`. Sums multiple GPUs, because the app
/// offloads to whatever is present.
pub fn nvidia_vram() -> Option<Vram> {
    let mut command = Command::new("nvidia-smi");
    command.args([
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    // A GUI parent has no console; without this every reading flashes a
    // console window on screen.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut used = 0.0;
    let mut total = 0.0;
    let mut found = false;
    for line in text.lines() {
        let mut parts = line.split(',').map(|part| part.trim().parse::<f64>());
        let (Some(Ok(line_used)), Some(Ok(line_total))) = (parts.next(), parts.next()) else {
            continue;
        };
        used += line_used;
        total += line_total;
        found = true;
    }
    found.then_some(Vram {
        used_gb: used / 1024.0,
        total_gb: total / 1024.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_machine_without_nvidia_returns_none_not_zero() {
        // This is the contract, not an environment assertion: on a machine
        // with no NVIDIA GPU the call must be absent rather than a zero meter.
        if let Some(vram) = nvidia_vram() {
            assert!(vram.total_gb > 0.0);
        }
    }

    #[test]
    fn nvidia_vram_and_vendor_agree() {
        // `vendor` asks the same question first, so it cannot report AMD on a
        // machine where nvidia-smi answered.
        if nvidia_vram().is_some() {
            assert_eq!(vendor(), GpuVendor::Nvidia);
        }
    }
}
