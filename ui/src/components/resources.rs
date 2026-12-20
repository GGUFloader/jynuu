//! The resource card. Every number here is a reading, and a value this machine
//! cannot supply is `None`, drawn as "not readable" - never a meter at zero.

use crate::store::Store;
use leptos::prelude::*;

#[component]
pub fn ResourcesPanel() -> impl IntoView {
    let store = expect_context::<Store>();
    let resources = store.resources;
    let model = store.model;

    view! {
        <div class="side-scroll">
            <div class="panel">
                <div class="panel-head">
                    <span class="dot ok"></span>
                    <b>"This machine"</b>
                    <div style="flex:1"></div>
                    <span>"live"</span>
                </div>
                <div style="padding:12px">
                    {move || resources.with(|reading| {
                        vec![
                            meter("CPU", reading.cpu_percent.map(|value| value / 100.0),
                                  reading.cpu_percent.map(|value| format!("{value:.0}%"))),
                            meter("RAM", ratio(reading.ram_used_gb, reading.ram_total_gb),
                                  pair(reading.ram_used_gb, reading.ram_total_gb, "GB")),
                            meter("VRAM", ratio(reading.vram_used_gb, reading.vram_total_gb),
                                  pair(reading.vram_used_gb, reading.vram_total_gb, "GB")),
                        ]
                    })}
                    <div class="meter">
                        <div class="meter-top">
                            <span>"Decode"</span>
                            <b>{move || resources.with(|reading| {
                                reading.decode_tps
                                    .map(|value| format!("{value:.1} tok/s"))
                                    .unwrap_or_else(|| "not measured".to_string())
                            })}</b>
                        </div>
                        <div class="meter-none">
                            "Measured first token to last, so prefill is not charged to it."
                        </div>
                    </div>
                </div>
            </div>

            <div class="panel">
                <div class="panel-head">
                    <b>"Model"</b>
                    <div style="flex:1"></div>
                    <span>{move || if model.with(|status| status.loaded) { "loaded" } else { "not loaded" }}</span>
                </div>
                <div style="padding:12px;display:flex;flex-direction:column;gap:7px;font-size:12.4px">
                    {move || model.with(|status| {
                        let mut lines: Vec<(String, String)> = Vec::new();
                        if let Some(path) = status.path.clone() {
                            lines.push(("File".into(), path));
                        }
                        if let Some(quant) = status.quant.clone() {
                            lines.push(("Quant".into(), quant));
                        }
                        if let Some(context) = status.context {
                            lines.push(("Context".into(), context.to_string()));
                        }
                        if let Some(layers) = status.gpu_layers {
                            lines.push(("GPU layers".into(), lines_label(layers)));
                        }
                        if let Some(backend) = status.backend.clone() {
                            lines.push(("Backend".into(), backend));
                        }
                        if let Some(error) = status.error.clone() {
                            lines.push(("Problem".into(), error));
                        }
                        if lines.is_empty() {
                            lines.push(("State".into(), "the model is not loaded yet".into()));
                        }
                        lines.into_iter().map(|(label, value)| view! {
                            <div style="display:flex;gap:9px">
                                <span style="color:var(--text-faint);min-width:74px">{label}</span>
                                <span style="flex:1;overflow-wrap:anywhere;font-family:var(--mono);font-size:11.5px">{value}</span>
                            </div>
                        }).collect::<Vec<_>>()
                    })}
                </div>
            </div>
        </div>
    }
}

fn lines_label(layers: i32) -> String {
    if layers < 0 {
        "all".to_string()
    } else {
        layers.to_string()
    }
}

fn ratio(used: Option<f64>, total: Option<f64>) -> Option<f64> {
    match (used, total) {
        (Some(used), Some(total)) if total > 0.0 => Some((used / total).clamp(0.0, 1.0)),
        _ => None,
    }
}

fn pair(used: Option<f64>, total: Option<f64>, unit: &str) -> Option<String> {
    match (used, total) {
        (Some(used), Some(total)) => Some(format!("{used:.1} / {total:.0} {unit}")),
        _ => None,
    }
}

fn meter(label: &'static str, fraction: Option<f64>, reading: Option<String>) -> AnyView {
    let class = match fraction {
        Some(value) if value > 0.9 => "meter-fill err",
        Some(value) if value > 0.75 => "meter-fill warn",
        _ => "meter-fill",
    };
    view! {
        <div class="meter">
            <div class="meter-top">
                <span>{label}</span>
                <b>{reading.unwrap_or_else(|| "not readable".to_string())}</b>
            </div>
            {match fraction {
                Some(value) => view! {
                    <div class="meter-track">
                        <div class=class style=format!("width:{:.1}%", value * 100.0)></div>
                    </div>
                }.into_any(),
                None => view! {
                    <div class="meter-track"></div>
                }.into_any(),
            }}
        </div>
    }
    .into_any()
}
