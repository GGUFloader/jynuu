fn main() {
    // `tauri::generate_context!` refuses a `frontendDist` that does not exist,
    // and this app serves its UI from the backend rather than bundling it. A
    // placeholder keeps a clean checkout building; `trunk build` overwrites it.
    let dist = std::path::Path::new("../ui/dist");
    let index = dist.join("index.html");
    if !index.exists() {
        let _ = std::fs::create_dir_all(dist);
        let _ = std::fs::write(
            &index,
            "<!doctype html><meta charset=\"utf-8\"><title>Jynuu</title>\
             <p>Build the UI with <code>trunk build --release</code> in ui/.</p>",
        );
    }

    // A bundle is the one place the placeholder would ship: the window would
    // open on a build instruction instead of the app. Debug builds and tests
    // stay usable on a checkout with no trunk.
    if std::env::var("PROFILE").as_deref() == Ok("release") {
        if let Ok(html) = std::fs::read_to_string(&index) {
            if html.contains("Build the UI with") {
                panic!(
                    "ui/dist is the placeholder, not the app: run `cd ui && trunk build --release` \
                     before packaging"
                );
            }
        }
    }

    tauri_build::build()
}
