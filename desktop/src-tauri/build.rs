fn main() {
    let commands = tauri_build::AppManifest::new().commands(&["hardware", "operate", "quit"]);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(commands)).unwrap();
}
