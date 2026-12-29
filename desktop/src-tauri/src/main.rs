#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod runtime;
mod windows;

use runtime::{ManagerState, Request};
use serde_json::Value;
use tauri::{AppHandle, Manager, WebviewWindow};

#[tauri::command]
async fn hardware(window: WebviewWindow) -> Result<Value, String> {
    windows::trusted(&window)?;
    let app = window.app_handle().clone();
    tauri::async_runtime::spawn_blocking(move || runtime::hardware(&app))
        .await
        .map_err(|_| "Hardware probe interrupted".to_string())?
}

#[tauri::command]
async fn operate(window: WebviewWindow, request: Request) -> Result<Value, String> {
    windows::trusted(&window)?;
    let app = window.app_handle().clone();
    tauri::async_runtime::spawn_blocking(move || runtime::execute(&app, request))
        .await
        .map_err(|_| "Runtime interrupted".to_string())?
}

#[tauri::command]
fn quit(window: WebviewWindow) -> Result<(), String> {
    windows::trusted(&window)?;
    window.app_handle().exit(0);
    Ok(())
}

fn focus(app: &AppHandle) {
    for label in ["room", "setup"] {
        if let Some(win) = app.get_webview_window(label)
            && win.is_visible().unwrap_or(false)
        {
            let _ = win.unminimize();
            let _ = win.set_focus();
            break;
        }
    }
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| focus(app)))
        .manage(ManagerState::default())
        .invoke_handler(tauri::generate_handler![hardware, operate, quit])
        .setup(|app| {
            windows::setup(app.handle())?;
            Ok(())
        })
        .on_window_event(|window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                window.app_handle().exit(0);
            }
        })
        .build(tauri::generate_context!())
        .expect("Habitat could not open its setup window")
        .run(|app, event| {
            if matches!(
                event,
                tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
            ) {
                app.state::<ManagerState>().stop();
            }
        });
}
