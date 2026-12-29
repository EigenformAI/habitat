use crate::runtime::{ManagerState, progress};
use serde_json::{Value, json};
use std::{
    sync::{atomic::Ordering, mpsc::Receiver},
    thread,
    time::Duration,
};
use tauri::{
    AppHandle, Manager, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder,
    webview::{
        NewWindowResponse,
        cookie::{Cookie, SameSite},
    },
};

fn bundled(url: &Url) -> bool {
    let expected = if cfg!(any(target_os = "windows", target_os = "android")) {
        "http://tauri.localhost"
    } else {
        "tauri://localhost"
    };
    url.as_str()
        .strip_prefix(expected)
        .is_some_and(|p| p.starts_with("/"))
        && matches!(url.path(), "/" | "/index.html")
        && url.username().is_empty()
        && url.password().is_none()
}

pub fn trusted(win: &WebviewWindow) -> Result<(), String> {
    if win.label() == "setup" && win.url().is_ok_and(|url| bundled(&url)) {
        Ok(())
    } else {
        Err("Only bundled setup can manage Habitat.".into())
    }
}

pub fn setup(app: &AppHandle) -> tauri::Result<()> {
    WebviewWindowBuilder::new(app, "setup", WebviewUrl::App("index.html".into()))
        .title("Habitat")
        .inner_size(1150., 760.)
        .min_inner_size(850., 600.)
        .center()
        .on_navigation(bundled)
        .on_new_window(|_, _| NewWindowResponse::Deny)
        .on_download(|_, _| false)
        .build()?;
    Ok(())
}

fn same_room(url: &Url, target: &Url) -> bool {
    url == target
}

pub fn open(
    app: &AppHandle,
    port: u16,
    secret: &str,
    status: &Receiver<Value>,
) -> Result<(), String> {
    if secret.len() != 64 || !secret.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("The server did not identify its session.".into());
    }
    let setup = app.get_webview_window("setup").ok_or("Setup closed.")?;
    let target: Url = format!("http://127.0.0.1:{port}/").parse().unwrap();
    let root = target.clone();
    let rendering = "The Conservatory could not render. Retry to reconnect.";
    let room = WebviewWindowBuilder::new(
        app,
        "room",
        WebviewUrl::External("about:blank".parse().unwrap()),
    )
    .title("Habitat · Conservatory")
    .visible(false)
    .focused(false)
    .incognito(true)
    .min_inner_size(850., 600.)
    .on_navigation(move |url| url.as_str() == "about:blank" || same_room(url, &root))
    .on_new_window(|_, _| NewWindowResponse::Deny)
    .on_download(|_, _| false)
    .build()
    .map_err(|_| rendering)?;
    let result = (|| {
        if let Ok(pos) = setup.outer_position() {
            let _ = room.set_position(pos);
        }
        if let Ok(size) = setup.inner_size() {
            let _ = room.set_size(size);
        }
        let cookie = Cookie::build((format!("habitat_{port}"), secret.to_owned()))
            .domain("127.0.0.1")
            .path("/")
            .http_only(true)
            .same_site(SameSite::Strict)
            .build();
        room.set_cookie(cookie)
            .map_err(|_| "This WebView could not establish a private session.")?;
        room.navigate(target.clone()).map_err(|_| rendering)?;
        for _ in 0..80 {
            if room.url().is_ok_and(|u| u == target) {
                let (tx, rx) = std::sync::mpsc::channel();
                room.eval_with_callback(
                    "!!(document.querySelector('form input[type=text]') && window.EventSource && typeof window.connect==='function' && document.readyState==='complete')",
                    move |value|{let _=tx.send(value);}).map_err(|_|rendering)?;
                if rx
                    .recv_timeout(Duration::from_millis(350))
                    .is_ok_and(|v| v == "true")
                {
                    // Require the room's authenticated SSE response before transferring focus.
                    if !status
                        .recv_timeout(Duration::from_secs(10))
                        .is_ok_and(|m| m["connected"] == true)
                    {
                        return Err(
                            "The room could not open its private event stream. Retry to reconnect.",
                        );
                    }
                    eprintln!("Conservatory rendered and authenticated event stream connected.");
                    setup.hide().map_err(|_| rendering)?;
                    room.show().map_err(|_| rendering)?;
                    let _ = room.set_focus();
                    return Ok(());
                }
            }
            thread::sleep(Duration::from_millis(150));
        }
        Err(rendering)
    })();
    if result.is_err() {
        let _ = room.destroy();
        let _ = setup.show();
    }
    result.map_err(str::to_owned)
}

pub fn watch(app: AppHandle, rx: Receiver<Value>) {
    thread::spawn(move || {
        let mut stage = "lost";
        while let Ok(msg) = rx.recv_timeout(Duration::from_secs(25)) {
            if msg["error"] == "model" {
                stage = "load";
                break;
            }
            if msg["heartbeat"] != true {
                break;
            }
        }
        let state = app.state::<ManagerState>();
        state.finish();
        if state.exiting.load(Ordering::Acquire) {
            return;
        }
        if let Some(room) = app.get_webview_window("room") {
            let _ = room.destroy();
        }
        state.busy.store(false, Ordering::Release);
        if let Some(setup) = app.get_webview_window("setup") {
            progress(&app, json!({"stage":stage}));
            let _ = setup.show();
            let _ = setup.set_focus();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neither_window_can_cross_the_origin_boundary() {
        let root: Url = "http://127.0.0.1:59401/".parse().unwrap();
        assert!(same_room(&root, &root));
        assert!(!bundled(&root));
        for link in [
            "http://localhost:59401/",
            "http://127.0.0.1:59402/",
            "http://127.0.0.1:59401/docs",
            "https://example.org",
            "file:///tmp/index.html",
            "javascript:alert(1)",
        ] {
            let url = link.parse().unwrap();
            assert!(!same_room(&url, &root));
            assert!(!bundled(&url));
        }
    }
}
