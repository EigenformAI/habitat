use crate::windows;
#[cfg(windows)]
use ::windows::Win32::System::Threading::CREATE_NO_WINDOW;
use dunce::simplified;
use process_wrap::std::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter, Manager};

type Reply = Result<Value, String>;
const INSTALL: Duration = Duration::from_secs(7200);
const PROBE: Duration = Duration::from_secs(120);

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    Cpu,
    Cuda,
}
impl Device {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

#[derive(Deserialize, PartialEq, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Action {
    Repair,
    Install,
    Inspect,
    Review,
    Create,
    Restore,
    Serve,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    action: Action,
    device: Device,
    settings: Option<Value>,
}

#[derive(Default)]
pub struct ManagerState {
    pub(super) busy: AtomicBool,
    pub(super) exiting: AtomicBool,
    child: Mutex<Option<Box<dyn ChildWrapper>>>,
}

impl ManagerState {
    pub fn stop(&self) {
        self.exiting.store(true, Ordering::Release);
        self.finish();
    }

    pub(super) fn finish(&self) {
        if let Some(mut child) = self.child.lock().unwrap().take() {
            // Installers have no control pipe. Terminate only their private group.
            if child.stdin().take().is_none() {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
            // Torch checkpoint mapping cannot observe cancellation until load returns.
            // shortcut: allow 45 seconds until native loaders expose cancellation.
            let deadline = Instant::now() + Duration::from_secs(45);
            while Instant::now() < deadline {
                if let Ok(Some(status)) = child.try_wait() {
                    eprintln!("Managed process exited. Success = {}", status.success());
                    return;
                }
                thread::sleep(Duration::from_millis(80));
            }
            eprintln!("Managed process missed the shutdown deadline. Stopping its process group.");
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn spawn(&self, cmd: Command) -> Result<(), String> {
        let mut slot = self.child.lock().unwrap();
        if self.exiting.load(Ordering::Acquire) || slot.is_some() {
            return Err("Habitat is already running or closing.".into());
        }
        let mut wrapped = CommandWrap::from(cmd);
        #[cfg(unix)]
        wrapped.wrap(ProcessGroup::leader());
        #[cfg(windows)]
        wrapped
            .wrap(CreationFlags(CREATE_NO_WINDOW))
            .wrap(JobObject);
        *slot = Some(wrapped.spawn().map_err(|e| {
            format!(
                "Cannot start the managed runtime ({:?}). Repair the installation.",
                e.kind()
            )
        })?);
        // Drain stderr without copying private paths, tool output or credentials.
        if let Some(stderr) = slot.as_mut().and_then(|child| child.stderr().take()) {
            thread::spawn(move || {
                for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
                    let message = String::from_utf8_lossy(&line);
                    if message.contains("resource_tracker") || message.contains("leaked semaphore")
                    {
                        eprintln!("Managed runtime reported a resource_tracker warning.");
                    }
                }
            });
        }
        Ok(())
    }

    fn install_step(&self, cmd: Command, problem: &str) -> Result<(), String> {
        self.spawn(cmd)?;
        let deadline = Instant::now() + INSTALL;
        loop {
            {
                let mut guard = self.child.lock().unwrap();
                let child = guard.as_mut().ok_or("Installation interrupted.")?;
                if let Some(status) = child
                    .try_wait()
                    .map_err(|_| "Installer status unavailable.")?
                {
                    guard.take();
                    return if status.success() {
                        Ok(())
                    } else {
                        Err(problem.into())
                    };
                }
            }
            if Instant::now() > deadline {
                return Err(format!("Timed out. {problem}"));
            }
            thread::sleep(Duration::from_millis(300));
        }
    }
}

fn location(app: &AppHandle) -> Result<PathBuf, String> {
    let data = app
        .path()
        .app_local_data_dir()
        .map_err(|_| "Cannot locate the data folder.")?;
    fs::create_dir_all(&data).map_err(|_| "Check write access to the Habitat data folder.")?;
    data.canonicalize()
        .map_err(|_| "Cannot resolve Habitat data folder.".into())
}

fn resources(app: &AppHandle) -> Result<PathBuf, String> {
    app.path()
        .resource_dir()
        .map_err(|_| "Missing application resources.")?
        .join("resources")
        .canonicalize()
        .map_err(|_| "Reinstall the package for this computer.".into())
}

pub fn hardware(app: &AppHandle) -> Reply {
    let data = location(app)?;
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    system.refresh_cpu_all();
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let disk = disks
        .list()
        .iter()
        .filter(|d| data.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space());
    let mut profiles = vec![];
    // Each native package contains only recipes resolved for its platform and ISA.
    for device in [Device::Cpu, Device::Cuda] {
        if let Ok(runtime) = Runtime::new(app, device) {
            profiles.push(json!({"device":device.name(),"installed":runtime.ready()}));
        }
    }
    Ok(
        json!({"os":sysinfo::System::long_os_version(),"arch":std::env::consts::ARCH,
        "cpu":system.cpus().first().map(|cpu| cpu.brand()),"ram":system.total_memory(),
        "available":system.available_memory(),"disk":disk,"profiles":profiles,
        "path":data,"existing":data.join("room").exists()}),
    )
}

struct Runtime {
    data: PathBuf,
    bundle: PathBuf,
    prefix: PathBuf,
    device: Device,
}

fn active_prefix(base: &Path) -> PathBuf {
    let mut prefix = base.to_owned();
    let mut generation = 0;
    while prefix.join(".retired").is_file() {
        generation += 1;
        prefix = base.with_extension(format!("repair-{generation}"));
    }
    prefix
}

impl Runtime {
    fn new(app: &AppHandle, device: Device) -> Result<Self, String> {
        let bundle = resources(app)?;
        let data = location(app)?;
        let key = fs::read_to_string(bundle.join(format!("{}.version", device.name())))
            .map_err(|_| "No locked recipe for this device. Select another runtime.")?;
        if key.len() != 16 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Damaged recipe. Reinstall Habitat.".into());
        }
        let prefix = active_prefix(&data.join(format!("{}-{key}", device.name())));
        Ok(Self {
            data,
            bundle,
            prefix,
            device,
        })
    }

    fn ready(&self) -> bool {
        !self.prefix.is_symlink()
            && self.prefix.join(".verified").is_file()
            && self.python().is_file()
    }

    fn python(&self) -> PathBuf {
        self.prefix.join(if cfg!(windows) {
            "python.exe"
        } else {
            "bin/python"
        })
    }

    fn command(&self, exe: &Path) -> Command {
        // Keep canonical paths for filesystem checks. Micromamba's config parser
        // rejects the Windows verbatim prefix in CONDA_PKGS_DIRS.
        let data = simplified(&self.data);
        let prefix = simplified(&self.prefix);
        let bundle = simplified(&self.bundle);
        let mut cmd = Command::new(simplified(exe));
        cmd.current_dir(data).env_clear().stderr(Stdio::null());
        for key in [
            "HOME",
            "USERPROFILE",
            "SystemRoot",
            "WINDIR",
            "LOCALAPPDATA",
            "APPDATA",
            "TEMP",
            "TMP",
            "TMPDIR",
            "LANG",
            "USER",
            "USERNAME",
            "COMSPEC",
            "PROGRAMDATA",
        ] {
            if let Some(val) = std::env::var_os(key) {
                cmd.env(key, val);
            }
        }
        let mut paths = vec![
            prefix.join("bin"),
            prefix.join("Library/bin"),
            prefix.join("Library/usr/bin"),
            prefix.join("Library/mingw-w64/bin"),
            prefix.join("Scripts"),
            prefix.to_owned(),
        ];
        if let Some(win) = std::env::var_os("SystemRoot") {
            paths.push(PathBuf::from(win).join("System32"));
        }
        if cfg!(unix) {
            paths.extend([PathBuf::from("/usr/bin"), PathBuf::from("/bin")]);
        }
        cmd.env("PATH", std::env::join_paths(paths).unwrap())
            .env("MAMBA_ROOT_PREFIX", data.join("packages"))
            .env("CONDA_PKGS_DIRS", data.join("packages").join("pkgs"))
            .env("HF_HOME", data.join("hf"))
            .env("TOKENIZERS_PARALLELISM", "false")
            .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
            .env("PYTHONUTF8", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("MODULO_VECTORS_DIR", data.join("vectors"))
            .env("PYTHONNOUSERSITE", "1")
            .env(
                "PYTHONPATH",
                std::env::join_paths(
                    [".", "habitat", "modulo", "afterlife/src"].map(|p| bundle.join(p)),
                )
                .unwrap(),
            );
        cmd
    }

    fn install(&self, app: &AppHandle) -> Result<(), String> {
        let manager = app.state::<ManagerState>();
        let device = self.device.name();
        let manager_path = self.bundle.join(if cfg!(windows) {
            "Library/bin/micromamba.exe"
        } else {
            "bin/micromamba"
        });
        progress(app, json!({"stage":"python"}));
        // Keep the verified Python transaction intact when an interrupted pip install resumes.
        let linked = self.prefix.join(".python-ready");
        if !linked.is_file() || !self.python().is_file() {
            let mut conda = self.command(&manager_path);
            conda
                .args(["create", "--no-rc", "--no-pyc", "--yes", "--prefix"])
                .arg(simplified(&self.prefix))
                .arg("--file")
                .arg(simplified(&self.bundle).join(format!("{device}.conda")));
            manager.install_step(conda,"Python installation failed. Check free space, the network and package integrity, then retry.")?;
            fs::write(linked, b"").map_err(|_| "Check runtime folder permissions.")?;
        }
        progress(app, json!({"stage":"dependencies"}));
        let mut pip = self.command(&self.python());
        pip.args([
            "-I",
            "-m",
            "pip",
            "--isolated",
            "install",
            "--disable-pip-version-check",
            "--require-hashes",
            "--only-binary=:all:",
        ])
        .arg("--cache-dir")
        .arg(simplified(&self.data).join("wheels"));
        if cfg!(target_os = "linux") || cfg!(windows) {
            let index = if device == "cuda" { "cu128" } else { "cpu" };
            pip.args([
                "--extra-index-url",
                &format!("https://download.pytorch.org/whl/{index}"),
            ]);
        }
        pip.arg("-r")
            .arg(simplified(&self.bundle).join(format!("{device}.txt")));
        manager.install_step(pip,"Inference packages failed to install. Check the network, free space and native wheel availability.")?;
        Ok(())
    }

    fn run(mut self, app: &AppHandle, request: Request) -> Reply {
        let action = request.action;
        if action == Action::Repair {
            if self.prefix.is_symlink() || !self.prefix.is_dir() {
                return Err("Check the managed runtime folder before repairing.".into());
            }
            // Keep one rollback copy per recipe. An interrupted install retries the
            // unverified replacement instead of allocating an unbounded chain.
            if self.prefix.extension().is_some() {
                return Err("This runtime already has a repair copy. Check storage and restore the previous runtime or reinstall from a backup.".into());
            }
            fs::write(self.prefix.join(".retired"), b"")
                .map_err(|_| "Check write access to the managed runtime folder.")?;
            self = Self::new(app, self.device)?;
        }
        if self.prefix.is_symlink() {
            return Err("Choose the original managed runtime folder before continuing.".into());
        }
        if matches!(action, Action::Install | Action::Repair) && !self.ready() {
            self.install(app)?;
        }
        if !self.python().is_file() {
            return Err("Install this runtime first.".into());
        }
        let operation = match action {
            Action::Install | Action::Repair | Action::Inspect => "inspect",
            Action::Review => "review",
            Action::Create => "create",
            Action::Restore => "restore",
            Action::Serve => "serve",
        };
        progress(app, json!({"stage":operation}));
        let mut cmd = self.command(&self.python());
        cmd.args(["-P", "-s", "-B", "-u"])
            .arg(simplified(&self.bundle).join("bridge.py"))
            .args([operation, self.device.name()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        if action == Action::Serve {
            cmd.env("HF_HUB_OFFLINE", "1").stderr(Stdio::piped());
        }
        let manager = app.state::<ManagerState>();
        manager.spawn(cmd)?;
        let output = {
            let mut slot = manager.child.lock().unwrap();
            let child = slot.as_mut().ok_or("Launch cancelled.")?;
            writeln!(
                child.stdin().as_mut().unwrap(),
                "{}",
                json!(request.settings)
            )
            .map_err(|_| "Setup pipe closed.")?;
            child.stdout().take().unwrap()
        };
        let (tx, rx) = mpsc::sync_channel(16);
        thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                if let Ok(msg) = serde_json::from_str::<Value>(&line)
                    && tx.send(msg).is_err()
                {
                    break;
                }
            }
        });
        let limit = if matches!(action, Action::Create | Action::Restore) {
            INSTALL
        } else {
            PROBE
        };
        let start = Instant::now();
        loop {
            let msg=rx.recv_timeout(limit.saturating_sub(start.elapsed()))
                .map_err(|_|"The runtime stopped or exceeded its startup deadline. Check available memory and retry.")?;
            if let Some(error) = msg["error"].as_str() {
                return Err(error.into());
            }
            if msg.get("stage").is_some() {
                progress(app, msg);
                continue;
            }
            if action == Action::Serve {
                let port = msg["port"]
                    .as_u64()
                    .and_then(|p| u16::try_from(p).ok())
                    .filter(|p| *p > 0)
                    .ok_or("Invalid server address.")?;
                let token = msg["secret"].as_str().ok_or("Missing session identity.")?;
                windows::open(app, port, token, &rx)?;
                windows::watch(app.clone(), rx);
                return Ok(json!({}));
            }
            if let Some(result) = msg.get("result") {
                if operation == "inspect"
                    && result["device"]
                        .as_str()
                        .is_none_or(|saved| saved == self.device.name())
                {
                    fs::write(self.prefix.join(".verified"), b"")
                        .map_err(|_| "Check runtime folder permissions.")?;
                }
                return Ok(result.clone());
            }
        }
    }
}

pub fn progress(app: &AppHandle, data: Value) {
    let _ = app.emit_to("setup", "progress", data);
}

pub fn execute(app: &AppHandle, request: Request) -> Reply {
    let manager = app.state::<ManagerState>();
    if manager.busy.swap(true, Ordering::AcqRel) {
        return Err("An operation is already running.".into());
    }
    let serve = request.action == Action::Serve;
    let result = Runtime::new(app, request.device).and_then(|runtime| runtime.run(app, request));
    if !serve || result.is_err() {
        manager.finish();
        manager.busy.store(false, Ordering::Release);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn micromamba_gets_ordinary_windows_cache_paths() {
        let runtime = Runtime {
            data: r"\\?\C:\Users\Jane Doe\Habitat".into(),
            bundle: r"\\?\C:\Program Files\Habitat\resources".into(),
            prefix: r"\\?\C:\Users\Jane Doe\Habitat\cpu-0123456789abcdef".into(),
            device: Device::Cpu,
        };
        let cmd = runtime.command(&runtime.bundle.join("Library/bin/micromamba.exe"));
        let env: std::collections::HashMap<_, _> = cmd.get_envs().collect();
        let packages = Path::new(r"C:\Users\Jane Doe\Habitat\packages");
        assert_eq!(
            env[std::ffi::OsStr::new("MAMBA_ROOT_PREFIX")],
            Some(packages.as_os_str())
        );
        assert_eq!(
            env[std::ffi::OsStr::new("CONDA_PKGS_DIRS")],
            Some(packages.join("pkgs").as_os_str())
        );
    }

    #[test]
    fn interrupted_repair_reuses_the_new_prefix_and_preserves_the_room() {
        let root = std::env::temp_dir().join(format!("habitat-repair-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let prefix = root.join("cpu-0123456789abcdef");
        fs::create_dir(&prefix).unwrap();
        fs::write(root.join("room"), "kept").unwrap();
        assert_eq!(active_prefix(&prefix), prefix);
        fs::write(prefix.join(".retired"), b"").unwrap();
        let next = active_prefix(&prefix);
        assert_ne!(next, prefix);
        fs::create_dir(&next).unwrap();
        assert_eq!(active_prefix(&prefix), next);
        assert_eq!(fs::read(root.join("room")).unwrap(), b"kept");
        fs::remove_dir_all(root).unwrap();
    }
}
