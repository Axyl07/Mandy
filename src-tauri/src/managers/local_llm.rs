//! Managed local `llama-server` sidecar and in-app GGUF + runtime downloader.
//!
//! Keeps Stage-2 LLM post-processing completely decoupled from ASR backends while
//! providing warm, sub-second local inference on consumer GPUs (e.g. RTX 3070 8 GB)
//! with idle auto-unload and Windows Job Object cleanup so crashed processes never
//! leak VRAM.

use crate::settings::{
    get_settings, LocalLlmConfig, LocalLlmMode, LocalLlmRuntimeBackend, ModelUnloadTimeout,
};
use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use log::{debug, error, info, warn};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime};
use tauri::{AppHandle, Manager};
use tauri_specta::Event;

const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(150);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(90);
const STDERR_TAIL_LINES: usize = 32;
const PROGRESS_THROTTLE: Duration = Duration::from_millis(120);

/// Curated GGUF models tuned for low-latency local dictation cleanup on 8 GB VRAM.
struct CuratedModelSpec {
    id: &'static str,
    name: &'static str,
    description: &'static str,
    repo_id: &'static str,
    filename: &'static str,
    size_bytes: u64,
    vram_gb: f32,
    recommended: bool,
    supports_thinking: bool,
}

const CURATED_MODELS: &[CuratedModelSpec] = &[
    CuratedModelSpec {
        id: "qwen3-4b-q4_k_m",
        name: "Qwen3 4B (Q4_K_M)",
        description: "Best balance of cleanup accuracy, self-correction resolution, and speed on RTX 3070 (8 GB).",
        repo_id: "Qwen/Qwen3-4B-GGUF",
        filename: "Qwen3-4B-Q4_K_M.gguf",
        size_bytes: 2_497_280_256,
        vram_gb: 2.9,
        recommended: true,
        supports_thinking: true,
    },
    CuratedModelSpec {
        id: "qwen2.5-3b-instruct-q4_k_m",
        name: "Qwen2.5 3B Instruct (Q4_K_M)",
        description: "Very fast non-thinking model with lower VRAM footprint and strong instruction following.",
        repo_id: "Qwen/Qwen2.5-3B-Instruct-GGUF",
        filename: "qwen2.5-3b-instruct-q4_k_m.gguf",
        size_bytes: 2_104_932_768,
        vram_gb: 2.4,
        recommended: false,
        supports_thinking: false,
    },
    CuratedModelSpec {
        id: "gemma-3-4b-it-q4_k_m",
        name: "Gemma 3 4B Instruct (Q4_K_M)",
        description: "Strong English prose, punctuation, and natural formatting for messages and emails.",
        repo_id: "unsloth/gemma-3-4b-it-GGUF",
        filename: "gemma-3-4b-it-Q4_K_M.gguf",
        size_bytes: 2_489_894_016,
        vram_gb: 2.9,
        recommended: false,
        supports_thinking: false,
    },
    CuratedModelSpec {
        id: "qwen3-1.7b-q4_k_m",
        name: "Qwen3 1.7B (Q4_K_M)",
        description: "Ultra-low VRAM (~1.5 GB) and fast token generation when gaming or running heavy GPU workloads.",
        repo_id: "unsloth/Qwen3-1.7B-GGUF",
        filename: "Qwen3-1.7B-Q4_K_M.gguf",
        size_bytes: 1_107_409_472,
        vram_gb: 1.5,
        recommended: false,
        supports_thinking: true,
    },
    CuratedModelSpec {
        id: "qwen2.5-1.5b-instruct-q4_k_m",
        name: "Qwen2.5 1.5B Instruct (Q4_K_M)",
        description: "Sub-300 ms non-thinking cleanup with ~1.2 GB VRAM for instant everyday dictation.",
        repo_id: "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        filename: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        size_bytes: 1_117_320_736,
        vram_gb: 1.2,
        recommended: false,
        supports_thinking: false,
    },
    CuratedModelSpec {
        id: "gemma-3-1b-it-q4_k_m",
        name: "Gemma 3 1B Instruct (Q4_K_M)",
        description: "Fastest & lightest (~1.0 GB VRAM, ~200 ms) English prose cleanup for low-VRAM or gaming setups.",
        repo_id: "unsloth/gemma-3-1b-it-GGUF",
        filename: "gemma-3-1b-it-Q4_K_M.gguf",
        size_bytes: 806_058_240,
        vram_gb: 1.0,
        recommended: false,
        supports_thinking: false,
    },
];

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct LocalLlmModelInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub repo_id: String,
    pub filename: String,
    pub size_bytes: u64,
    pub vram_gb: f32,
    pub recommended: bool,
    pub supports_thinking: bool,
    pub is_downloaded: bool,
    pub is_downloading: bool,
    pub partial_bytes: u64,
    pub local_path: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum LocalLlmServerState {
    Stopped,
    Starting,
    Ready,
    Error,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct LocalLlmStatus {
    pub mode: LocalLlmMode,
    pub state: LocalLlmServerState,
    pub runtime_installed: bool,
    pub runtime_path: Option<String>,
    pub active_model_id: Option<String>,
    pub active_model_path: Option<String>,
    pub base_url: String,
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct LocalLlmStatusEvent {
    pub status: LocalLlmStatus,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct LocalLlmDownloadProgressEvent {
    /// `"model"` or `"runtime"`.
    pub kind: String,
    pub id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percentage: f64,
    pub stage: String,
    pub done: bool,
    pub error: Option<String>,
}

/// Active child process plus metadata describing what it was started with.
struct RunningServer {
    child: Child,
    model_path: PathBuf,
    port: u16,
    ctx_size: u32,
    gpu_layers: i32,
    low_vram_kv_cache: bool,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    #[cfg(windows)]
    _job_handle: Option<WinJobHandle>,
}

impl RunningServer {
    fn matches_config(&self, model_path: &Path, cfg: &LocalLlmConfig) -> bool {
        self.model_path == model_path
            && self.port == cfg.port
            && self.ctx_size == cfg.ctx_size
            && self.gpu_layers == cfg.gpu_layers
            && self.low_vram_kv_cache == cfg.low_vram_kv_cache
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn kill_and_wait(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(windows)]
struct WinJobHandle(windows::Win32::Foundation::HANDLE);

#[cfg(windows)]
unsafe impl Send for WinJobHandle {}
#[cfg(windows)]
unsafe impl Sync for WinJobHandle {}

#[cfg(windows)]
impl Drop for WinJobHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

/// Attach `child` to a Windows Job Object configured with
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. If Handy exits or crashes, Windows
/// immediately kills `llama-server.exe` so it never leaks GPU VRAM.
#[cfg(windows)]
fn attach_to_kill_on_close_job(child: &Child) -> Option<WinJobHandle> {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    unsafe {
        let job = CreateJobObjectW(None, None).ok()?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const std::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .is_err()
        {
            let _ = CloseHandle(job);
            return None;
        }
        let process_handle = HANDLE(child.as_raw_handle() as *mut std::ffi::c_void);
        if AssignProcessToJobObject(job, process_handle).is_err() {
            let _ = CloseHandle(job);
            return None;
        }
        Some(WinJobHandle(job))
    }
}

/// RAII guard that increments `active_requests` for the lifetime of a Stage-2
/// LLM call so the idle watcher never unloads `llama-server` mid-request.
pub struct ActiveRequestGuard {
    counter: Arc<AtomicUsize>,
    last_activity: Arc<AtomicU64>,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
        self.last_activity
            .store(LocalLlmManager::now_ms(), Ordering::Release);
    }
}

pub struct LocalLlmManager {
    app_handle: AppHandle,
    models_dir: PathBuf,
    runtime_dir: PathBuf,
    running: Mutex<Option<RunningServer>>,
    starting: Mutex<bool>,
    state: Mutex<LocalLlmServerState>,
    last_error: Mutex<Option<String>>,
    last_activity: Arc<AtomicU64>,
    active_requests: Arc<AtomicUsize>,
    shutdown_signal: Arc<AtomicBool>,
    cancel_flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
    http_client: reqwest::Client,
}

impl LocalLlmManager {
    pub fn new(app_handle: &AppHandle) -> Result<Arc<Self>> {
        let app_data_dir = crate::portable::app_data_dir(app_handle)?;
        let models_dir = app_data_dir.join("llm_models");
        let runtime_dir = app_data_dir.join("llama_runtime");
        fs::create_dir_all(&models_dir)?;
        fs::create_dir_all(&runtime_dir)?;

        let http_client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("Failed to build local LLM HTTP client")?;

        let manager = Arc::new(Self {
            app_handle: app_handle.clone(),
            models_dir,
            runtime_dir,
            running: Mutex::new(None),
            starting: Mutex::new(false),
            state: Mutex::new(LocalLlmServerState::Stopped),
            last_error: Mutex::new(None),
            last_activity: Arc::new(AtomicU64::new(Self::now_ms())),
            active_requests: Arc::new(AtomicUsize::new(0)),
            shutdown_signal: Arc::new(AtomicBool::new(false)),
            cancel_flags: Mutex::new(HashMap::new()),
            http_client,
        });

        Self::spawn_idle_watcher(Arc::clone(&manager));
        Ok(manager)
    }

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    pub fn touch_activity(&self) {
        self.last_activity.store(Self::now_ms(), Ordering::Release);
    }

    pub fn begin_request(&self) -> ActiveRequestGuard {
        self.active_requests.fetch_add(1, Ordering::AcqRel);
        self.touch_activity();
        ActiveRequestGuard {
            counter: Arc::clone(&self.active_requests),
            last_activity: Arc::clone(&self.last_activity),
        }
    }

    fn spawn_idle_watcher(manager: Arc<Self>) {
        thread::Builder::new()
            .name("local-llm-idle".into())
            .spawn(move || {
                debug!("Local LLM idle watcher started");
                while !manager.shutdown_signal.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_secs(10));
                    if manager.shutdown_signal.load(Ordering::Relaxed) {
                        break;
                    }

                    let settings = get_settings(&manager.app_handle);
                    if settings.local_llm.mode != LocalLlmMode::Managed {
                        continue;
                    }

                    let timeout = settings.local_llm.unload_timeout;
                    if timeout == ModelUnloadTimeout::Immediately
                        || timeout == ModelUnloadTimeout::Never
                    {
                        continue;
                    }

                    // Keep warm while recording or serving a request.
                    let is_recording = manager
                        .app_handle
                        .try_state::<Arc<crate::managers::audio::AudioRecordingManager>>()
                        .is_some_and(|a| a.is_recording());
                    if is_recording || manager.active_requests.load(Ordering::Acquire) > 0 {
                        manager.touch_activity();
                        continue;
                    }

                    if let Some(limit_secs) = timeout.to_seconds() {
                        let idle_ms = Self::now_ms()
                            .saturating_sub(manager.last_activity.load(Ordering::Acquire));
                        if idle_ms >= limit_secs * 1000 && manager.is_running() {
                            info!(
                                "Local LLM idle for {}s (limit {}s); stopping llama-server to free VRAM",
                                idle_ms / 1000,
                                limit_secs
                            );
                            manager.stop_server();
                        }
                    }
                }
                debug!("Local LLM idle watcher exiting");
            })
            .ok();
    }

    /// Returns whether the managed `llama-server` process is currently alive.
    pub fn is_running(&self) -> bool {
        let mut guard = self.running.lock().unwrap();
        if let Some(server) = guard.as_mut() {
            if server.is_alive() {
                return true;
            }
            // Process exited unexpectedly; clean up slot.
            *guard = None;
        }
        false
    }

    /// Unload immediately after a request if `unload_timeout == Immediately`.
    pub fn maybe_unload_immediately(&self) {
        let settings = get_settings(&self.app_handle);
        if settings.local_llm.mode == LocalLlmMode::Managed
            && settings.local_llm.unload_timeout == ModelUnloadTimeout::Immediately
            && self.active_requests.load(Ordering::Acquire) == 0
        {
            info!("Local LLM unload timeout is Immediately; stopping llama-server");
            self.stop_server();
        }
    }

    /// Shut down the idle watcher and any running `llama-server` child process.
    pub fn shutdown(&self) {
        self.shutdown_signal.store(true, Ordering::Release);
        self.stop_server();
    }

    pub fn stop_server(&self) {
        let mut guard = self.running.lock().unwrap();
        if let Some(mut server) = guard.take() {
            info!("Stopping managed llama-server on port {}", server.port);
            server.kill_and_wait();
        }
        drop(guard);
        self.set_state(LocalLlmServerState::Stopped, None);
    }

    fn set_state(&self, new_state: LocalLlmServerState, err: Option<String>) {
        *self.state.lock().unwrap() = new_state;
        *self.last_error.lock().unwrap() = err;
        let status = self.status();
        let _ = LocalLlmStatusEvent { status }.emit(&self.app_handle);
    }

    /// Return curated models merged with on-disk download status.
    pub fn list_models(&self) -> Vec<LocalLlmModelInfo> {
        let active_downloads: std::collections::HashSet<String> =
            self.cancel_flags.lock().unwrap().keys().cloned().collect();

        CURATED_MODELS
            .iter()
            .map(|spec| {
                let path = self.models_dir.join(spec.filename);
                let partial_path = self.models_dir.join(format!("{}.partial", spec.filename));
                let is_downloaded =
                    path.is_file() && fs::metadata(&path).map(|m| m.len() > 0).unwrap_or(false);
                let partial_bytes = fs::metadata(&partial_path).map(|m| m.len()).unwrap_or(0);
                LocalLlmModelInfo {
                    id: spec.id.to_string(),
                    name: spec.name.to_string(),
                    description: spec.description.to_string(),
                    repo_id: spec.repo_id.to_string(),
                    filename: spec.filename.to_string(),
                    size_bytes: spec.size_bytes,
                    vram_gb: spec.vram_gb,
                    recommended: spec.recommended,
                    supports_thinking: spec.supports_thinking,
                    is_downloaded,
                    is_downloading: active_downloads.contains(spec.id),
                    partial_bytes,
                    local_path: is_downloaded.then(|| path.to_string_lossy().to_string()),
                }
            })
            .collect()
    }

    pub fn curated_model_spec(model_id: &str) -> Option<(String, String, u64, bool)> {
        CURATED_MODELS.iter().find(|m| m.id == model_id).map(|m| {
            (
                m.repo_id.to_string(),
                m.filename.to_string(),
                m.size_bytes,
                m.supports_thinking,
            )
        })
    }

    /// Resolve the GGUF model path for the current config.
    pub fn resolve_model_path(&self, cfg: &LocalLlmConfig) -> Option<PathBuf> {
        if let Some(custom) = cfg.custom_model_path.as_deref() {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        let spec = CURATED_MODELS
            .iter()
            .find(|m| m.id == cfg.selected_model_id)?;
        let candidate = self.models_dir.join(spec.filename);
        candidate.is_file().then_some(candidate)
    }

    /// Resolve the `llama-server` executable from explicit config override,
    /// app-managed `llama_runtime/`, or system `PATH`.
    pub fn resolve_server_binary(&self, cfg: &LocalLlmConfig) -> Option<PathBuf> {
        if let Some(custom) = cfg.server_binary_path.as_deref() {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() {
                    return Some(p);
                }
            }
        }

        let bin_name = Self::server_binary_name();
        let managed = self.runtime_dir.join(bin_name);
        if managed.is_file() {
            return Some(managed);
        }

        // Also check one level down (some llama.cpp archives unpack into build/bin/).
        if let Ok(entries) = fs::read_dir(&self.runtime_dir) {
            for entry in entries.flatten() {
                let nested = entry.path().join(bin_name);
                if nested.is_file() {
                    return Some(nested);
                }
            }
        }

        // Fall back to PATH lookup.
        if let Some(path_env) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_env) {
                let candidate = dir.join(bin_name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }

        None
    }

    fn server_binary_name() -> &'static str {
        if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        }
    }

    pub fn effective_base_url(cfg: &LocalLlmConfig) -> String {
        match cfg.mode {
            LocalLlmMode::Managed => format!("http://127.0.0.1:{}/v1", cfg.port),
            LocalLlmMode::External => cfg.external_base_url.trim_end_matches('/').to_string(),
        }
    }

    pub fn effective_model_name(cfg: &LocalLlmConfig) -> String {
        match cfg.mode {
            LocalLlmMode::Managed => {
                if let Some(custom) = cfg.custom_model_path.as_deref() {
                    if let Some(name) = Path::new(custom).file_name().and_then(|n| n.to_str()) {
                        return name.to_string();
                    }
                }
                cfg.selected_model_id.clone()
            }
            LocalLlmMode::External => {
                if cfg.external_model.trim().is_empty() {
                    "local-model".to_string()
                } else {
                    cfg.external_model.trim().to_string()
                }
            }
        }
    }

    pub fn status(&self) -> LocalLlmStatus {
        let cfg = get_settings(&self.app_handle).local_llm;
        let runtime_path = self.resolve_server_binary(&cfg);
        let model_path = self.resolve_model_path(&cfg);
        let mut state = *self.state.lock().unwrap();
        if cfg.mode == LocalLlmMode::Managed
            && state == LocalLlmServerState::Ready
            && !self.is_running()
        {
            state = LocalLlmServerState::Stopped;
            *self.state.lock().unwrap() = state;
        }
        LocalLlmStatus {
            mode: cfg.mode,
            state,
            runtime_installed: runtime_path.is_some(),
            runtime_path: runtime_path.map(|p| p.to_string_lossy().to_string()),
            active_model_id: Some(cfg.selected_model_id.clone()),
            active_model_path: model_path.map(|p| p.to_string_lossy().to_string()),
            base_url: Self::effective_base_url(&cfg),
            last_error: self.last_error.lock().unwrap().clone(),
        }
    }

    /// Fire-and-forget warm-up called on hotkey press (in parallel with ASR load)
    /// so an idle-unloaded `llama-server` reloads while the user is speaking.
    pub fn warm_up_in_background(self: &Arc<Self>) {
        let settings = get_settings(&self.app_handle);
        if !settings.post_process_enabled
            || settings.post_process_provider_id != crate::settings::LOCAL_LLM_PROVIDER_ID
            || settings.local_llm.mode != LocalLlmMode::Managed
        {
            return;
        }
        if self.is_running() {
            self.touch_activity();
            return;
        }
        let this = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            if let Err(e) = this.ensure_ready().await {
                debug!("Background local LLM warm-up skipped/failed: {e:#}");
            }
        });
    }

    /// Ensure the managed `llama-server` is running and healthy, returning its OpenAI-compatible base URL.
    pub async fn ensure_ready(&self) -> Result<String> {
        let cfg = get_settings(&self.app_handle).local_llm;
        self.touch_activity();

        if cfg.mode == LocalLlmMode::External {
            let url = Self::effective_base_url(&cfg);
            if url.trim().is_empty() {
                return Err(anyhow!("External local LLM base URL is empty"));
            }
            return Ok(url);
        }

        let model_path = self.resolve_model_path(&cfg).ok_or_else(|| {
            anyhow!(
                "No local LLM GGUF model downloaded for '{}'. Download a model in Post-Processing settings.",
                cfg.selected_model_id
            )
        })?;
        let binary_path = self.resolve_server_binary(&cfg).ok_or_else(|| {
            anyhow!(
                "llama-server runtime is not installed. Click 'Install llama-server' in Post-Processing settings or set a custom binary path."
            )
        })?;

        // Fast path: already running with matching config.
        {
            let mut guard = self.running.lock().unwrap();
            if let Some(server) = guard.as_mut() {
                if server.is_alive() && server.matches_config(&model_path, &cfg) {
                    if *self.state.lock().unwrap() != LocalLlmServerState::Ready {
                        self.set_state(LocalLlmServerState::Ready, None);
                    }
                    return Ok(Self::effective_base_url(&cfg));
                }
                // Config changed or process died; stop old process.
                server.kill_and_wait();
                *guard = None;
            }
        }

        // Wait if another task is already starting the server.
        loop {
            let already_starting = {
                let mut starting = self.starting.lock().unwrap();
                if *starting {
                    true
                } else {
                    *starting = true;
                    false
                }
            };
            if !already_starting {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
            let mut guard = self.running.lock().unwrap();
            if let Some(server) = guard.as_mut() {
                if server.is_alive() && server.matches_config(&model_path, &cfg) {
                    return Ok(Self::effective_base_url(&cfg));
                }
            }
        }

        let start_result = self.spawn_and_wait(&binary_path, &model_path, &cfg).await;
        *self.starting.lock().unwrap() = false;
        start_result
    }

    async fn spawn_and_wait(
        &self,
        binary_path: &Path,
        model_path: &Path,
        cfg: &LocalLlmConfig,
    ) -> Result<String> {
        self.set_state(LocalLlmServerState::Starting, None);

        let args = build_llama_server_args(model_path, cfg);
        info!(
            "Starting managed llama-server: {} {:?}",
            binary_path.display(),
            args
        );

        let mut cmd = Command::new(binary_path);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        if let Some(bin_dir) = binary_path.parent() {
            cmd.current_dir(bin_dir);

            #[cfg(target_os = "linux")]
            {
                let mut paths = vec![bin_dir.to_path_buf()];
                if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
                    paths.extend(std::env::split_paths(&existing));
                }
                if let Ok(joined) = std::env::join_paths(paths) {
                    cmd.env("LD_LIBRARY_PATH", joined);
                }
            }

            #[cfg(target_os = "macos")]
            {
                let mut paths = vec![bin_dir.to_path_buf()];
                if let Some(existing) = std::env::var_os("DYLD_LIBRARY_PATH") {
                    paths.extend(std::env::split_paths(&existing));
                }
                if let Ok(joined) = std::env::join_paths(paths) {
                    cmd.env("DYLD_LIBRARY_PATH", joined);
                }
            }
        }

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            // Ensure llama-server receives SIGTERM and releases GPU VRAM if Mandy exits abruptly.
            unsafe {
                cmd.pre_exec(|| {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                    Ok(())
                });
            }
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // `DETACHED_PROCESS` avoids spawning a hidden `conhost.exe` child
            // process (~8 MB WS, 4 threads, 106 handles) while keeping piped
            // stderr and our kill-on-close Job Object fully intact.
            const DETACHED_PROCESS: u32 = 0x0000_0008;
            cmd.creation_flags(DETACHED_PROCESS);
        }

        let mut child = cmd.spawn().map_err(|e| {
            let msg = format!(
                "Failed to spawn llama-server ({}): {}",
                binary_path.display(),
                e
            );
            self.set_state(LocalLlmServerState::Error, Some(msg.clone()));
            anyhow!(msg)
        })?;

        #[cfg(windows)]
        let job_handle = attach_to_kill_on_close_job(&child);

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LINES)));
        if let Some(stderr) = child.stderr.take() {
            let tail_clone = Arc::clone(&stderr_tail);
            thread::Builder::new()
                .name("llama-server-stderr".into())
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        debug!("[llama-server] {}", line);
                        if let Ok(mut tail) = tail_clone.lock() {
                            if tail.len() >= STDERR_TAIL_LINES {
                                tail.pop_front();
                            }
                            tail.push_back(line);
                        }
                    }
                })
                .ok();
        }

        {
            let mut guard = self.running.lock().unwrap();
            *guard = Some(RunningServer {
                child,
                model_path: model_path.to_path_buf(),
                port: cfg.port,
                ctx_size: cfg.ctx_size,
                gpu_layers: cfg.gpu_layers,
                low_vram_kv_cache: cfg.low_vram_kv_cache,
                stderr_tail: Arc::clone(&stderr_tail),
                #[cfg(windows)]
                _job_handle: job_handle,
            });
        }

        let health_url = format!("http://127.0.0.1:{}/health", cfg.port);
        let deadline = Instant::now() + STARTUP_TIMEOUT;

        loop {
            // Check if process crashed during startup.
            {
                let mut guard = self.running.lock().unwrap();
                if let Some(server) = guard.as_mut() {
                    if let Ok(Some(status)) = server.child.try_wait() {
                        let tail = server
                            .stderr_tail
                            .lock()
                            .map(|q| q.iter().cloned().collect::<Vec<_>>().join("\n"))
                            .unwrap_or_default();
                        *guard = None;
                        let msg = if tail.is_empty() {
                            format!("llama-server exited prematurely ({status})")
                        } else {
                            format!(
                                "llama-server exited ({status}): {}",
                                tail.lines().last().unwrap_or("")
                            )
                        };
                        error!("{msg}\n{tail}");
                        self.set_state(LocalLlmServerState::Error, Some(msg.clone()));
                        return Err(anyhow!(msg));
                    }
                } else {
                    let msg = "llama-server was stopped during startup".to_string();
                    self.set_state(LocalLlmServerState::Stopped, None);
                    return Err(anyhow!(msg));
                }
            }

            if let Ok(resp) = self
                .http_client
                .get(&health_url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    info!("Managed llama-server is ready on port {}", cfg.port);
                    self.touch_activity();
                    self.set_state(LocalLlmServerState::Ready, None);
                    return Ok(Self::effective_base_url(cfg));
                }
            }

            if Instant::now() >= deadline {
                self.stop_server();
                let msg = format!(
                    "Timed out waiting {}s for llama-server to load the model",
                    STARTUP_TIMEOUT.as_secs()
                );
                self.set_state(LocalLlmServerState::Error, Some(msg.clone()));
                return Err(anyhow!(msg));
            }

            tokio::time::sleep(HEALTH_POLL_INTERVAL).await;
        }
    }

    /// Ping the active local LLM endpoint (`/health` or `/models`) for diagnostics.
    pub async fn test_connection(&self) -> Result<String> {
        let cfg = get_settings(&self.app_handle).local_llm;
        let base_url = match cfg.mode {
            LocalLlmMode::Managed => self.ensure_ready().await?,
            LocalLlmMode::External => Self::effective_base_url(&cfg),
        };
        let models_url = format!("{}/models", base_url.trim_end_matches('/'));
        let started = Instant::now();
        let resp = self
            .http_client
            .get(&models_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| anyhow!("Could not reach {models_url}: {e}"))?;

        if !resp.status().is_success() {
            return Err(anyhow!(
                "Server at {models_url} returned HTTP {}",
                resp.status()
            ));
        }

        Ok(format!(
            "Connected to {} ({} ms)",
            base_url,
            started.elapsed().as_millis()
        ))
    }

    /// Cancel an active model or runtime download.
    pub fn cancel_download(&self, id: &str) {
        if let Some(flag) = self.cancel_flags.lock().unwrap().get(id) {
            flag.store(true, Ordering::Release);
        }
    }

    /// Delete a downloaded curated GGUF model from disk.
    pub fn delete_model(&self, model_id: &str) -> Result<()> {
        let spec = CURATED_MODELS
            .iter()
            .find(|m| m.id == model_id)
            .ok_or_else(|| anyhow!("Unknown local LLM model '{model_id}'"))?;
        let target = self.models_dir.join(spec.filename);
        let partial = self.models_dir.join(format!("{}.partial", spec.filename));

        // Stop server if it is currently serving this model.
        let using_this_model = self
            .running
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|s| s.model_path == target);
        if using_this_model {
            self.stop_server();
        }

        if target.exists() {
            fs::remove_file(&target)?;
        }
        if partial.exists() {
            let _ = fs::remove_file(&partial);
        }
        let _ = LocalLlmStatusEvent {
            status: self.status(),
        }
        .emit(&self.app_handle);
        Ok(())
    }

    /// Download a curated GGUF model from Hugging Face with resumable HTTP Range support.
    pub async fn download_model(&self, model_id: &str) -> Result<String> {
        let spec = CURATED_MODELS
            .iter()
            .find(|m| m.id == model_id)
            .ok_or_else(|| anyhow!("Unknown local LLM model '{model_id}'"))?;

        let final_path = self.models_dir.join(spec.filename);
        if final_path.is_file()
            && fs::metadata(&final_path)
                .map(|m| m.len() > 0)
                .unwrap_or(false)
        {
            return Ok(final_path.to_string_lossy().to_string());
        }

        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut flags = self.cancel_flags.lock().unwrap();
            if flags.contains_key(model_id) {
                return Err(anyhow!("Download already in progress for '{model_id}'"));
            }
            flags.insert(model_id.to_string(), Arc::clone(&cancel_flag));
        }

        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            spec.repo_id, spec.filename
        );
        let partial_path = self.models_dir.join(format!("{}.partial", spec.filename));

        let result = self
            .download_file_resumable(
                "model",
                model_id,
                &url,
                &partial_path,
                &final_path,
                spec.size_bytes,
                "Downloading model",
                &cancel_flag,
            )
            .await;

        self.cancel_flags.lock().unwrap().remove(model_id);

        match result {
            Ok(()) => {
                let _ = LocalLlmDownloadProgressEvent {
                    kind: "model".to_string(),
                    id: model_id.to_string(),
                    downloaded_bytes: spec.size_bytes,
                    total_bytes: spec.size_bytes,
                    percentage: 100.0,
                    stage: "Ready".to_string(),
                    done: true,
                    error: None,
                }
                .emit(&self.app_handle);
                let _ = LocalLlmStatusEvent {
                    status: self.status(),
                }
                .emit(&self.app_handle);
                Ok(final_path.to_string_lossy().to_string())
            }
            Err(e) => {
                let msg = e.to_string();
                let _ = LocalLlmDownloadProgressEvent {
                    kind: "model".to_string(),
                    id: model_id.to_string(),
                    downloaded_bytes: 0,
                    total_bytes: spec.size_bytes,
                    percentage: 0.0,
                    stage: "Failed".to_string(),
                    done: true,
                    error: Some(msg.clone()),
                }
                .emit(&self.app_handle);
                Err(e)
            }
        }
    }

    /// Download and install the latest official `llama-server` release from `ggml-org/llama.cpp`.
    pub async fn install_runtime(&self, backend: LocalLlmRuntimeBackend) -> Result<String> {
        let cancel_key = "llama_runtime";
        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut flags = self.cancel_flags.lock().unwrap();
            if flags.contains_key(cancel_key) {
                return Err(anyhow!("llama-server installation is already in progress"));
            }
            flags.insert(cancel_key.to_string(), Arc::clone(&cancel_flag));
        }

        let res = self.install_runtime_inner(backend, &cancel_flag).await;
        self.cancel_flags.lock().unwrap().remove(cancel_key);

        match res {
            Ok(bin_path) => {
                let _ = LocalLlmDownloadProgressEvent {
                    kind: "runtime".to_string(),
                    id: cancel_key.to_string(),
                    downloaded_bytes: 100,
                    total_bytes: 100,
                    percentage: 100.0,
                    stage: "Installed".to_string(),
                    done: true,
                    error: None,
                }
                .emit(&self.app_handle);
                let _ = LocalLlmStatusEvent {
                    status: self.status(),
                }
                .emit(&self.app_handle);
                Ok(bin_path)
            }
            Err(e) => {
                let _ = LocalLlmDownloadProgressEvent {
                    kind: "runtime".to_string(),
                    id: cancel_key.to_string(),
                    downloaded_bytes: 0,
                    total_bytes: 0,
                    percentage: 0.0,
                    stage: "Failed".to_string(),
                    done: true,
                    error: Some(e.to_string()),
                }
                .emit(&self.app_handle);
                Err(e)
            }
        }
    }

    async fn install_runtime_inner(
        &self,
        backend: LocalLlmRuntimeBackend,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<String> {
        // Stop any running instance before replacing binaries on disk (Windows locks open EXEs/DLLs).
        self.stop_server();

        let _ = LocalLlmDownloadProgressEvent {
            kind: "runtime".to_string(),
            id: "llama_runtime".to_string(),
            downloaded_bytes: 0,
            total_bytes: 0,
            percentage: 0.0,
            stage: "Checking latest llama.cpp release...".to_string(),
            done: false,
            error: None,
        }
        .emit(&self.app_handle);

        let client = reqwest::Client::builder()
            .user_agent("Mandy/1.0 (+https://github.com/Axyl07/Mandy)")
            .connect_timeout(Duration::from_secs(15))
            .build()?;

        #[derive(Deserialize, Clone)]
        struct GhAsset {
            name: String,
            browser_download_url: String,
            size: u64,
        }
        #[derive(Deserialize)]
        struct GhRelease {
            tag_name: String,
            assets: Vec<GhAsset>,
        }

        let asset_matchers = runtime_asset_matchers(backend);

        // Try GitHub REST API first; fall back to `nightly-tag.txt` (rate-limit-free
        // direct release download) if unauthenticated API quota (60 req/hr) is exhausted.
        let (release_tag, selected_assets): (String, Vec<GhAsset>) = match client
            .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")
            .send()
            .await
            .and_then(|resp| resp.error_for_status())
        {
            Ok(resp) => {
                let releases: Vec<GhRelease> = resp
                    .json()
                    .await
                    .context("Failed to parse llama.cpp releases JSON")?;
                let release = releases
                    .into_iter()
                    .find(|r| r.tag_name.starts_with('b') && !r.assets.is_empty())
                    .ok_or_else(|| anyhow!("No binary llama.cpp release found on GitHub"))?;
                let picked: Vec<GhAsset> =
                    select_runtime_assets(&release.assets, &asset_matchers, |a| a.name.as_str())
                        .into_iter()
                        .cloned()
                        .collect();
                if picked.is_empty() {
                    return Err(anyhow!(
                        "No compatible llama-server archive found in release '{}' for this platform/backend ({:?})",
                        release.tag_name,
                        backend
                    ));
                }
                (release.tag_name, picked)
            }
            Err(api_err) => {
                warn!(
                    "GitHub releases API unavailable ({}); falling back to rate-limit-free nightly-tag.txt",
                    api_err
                );
                let tag_raw = client
                    .get("https://github.com/ggml-org/llama.cpp/releases/latest/download/nightly-tag.txt")
                    .send()
                    .await
                    .with_context(|| {
                        format!(
                            "Failed to fetch llama.cpp releases from GitHub API ({api_err}) and fallback nightly-tag.txt"
                        )
                    })?
                    .error_for_status()?
                    .text()
                    .await?;
                let tag = tag_raw.trim().to_string();
                if !tag.starts_with('b') || tag.contains(char::is_whitespace) {
                    return Err(anyhow!(
                        "Unexpected llama.cpp tag '{}' from nightly-tag.txt",
                        tag
                    ));
                }
                let assets = fallback_direct_runtime_assets(&tag, &asset_matchers)
                    .into_iter()
                    .map(|(name, url)| GhAsset {
                        name,
                        browser_download_url: url,
                        size: 0,
                    })
                    .collect();
                (tag, assets)
            }
        };

        fs::create_dir_all(&self.runtime_dir)?;

        for (idx, asset) in selected_assets.iter().enumerate() {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(anyhow!("Download cancelled"));
            }
            let stage = format!(
                "Downloading {} ({}/{})",
                asset.name,
                idx + 1,
                selected_assets.len()
            );
            let archive_partial = self.runtime_dir.join(format!("{}.partial", asset.name));
            let archive_final = self.runtime_dir.join(&asset.name);

            self.download_file_resumable(
                "runtime",
                "llama_runtime",
                &asset.browser_download_url,
                &archive_partial,
                &archive_final,
                asset.size,
                &stage,
                cancel_flag,
            )
            .await?;

            let _ = LocalLlmDownloadProgressEvent {
                kind: "runtime".to_string(),
                id: "llama_runtime".to_string(),
                downloaded_bytes: asset.size,
                total_bytes: asset.size,
                percentage: 98.0,
                stage: format!("Extracting {}...", asset.name),
                done: false,
                error: None,
            }
            .emit(&self.app_handle);

            let archive_for_extract = archive_final.clone();
            let target_dir = self.runtime_dir.clone();
            tokio::task::spawn_blocking(move || extract_archive(&archive_for_extract, &target_dir))
                .await
                .map_err(|e| anyhow!("Archive extraction task failed: {e}"))??;

            let _ = fs::remove_file(&archive_final);
        }

        let cfg = get_settings(&self.app_handle).local_llm;
        let binary = self.resolve_server_binary(&cfg).ok_or_else(|| {
            anyhow!(
                "Archive extracted, but '{}' was not found inside {}",
                Self::server_binary_name(),
                self.runtime_dir.display()
            )
        })?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(&binary) {
                let mut perms = meta.permissions();
                perms.set_mode(0o755);
                let _ = fs::set_permissions(&binary, perms);
            }
        }

        info!(
            "Installed llama-server ({}) at {}",
            release_tag,
            binary.display()
        );
        Ok(binary.to_string_lossy().to_string())
    }

    #[allow(clippy::too_many_arguments)]
    async fn download_file_resumable(
        &self,
        kind: &str,
        id: &str,
        url: &str,
        partial_path: &Path,
        final_path: &Path,
        fallback_total: u64,
        stage: &str,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<()> {
        let existing_len = fs::metadata(partial_path).map(|m| m.len()).unwrap_or(0);
        let client = reqwest::Client::builder()
            .user_agent("Mandy/1.0 (+https://github.com/Axyl07/Mandy)")
            .connect_timeout(Duration::from_secs(15))
            .build()?;

        let mut req = client.get(url);
        if existing_len > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
        }

        let response = req
            .send()
            .await
            .with_context(|| format!("Failed to start download from {url}"))?;

        let status = response.status();
        if !status.is_success() && status != reqwest::StatusCode::PARTIAL_CONTENT {
            return Err(anyhow!("Download failed with HTTP {status}"));
        }

        let resuming = status == reqwest::StatusCode::PARTIAL_CONTENT && existing_len > 0;
        let content_len = response.content_length().unwrap_or(0);
        let total_bytes = if resuming && content_len > 0 {
            existing_len + content_len
        } else if content_len > 0 {
            content_len
        } else {
            fallback_total
        };

        let mut file = if resuming {
            OpenOptions::new().append(true).open(partial_path)?
        } else {
            File::create(partial_path)?
        };

        let mut downloaded = if resuming { existing_len } else { 0 };
        let mut last_emit = Instant::now() - PROGRESS_THROTTLE;
        let mut stream = response.bytes_stream();

        while let Some(chunk) = stream.next().await {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(anyhow!("Download cancelled"));
            }
            let bytes = chunk.context("Stream read failed during download")?;
            file.write_all(&bytes)?;
            downloaded += bytes.len() as u64;

            if last_emit.elapsed() >= PROGRESS_THROTTLE {
                let pct = if total_bytes > 0 {
                    (downloaded as f64 / total_bytes as f64 * 100.0).min(99.9)
                } else {
                    0.0
                };
                let _ = LocalLlmDownloadProgressEvent {
                    kind: kind.to_string(),
                    id: id.to_string(),
                    downloaded_bytes: downloaded,
                    total_bytes,
                    percentage: pct,
                    stage: stage.to_string(),
                    done: false,
                    error: None,
                }
                .emit(&self.app_handle);
                last_emit = Instant::now();
            }
        }

        file.flush()?;
        drop(file);
        fs::rename(partial_path, final_path)?;
        Ok(())
    }
}

/// Build `llama-server` CLI arguments tuned for low-latency, low-VRAM dictation cleanup.
pub fn build_llama_server_args(model_path: &Path, cfg: &LocalLlmConfig) -> Vec<String> {
    let mut args = vec![
        "--model".to_string(),
        model_path.to_string_lossy().to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        cfg.port.to_string(),
        "--ctx-size".to_string(),
        cfg.ctx_size.clamp(512, 8192).to_string(),
        "--n-gpu-layers".to_string(),
        cfg.gpu_layers.to_string(),
        // Single inference slot avoids multiplying KV-cache VRAM on 8 GB cards.
        "--parallel".to_string(),
        "1".to_string(),
        "--no-ui".to_string(),
        // Skip dummy warmup generation at boot so cold start after idle-unload is faster.
        "--no-warmup".to_string(),
        // Prevent Qwen3/thinking models from spending seconds inside <think> blocks.
        "--reasoning-budget".to_string(),
        "0".to_string(),
    ];

    if cfg.low_vram_kv_cache {
        args.extend([
            "--flash-attn".to_string(),
            "on".to_string(),
            "--cache-type-k".to_string(),
            "q8_0".to_string(),
            "--cache-type-v".to_string(),
            "q8_0".to_string(),
        ]);
    }

    args
}

#[derive(Clone, Copy)]
struct AssetMatcher {
    /// Required lowercase filename prefix (e.g. `"llama-"` vs `"cudart-llama"`),
    /// so `cudart-llama-...` never shadows the main `llama-bXXXX-...` binary archive.
    prefix: &'static str,
    /// Whether direct release filenames include `-{tag}-bin-` (true for `llama-*` and
    /// Linux `cudart-llama-bXXXX-bin-*`; false for Windows `cudart-llama-bin-*`).
    include_tag: bool,
    contains: &'static [&'static str],
}

impl AssetMatcher {
    fn matches(&self, filename: &str) -> bool {
        let lower = filename.to_lowercase();
        lower.starts_with(self.prefix) && self.contains.iter().all(|needle| lower.contains(needle))
    }
}

fn select_runtime_assets<'a, T>(
    assets: &'a [T],
    matchers: &[AssetMatcher],
    name_of: impl Fn(&T) -> &str,
) -> Vec<&'a T> {
    let mut selected = Vec::new();
    for matcher in matchers {
        if let Some(asset) = assets.iter().find(|a| matcher.matches(name_of(a))) {
            selected.push(asset);
        }
    }
    selected
}

/// Construct deterministic GitHub Release direct download URLs (not subject to the
/// 60 req/hr unauthenticated `api.github.com` rate limit) from a `bXXXX` release tag.
fn fallback_direct_runtime_assets(tag: &str, matchers: &[AssetMatcher]) -> Vec<(String, String)> {
    matchers
        .iter()
        .filter_map(|m| {
            let suffix = *m.contains.first()?;
            let stem = m.prefix.trim_end_matches('-');
            let filename = if m.include_tag {
                format!("{stem}-{tag}-bin-{suffix}")
            } else {
                format!("{stem}-bin-{suffix}")
            };
            let url =
                format!("https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{filename}");
            Some((filename, url))
        })
        .collect()
}

/// Asset matchers for downloading official `ggml-org/llama.cpp` prebuilt binaries.
/// On Windows/Linux CUDA, returns BOTH the main `llama-*` binary pack and the
/// companion `cudart-llama-*` CUDA runtime libraries.
fn runtime_asset_matchers(backend: LocalLlmRuntimeBackend) -> Vec<AssetMatcher> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        match backend {
            LocalLlmRuntimeBackend::Auto | LocalLlmRuntimeBackend::Cuda => vec![
                AssetMatcher {
                    prefix: "llama-",
                    include_tag: true,
                    contains: &["win-cuda-12.4-x64.zip"],
                },
                AssetMatcher {
                    prefix: "cudart-llama",
                    include_tag: false,
                    contains: &["win-cuda-12.4-x64.zip"],
                },
            ],
            LocalLlmRuntimeBackend::Vulkan => vec![AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["win-vulkan-x64.zip"],
            }],
            LocalLlmRuntimeBackend::Cpu => vec![AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["win-cpu-x64.zip"],
            }],
        }
    }
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    {
        match backend {
            LocalLlmRuntimeBackend::Vulkan => vec![AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["win-vulkan-arm64.zip"],
            }],
            _ => vec![AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["win-cpu-arm64.zip"],
            }],
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        match backend {
            LocalLlmRuntimeBackend::Cuda => vec![
                AssetMatcher {
                    prefix: "llama-",
                    include_tag: true,
                    contains: &["ubuntu-cuda-12.8-x64.tar.gz"],
                },
                AssetMatcher {
                    prefix: "cudart-llama",
                    include_tag: true,
                    contains: &["ubuntu-cuda-12.8-x64.tar.gz"],
                },
            ],
            LocalLlmRuntimeBackend::Auto | LocalLlmRuntimeBackend::Vulkan => vec![AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["ubuntu-vulkan-x64.tar.gz"],
            }],
            LocalLlmRuntimeBackend::Cpu => vec![AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["ubuntu-x64.tar.gz"],
            }],
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        match backend {
            LocalLlmRuntimeBackend::Cuda => vec![
                AssetMatcher {
                    prefix: "llama-",
                    include_tag: true,
                    contains: &["ubuntu-cuda-13.5-arm64.tar.gz"],
                },
                AssetMatcher {
                    prefix: "cudart-llama",
                    include_tag: true,
                    contains: &["ubuntu-cuda-13.5-arm64.tar.gz"],
                },
            ],
            LocalLlmRuntimeBackend::Auto | LocalLlmRuntimeBackend::Vulkan => vec![AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["ubuntu-vulkan-arm64.tar.gz"],
            }],
            LocalLlmRuntimeBackend::Cpu => vec![AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["ubuntu-arm64.tar.gz"],
            }],
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let _ = backend;
        vec![AssetMatcher {
            prefix: "llama-",
            include_tag: true,
            contains: &["macos-arm64.tar.gz"],
        }]
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        let _ = backend;
        vec![AssetMatcher {
            prefix: "llama-",
            include_tag: true,
            contains: &["macos-x64.tar.gz"],
        }]
    }
    #[cfg(not(any(
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "aarch64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
    )))]
    {
        let _ = backend;
        vec![]
    }
}

fn extract_archive(archive_path: &Path, dest_dir: &Path) -> Result<()> {
    let name = archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_lowercase();

    if name.ends_with(".zip") {
        let file = File::open(archive_path)?;
        let mut archive = zip::ZipArchive::new(file)?;
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            if entry.is_dir() {
                continue;
            }
            let Some(file_name) = entry
                .enclosed_name()
                .and_then(|p| p.file_name().map(|n| n.to_os_string()))
            else {
                continue;
            };
            // Flatten binaries and DLLs directly into `dest_dir` so `llama-server.exe`
            // finds its sibling DLLs (ggml-cuda.dll, cudart64_12.dll, etc.).
            let out_path = dest_dir.join(file_name);
            let mut out_file = File::create(&out_path)?;
            std::io::copy(&mut entry, &mut out_file)?;
        }
        return Ok(());
    }

    #[cfg(unix)]
    if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let file = File::open(archive_path)?;
        let gz = flate2::read::GzDecoder::new(file);
        let mut tar = tar::Archive::new(gz);
        for entry in tar.entries()? {
            let mut entry = entry?;
            let entry_type = entry.header().entry_type();
            let Ok(path) = entry.path() else {
                continue;
            };
            let Some(file_name) = path.file_name().map(|n| n.to_os_string()) else {
                continue;
            };
            let out_path = dest_dir.join(&file_name);

            if entry_type.is_symlink() {
                // Preserve versioned shared-library symlinks (e.g. `libllama.so.0 -> libllama.so.0.0.x`
                // or `libggml.0.dylib`) flattened into `dest_dir` so dynamic linking succeeds on
                // Linux and macOS.
                if let Ok(Some(target)) = entry.link_name() {
                    if let Some(target_name) = target.file_name() {
                        if target_name != file_name {
                            let _ = fs::remove_file(&out_path);
                            symlink(target_name, &out_path)?;
                        }
                    }
                }
                continue;
            }

            if !entry_type.is_file() {
                continue;
            }

            let mode = entry.header().mode().ok();
            let _ = fs::remove_file(&out_path);
            let mut out_file = File::create(&out_path)?;
            std::io::copy(&mut entry, &mut out_file)?;
            if let Some(m) = mode {
                let perm = if m & 0o111 != 0 { 0o755 } else { 0o644 };
                let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(perm));
            }
        }
        return Ok(());
    }

    Err(anyhow!(
        "Unsupported archive format: {}",
        archive_path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_server_args_enforce_low_vram_and_no_thinking() {
        let cfg = LocalLlmConfig::default();
        let args = build_llama_server_args(Path::new("/models/qwen3.gguf"), &cfg);
        assert!(args.contains(&"--parallel".to_string()));
        assert!(args.contains(&"1".to_string()));
        assert!(args.contains(&"--no-warmup".to_string()));
        assert!(args.contains(&"--reasoning-budget".to_string()));
        assert!(args.contains(&"0".to_string()));
        assert!(args.contains(&"--flash-attn".to_string()));
        assert!(args.contains(&"q8_0".to_string()));
        assert!(args.contains(&"4096".to_string()));
        assert!(args.contains(&"8178".to_string()));
    }

    #[test]
    fn llama_server_args_omit_kv_quant_when_disabled() {
        let cfg = LocalLlmConfig {
            low_vram_kv_cache: false,
            ctx_size: 2048,
            ..Default::default()
        };
        let args = build_llama_server_args(Path::new("/models/qwen3.gguf"), &cfg);
        assert!(!args.contains(&"--cache-type-k".to_string()));
        assert!(args.contains(&"2048".to_string()));
    }

    #[test]
    fn curated_catalog_has_default_model() {
        let spec = LocalLlmManager::curated_model_spec(crate::settings::LOCAL_LLM_DEFAULT_MODEL_ID);
        assert!(spec.is_some());
    }

    #[test]
    fn cudart_asset_does_not_shadow_main_llama_binary_archive() {
        // Mirrors GitHub's alphabetical asset ordering where `cudart-llama-*`
        // appears before `llama-b*`.
        let assets = vec![
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "llama-b13069-bin-win-cpu-x64.zip",
            "llama-b13069-bin-win-cuda-12.4-x64.zip",
            "llama-b13069-bin-win-vulkan-x64.zip",
        ];
        let matchers = vec![
            AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["win-cuda-12.4-x64.zip"],
            },
            AssetMatcher {
                prefix: "cudart-llama",
                include_tag: false,
                contains: &["win-cuda-12.4-x64.zip"],
            },
        ];
        let picked = select_runtime_assets(&assets, &matchers, |a| a);
        assert_eq!(
            picked,
            vec![
                &"llama-b13069-bin-win-cuda-12.4-x64.zip",
                &"cudart-llama-bin-win-cuda-12.4-x64.zip",
            ]
        );
    }

    #[test]
    fn fallback_direct_runtime_assets_builds_valid_urls() {
        let matchers = vec![
            AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["win-cuda-12.4-x64.zip"],
            },
            AssetMatcher {
                prefix: "cudart-llama",
                include_tag: false,
                contains: &["win-cuda-12.4-x64.zip"],
            },
        ];
        let urls = fallback_direct_runtime_assets("b12977", &matchers);
        assert_eq!(
            urls,
            vec![
                (
                    "llama-b12977-bin-win-cuda-12.4-x64.zip".to_string(),
                    "https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-win-cuda-12.4-x64.zip".to_string(),
                ),
                (
                    "cudart-llama-bin-win-cuda-12.4-x64.zip".to_string(),
                    "https://github.com/ggml-org/llama.cpp/releases/download/b12977/cudart-llama-bin-win-cuda-12.4-x64.zip".to_string(),
                ),
            ]
        );
    }

    #[test]
    fn fallback_direct_runtime_assets_handles_linux_and_macos() {
        let linux_cuda = vec![
            AssetMatcher {
                prefix: "llama-",
                include_tag: true,
                contains: &["ubuntu-cuda-12.8-x64.tar.gz"],
            },
            AssetMatcher {
                prefix: "cudart-llama",
                include_tag: true,
                contains: &["ubuntu-cuda-12.8-x64.tar.gz"],
            },
        ];
        let linux_urls = fallback_direct_runtime_assets("b13171", &linux_cuda);
        assert_eq!(
            linux_urls[0].0,
            "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        assert_eq!(
            linux_urls[1].0,
            "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );

        let macos = vec![AssetMatcher {
            prefix: "llama-",
            include_tag: true,
            contains: &["macos-arm64.tar.gz"],
        }];
        let mac_urls = fallback_direct_runtime_assets("b13171", &macos);
        assert_eq!(mac_urls[0].0, "llama-b13171-bin-macos-arm64.tar.gz");
    }

    #[cfg(unix)]
    #[test]
    fn extract_tar_gz_preserves_symlinks_and_exec_bit() {
        use flate2::write::GzEncoder;
        use flate2::Compression;
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let archive_path = tmp.path().join("llama-test.tar.gz");
        {
            let tar_gz = File::create(&archive_path).unwrap();
            let enc = GzEncoder::new(tar_gz, Compression::default());
            let mut builder = tar::Builder::new(enc);

            let mut bin_hdr = tar::Header::new_gnu();
            let bin_bytes = b"#!/bin/sh\necho ok\n";
            bin_hdr.set_size(bin_bytes.len() as u64);
            bin_hdr.set_mode(0o755);
            bin_hdr.set_cksum();
            builder
                .append_data(&mut bin_hdr, "build/bin/llama-server", &bin_bytes[..])
                .unwrap();

            let mut lib_hdr = tar::Header::new_gnu();
            let lib_bytes = b"fake-so";
            lib_hdr.set_size(lib_bytes.len() as u64);
            lib_hdr.set_mode(0o644);
            lib_hdr.set_cksum();
            builder
                .append_data(&mut lib_hdr, "build/bin/libllama.so.0.0.1", &lib_bytes[..])
                .unwrap();

            let mut link_hdr = tar::Header::new_gnu();
            link_hdr.set_entry_type(tar::EntryType::Symlink);
            link_hdr.set_size(0);
            link_hdr.set_mode(0o777);
            link_hdr.set_cksum();
            builder
                .append_link(
                    &mut link_hdr,
                    "build/bin/libllama.so.0",
                    "libllama.so.0.0.1",
                )
                .unwrap();

            builder.finish().unwrap();
        }

        let dest = tmp.path().join("out");
        fs::create_dir_all(&dest).unwrap();
        extract_archive(&archive_path, &dest).unwrap();

        let extracted_bin = dest.join("llama-server");
        assert!(extracted_bin.exists());
        let mode = fs::metadata(&extracted_bin).unwrap().permissions().mode();
        assert_ne!(mode & 0o111, 0, "executable bit should be preserved");

        let symlink_path = dest.join("libllama.so.0");
        assert!(symlink_path
            .symlink_metadata()
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(
            fs::read_link(&symlink_path).unwrap(),
            Path::new("libllama.so.0.0.1")
        );
        assert_eq!(fs::read(&symlink_path).unwrap(), b"fake-so");
    }
}
