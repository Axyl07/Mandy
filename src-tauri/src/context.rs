//! Tier 2 active-window, on-screen UI Automation context, per-app style profile
//! resolution, and selected-text Command/Edit Mode capture.
//!
//! Designed to stay 100% ASR-agnostic and KV-cache friendly:
//! - Foreground window handle is snapshotted synchronously at hotkey press (<0.2 ms),
//!   before any overlay can appear.
//! - UIA extraction runs off-thread in parallel with audio recording (bounded to
//!   <= 120 ms and <= 600 chars of visible context) so keypress->mic latency is 0 ms.
//! - Dynamic context is injected into the `user` message (not `system`) so local
//!   `llama-server` keeps ~95% KV-cache prefix hits across dictations.
//! - Strict guardrails: password fields (`CurrentIsPassword`), privacy-denylisted apps
//!   (password managers, incognito/InPrivate windows), and terminals (never sent Ctrl+C).

use crate::settings::{AppCategory, ContextConfig, ToneStyle};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const MAX_SCREEN_CONTEXT_CHARS: usize = 600;
const MAX_SELECTED_TEXT_CHARS: usize = 4000;
const MAX_WINDOW_TITLE_CHARS: usize = 160;
#[cfg(windows)]
const UIA_BUDGET_MS: u64 = 120;
#[cfg(windows)]
const UIA_MAX_NODES: usize = 28;

/// Built-in terminal process names (lowercase) that MUST NEVER receive synthetic Ctrl+C
/// during clipboard selection capture (sending Ctrl+C to a terminal sends SIGINT).
const TERMINAL_PROCESSES: &[&str] = &[
    "windowsterminal.exe",
    "wt.exe",
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "conhost.exe",
    "wezterm-gui.exe",
    "alacritty.exe",
    "mintty.exe",
    "kitty.exe",
    "ghostty.exe",
    "hyper.exe",
    "tabby.exe",
    "warp.exe",
    "git-bash.exe",
    "bash.exe",
    "wsl.exe",
];

/// Captured desktop context for a single dictation session.
#[derive(Serialize, Deserialize, Debug, Clone, Default, Type)]
pub struct ContextCapture {
    pub app_name: String,
    pub window_title: String,
    pub category: AppCategory,
    pub resolved_tone: ToneStyle,
    pub resolved_profile_name: Option<String>,
    pub resolved_custom_instructions: Option<String>,
    /// Bounded visible / focused text snippet (up to 600 chars) for proper-noun & spelling hints.
    pub screen_context: Option<String>,
    /// Highlighted text captured for Command / Edit Mode (when enabled & safe).
    pub selected_text: Option<String>,
    /// True when the active app/title matched the privacy denylist or focused a password box.
    pub redacted_for_privacy: bool,
    /// True when the active app is a terminal emulator (blocks synthetic Ctrl+C).
    pub is_terminal: bool,
}

impl ContextCapture {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn has_selected_text(&self) -> bool {
        self.selected_text
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }
}

/// Platform-opaque snapshot of the active foreground window taken synchronously at keypress.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForegroundSnapshot {
    #[cfg(windows)]
    hwnd_raw: isize,
}

/// Thread-safe per-recording-session store holding in-flight or completed context captures.
#[derive(Default)]
pub struct SessionContextStore {
    inner: Mutex<HashMap<u64, SessionEntry>>,
    condvar: Condvar,
}

#[derive(Default)]
struct SessionEntry {
    ready: bool,
    capture: Option<ContextCapture>,
}

impl SessionContextStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserve a slot for `session_id` before spawning the background capture thread.
    pub fn begin_session(&self, session_id: u64) {
        let mut map = self.inner.lock().unwrap();
        // Keep map bounded if any past session exited abnormally without calling take.
        if map.len() > 8 {
            map.retain(|&id, _| id + 4 >= session_id);
        }
        map.insert(
            session_id,
            SessionEntry {
                ready: false,
                capture: None,
            },
        );
    }

    /// Store the completed capture and wake any waiter on `session_id`.
    pub fn finish_session(&self, session_id: u64, capture: ContextCapture) {
        let mut map = self.inner.lock().unwrap();
        if let Some(entry) = map.get_mut(&session_id) {
            entry.capture = Some(capture);
            entry.ready = true;
            self.condvar.notify_all();
        }
    }

    /// Wait up to `timeout` for `session_id`'s capture to complete, then remove and return it.
    pub fn take_session(&self, session_id: u64, timeout: Duration) -> Option<ContextCapture> {
        let mut map = self.inner.lock().unwrap();
        let deadline = std::time::Instant::now() + timeout;
        loop {
            match map.get(&session_id) {
                Some(entry) if entry.ready => {
                    return map.remove(&session_id).and_then(|e| e.capture);
                }
                None => return None,
                Some(_) => {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        return map.remove(&session_id).and_then(|e| e.capture);
                    }
                    let (guard, wait_res) = self.condvar.wait_timeout(map, remaining).unwrap();
                    map = guard;
                    if wait_res.timed_out() {
                        return map.remove(&session_id).and_then(|e| e.capture);
                    }
                }
            }
        }
    }
}

/// Snapshot the foreground window handle synchronously (<0.2 ms on Windows).
pub fn capture_foreground_handle() -> ForegroundSnapshot {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
        let hwnd = unsafe { GetForegroundWindow() };
        ForegroundSnapshot {
            hwnd_raw: hwnd.0 as isize,
        }
    }
    #[cfg(not(windows))]
    {
        ForegroundSnapshot {}
    }
}

/// Spawn a background thread to capture active window, screen context, and optional
/// selected text for `session_id`. Adds 0 ms to keypress->mic latency.
pub fn spawn_session_capture(
    store: Arc<SessionContextStore>,
    session_id: u64,
    snapshot: ForegroundSnapshot,
    config: ContextConfig,
    app_handle: tauri::AppHandle,
) {
    if !config.active_window_enabled
        && !config.screen_context_enabled
        && !config.command_mode_enabled
    {
        return;
    }

    store.begin_session(session_id);
    std::thread::Builder::new()
        .name("handy-context-capture".into())
        .spawn(move || {
            let capture = capture_for_snapshot(snapshot, &config, Some(&app_handle));
            log::debug!(
                "Context captured (session={}): app='{}' category={:?} tone={:?} screen_chars={} selected_chars={} redacted={} terminal={}",
                session_id,
                capture.app_name,
                capture.category,
                capture.resolved_tone,
                capture.screen_context.as_ref().map(|s| s.len()).unwrap_or(0),
                capture.selected_text.as_ref().map(|s| s.len()).unwrap_or(0),
                capture.redacted_for_privacy,
                capture.is_terminal,
            );
            store.finish_session(session_id, capture);
        })
        .ok();
}

/// Synchronously inspect the current foreground desktop context (used by diagnostic UI/tests).
pub fn inspect_current_context(
    config: &ContextConfig,
    app_handle: Option<&tauri::AppHandle>,
) -> ContextCapture {
    let snapshot = capture_foreground_handle();
    capture_for_snapshot(snapshot, config, app_handle)
}

/// Classify a desktop app into a high-level category from its executable name and window title.
pub fn classify_app(app_name: &str, window_title: &str) -> AppCategory {
    let app = app_name.to_lowercase();
    let title = window_title.to_lowercase();

    // Code / developer environments & terminals
    if matches_any(
        &app,
        &[
            "code.exe",
            "code - insiders.exe",
            "cursor.exe",
            "windsurf.exe",
            "t3 code",
            "zed.exe",
            "idea64.exe",
            "pycharm",
            "clion",
            "rustrover",
            "webstorm",
            "goland",
            "rider",
            "devenv.exe",
            "sublime_text.exe",
            "nvim",
            "antigravity",
        ],
    ) || is_terminal_app(&app)
    {
        return AppCategory::Code;
    }

    // Chat / messaging apps
    if matches_any(
        &app,
        &[
            "slack.exe",
            "discord.exe",
            "whatsapp",
            "telegram.exe",
            "ms-teams.exe",
            "teams.exe",
            "signal.exe",
            "messenger",
            "element.exe",
            "zulip.exe",
        ],
    ) {
        return AppCategory::Chat;
    }

    // Email clients
    if matches_any(
        &app,
        &[
            "outlook.exe",
            "olk.exe",
            "thunderbird.exe",
            "mailspring.exe",
            "superhuman",
            "sparkdesktop",
        ],
    ) {
        return AppCategory::Email;
    }

    // Document & notes apps
    if matches_any(
        &app,
        &[
            "winword.exe",
            "notion.exe",
            "obsidian.exe",
            "onenote.exe",
            "notepad.exe",
            "notepad++.exe",
            "typora.exe",
            "logseq.exe",
            "linear.exe",
        ],
    ) {
        return AppCategory::Docs;
    }

    // Browsers: inspect window title to detect web apps (Gmail, Slack, Google Docs, GitHub, etc.)
    if matches_any(
        &app,
        &[
            "chrome.exe",
            "msedge.exe",
            "brave.exe",
            "firefox.exe",
            "zen.exe",
            "arc.exe",
            "opera.exe",
            "vivaldi.exe",
        ],
    ) {
        if matches_any(
            &title,
            &[
                "gmail",
                "outlook",
                "mail -",
                "proton mail",
                "fastmail",
                "superhuman",
            ],
        ) {
            return AppCategory::Email;
        }
        if matches_any(
            &title,
            &[
                "slack", "discord", "whatsapp", "telegram", "teams", "messages",
            ],
        ) {
            return AppCategory::Chat;
        }
        if matches_any(
            &title,
            &[
                "google docs",
                "notion",
                "confluence",
                "coda",
                "dropbox paper",
                "overleaf",
            ],
        ) {
            return AppCategory::Docs;
        }
        if matches_any(
            &title,
            &[
                "github",
                "gitlab",
                "bitbucket",
                "stackoverflow",
                "stack overflow",
                "localhost",
            ],
        ) {
            return AppCategory::Code;
        }
        return AppCategory::Browser;
    }

    AppCategory::Default
}

/// Returns true if `app_name` (process filename) is a known terminal emulator.
pub fn is_terminal_app(app_name: &str) -> bool {
    let lower = app_name.trim().to_lowercase();
    TERMINAL_PROCESSES.iter().any(|t| lower == *t)
}

/// Returns true if `app_name` or `window_title` matches any entry in `privacy_denylist`.
pub fn is_privacy_redacted(app_name: &str, window_title: &str, denylist: &[String]) -> bool {
    let app = app_name.to_lowercase();
    let title = window_title.to_lowercase();
    denylist.iter().any(|entry| {
        let pat = entry.trim().to_lowercase();
        !pat.is_empty() && (app.contains(&pat) || title.contains(&pat))
    })
}

/// Default built-in tone mapping for an app category.
pub fn default_tone_for_category(category: AppCategory) -> ToneStyle {
    match category {
        AppCategory::Chat => ToneStyle::Casual,
        AppCategory::Email | AppCategory::Docs => ToneStyle::Formal,
        AppCategory::Code => ToneStyle::Technical,
        AppCategory::Browser | AppCategory::Default => ToneStyle::Balanced,
    }
}

/// Resolve the active tone profile: checks enabled custom profiles first, then built-in category heuristics.
pub fn resolve_style_profile<'a>(
    app_name: &str,
    window_title: &str,
    category: AppCategory,
    config: &'a ContextConfig,
) -> (ToneStyle, Option<String>, Option<String>) {
    let app = app_name.to_lowercase();
    let title = window_title.to_lowercase();

    for profile in &config.custom_profiles {
        if !profile.enabled {
            continue;
        }
        let pat = profile.app_match.trim().to_lowercase();
        if !pat.is_empty() && (app.contains(&pat) || title.contains(&pat)) {
            let custom_instr = profile.custom_instructions.trim();
            return (
                profile.tone,
                Some(profile.name.clone()),
                (!custom_instr.is_empty()).then(|| custom_instr.to_string()),
            );
        }
    }

    if config.app_profiles_enabled {
        (default_tone_for_category(category), None, None)
    } else {
        (ToneStyle::Balanced, None, None)
    }
}

/// Concise style guidance line injected into `<context>` for each tone.
pub fn tone_instruction(tone: ToneStyle) -> &'static str {
    match tone {
        ToneStyle::Balanced => "Balanced (clear, natural punctuation and capitalization)",
        ToneStyle::Casual => {
            "Casual (concise, relaxed conversational messaging tone; avoid stiff corporate wording)"
        }
        ToneStyle::Formal => {
            "Formal (polished, professional prose with clean punctuation and paragraph structure)"
        }
        ToneStyle::Technical => {
            "Technical (preserve code identifiers, camelCase/snake_case, file paths, library/model names, and CLI flags accurately)"
        }
    }
}

/// Build the dynamic per-utterance `<context>` (and optional `<selected_text>`) XML prefix
/// placed inside the `user` message right before `<transcript>...</transcript>`.
/// Keeps the `system` prompt 100% static so `llama-server` retains ~95% KV-cache reuse.
pub fn format_user_message_with_context(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
) -> String {
    let mut out = String::new();

    if let Some(ctx) = context {
        if !ctx.redacted_for_privacy {
            let mut lines: Vec<String> = Vec::new();
            if !ctx.app_name.is_empty() {
                lines.push(format!("App: {}", ctx.app_name));
            }
            if !ctx.window_title.is_empty() {
                lines.push(format!(
                    "Window: {}",
                    truncate_chars(&ctx.window_title, MAX_WINDOW_TITLE_CHARS)
                ));
            }
            if ctx.resolved_tone != ToneStyle::Balanced || ctx.resolved_profile_name.is_some() {
                let style_line = if let Some(name) = &ctx.resolved_profile_name {
                    format!("Style ({}): {}", name, tone_instruction(ctx.resolved_tone))
                } else {
                    format!("Style: {}", tone_instruction(ctx.resolved_tone))
                };
                lines.push(style_line);
            }
            if let Some(custom) = &ctx.resolved_custom_instructions {
                if !custom.trim().is_empty() {
                    lines.push(format!("Extra style note: {}", custom.trim()));
                }
            }
            if let Some(snippet) = &ctx.screen_context {
                let clean = snippet.trim();
                if !clean.is_empty() {
                    lines.push(format!(
                        "Visible screen text (for spelling/terminology reference only): {}",
                        truncate_chars(clean, MAX_SCREEN_CONTEXT_CHARS)
                    ));
                }
            }

            if !lines.is_empty() {
                out.push_str("<context>\n");
                out.push_str(&lines.join("\n"));
                out.push_str("\n</context>\n");
            }

            if let Some(selected) = &ctx.selected_text {
                let trimmed = selected.trim();
                if !trimmed.is_empty() {
                    out.push_str("<selected_text>\n");
                    out.push_str(&truncate_chars(trimmed, MAX_SELECTED_TEXT_CHARS));
                    out.push_str("\n</selected_text>\n");
                }
            }
        }
    }

    out.push_str("<transcript>\n");
    out.push_str(raw_transcript.trim());
    out.push_str("\n</transcript>");
    out
}

fn matches_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn normalize_snippet(raw: &str, max_chars: usize) -> Option<String> {
    let mut collapsed = String::with_capacity(raw.len().min(max_chars + 16));
    let mut prev_ws = false;
    for ch in raw.chars() {
        if ch.is_control() && ch != '\n' && ch != '\t' {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_ws && !collapsed.is_empty() {
                collapsed.push(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push(ch);
            prev_ws = false;
        }
        if collapsed.chars().count() >= max_chars {
            break;
        }
    }
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

/// Platform capture implementation.
#[cfg(windows)]
fn capture_for_snapshot(
    snapshot: ForegroundSnapshot,
    config: &ContextConfig,
    app_handle: Option<&tauri::AppHandle>,
) -> ContextCapture {
    use std::path::Path;
    use std::time::Instant;
    use windows::core::PWSTR;
    use windows::Win32::Foundation::{CloseHandle, HWND};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_MULTITHREADED,
    };
    use windows::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationElement, IUIAutomationTextPattern,
        IUIAutomationValuePattern, UIA_TextPatternId, UIA_ValuePatternId,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowTextW, GetWindowThreadProcessId,
    };

    let hwnd = if snapshot.hwnd_raw != 0 {
        HWND(snapshot.hwnd_raw as *mut std::ffi::c_void)
    } else {
        unsafe { GetForegroundWindow() }
    };

    if hwnd.0.is_null() {
        return ContextCapture::empty();
    }

    // 1. Window title
    let mut title_buf = [0u16; 512];
    let title_len = unsafe { GetWindowTextW(hwnd, &mut title_buf) };
    let window_title = if title_len > 0 {
        String::from_utf16_lossy(&title_buf[..title_len as usize])
            .trim()
            .to_string()
    } else {
        String::new()
    };

    // 2. Process executable name
    let mut pid: u32 = 0;
    unsafe {
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
    }
    let app_name = if pid != 0 {
        unsafe {
            match OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
                Ok(handle) if !handle.is_invalid() => {
                    let mut path_buf = vec![0u16; 1024];
                    let mut size = path_buf.len() as u32;
                    let name = if QueryFullProcessImageNameW(
                        handle,
                        PROCESS_NAME_FORMAT(0),
                        PWSTR(path_buf.as_mut_ptr()),
                        &mut size,
                    )
                    .is_ok()
                    {
                        let full = String::from_utf16_lossy(&path_buf[..size as usize]);
                        Path::new(&full)
                            .file_name()
                            .map(|f| f.to_string_lossy().to_string())
                            .unwrap_or(full)
                    } else {
                        String::new()
                    };
                    let _ = CloseHandle(handle);
                    name
                }
                _ => String::new(),
            }
        }
    } else {
        String::new()
    };

    let is_terminal = is_terminal_app(&app_name);

    // 3. Privacy denylist check BEFORE touching UIA or selection!
    if is_privacy_redacted(&app_name, &window_title, &config.privacy_denylist) {
        return ContextCapture {
            app_name: String::new(),
            window_title: String::new(),
            category: AppCategory::Default,
            resolved_tone: ToneStyle::Balanced,
            resolved_profile_name: None,
            resolved_custom_instructions: None,
            screen_context: None,
            selected_text: None,
            redacted_for_privacy: true,
            is_terminal,
        };
    }

    let category = classify_app(&app_name, &window_title);
    let (resolved_tone, resolved_profile_name, resolved_custom_instructions) =
        resolve_style_profile(&app_name, &window_title, category, config);

    let mut screen_context: Option<String> = None;
    let mut selected_text: Option<String> = None;
    let mut password_focused = false;

    // 4. Bounded Windows UI Automation probe (screen context + silent selected text)
    if config.screen_context_enabled || config.command_mode_enabled {
        struct ComGuard(bool);
        impl Drop for ComGuard {
            fn drop(&mut self) {
                if self.0 {
                    unsafe { CoUninitialize() };
                }
            }
        }

        let com_ok = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED).is_ok() };
        let _com_guard = ComGuard(com_ok);

        if let Ok(automation) = unsafe {
            CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
        } {
            let started = Instant::now();
            let deadline = Duration::from_millis(UIA_BUDGET_MS);

            if let Ok(focused) = unsafe { automation.GetFocusedElement() } {
                // Never read password inputs!
                if unsafe { focused.CurrentIsPassword() }
                    .map(|b| b.as_bool())
                    .unwrap_or(false)
                {
                    password_focused = true;
                } else {
                    // 4a. TextPattern: silent selection + focused document snippet
                    if let Ok(text_pattern) = unsafe {
                        focused.GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId)
                    } {
                        if config.command_mode_enabled {
                            if let Ok(ranges) = unsafe { text_pattern.GetSelection() } {
                                let len = unsafe { ranges.Length() }.unwrap_or(0).min(8);
                                let mut parts = Vec::new();
                                for i in 0..len {
                                    if let Ok(r) = unsafe { ranges.GetElement(i) } {
                                        if let Ok(bstr) =
                                            unsafe { r.GetText(MAX_SELECTED_TEXT_CHARS as i32) }
                                        {
                                            let s = bstr.to_string();
                                            if !s.trim().is_empty() {
                                                parts.push(s);
                                            }
                                        }
                                    }
                                }
                                let joined = parts.join("\n");
                                if !joined.trim().is_empty() {
                                    selected_text = Some(truncate_chars(
                                        joined.trim(),
                                        MAX_SELECTED_TEXT_CHARS,
                                    ));
                                }
                            }
                        }

                        if config.screen_context_enabled && started.elapsed() < deadline {
                            if let Ok(doc_range) = unsafe { text_pattern.DocumentRange() } {
                                // Pull tail/head up to 1,200 chars and normalize to 600 chars
                                if let Ok(bstr) = unsafe { doc_range.GetText(1200) } {
                                    let doc_str = bstr.to_string();
                                    screen_context =
                                        normalize_snippet(&doc_str, MAX_SCREEN_CONTEXT_CHARS);
                                }
                            }
                        }
                    }

                    // 4b. ValuePattern fallback for standard edit boxes / comboboxes
                    if config.screen_context_enabled
                        && screen_context.is_none()
                        && started.elapsed() < deadline
                    {
                        if let Ok(val_pattern) = unsafe {
                            focused.GetCurrentPatternAs::<IUIAutomationValuePattern>(
                                UIA_ValuePatternId,
                            )
                        } {
                            if let Ok(bstr) = unsafe { val_pattern.CurrentValue() } {
                                screen_context =
                                    normalize_snippet(&bstr.to_string(), MAX_SCREEN_CONTEXT_CHARS);
                            }
                        }
                    }

                    // 4c. Nearby ancestor/sibling visible labels & text (bounded, <120 ms)
                    // Helps capture surrounding chat/code/browser text like "Gemma 3" when the
                    // focused compose box itself is currently empty!
                    if config.screen_context_enabled
                        && screen_context.as_ref().map(|s| s.len()).unwrap_or(0) < 200
                        && started.elapsed() < deadline
                    {
                        if let Ok(walker) = unsafe { automation.ControlViewWalker() } {
                            let mut collected = Vec::<String>::new();
                            if let Some(existing) = &screen_context {
                                collected.push(existing.clone());
                            }
                            let mut visited = 0usize;
                            let mut current: Option<IUIAutomationElement> = Some(focused);

                            // Walk up 3 parent levels and inspect immediate siblings/children's Name/Value
                            for _depth in 0..3 {
                                if visited >= UIA_MAX_NODES || started.elapsed() >= deadline {
                                    break;
                                }
                                let Some(node) = current.take() else {
                                    break;
                                };
                                let parent = unsafe { walker.GetParentElement(&node) }.ok();
                                if let Some(ref p) = parent {
                                    if let Ok(mut child) = unsafe { walker.GetFirstChildElement(p) }
                                    {
                                        loop {
                                            if visited >= UIA_MAX_NODES
                                                || started.elapsed() >= deadline
                                            {
                                                break;
                                            }
                                            visited += 1;
                                            if !unsafe { child.CurrentIsPassword() }
                                                .map(|b| b.as_bool())
                                                .unwrap_or(false)
                                            {
                                                if let Ok(name) = unsafe { child.CurrentName() } {
                                                    let s = name.to_string();
                                                    let trimmed = s.trim();
                                                    if trimmed.len() >= 3
                                                        && !collected.iter().any(|c| c == trimmed)
                                                    {
                                                        collected.push(trimmed.to_string());
                                                    }
                                                }
                                            }
                                            match unsafe { walker.GetNextSiblingElement(&child) } {
                                                Ok(next) => child = next,
                                                Err(_) => break,
                                            }
                                        }
                                    }
                                }
                                current = parent;
                            }

                            if !collected.is_empty() {
                                let joined = collected.join(" | ");
                                screen_context =
                                    normalize_snippet(&joined, MAX_SCREEN_CONTEXT_CHARS);
                            }
                        }
                    }
                }
            }
        }
    }

    if password_focused {
        return ContextCapture {
            app_name: String::new(),
            window_title: String::new(),
            category: AppCategory::Default,
            resolved_tone: ToneStyle::Balanced,
            resolved_profile_name: None,
            resolved_custom_instructions: None,
            screen_context: None,
            selected_text: None,
            redacted_for_privacy: true,
            is_terminal,
        };
    }

    // 5. Optional safe Ctrl+C clipboard fallback for legacy apps that lack UIA TextPattern.
    // STRICTLY skipped in terminals (would send SIGINT!) and privacy-denylisted apps.
    if config.command_mode_enabled
        && config.clipboard_selection_fallback
        && selected_text.is_none()
        && !is_terminal
    {
        if let Some(app) = app_handle {
            selected_text = try_clipboard_selection_fallback_windows(app);
        }
    }

    ContextCapture {
        app_name: if config.active_window_enabled {
            app_name
        } else {
            String::new()
        },
        window_title: if config.active_window_enabled {
            truncate_chars(&window_title, MAX_WINDOW_TITLE_CHARS)
        } else {
            String::new()
        },
        category,
        resolved_tone,
        resolved_profile_name,
        resolved_custom_instructions,
        screen_context: if config.screen_context_enabled {
            screen_context
        } else {
            None
        },
        selected_text: if config.command_mode_enabled {
            selected_text
        } else {
            None
        },
        redacted_for_privacy: false,
        is_terminal,
    }
}

/// Safe Windows clipboard selection fallback: snapshots clipboard sequence number + text,
/// sends a brief Ctrl+C, checks if the clipboard sequence number actually incremented,
/// reads the copied selection, and restores the original clipboard text.
#[cfg(windows)]
fn try_clipboard_selection_fallback_windows(app: &tauri::AppHandle) -> Option<String> {
    use enigo::{Direction, Key, Keyboard};
    use tauri::Manager;
    use tauri_plugin_clipboard_manager::ClipboardExt;
    use windows::Win32::System::DataExchange::GetClipboardSequenceNumber;

    let clipboard = app.clipboard();
    let original_text = clipboard.read_text().ok();
    let seq_before = unsafe { GetClipboardSequenceNumber() };

    let app_clone = app.clone();
    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
    if app
        .run_on_main_thread(move || {
            let res = (|| {
                let enigo_state = app_clone
                    .try_state::<crate::input::EnigoState>()
                    .ok_or_else(|| "Enigo state unavailable".to_string())?;
                let mut enigo = enigo_state
                    .0
                    .lock()
                    .map_err(|e| format!("Enigo lock failed: {e}"))?;
                enigo
                    .key(Key::Control, Direction::Press)
                    .map_err(|e| e.to_string())?;
                let click_res = enigo
                    .key(Key::Unicode('c'), Direction::Click)
                    .map_err(|e| e.to_string());
                let _ = enigo.key(Key::Control, Direction::Release);
                click_res
            })();
            let _ = tx.send(res);
        })
        .is_err()
    {
        return None;
    }

    if rx.recv_timeout(Duration::from_millis(120)).ok()?.is_err() {
        return None;
    }

    // Wait briefly for the target app to populate the clipboard if anything was selected.
    std::thread::sleep(Duration::from_millis(55));
    let seq_after = unsafe { GetClipboardSequenceNumber() };
    if seq_after == seq_before {
        // Nothing was highlighted; clipboard was not touched.
        return None;
    }

    let copied = clipboard
        .read_text()
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(&s, MAX_SELECTED_TEXT_CHARS));

    // Restore prior clipboard text cleanly.
    if let Some(prev) = original_text {
        let _ = clipboard.write_text(prev);
    }

    copied
}

#[cfg(not(windows))]
fn capture_for_snapshot(
    _snapshot: ForegroundSnapshot,
    _config: &ContextConfig,
    _app_handle: Option<&tauri::AppHandle>,
) -> ContextCapture {
    ContextCapture::empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::AppStyleProfile;

    #[test]
    fn classifies_common_desktop_and_browser_apps() {
        assert_eq!(
            classify_app("slack.exe", "general - Slack"),
            AppCategory::Chat
        );
        assert_eq!(classify_app("Discord.exe", "Server"), AppCategory::Chat);
        assert_eq!(classify_app("OUTLOOK.EXE", "Inbox"), AppCategory::Email);
        assert_eq!(
            classify_app("brave.exe", "Inbox (3) - user@gmail.com - Gmail - Brave"),
            AppCategory::Email
        );
        assert_eq!(
            classify_app("chrome.exe", "Pull Requests · Axyl07/Mandy - GitHub"),
            AppCategory::Code
        );
        assert_eq!(
            classify_app("T3 Code (Nightly).exe", "Handy Dictation Pipeline Design"),
            AppCategory::Code
        );
        assert_eq!(
            classify_app("WindowsTerminal.exe", "PowerShell"),
            AppCategory::Code
        );
        assert_eq!(classify_app("Notion.exe", "Roadmap"), AppCategory::Docs);
        assert_eq!(
            classify_app("zen.exe", "Wikipedia — Main Page"),
            AppCategory::Browser
        );
    }

    #[test]
    fn detects_terminals_and_privacy_denylist() {
        assert!(is_terminal_app("WindowsTerminal.exe"));
        assert!(is_terminal_app("pwsh.exe"));
        assert!(is_terminal_app("cmd.exe"));
        assert!(!is_terminal_app("code.exe"));
        assert!(!is_terminal_app("slack.exe"));

        let cfg = ContextConfig::default();
        assert!(is_privacy_redacted(
            "1Password.exe",
            "Vault",
            &cfg.privacy_denylist
        ));
        assert!(is_privacy_redacted(
            "msedge.exe",
            "Bank Login - InPrivate - Microsoft Edge",
            &cfg.privacy_denylist
        ));
        assert!(is_privacy_redacted(
            "brave.exe",
            "Secret - Incognito",
            &cfg.privacy_denylist
        ));
        assert!(!is_privacy_redacted(
            "brave.exe",
            "GitHub - Axyl07/Mandy",
            &cfg.privacy_denylist
        ));
    }

    #[test]
    fn custom_profile_overrides_built_in_category() {
        let mut cfg = ContextConfig::default();
        cfg.custom_profiles.push(AppStyleProfile {
            id: "1".into(),
            name: "Exec Slack".into(),
            app_match: "slack".into(),
            tone: ToneStyle::Formal,
            custom_instructions: "Keep bullets crisp and executive-ready.".into(),
            enabled: true,
        });

        let (tone, name, custom) =
            resolve_style_profile("slack.exe", "leadership - Slack", AppCategory::Chat, &cfg);
        assert_eq!(tone, ToneStyle::Formal);
        assert_eq!(name.as_deref(), Some("Exec Slack"));
        assert_eq!(
            custom.as_deref(),
            Some("Keep bullets crisp and executive-ready.")
        );
    }

    #[test]
    fn formats_user_message_with_context_and_selected_text_and_respects_redaction() {
        let ctx = ContextCapture {
            app_name: "T3 Code (Nightly).exe".into(),
            window_title: "Handy Dictation".into(),
            category: AppCategory::Code,
            resolved_tone: ToneStyle::Technical,
            resolved_profile_name: None,
            resolved_custom_instructions: None,
            screen_context: Some("Gemma 3 4B Instruct (Q4_K_M)".into()),
            selected_text: Some("make this text cleaner please".into()),
            redacted_for_privacy: false,
            is_terminal: false,
        };

        let msg = format_user_message_with_context("make it shorter", Some(&ctx));
        assert!(msg.contains("<context>"));
        assert!(msg.contains("Gemma 3 4B Instruct"));
        assert!(msg.contains("<selected_text>"));
        assert!(msg.contains("make this text cleaner please"));
        assert!(msg.contains("<transcript>\nmake it shorter\n</transcript>"));

        let mut redacted = ctx;
        redacted.redacted_for_privacy = true;
        let redacted_msg = format_user_message_with_context("hello world", Some(&redacted));
        assert!(!redacted_msg.contains("<context>"));
        assert!(!redacted_msg.contains("<selected_text>"));
        assert!(!redacted_msg.contains("Gemma 3"));
        assert_eq!(redacted_msg, "<transcript>\nhello world\n</transcript>");
    }

    #[test]
    fn session_context_store_delivers_async_capture() {
        let store = Arc::new(SessionContextStore::new());
        store.begin_session(42);
        let store_bg = Arc::clone(&store);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            store_bg.finish_session(
                42,
                ContextCapture {
                    app_name: "notepad.exe".into(),
                    ..Default::default()
                },
            );
        });
        let got = store.take_session(42, Duration::from_millis(200));
        assert_eq!(got.unwrap().app_name, "notepad.exe");
    }
}
