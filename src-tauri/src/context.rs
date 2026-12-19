//! Tier 2 active-window, on-screen accessibility context, per-app style profile
//! resolution, and selected-text Command/Edit Mode capture across Windows, Linux, and macOS.
//!
//! Designed to stay 100% ASR-agnostic and KV-cache friendly:
//! - Foreground window/app info is snapshotted synchronously at hotkey press (<1 ms),
//!   before any overlay can appear.
//! - Native accessibility extraction (Windows UI Automation, macOS AXUIElement,
//!   Linux AT-SPI2) runs off-thread in parallel with audio recording (bounded to
//!   <= 120 ms and <= 600 chars of visible context) so keypress->mic latency is 0 ms.
//! - Dynamic context is injected into the `user` message (not `system`) so local
//!   `llama-server` keeps ~95% KV-cache prefix hits across dictations.
//! - Strict guardrails: password fields (`CurrentIsPassword` / `AXSecureTextField` /
//!   `ATSPI_ROLE_PASSWORD_TEXT`), privacy-denylisted apps (password managers,
//!   incognito/InPrivate windows), and terminals (never sent synthetic Ctrl+C / Cmd+C).

use crate::settings::{AppCategory, ContextConfig, StyleMode, ToneStyle};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const MAX_SCREEN_CONTEXT_CHARS: usize = 900;
const MAX_FULL_SCREEN_TEXT_CHARS: usize = 16_000;
const MAX_MATCHED_SCREEN_TERMS: usize = 12;
const MAX_SELECTED_TEXT_CHARS: usize = 4000;
const MAX_WINDOW_TITLE_CHARS: usize = 160;
#[cfg(windows)]
const OCR_MAX_WIDTH: i32 = 1600;
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
const A11Y_BUDGET_MS: u64 = 120;
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
const A11Y_MAX_NODES: usize = 28;

/// Built-in terminal process names / WM classes / bundle IDs (lowercase) that MUST NEVER
/// receive synthetic Ctrl+C / Cmd+C during clipboard selection capture (would send SIGINT).
const TERMINAL_PROCESSES: &[&str] = &[
    // Windows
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
    // Linux & macOS process names, WM classes, and bundle identifiers
    "alacritty",
    "kitty",
    "ghostty",
    "com.mitchellh.ghostty",
    "wezterm",
    "wezterm-gui",
    "org.wezfurlong.wezterm",
    "foot",
    "footclient",
    "konsole",
    "org.kde.konsole",
    "gnome-terminal",
    "gnome-terminal-server",
    "org.gnome.terminal",
    "org.gnome.console",
    "kgx",
    "ptyxis",
    "org.gnome.ptyxis",
    "tilix",
    "terminator",
    "xfce4-terminal",
    "mate-terminal",
    "lxterminal",
    "qterminal",
    "sakura",
    "urxvt",
    "rxvt",
    "xterm",
    "st",
    "rio",
    "warp",
    "warp-terminal",
    "dev.warp.warp-stable",
    "hyper",
    "tabby",
    "terminal",
    "com.apple.terminal",
    "iterm",
    "iterm2",
    "com.googlecode.iterm2",
    "bash",
    "zsh",
    "fish",
    "pwsh",
    "tmux",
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
    /// Bounded visible / focused text snippet (up to 900 chars) for proper-noun & spelling hints.
    pub screen_context: Option<String>,
    /// Highlighted text captured for Command / Edit Mode (when enabled & safe).
    pub selected_text: Option<String>,
    /// True when the active app/title matched the privacy denylist or focused a password box.
    pub redacted_for_privacy: bool,
    /// True when the active app is a terminal emulator (blocks synthetic Ctrl+C).
    pub is_terminal: bool,
    /// Ephemeral, memory-only full display text (full-screen OCR + visible window titles + UIA)
    /// used strictly for post-ASR phonetic/fuzzy term matching against the spoken transcript.
    /// Never serialized across IPC or persisted to disk.
    #[serde(skip)]
    #[specta(skip)]
    pub full_screen_text: Option<String>,
}

impl ContextCapture {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn redacted(is_terminal: bool) -> Self {
        Self {
            redacted_for_privacy: true,
            is_terminal,
            ..Self::default()
        }
    }

    pub fn has_selected_text(&self) -> bool {
        self.selected_text
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }
}

/// Platform-opaque snapshot of the active foreground window taken synchronously at keypress.
#[derive(Clone, Debug, Default)]
pub struct ForegroundSnapshot {
    #[cfg(windows)]
    hwnd_raw: isize,
    #[cfg(target_os = "linux")]
    linux_window: Option<LinuxWindowInfo>,
    #[cfg(target_os = "macos")]
    macos_app: Option<MacosAppSnapshot>,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug, Default)]
struct LinuxWindowInfo {
    app_name: String,
    window_title: String,
    pid: Option<u32>,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Debug, Default)]
struct MacosAppSnapshot {
    pid: i32,
    app_name: String,
    bundle_id: String,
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

    /// Non-destructive peek at `session_id`'s completed capture (used by speculative
    /// background cleanup chunks while the recording is still in progress).
    pub fn peek_session(&self, session_id: u64) -> Option<ContextCapture> {
        let map = self.inner.lock().unwrap();
        map.get(&session_id)
            .filter(|e| e.ready)
            .and_then(|e| e.capture.clone())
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

/// Snapshot the foreground window/application synchronously (<1 ms) before overlays appear.
pub fn capture_foreground_handle() -> ForegroundSnapshot {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
        let hwnd = unsafe { GetForegroundWindow() };
        ForegroundSnapshot {
            hwnd_raw: hwnd.0 as isize,
        }
    }
    #[cfg(target_os = "linux")]
    {
        ForegroundSnapshot {
            linux_window: capture_active_window_linux_fast(),
        }
    }
    #[cfg(target_os = "macos")]
    {
        ForegroundSnapshot {
            macos_app: capture_frontmost_app_macos(),
        }
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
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

/// Classify a desktop app into a high-level category from its executable name / WM class /
/// macOS bundle ID and window title.
pub fn classify_app(app_name: &str, window_title: &str) -> AppCategory {
    let app = app_name.trim().to_lowercase();
    let app_stem = app
        .strip_suffix(".exe")
        .or_else(|| app.strip_suffix(".app"))
        .unwrap_or(&app);
    let title = window_title.to_lowercase();

    // Code / developer environments & terminals
    if matches_any(
        &app,
        &[
            "code.exe",
            "code - insiders",
            "code-oss",
            "vscodium",
            "visual studio code",
            "com.microsoft.vscode",
            "cursor",
            "windsurf",
            "t3 code",
            "t3code",
            "com.t3tools.t3code",
            "zed",
            "dev.zed.zed",
            "xcode",
            "com.apple.dt.xcode",
            "idea64",
            "intellij",
            "pycharm",
            "clion",
            "rustrover",
            "webstorm",
            "goland",
            "rider",
            "devenv",
            "sublime_text",
            "sublime text",
            "nvim",
            "neovide",
            "antigravity",
        ],
    ) || app_stem == "code"
        || is_terminal_app(&app)
    {
        return AppCategory::Code;
    }

    // Chat / messaging apps
    if matches_any(
        &app,
        &[
            "slack",
            "discord",
            "vesktop",
            "whatsapp",
            "telegram",
            "ms-teams",
            "teams",
            "signal",
            "messenger",
            "element",
            "zulip",
            "com.apple.mobilesms",
        ],
    ) || app_stem == "messages"
    {
        return AppCategory::Chat;
    }

    // Email clients
    if matches_any(
        &app,
        &[
            "outlook",
            "olk.exe",
            "thunderbird",
            "mailspring",
            "superhuman",
            "sparkdesktop",
            "geary",
            "evolution",
            "com.apple.mail",
            "apple mail",
        ],
    ) || app_stem == "mail"
    {
        return AppCategory::Email;
    }

    // Document & notes apps
    if matches_any(
        &app,
        &[
            "winword",
            "microsoft word",
            "notion",
            "obsidian",
            "onenote",
            "notepad",
            "typora",
            "logseq",
            "linear",
            "libreoffice",
            "soffice",
            "com.apple.iwork.pages",
            "com.apple.notes",
            "com.apple.textedit",
            "textedit",
            "gedit",
            "kate",
            "mousepad",
            "gnome-text-editor",
        ],
    ) || app_stem == "pages"
        || app_stem == "notes"
    {
        return AppCategory::Docs;
    }

    // Browsers: inspect window title to detect web apps (Gmail, Slack, Google Docs, GitHub, etc.)
    if matches_any(
        &app,
        &[
            "chrome",
            "chromium",
            "msedge",
            "microsoft edge",
            "brave",
            "firefox",
            "librewolf",
            "zen",
            "safari",
            "arc",
            "opera",
            "vivaldi",
            "epiphany",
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

/// Returns true if `app_name` (process filename, WM class, or bundle ID) is a known terminal emulator.
pub fn is_terminal_app(app_name: &str) -> bool {
    let lower = app_name.trim().to_lowercase();
    if TERMINAL_PROCESSES.iter().any(|t| lower == *t) {
        return true;
    }
    if let Some(stem) = lower.strip_suffix(".app") {
        if TERMINAL_PROCESSES.iter().any(|t| stem == *t) {
            return true;
        }
    }
    false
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
    format_user_message_with_context_and_continuation(raw_transcript, context, None)
}

/// Returns true if any visible on-screen term phonetically/fuzzily matches
/// words in `raw_transcript` — used by the short-utterance fast-path so we never
/// skip Stage-2 LLM when an on-screen proper noun (e.g. "Tripo3D") should be rescued.
pub fn has_matching_screen_terms(raw_transcript: &str, context: Option<&ContextCapture>) -> bool {
    let Some(ctx) = context else {
        return false;
    };
    if ctx.redacted_for_privacy {
        return false;
    }
    let mut corpus_parts: Vec<&str> = Vec::new();
    if !ctx.window_title.trim().is_empty() {
        corpus_parts.push(ctx.window_title.trim());
    }
    if let Some(ref s) = ctx.screen_context {
        if !s.trim().is_empty() {
            corpus_parts.push(s.trim());
        }
    }
    if let Some(ref full) = ctx.full_screen_text {
        if !full.trim().is_empty() {
            corpus_parts.push(full.trim());
        }
    }
    if corpus_parts.is_empty() {
        return false;
    }
    !match_screen_terms_for_transcript(raw_transcript, &corpus_parts.join("\n")).is_empty()
}

/// Same as [`format_user_message_with_context`], with an optional read-only
/// `previous_cleaned_tail` hint for incremental chunk/tail cleanup so capitalization,
/// punctuation, and sentence continuity flow smoothly without repeating earlier text.
pub fn format_user_message_with_context_and_continuation(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
    previous_cleaned_tail: Option<&str>,
) -> String {
    format_user_message_with_context_and_style(
        raw_transcript,
        context,
        previous_cleaned_tail,
        StyleMode::Auto,
    )
}

/// Same as [`format_user_message_with_context_and_continuation`], with an optional
/// 1-click [`StyleMode`] override injected into `<context>` so the static `system`
/// prompt stays KV-cached.
pub fn format_user_message_with_context_and_style(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
    previous_cleaned_tail: Option<&str>,
    style_mode: StyleMode,
) -> String {
    let mut out = String::new();
    let mut lines: Vec<String> = Vec::new();
    let mut selected_block: Option<String> = None;

    if let Some(directive) = style_mode.prompt_directive() {
        lines.push(format!("Style override: {}", directive));
    }

    if let Some(ctx) = context {
        if !ctx.redacted_for_privacy {
            if !ctx.app_name.is_empty() {
                lines.push(format!("App: {}", ctx.app_name));
            }
            if !ctx.window_title.is_empty() {
                lines.push(format!(
                    "Window: {}",
                    truncate_chars(&ctx.window_title, MAX_WINDOW_TITLE_CHARS)
                ));
            }
            if style_mode == StyleMode::Auto
                && (ctx.resolved_tone != ToneStyle::Balanced || ctx.resolved_profile_name.is_some())
            {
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

            // Build combined on-screen corpus (full-display OCR + visible titles + UIA snippet)
            // and surface exact on-screen terms that phonetically/fuzzily match spoken words!
            let mut corpus_parts: Vec<&str> = Vec::new();
            if !ctx.window_title.trim().is_empty() {
                corpus_parts.push(ctx.window_title.trim());
            }
            if let Some(ref s) = ctx.screen_context {
                if !s.trim().is_empty() {
                    corpus_parts.push(s.trim());
                }
            }
            if let Some(ref full) = ctx.full_screen_text {
                if !full.trim().is_empty() {
                    corpus_parts.push(full.trim());
                }
            }
            let combined_corpus = corpus_parts.join("\n");
            let matched_terms = if !combined_corpus.is_empty() {
                match_screen_terms_for_transcript(raw_transcript, &combined_corpus)
            } else {
                Vec::new()
            };

            if !matched_terms.is_empty() {
                lines.push(format!(
                    "On-screen terms matching spoken words (strongly prefer these exact spellings when phonetically similar): {}",
                    matched_terms.join(", ")
                ));
            }

            if let Some(snippet) = select_relevant_screen_snippet(
                ctx.screen_context.as_deref(),
                ctx.full_screen_text.as_deref(),
                &matched_terms,
                MAX_SCREEN_CONTEXT_CHARS,
            ) {
                lines.push(format!(
                    "Visible screen text (for spelling/terminology reference only): {}",
                    snippet
                ));
            }

            if let Some(selected) = &ctx.selected_text {
                let trimmed = selected.trim();
                if !trimmed.is_empty() {
                    selected_block = Some(truncate_chars(trimmed, MAX_SELECTED_TEXT_CHARS));
                }
            }
        }
    }

    if let Some(prev) = previous_cleaned_tail
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        lines.push(format!(
            "Preceding already-cleaned text (for continuity ONLY — DO NOT repeat it; output ONLY the cleaned version of <transcript>): {}",
            truncate_chars(prev, 220)
        ));
    }

    if !lines.is_empty() {
        out.push_str("<context>\n");
        out.push_str(&lines.join("\n"));
        out.push_str("\n</context>\n");
    }

    if let Some(selected) = selected_block {
        out.push_str("<selected_text>\n");
        out.push_str(&selected);
        out.push_str("\n</selected_text>\n");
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

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "that", "this", "with", "from", "have", "just", "like", "what", "when",
    "where", "which", "while", "would", "could", "should", "about", "there", "their", "they",
    "them", "then", "than", "into", "onto", "over", "under", "also", "very", "really", "actually",
    "here", "said", "wrote", "screen", "window", "open", "your", "youre", "been", "being", "were",
    "was", "are", "not", "but", "all", "any", "can", "did", "does", "done", "had", "has", "her",
    "him", "his", "how", "its", "may", "now", "off", "one", "two", "our", "out", "own", "put",
    "say", "see", "she", "too", "use", "way", "who", "why", "will", "yes", "yet", "you", "more",
    "most", "much", "make", "made", "some", "such", "only", "same", "well", "even", "back", "good",
    "want", "know", "think", "look", "work", "time", "file", "edit", "view", "help", "menu",
    "close", "cancel", "save", "copy", "paste", "click", "button", "settings", "search",
];

fn is_stopword(lower: &str) -> bool {
    STOPWORDS.contains(&lower)
}

/// Normalize a token into a rough English phonetic consonant skeleton so ASR homophones
/// and phonetic slips (e.g. "jama" <-> "Gemma", "tripod" <-> "Tripo3D"/"TryPod",
/// "kaylith" <-> "Kaelith", "cube ctl" <-> "kubectl") match reliably.
pub fn phonetic_key(input: &str) -> String {
    let lower: String = input
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if lower.is_empty() {
        return String::new();
    }

    // Map common English sound-alike digraphs/letters before collapsing vowels.
    let replaced = lower
        .replace("ph", "f")
        .replace("wh", "v")
        .replace("kn", "n")
        .replace("wr", "r")
        .replace("gh", "")
        .replace("ck", "k")
        .replace("qu", "k")
        .replace("x", "ks")
        .replace("ce", "se")
        .replace("ci", "si")
        .replace("cy", "si")
        .replace('c', "k")
        .replace('q', "k")
        .replace('j', "g")
        .replace('z', "s")
        .replace('w', "v")
        .replace('y', "i")
        // Spoken single-digit words & digits in compound names like "Tripo3D" / "Gemma 3"
        .replace("three", "3")
        .replace("two", "2")
        .replace("one", "1")
        .replace("four", "4")
        .replace("five", "5");

    let mut out = String::with_capacity(replaced.len());
    let mut prev: Option<char> = None;
    for (idx, ch) in replaced.chars().enumerate() {
        let is_vowel = matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u');
        // Keep the very first character (even if a vowel) and all consonants/digits;
        // drop interior vowels and silent 'h' after a consonant.
        if idx > 0 && (is_vowel || ch == 'h') {
            continue;
        }
        if prev == Some(ch) {
            continue;
        }
        out.push(ch);
        prev = Some(ch);
    }
    out
}

fn is_distinctive_term(term: &str) -> bool {
    let mut has_upper = false;
    let mut has_lower = false;
    let mut has_digit = false;
    let mut has_symbol = false;
    for (i, ch) in term.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            has_upper = true;
            if i > 0 {
                // Interior uppercase (CamelCase / PascalCase / acronyms) is strongly distinctive.
                return true;
            }
        } else if ch.is_ascii_lowercase() {
            has_lower = true;
        } else if ch.is_ascii_digit() {
            has_digit = true;
        } else if matches!(ch, '.' | '-' | '_' | '/' | '+' | '#') {
            has_symbol = true;
        }
    }
    has_digit || has_symbol || (has_upper && has_lower) || has_upper
}

fn clean_token_edges(raw: &str) -> &str {
    raw.trim_matches(|c: char| !c.is_alphanumeric() && !matches!(c, '+' | '#'))
}

/// Extract candidate terms (1-word and 2-word distinctive phrases) from the on-screen
/// corpus and rank those that phonetically or fuzzily match words spoken in `raw_transcript`.
pub fn match_screen_terms_for_transcript(raw_transcript: &str, screen_corpus: &str) -> Vec<String> {
    use std::collections::HashSet;

    // 1. Collect spoken unigrams & bigrams (with normalized alpha + phonetic keys).
    let spoken_raw: Vec<String> = raw_transcript
        .split_whitespace()
        .map(clean_token_edges)
        .filter(|w| w.chars().count() >= 2)
        .map(|w| w.to_lowercase())
        .collect();

    if spoken_raw.is_empty() {
        return Vec::new();
    }

    struct SpokenProbe {
        norm: String,
        phon: String,
        is_bigram: bool,
    }

    let mut probes: Vec<SpokenProbe> = Vec::new();
    let mut seen_probes: HashSet<String> = HashSet::new();

    for w in &spoken_raw {
        if w.chars().count() < 3 || is_stopword(w) || w.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let norm: String = w.chars().filter(|c| c.is_alphanumeric()).collect();
        if norm.len() >= 3 && seen_probes.insert(norm.clone()) {
            let phon = phonetic_key(&norm);
            probes.push(SpokenProbe {
                norm,
                phon,
                is_bigram: false,
            });
        }
    }

    for pair in spoken_raw.windows(2) {
        let combined = format!("{}{}", pair[0], pair[1]);
        let norm: String = combined.chars().filter(|c| c.is_alphanumeric()).collect();
        if norm.len() >= 4
            && !(is_stopword(&pair[0]) && is_stopword(&pair[1]))
            && seen_probes.insert(norm.clone())
        {
            let phon = phonetic_key(&format!("{} {}", pair[0], pair[1]));
            probes.push(SpokenProbe {
                norm,
                phon,
                is_bigram: true,
            });
        }
    }

    if probes.is_empty() {
        return Vec::new();
    }

    // 2. Collect unique candidate terms (1-word and 2-word phrases) from the full display corpus.
    let mut candidates: Vec<String> = Vec::new();
    let mut seen_cand: HashSet<String> = HashSet::new();

    for line in screen_corpus.lines() {
        let words: Vec<&str> = line
            .split(|c: char| {
                c.is_whitespace()
                    || matches!(
                        c,
                        '|' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\''
                    )
            })
            .map(clean_token_edges)
            .filter(|w| {
                let len = w.chars().count();
                (3..=36).contains(&len) && w.chars().any(char::is_alphabetic)
            })
            .collect();

        for &w in &words {
            let lower = w.to_lowercase();
            if is_stopword(&lower) {
                continue;
            }
            if seen_cand.insert(lower) {
                candidates.push(w.to_string());
            }
        }

        // Also index 2-word phrases where at least one token is distinctive (e.g. "Gemma 3",
        // "RTX 3070", "T3 Code", "Tripo 3D", "Next.js App").
        for pair in words.windows(2) {
            let p0 = pair[0];
            let p1 = pair[1];
            if p0.len() + p1.len() > 36 {
                continue;
            }
            if is_distinctive_term(p0) || is_distinctive_term(p1) {
                let phrase = format!("{p0} {p1}");
                let lower = phrase.to_lowercase();
                if seen_cand.insert(lower) {
                    candidates.push(phrase);
                }
            }
        }

        if candidates.len() >= 1800 {
            break;
        }
    }

    // 3. Score each candidate against spoken probes.
    let mut scored: Vec<(f64, String)> = Vec::new();
    for cand in candidates {
        let cand_norm: String = cand
            .chars()
            .filter(|c| c.is_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if cand_norm.len() < 3 {
            continue;
        }
        let cand_alpha: String = cand_norm
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .collect();
        let cand_phon = phonetic_key(&cand);
        let distinctive = is_distinctive_term(&cand);
        let cand_is_phrase = cand.contains(' ');

        let mut best_score = 0.0_f64;

        for probe in &probes {
            // Length ratio guard prevents tiny words from accidentally matching huge strings.
            let max_len = probe.norm.len().max(cand_norm.len()) as f64;
            let min_len = probe.norm.len().min(cand_norm.len()) as f64;
            if min_len / max_len < 0.50 {
                continue;
            }

            // Exact normalized match (captures exact casing/digits/punctuation like "Tauri", "Tripo3D", "Gemma 3").
            let score = if probe.norm == cand_norm {
                if distinctive || cand_is_phrase {
                    1.0
                } else {
                    // Plain all-lowercase word already spelled identically doesn't need hinting.
                    continue;
                }
            } else {
                // Direct edit/Jaro-Winkler similarity (catches "tripod" <-> "Tripo3D" / "TryPod" / "Tripo").
                let jw = strsim::jaro_winkler(&probe.norm, &cand_norm);
                let lev = strsim::normalized_levenshtein(&probe.norm, &cand_norm);

                // Prefix/alpha similarity (e.g. "tripod" vs "tripo3d" -> alpha "tripo" vs "tripod").
                let alpha_jw = if cand_alpha.len() >= 4 {
                    let probe_alpha: String = probe
                        .norm
                        .chars()
                        .filter(|c| c.is_ascii_alphabetic())
                        .collect();
                    strsim::jaro_winkler(&probe_alpha, &cand_alpha)
                } else {
                    0.0
                };

                // Phonetic skeleton similarity (catches "jama 3" <-> "Gemma 3", "kaylith" <-> "Kaelith",
                // "cube ctl" <-> "kubectl", "tripod" <-> "TryPod"/"Tripo3D").
                let phon_score = if !probe.phon.is_empty() && !cand_phon.is_empty() {
                    if probe.phon == cand_phon && probe.phon.len() >= 2 {
                        0.94
                    } else {
                        let p_jw = strsim::jaro_winkler(&probe.phon, &cand_phon);
                        let p_lev = strsim::normalized_levenshtein(&probe.phon, &cand_phon);
                        if p_jw >= 0.85 && p_lev >= 0.65 {
                            0.86
                        } else {
                            0.0
                        }
                    }
                } else {
                    0.0
                };

                // Soundex agreement boosted by edit distance so unrelated same-soundex words don't leak.
                let soundex_boost = if !probe.is_bigram
                    && !cand_is_phrase
                    && cand_alpha.len() >= 4
                    && natural::phonetics::soundex(&probe.norm, &cand_alpha)
                    && jw >= 0.72
                {
                    0.88
                } else {
                    0.0
                };

                let lexical = if jw >= 0.86 && lev >= 0.60 {
                    jw * 0.6 + lev * 0.4
                } else if alpha_jw >= 0.88 && distinctive {
                    alpha_jw * 0.90
                } else {
                    0.0
                };

                let mut s = lexical.max(phon_score).max(soundex_boost);
                if distinctive && s > 0.0 {
                    s += 0.04;
                }
                s
            };

            if score > best_score {
                best_score = score;
            }
        }

        // Only surface high-confidence matches (distinctive terms have a slightly friendlier bar).
        let threshold = if distinctive { 0.82 } else { 0.89 };
        if best_score >= threshold {
            scored.push((best_score, cand));
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.len().cmp(&a.1.len()))
    });

    let mut out = Vec::new();
    let mut seen_out: HashSet<String> = HashSet::new();
    for (_, term) in scored {
        if seen_out.insert(term.to_lowercase()) {
            out.push(term);
            if out.len() >= MAX_MATCHED_SCREEN_TERMS {
                break;
            }
        }
    }
    out
}

/// Build a compact `<context>` visible-screen snippet up to `max_chars` that prioritizes:
/// 1) Lines from `full_screen_text` containing any phonetically matched term,
/// 2) Focused-field UIA/accessibility `screen_context`,
/// 3) Top distinctive lines from `full_screen_text`.
fn select_relevant_screen_snippet(
    screen_context: Option<&str>,
    full_screen_text: Option<&str>,
    matched_terms: &[String],
    max_chars: usize,
) -> Option<String> {
    use std::collections::HashSet;

    let mut parts: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut total_chars = 0usize;

    fn push_part(
        raw: &str,
        max_chars: usize,
        total_chars: &mut usize,
        seen: &mut HashSet<String>,
        parts: &mut Vec<String>,
    ) {
        if *total_chars >= max_chars {
            return;
        }
        let Some(clean) = normalize_snippet(raw, max_chars.saturating_sub(*total_chars)) else {
            return;
        };
        if clean.len() < 3 {
            return;
        }
        if seen.insert(clean.to_lowercase()) {
            *total_chars += clean.chars().count() + 3;
            parts.push(clean);
        }
    }

    // 1. Prioritize lines from full-display OCR/windows containing matched terms.
    if let Some(full) = full_screen_text {
        if !matched_terms.is_empty() {
            let needles: Vec<String> = matched_terms.iter().map(|t| t.to_lowercase()).collect();
            for line in full.lines() {
                let lower = line.to_lowercase();
                if needles.iter().any(|n| lower.contains(n)) {
                    push_part(line, max_chars, &mut total_chars, &mut seen, &mut parts);
                }
                if total_chars >= max_chars / 2 {
                    break;
                }
            }
        }
    }

    // 2. Include focused-field / UIA snippet.
    if let Some(sc) = screen_context {
        push_part(sc, max_chars, &mut total_chars, &mut seen, &mut parts);
    }

    // 3. Fill remaining budget with top visible lines from full-display text.
    if let Some(full) = full_screen_text {
        for line in full.lines() {
            if total_chars >= max_chars {
                break;
            }
            push_part(line, max_chars, &mut total_chars, &mut seen, &mut parts);
        }
    }

    if parts.is_empty() {
        None
    } else {
        normalize_snippet(&parts.join(" | "), max_chars)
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

    // 3. Privacy denylist check BEFORE touching UIA, OCR, or selection!
    if is_privacy_redacted(&app_name, &window_title, &config.privacy_denylist) {
        return ContextCapture::redacted(is_terminal);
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
            let deadline = Duration::from_millis(A11Y_BUDGET_MS);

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
                                if visited >= A11Y_MAX_NODES || started.elapsed() >= deadline {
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
                                            if visited >= A11Y_MAX_NODES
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
        return ContextCapture::redacted(is_terminal);
    }

    // 4d. Full-display native Windows OCR (Windows.Media.Ocr) + visible window titles.
    // Runs off-thread while the user speaks (0 ms added to mic startup), capturing text
    // across ALL visible windows on the active monitor (including windows open on top,
    // Electron/browser panes, PDFs, and canvases) while masking any privacy-denylisted
    // windows black before OCR.
    let mut full_screen_text: Option<String> = None;
    if config.screen_context_enabled {
        let mut corpus_lines: Vec<String> = Vec::new();
        if let Some(ref uia_text) = screen_context {
            if !uia_text.trim().is_empty() {
                corpus_lines.push(uia_text.trim().to_string());
            }
        }
        if let Some((visible_titles, ocr_lines)) =
            capture_display_ocr_windows(hwnd, &config.privacy_denylist)
        {
            for t in visible_titles {
                if !corpus_lines.iter().any(|c| c.eq_ignore_ascii_case(&t)) {
                    corpus_lines.push(t);
                }
            }
            for line in ocr_lines {
                if !corpus_lines.iter().any(|c| c == &line) {
                    corpus_lines.push(line);
                }
            }
        }
        if !corpus_lines.is_empty() {
            let full = truncate_chars(&corpus_lines.join("\n"), MAX_FULL_SCREEN_TEXT_CHARS);
            if screen_context.as_ref().map(|s| s.len()).unwrap_or(0) < 200 {
                screen_context =
                    normalize_snippet(&corpus_lines.join(" | "), MAX_SCREEN_CONTEXT_CHARS);
            }
            full_screen_text = Some(full);
        }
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
        full_screen_text: if config.screen_context_enabled {
            full_screen_text
        } else {
            None
        },
    }
}

/// Capture the active monitor containing `fg_hwnd`, black-mask any visible privacy-denylisted
/// windows on that monitor, and run Windows built-in offline `Windows.Media.Ocr.OcrEngine` to
/// extract all visible display text (including windows open on top and Electron/browser apps).
#[cfg(windows)]
fn capture_display_ocr_windows(
    fg_hwnd: windows::Win32::Foundation::HWND,
    privacy_denylist: &[String],
) -> Option<(Vec<String>, Vec<String>)> {
    use std::path::Path;
    use std::time::Instant;
    use windows::core::{BOOL, PWSTR};
    use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Security::Cryptography::CryptographicBuffer;
    use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, RECT};
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC,
        GetMonitorInfoW, MonitorFromWindow, ReleaseDC, SelectObject, SetStretchBltMode, StretchBlt,
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HALFTONE, HGDIOBJ, MONITORINFO,
        MONITOR_DEFAULTTONEAREST, SRCCOPY,
    };
    use windows::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowRect, GetWindowTextW, GetWindowThreadProcessId, IsIconic,
        IsWindowVisible,
    };

    let started = Instant::now();

    // 1. Locate the monitor containing the foreground window.
    let hmon = unsafe { MonitorFromWindow(fg_hwnd, MONITOR_DEFAULTTONEAREST) };
    if hmon.0.is_null() {
        return None;
    }
    let mut mon_info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    if !unsafe { GetMonitorInfoW(hmon, &mut mon_info) }.as_bool() {
        return None;
    }
    let mon = mon_info.rcMonitor;
    let mon_w = mon.right - mon.left;
    let mon_h = mon.bottom - mon.top;
    if mon_w <= 0 || mon_h <= 0 || mon_w > 16384 || mon_h > 16384 {
        return None;
    }

    // 2. Enumerate visible top-level windows on this monitor: collect safe titles and
    // privacy-denylisted rectangles to black-mask before OCR.
    struct EnumCtx<'a> {
        mon: RECT,
        denylist: &'a [String],
        visible_titles: Vec<String>,
        masked_rects: Vec<RECT>,
    }

    unsafe extern "system" fn enum_windows_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = &mut *(lparam.0 as *mut EnumCtx<'_>);
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return BOOL(1);
        }
        let mut rect = RECT::default();
        if GetWindowRect(hwnd, &mut rect).is_err() {
            return BOOL(1);
        }
        let w = rect.right - rect.left;
        let h = rect.bottom - rect.top;
        if w < 40 || h < 20 {
            return BOOL(1);
        }
        // Check intersection with target monitor
        let ix0 = rect.left.max(ctx.mon.left);
        let iy0 = rect.top.max(ctx.mon.top);
        let ix1 = rect.right.min(ctx.mon.right);
        let iy1 = rect.bottom.min(ctx.mon.bottom);
        if ix1 <= ix0 || iy1 <= iy0 {
            return BOOL(1);
        }

        let mut title_buf = [0u16; 256];
        let tlen = GetWindowTextW(hwnd, &mut title_buf);
        let title = if tlen > 0 {
            String::from_utf16_lossy(&title_buf[..tlen as usize])
                .trim()
                .to_string()
        } else {
            String::new()
        };
        if title.is_empty() || title == "Recording" || title == "Program Manager" {
            return BOOL(1);
        }

        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        let proc_name = if pid != 0 {
            match OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
                Ok(handle) if !handle.is_invalid() => {
                    let mut path_buf = [0u16; 512];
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
        } else {
            String::new()
        };

        if is_privacy_redacted(&proc_name, &title, ctx.denylist) {
            ctx.masked_rects.push(RECT {
                left: ix0 - ctx.mon.left,
                top: iy0 - ctx.mon.top,
                right: ix1 - ctx.mon.left,
                bottom: iy1 - ctx.mon.top,
            });
        } else if ctx.visible_titles.len() < 12
            && !ctx
                .visible_titles
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&title))
        {
            ctx.visible_titles.push(title);
        }
        BOOL(1)
    }

    let mut enum_ctx = EnumCtx {
        mon,
        denylist: privacy_denylist,
        visible_titles: Vec::new(),
        masked_rects: Vec::new(),
    };
    let _ = unsafe {
        EnumWindows(
            Some(enum_windows_cb),
            LPARAM(&mut enum_ctx as *mut _ as isize),
        )
    };

    // 3. Downscale if > OCR_MAX_WIDTH so 1440p/4K screens OCR quickly (~100-180 ms).
    let (dst_w, dst_h) = if mon_w > OCR_MAX_WIDTH {
        let scaled_h = ((mon_h as f64) * (OCR_MAX_WIDTH as f64) / (mon_w as f64)).round() as i32;
        (OCR_MAX_WIDTH, scaled_h.max(1))
    } else {
        (mon_w, mon_h)
    };

    // 4. Capture the monitor into a top-down 32-bit BGRA DIBSection.
    let bgra_bytes: Vec<u8> = unsafe {
        let screen_dc = GetDC(None);
        if screen_dc.0.is_null() {
            return Some((enum_ctx.visible_titles, Vec::new()));
        }
        let mem_dc = CreateCompatibleDC(Some(screen_dc));
        if mem_dc.0.is_null() {
            ReleaseDC(None, screen_dc);
            return Some((enum_ctx.visible_titles, Vec::new()));
        }

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: dst_w,
                biHeight: -dst_h, // Negative height = top-down DIB matching WinRT Bgra8
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut bits_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hbmp =
            match CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0) {
                Ok(b) if !b.0.is_null() && !bits_ptr.is_null() => b,
                _ => {
                    let _ = DeleteDC(mem_dc);
                    ReleaseDC(None, screen_dc);
                    return Some((enum_ctx.visible_titles, Vec::new()));
                }
            };

        let old_obj = SelectObject(mem_dc, HGDIOBJ(hbmp.0));
        let blt_ok = if dst_w == mon_w && dst_h == mon_h {
            BitBlt(
                mem_dc,
                0,
                0,
                dst_w,
                dst_h,
                Some(screen_dc),
                mon.left,
                mon.top,
                SRCCOPY,
            )
            .is_ok()
        } else {
            let _ = SetStretchBltMode(mem_dc, HALFTONE);
            StretchBlt(
                mem_dc,
                0,
                0,
                dst_w,
                dst_h,
                Some(screen_dc),
                mon.left,
                mon.top,
                mon_w,
                mon_h,
                SRCCOPY,
            )
            .as_bool()
        };

        let total_bytes = (dst_w as usize)
            .saturating_mul(dst_h as usize)
            .saturating_mul(4);
        let pixels = if blt_ok && total_bytes > 0 {
            std::slice::from_raw_parts(bits_ptr as *const u8, total_bytes).to_vec()
        } else {
            Vec::new()
        };

        let _ = SelectObject(mem_dc, old_obj);
        let _ = DeleteObject(HGDIOBJ(hbmp.0));
        let _ = DeleteDC(mem_dc);
        ReleaseDC(None, screen_dc);
        pixels
    };

    if bgra_bytes.is_empty() {
        return Some((enum_ctx.visible_titles, Vec::new()));
    }

    // 5. Black-mask every privacy-denylisted window rectangle in the captured BGRA buffer!
    let mut masked_bgra = bgra_bytes;
    if !enum_ctx.masked_rects.is_empty() {
        let sx = (dst_w as f64) / (mon_w as f64);
        let sy = (dst_h as f64) / (mon_h as f64);
        let stride = (dst_w as usize) * 4;
        for r in &enum_ctx.masked_rects {
            let x0 = ((r.left as f64 * sx).floor() as i32).clamp(0, dst_w) as usize;
            let x1 = ((r.right as f64 * sx).ceil() as i32).clamp(0, dst_w) as usize;
            let y0 = ((r.top as f64 * sy).floor() as i32).clamp(0, dst_h) as usize;
            let y1 = ((r.bottom as f64 * sy).ceil() as i32).clamp(0, dst_h) as usize;
            if x1 > x0 && y1 > y0 {
                for y in y0..y1 {
                    let row_start = y * stride + x0 * 4;
                    let row_end = y * stride + x1 * 4;
                    masked_bgra[row_start..row_end].fill(0);
                }
            }
        }
    }

    // 6. Run Windows built-in offline WinRT OcrEngine on the BGRA SoftwareBitmap.
    let mut ocr_lines: Vec<String> = Vec::new();
    let ocr_res: windows::core::Result<()> = (|| {
        let engine = OcrEngine::TryCreateFromUserProfileLanguages()?;
        let buffer = CryptographicBuffer::CreateFromByteArray(&masked_bgra)?;
        let bitmap =
            SoftwareBitmap::CreateCopyFromBuffer(&buffer, BitmapPixelFormat::Bgra8, dst_w, dst_h)?;
        let result = engine.RecognizeAsync(&bitmap)?.get()?;
        let lines = result.Lines()?;
        let mut total_chars = 0usize;
        for line in lines {
            if total_chars >= MAX_FULL_SCREEN_TEXT_CHARS {
                break;
            }
            let text = line.Text()?.to_string();
            let trimmed = text.trim();
            if trimmed.len() >= 2 {
                total_chars += trimmed.chars().count() + 1;
                ocr_lines.push(trimmed.to_string());
            }
        }
        Ok(())
    })();

    if let Err(e) = ocr_res {
        log::debug!("Windows display OCR unavailable/failed: {e}");
    } else {
        log::debug!(
            "Windows display OCR extracted {} lines ({} titles, {} masked rects) in {:?}",
            ocr_lines.len(),
            enum_ctx.visible_titles.len(),
            enum_ctx.masked_rects.len(),
            started.elapsed()
        );
    }

    Some((enum_ctx.visible_titles, ocr_lines))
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

#[cfg(target_os = "linux")]
const ATSPI_STATE_ACTIVE: u32 = 1;
#[cfg(target_os = "linux")]
const ATSPI_STATE_FOCUSED: u32 = 12;
#[cfg(target_os = "linux")]
const ATSPI_ROLE_PASSWORD_TEXT: u32 = 40;

#[cfg(target_os = "linux")]
fn atspi_has_state(states: &[u32], bit: u32) -> bool {
    let word_idx = (bit / 32) as usize;
    let bit_idx = bit % 32;
    states
        .get(word_idx)
        .is_some_and(|word| (word & (1u32 << bit_idx)) != 0)
}

#[cfg(target_os = "linux")]
fn parse_hyprland_active_window_json(raw: &str) -> Option<LinuxWindowInfo> {
    let v: serde_json::Value = serde_json::from_str(raw).ok()?;
    let class = v
        .get("class")
        .and_then(|s| s.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| v.get("initialClass").and_then(|s| s.as_str()))
        .unwrap_or("")
        .trim()
        .to_string();
    let title = v
        .get("title")
        .and_then(|s| s.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| v.get("initialTitle").and_then(|s| s.as_str()))
        .unwrap_or("")
        .trim()
        .to_string();
    let pid = v
        .get("pid")
        .and_then(|p| p.as_i64())
        .filter(|&p| p > 0)
        .map(|p| p as u32);
    if class.is_empty() && title.is_empty() && pid.is_none() {
        return None;
    }
    let app_name = if !class.is_empty() {
        class
    } else if let Some(p) = pid {
        read_proc_comm(p).unwrap_or_default()
    } else {
        String::new()
    };
    Some(LinuxWindowInfo {
        app_name,
        window_title: title,
        pid,
    })
}

#[cfg(target_os = "linux")]
fn find_focused_sway_node(node: &serde_json::Value) -> Option<LinuxWindowInfo> {
    if node.get("focused").and_then(|f| f.as_bool()) == Some(true)
        && node.get("type").and_then(|t| t.as_str()) != Some("workspace")
    {
        let app_id = node
            .get("app_id")
            .and_then(|s| s.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                node.get("window_properties")
                    .and_then(|wp| wp.get("class"))
                    .and_then(|s| s.as_str())
            })
            .unwrap_or("")
            .trim()
            .to_string();
        let title = node
            .get("name")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let pid = node
            .get("pid")
            .and_then(|p| p.as_i64())
            .filter(|&p| p > 0)
            .map(|p| p as u32);
        let app_name = if !app_id.is_empty() {
            app_id
        } else if let Some(p) = pid {
            read_proc_comm(p).unwrap_or_default()
        } else {
            String::new()
        };
        if !app_name.is_empty() || !title.is_empty() {
            return Some(LinuxWindowInfo {
                app_name,
                window_title: title,
                pid,
            });
        }
    }

    for key in ["nodes", "floating_nodes"] {
        if let Some(children) = node.get(key).and_then(|c| c.as_array()) {
            for child in children {
                if let Some(found) = find_focused_sway_node(child) {
                    return Some(found);
                }
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_proc_comm(pid: u32) -> Option<String> {
    std::fs::read_to_string(format!("/proc/{pid}/comm"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(target_os = "linux")]
fn capture_active_window_hyprland_socket() -> Option<LinuxWindowInfo> {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    let sig = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok()?;
    if sig.trim().is_empty() {
        return None;
    }
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".to_string());
    let candidates = [
        format!("{runtime_dir}/hypr/{sig}/.socket.sock"),
        format!("/tmp/hypr/{sig}/.socket.sock"),
    ];
    for path in candidates {
        if let Ok(mut stream) = UnixStream::connect(&path) {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(40)));
            let _ = stream.set_write_timeout(Some(Duration::from_millis(40)));
            if stream.write_all(b"j/activewindow").is_ok() {
                let mut buf = String::new();
                if stream.read_to_string(&mut buf).is_ok() {
                    if let Some(info) = parse_hyprland_active_window_json(&buf) {
                        return Some(info);
                    }
                }
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn run_command_with_timeout(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::time::Instant;

    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut out = String::new();
                child.stdout.take()?.read_to_string(&mut out).ok()?;
                return Some(out);
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(3));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn capture_active_window_sway_or_i3() -> Option<LinuxWindowInfo> {
    let tool = if std::env::var_os("SWAYSOCK").is_some() {
        "swaymsg"
    } else if std::env::var_os("I3SOCK").is_some() {
        "i3-msg"
    } else {
        return None;
    };
    let out = run_command_with_timeout(tool, &["-t", "get_tree"], Duration::from_millis(75))?;
    let root: serde_json::Value = serde_json::from_str(&out).ok()?;
    find_focused_sway_node(&root)
}

#[cfg(target_os = "linux")]
fn capture_active_window_x11() -> Option<LinuxWindowInfo> {
    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt};

    if std::env::var_os("DISPLAY").is_none() {
        return None;
    }

    let (conn, screen_num) = x11rb::connect(None).ok()?;
    let root = conn.setup().roots.get(screen_num)?.root;

    let net_active = conn
        .intern_atom(false, b"_NET_ACTIVE_WINDOW")
        .ok()?
        .reply()
        .ok()?
        .atom;
    let active_reply = conn
        .get_property(false, root, net_active, AtomEnum::WINDOW, 0, 1)
        .ok()?
        .reply()
        .ok()?;
    let win = active_reply.value32()?.next().filter(|&w| w != 0)?;

    // Title: prefer UTF-8 _NET_WM_NAME, fall back to WM_NAME
    let net_wm_name = conn
        .intern_atom(false, b"_NET_WM_NAME")
        .ok()?
        .reply()
        .ok()?
        .atom;
    let utf8_string = conn
        .intern_atom(false, b"UTF8_STRING")
        .ok()?
        .reply()
        .ok()?
        .atom;

    let mut window_title = conn
        .get_property(false, win, net_wm_name, utf8_string, 0, 512)
        .ok()
        .and_then(|c| c.reply().ok())
        .map(|r| String::from_utf8_lossy(&r.value).trim().to_string())
        .unwrap_or_default();

    if window_title.is_empty() {
        window_title = conn
            .get_property(false, win, AtomEnum::WM_NAME, AtomEnum::STRING, 0, 512)
            .ok()
            .and_then(|c| c.reply().ok())
            .map(|r| String::from_utf8_lossy(&r.value).trim().to_string())
            .unwrap_or_default();
    }

    // PID from _NET_WM_PID
    let pid = conn
        .intern_atom(false, b"_NET_WM_PID")
        .ok()
        .and_then(|c| c.reply().ok())
        .and_then(|atom_reply| {
            conn.get_property(false, win, atom_reply.atom, AtomEnum::CARDINAL, 0, 1)
                .ok()?
                .reply()
                .ok()?
                .value32()?
                .next()
        })
        .filter(|&p| p > 0);

    // App name from WM_CLASS (second NUL-separated string is class, first is instance)
    let mut app_name = conn
        .get_property(false, win, AtomEnum::WM_CLASS, AtomEnum::STRING, 0, 256)
        .ok()
        .and_then(|c| c.reply().ok())
        .map(|r| {
            let parts: Vec<String> = r
                .value
                .split(|&b| b == 0)
                .map(|s| String::from_utf8_lossy(s).trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            parts
                .get(1)
                .or_else(|| parts.first())
                .cloned()
                .unwrap_or_default()
        })
        .unwrap_or_default();

    if app_name.is_empty() {
        if let Some(p) = pid {
            app_name = read_proc_comm(p).unwrap_or_default();
        }
    }

    if app_name.is_empty() && window_title.is_empty() {
        return None;
    }

    Some(LinuxWindowInfo {
        app_name,
        window_title,
        pid,
    })
}

#[cfg(target_os = "linux")]
fn capture_active_window_linux_fast() -> Option<LinuxWindowInfo> {
    if let Some(info) = capture_active_window_hyprland_socket() {
        return Some(info);
    }
    // Only probe X11 synchronously on pure X11 sessions (on Wayland, XWayland's
    // _NET_ACTIVE_WINDOW may lag or reflect an older XWayland window instead of the
    // native Wayland window).
    if std::env::var_os("WAYLAND_DISPLAY").is_none() {
        return capture_active_window_x11();
    }
    None
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct AtspiProbeResult {
    fallback_app_name: Option<String>,
    fallback_window_title: Option<String>,
    screen_context: Option<String>,
    selected_text: Option<String>,
    password_focused: bool,
    redacted_for_privacy: bool,
}

#[cfg(target_os = "linux")]
fn atspi_get_string_prop(
    conn: &zbus::blocking::Connection,
    bus: &str,
    path: &str,
    iface: &str,
    prop: &str,
) -> Option<String> {
    let msg = conn
        .call_method(
            Some(bus),
            path,
            Some("org.freedesktop.DBus.Properties"),
            "Get",
            &(iface, prop),
        )
        .ok()?;
    let val: zbus::zvariant::OwnedValue = msg.body().deserialize().ok()?;
    String::try_from(val).ok()
}

#[cfg(target_os = "linux")]
fn atspi_get_children(
    conn: &zbus::blocking::Connection,
    bus: &str,
    path: &str,
) -> Vec<(String, String)> {
    let Ok(msg) = conn.call_method(
        Some(bus),
        path,
        Some("org.a11y.atspi.Accessible"),
        "GetChildren",
        &(),
    ) else {
        return Vec::new();
    };
    let Ok(children) = msg
        .body()
        .deserialize::<Vec<(String, zbus::zvariant::OwnedObjectPath)>>()
    else {
        return Vec::new();
    };
    children
        .into_iter()
        .map(|(b, p)| (b, p.to_string()))
        .collect()
}

#[cfg(target_os = "linux")]
fn atspi_get_state(conn: &zbus::blocking::Connection, bus: &str, path: &str) -> Vec<u32> {
    conn.call_method(
        Some(bus),
        path,
        Some("org.a11y.atspi.Accessible"),
        "GetState",
        &(),
    )
    .ok()
    .and_then(|m| m.body().deserialize::<Vec<u32>>().ok())
    .unwrap_or_default()
}

#[cfg(target_os = "linux")]
fn atspi_get_role(conn: &zbus::blocking::Connection, bus: &str, path: &str) -> Option<u32> {
    conn.call_method(
        Some(bus),
        path,
        Some("org.a11y.atspi.Accessible"),
        "GetRole",
        &(),
    )
    .ok()
    .and_then(|m| m.body().deserialize::<u32>().ok())
}

#[cfg(target_os = "linux")]
fn atspi_read_text_and_selection(
    conn: &zbus::blocking::Connection,
    bus: &str,
    path: &str,
    want_selection: bool,
    want_screen_text: bool,
) -> (Option<String>, Option<String>) {
    let mut selected_text = None;
    let mut screen_context = None;

    if want_selection {
        if let Ok(msg) = conn.call_method(
            Some(bus),
            path,
            Some("org.a11y.atspi.Text"),
            "GetNSelections",
            &(),
        ) {
            if let Ok(n) = msg.body().deserialize::<i32>() {
                let mut parts = Vec::new();
                for i in 0..n.clamp(0, 4) {
                    if let Ok(sel_msg) = conn.call_method(
                        Some(bus),
                        path,
                        Some("org.a11y.atspi.Text"),
                        "GetSelection",
                        &(i,),
                    ) {
                        if let Ok((start, end)) = sel_msg.body().deserialize::<(i32, i32)>() {
                            if end > start {
                                let clamped_end =
                                    end.min(start.saturating_add(MAX_SELECTED_TEXT_CHARS as i32));
                                if let Ok(txt_msg) = conn.call_method(
                                    Some(bus),
                                    path,
                                    Some("org.a11y.atspi.Text"),
                                    "GetText",
                                    &(start, clamped_end),
                                ) {
                                    if let Ok(s) = txt_msg.body().deserialize::<String>() {
                                        if !s.trim().is_empty() {
                                            parts.push(s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let joined = parts.join("\n");
                if !joined.trim().is_empty() {
                    selected_text = Some(truncate_chars(joined.trim(), MAX_SELECTED_TEXT_CHARS));
                }
            }
        }
    }

    if want_screen_text {
        if let Ok(txt_msg) = conn.call_method(
            Some(bus),
            path,
            Some("org.a11y.atspi.Text"),
            "GetText",
            &(0i32, 1200i32),
        ) {
            if let Ok(raw) = txt_msg.body().deserialize::<String>() {
                screen_context = normalize_snippet(&raw, MAX_SCREEN_CONTEXT_CHARS);
            }
        }
    }

    (selected_text, screen_context)
}

#[cfg(target_os = "linux")]
fn probe_atspi_linux(
    known_app_name: &str,
    known_window_title: &str,
    target_pid: Option<u32>,
    config: &ContextConfig,
    deadline: std::time::Instant,
) -> AtspiProbeResult {
    use std::collections::VecDeque;
    use std::time::Instant;

    let mut result = AtspiProbeResult::default();
    if Instant::now() >= deadline {
        return result;
    }

    let Ok(session) = zbus::blocking::Connection::session() else {
        return result;
    };
    let Ok(addr_msg) = session.call_method(
        Some("org.a11y.Bus"),
        "/org/a11y/bus",
        Some("org.a11y.Bus"),
        "GetAddress",
        &(),
    ) else {
        return result;
    };
    let Ok(atspi_addr) = addr_msg.body().deserialize::<String>() else {
        return result;
    };
    if atspi_addr.trim().is_empty() {
        return result;
    }

    let Ok(builder) = zbus::blocking::connection::Builder::address(atspi_addr.as_str()) else {
        return result;
    };
    let Ok(a11y_conn) = builder.build() else {
        return result;
    };

    let apps = atspi_get_children(
        &a11y_conn,
        "org.a11y.atspi.Registry",
        "/org/a11y/atspi/accessible/root",
    );
    if apps.is_empty() {
        return result;
    }

    let known_app_lower = known_app_name.trim().to_lowercase();

    // Rank registered accessible apps: exact PID match first, then app name match, then others.
    let mut ranked: Vec<(u8, String, String, String)> = Vec::new();
    for (bus, path) in apps {
        if Instant::now() >= deadline {
            break;
        }
        let app_pid = a11y_conn
            .call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "GetConnectionUnixProcessID",
                &(bus.as_str(),),
            )
            .ok()
            .and_then(|m| m.body().deserialize::<u32>().ok());
        let name =
            atspi_get_string_prop(&a11y_conn, &bus, &path, "org.a11y.atspi.Accessible", "Name")
                .unwrap_or_default();
        let name_lower = name.to_lowercase();

        let priority = if target_pid.is_some() && app_pid == target_pid {
            0
        } else if !known_app_lower.is_empty()
            && !name_lower.is_empty()
            && (name_lower.contains(&known_app_lower) || known_app_lower.contains(&name_lower))
        {
            1
        } else {
            2
        };
        ranked.push((priority, bus, path, name));
    }
    ranked.sort_by_key(|(prio, _, _, _)| *prio);

    // Find active top-level window across ranked apps.
    let mut target_window: Option<(String, String, String, String)> = None;
    for (prio, bus, path, app_label) in &ranked {
        if Instant::now() >= deadline {
            break;
        }
        // If we already know the active app/PID from Hyprland/Sway/X11 and didn't match it
        // in AT-SPI2, don't mistakenly scrape an unrelated background tray app's inactive window.
        if *prio == 2 && (!known_app_lower.is_empty() || target_pid.is_some()) {
            // Only accept a prio-2 app if one of its windows explicitly reports ATSPI_STATE_ACTIVE.
        }
        let windows = atspi_get_children(&a11y_conn, bus, path);
        let mut active_match: Option<(String, String, String)> = None;
        for (w_bus, w_path) in &windows {
            if Instant::now() >= deadline {
                break;
            }
            let states = atspi_get_state(&a11y_conn, w_bus, w_path);
            if atspi_has_state(&states, ATSPI_STATE_ACTIVE) {
                let w_title = atspi_get_string_prop(
                    &a11y_conn,
                    w_bus,
                    w_path,
                    "org.a11y.atspi.Accessible",
                    "Name",
                )
                .unwrap_or_default();
                active_match = Some((w_bus.clone(), w_path.clone(), w_title));
                break;
            }
        }
        if let Some((w_bus, w_path, w_title)) = active_match {
            target_window = Some((w_bus, w_path, app_label.clone(), w_title));
            break;
        }
        if *prio == 0 {
            if let Some((w_bus, w_path)) = windows.first() {
                let w_title = atspi_get_string_prop(
                    &a11y_conn,
                    w_bus,
                    w_path,
                    "org.a11y.atspi.Accessible",
                    "Name",
                )
                .unwrap_or_default();
                target_window = Some((w_bus.clone(), w_path.clone(), app_label.clone(), w_title));
                break;
            }
        }
    }

    let Some((win_bus, win_path, atspi_app_name, atspi_win_title)) = target_window else {
        return result;
    };

    if known_app_name.is_empty() && !atspi_app_name.is_empty() {
        result.fallback_app_name = Some(atspi_app_name.clone());
    }
    if known_window_title.is_empty() && !atspi_win_title.is_empty() {
        result.fallback_window_title = Some(atspi_win_title.clone());
    }

    let eff_app = if known_app_name.is_empty() {
        atspi_app_name.as_str()
    } else {
        known_app_name
    };
    let eff_title = if known_window_title.is_empty() {
        atspi_win_title.as_str()
    } else {
        known_window_title
    };
    if is_privacy_redacted(eff_app, eff_title, &config.privacy_denylist) {
        result.redacted_for_privacy = true;
        return result;
    }

    if !config.screen_context_enabled && !config.command_mode_enabled {
        return result;
    }

    // Bounded BFS inside the active window to find focused control + visible text.
    let mut queue: VecDeque<(String, String, u8)> = VecDeque::new();
    queue.push_back((win_bus, win_path, 0));
    let mut visited = 0usize;
    let mut collected_snippets: Vec<String> = Vec::new();

    while let Some((bus, path, depth)) = queue.pop_front() {
        if visited >= A11Y_MAX_NODES || Instant::now() >= deadline {
            break;
        }
        visited += 1;

        let role = atspi_get_role(&a11y_conn, &bus, &path);
        let is_password = role == Some(ATSPI_ROLE_PASSWORD_TEXT);
        let states = atspi_get_state(&a11y_conn, &bus, &path);
        let is_focused = atspi_has_state(&states, ATSPI_STATE_FOCUSED);

        if is_password {
            if is_focused {
                result.password_focused = true;
                return result;
            }
            // Never inspect or descend into password elements.
            continue;
        }

        if is_focused {
            let (sel, focused_text) = atspi_read_text_and_selection(
                &a11y_conn,
                &bus,
                &path,
                config.command_mode_enabled,
                config.screen_context_enabled,
            );
            result.selected_text = sel;
            if let Some(txt) = focused_text {
                collected_snippets.insert(0, txt);
            }
            if result.selected_text.is_some()
                && (!config.screen_context_enabled
                    || collected_snippets
                        .first()
                        .map(|s| s.len() >= 200)
                        .unwrap_or(false))
            {
                break;
            }
        } else if config.screen_context_enabled && depth > 0 {
            if let Some(label) =
                atspi_get_string_prop(&a11y_conn, &bus, &path, "org.a11y.atspi.Accessible", "Name")
            {
                let trimmed = label.trim();
                if trimmed.len() >= 3 && !collected_snippets.iter().any(|c| c == trimmed) {
                    collected_snippets.push(trimmed.to_string());
                }
            }
        }

        if depth < 6 && visited < A11Y_MAX_NODES && Instant::now() < deadline {
            let children = atspi_get_children(&a11y_conn, &bus, &path);
            for (c_bus, c_path) in children.into_iter().take(12) {
                queue.push_back((c_bus, c_path, depth + 1));
            }
        }
    }

    if config.screen_context_enabled && !collected_snippets.is_empty() {
        let joined = collected_snippets.join(" | ");
        result.screen_context = normalize_snippet(&joined, MAX_SCREEN_CONTEXT_CHARS);
    }

    result
}

/// Safe Linux clipboard selection fallback: snapshots clipboard text, sends Ctrl+C via Enigo,
/// checks whether the clipboard text actually changed (leaving non-text clipboards untouched
/// if nothing was highlighted), and restores the previous clipboard text.
#[cfg(target_os = "linux")]
fn try_clipboard_selection_fallback_linux(app: &tauri::AppHandle) -> Option<String> {
    use enigo::{Direction, Key, Keyboard};
    use tauri::Manager;
    use tauri_plugin_clipboard_manager::ClipboardExt;

    let clipboard = app.clipboard();
    let original_text = clipboard.read_text().ok();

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

    std::thread::sleep(Duration::from_millis(65));
    let after_text = clipboard.read_text().ok();
    if after_text == original_text {
        return None;
    }

    let copied = after_text
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(&s, MAX_SELECTED_TEXT_CHARS));

    if let Some(prev) = original_text {
        let _ = clipboard.write_text(prev);
    }

    copied
}

#[cfg(target_os = "linux")]
fn capture_for_snapshot(
    snapshot: ForegroundSnapshot,
    config: &ContextConfig,
    app_handle: Option<&tauri::AppHandle>,
) -> ContextCapture {
    use std::time::Instant;

    let started = Instant::now();
    let deadline = started + Duration::from_millis(A11Y_BUDGET_MS);

    let win_info = snapshot
        .linux_window
        .or_else(capture_active_window_hyprland_socket)
        .or_else(|| {
            if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
                run_command_with_timeout(
                    "hyprctl",
                    &["activewindow", "-j"],
                    Duration::from_millis(60),
                )
                .and_then(|out| parse_hyprland_active_window_json(&out))
            } else {
                None
            }
        })
        .or_else(capture_active_window_sway_or_i3)
        .or_else(capture_active_window_x11)
        .unwrap_or_default();

    let mut app_name = win_info.app_name;
    let mut window_title = win_info.window_title;
    let mut is_terminal = is_terminal_app(&app_name);

    // Privacy denylist check BEFORE touching AT-SPI2 or clipboard.
    if (!app_name.is_empty() || !window_title.is_empty())
        && is_privacy_redacted(&app_name, &window_title, &config.privacy_denylist)
    {
        return ContextCapture::redacted(is_terminal);
    }

    let mut screen_context: Option<String> = None;
    let mut selected_text: Option<String> = None;

    if config.screen_context_enabled || config.command_mode_enabled || app_name.is_empty() {
        let atspi = probe_atspi_linux(&app_name, &window_title, win_info.pid, config, deadline);
        if atspi.password_focused || atspi.redacted_for_privacy {
            return ContextCapture::redacted(is_terminal);
        }
        if app_name.is_empty() {
            if let Some(fallback_app) = atspi.fallback_app_name {
                app_name = fallback_app;
                is_terminal = is_terminal_app(&app_name);
            }
        }
        if window_title.is_empty() {
            if let Some(fallback_title) = atspi.fallback_window_title {
                window_title = fallback_title;
            }
        }
        screen_context = atspi.screen_context;
        selected_text = atspi.selected_text;
    }

    let mut full_screen_text: Option<String> = None;
    if config.screen_context_enabled {
        let mut lines: Vec<String> = Vec::new();
        if let Some(ref sc) = screen_context {
            if !sc.trim().is_empty() {
                lines.push(sc.trim().to_string());
            }
        }
        for title in capture_visible_window_titles_hyprland(&config.privacy_denylist) {
            if !lines.iter().any(|l| l.eq_ignore_ascii_case(&title)) {
                lines.push(title);
            }
        }
        if !lines.is_empty() {
            full_screen_text = Some(truncate_chars(
                &lines.join("\n"),
                MAX_FULL_SCREEN_TEXT_CHARS,
            ));
        }
    }

    if app_name.is_empty()
        && window_title.is_empty()
        && screen_context.is_none()
        && selected_text.is_none()
    {
        return ContextCapture::empty();
    }

    let category = classify_app(&app_name, &window_title);
    let (resolved_tone, resolved_profile_name, resolved_custom_instructions) =
        resolve_style_profile(&app_name, &window_title, category, config);

    if config.command_mode_enabled
        && config.clipboard_selection_fallback
        && selected_text.is_none()
        && !is_terminal
    {
        if let Some(app) = app_handle {
            selected_text = try_clipboard_selection_fallback_linux(app);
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
        full_screen_text: if config.screen_context_enabled {
            full_screen_text
        } else {
            None
        },
    }
}

#[cfg(target_os = "linux")]
fn capture_visible_window_titles_hyprland(denylist: &[String]) -> Vec<String> {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    let Ok(sig) = std::env::var("HYPRLAND_INSTANCE_SIGNATURE") else {
        return Vec::new();
    };
    if sig.trim().is_empty() {
        return Vec::new();
    }
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".to_string());
    let candidates = [
        format!("{runtime_dir}/hypr/{sig}/.socket.sock"),
        format!("/tmp/hypr/{sig}/.socket.sock"),
    ];
    for path in candidates {
        if let Ok(mut stream) = UnixStream::connect(&path) {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(40)));
            let _ = stream.set_write_timeout(Some(Duration::from_millis(40)));
            if stream.write_all(b"j/clients").is_ok() {
                let mut buf = String::new();
                if stream.read_to_string(&mut buf).is_ok() {
                    if let Ok(serde_json::Value::Array(arr)) = serde_json::from_str(&buf) {
                        let mut titles = Vec::new();
                        for c in arr {
                            if c.get("mapped").and_then(|v| v.as_bool()) != Some(true)
                                || c.get("hidden").and_then(|v| v.as_bool()) == Some(true)
                            {
                                continue;
                            }
                            let class = c.get("class").and_then(|s| s.as_str()).unwrap_or("");
                            let title =
                                c.get("title").and_then(|s| s.as_str()).unwrap_or("").trim();
                            if title.is_empty() || is_privacy_redacted(class, title, denylist) {
                                continue;
                            }
                            if !titles
                                .iter()
                                .any(|t: &String| t.eq_ignore_ascii_case(title))
                            {
                                titles.push(title.to_string());
                                if titles.len() >= 12 {
                                    break;
                                }
                            }
                        }
                        return titles;
                    }
                }
            }
        }
    }
    Vec::new()
}

#[cfg(target_os = "macos")]
mod macos_a11y {
    use std::ffi::{c_char, c_void, CStr};

    pub type CFTypeRef = *const c_void;
    pub type CFStringRef = *const c_void;
    pub type CFArrayRef = *const c_void;
    pub type CFAllocatorRef = *const c_void;
    pub type CFIndex = isize;
    pub type CFTypeID = usize;
    pub type AXUIElementRef = CFTypeRef;
    pub type AXError = i32;

    pub const K_AX_ERROR_SUCCESS: AXError = 0;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(cf: CFTypeRef);
        fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
        fn CFStringGetTypeID() -> CFTypeID;
        fn CFArrayGetTypeID() -> CFTypeID;
        fn CFStringCreateWithBytes(
            alloc: CFAllocatorRef,
            bytes: *const u8,
            num_bytes: CFIndex,
            encoding: u32,
            is_external_representation: u8,
        ) -> CFStringRef;
        fn CFStringGetLength(the_string: CFStringRef) -> CFIndex;
        fn CFStringGetMaximumSizeForEncoding(length: CFIndex, encoding: u32) -> CFIndex;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut c_char,
            buffer_size: CFIndex,
            encoding: u32,
        ) -> u8;
        fn CFArrayGetCount(the_array: CFArrayRef) -> CFIndex;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: CFIndex) -> CFTypeRef;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> u8;
        fn AXUIElementCreateApplication(pid: i32) -> AXUIElementRef;
        fn AXUIElementGetTypeID() -> CFTypeID;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> AXError;
        fn AXUIElementSetMessagingTimeout(
            element: AXUIElementRef,
            timeout_in_seconds: f32,
        ) -> AXError;
    }

    /// RAII wrapper for owned CoreFoundation / AXUIElement references returned by Create/Copy APIs.
    pub struct CfOwned(CFTypeRef);

    impl CfOwned {
        pub fn new(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                Some(Self(ptr))
            }
        }

        pub fn as_ptr(&self) -> CFTypeRef {
            self.0
        }
    }

    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    pub fn is_trusted() -> bool {
        unsafe { AXIsProcessTrusted() != 0 }
    }

    pub fn create_app_element(pid: i32) -> Option<CfOwned> {
        let elem = CfOwned::new(unsafe { AXUIElementCreateApplication(pid) })?;
        // Keep IPC calls bounded so an unresponsive app never stalls context capture.
        unsafe {
            AXUIElementSetMessagingTimeout(elem.as_ptr(), 0.08);
        }
        Some(elem)
    }

    fn make_cf_string(s: &str) -> Option<CfOwned> {
        CfOwned::new(unsafe {
            CFStringCreateWithBytes(
                std::ptr::null(),
                s.as_ptr(),
                s.len() as CFIndex,
                K_CF_STRING_ENCODING_UTF8,
                0,
            )
        })
    }

    fn cf_string_to_rust(cf: CFTypeRef) -> Option<String> {
        if cf.is_null() {
            return None;
        }
        unsafe {
            if CFGetTypeID(cf) != CFStringGetTypeID() {
                return None;
            }
            let len = CFStringGetLength(cf);
            if len <= 0 {
                return Some(String::new());
            }
            let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
            if max_size <= 0 || max_size > 1_048_576 {
                return None;
            }
            let mut buf = vec![0u8; max_size as usize];
            if CFStringGetCString(
                cf,
                buf.as_mut_ptr() as *mut c_char,
                max_size,
                K_CF_STRING_ENCODING_UTF8,
            ) == 0
            {
                return None;
            }
            let cstr = CStr::from_ptr(buf.as_ptr() as *const c_char);
            Some(cstr.to_string_lossy().into_owned())
        }
    }

    pub fn copy_attribute(element: AXUIElementRef, attr_name: &str) -> Option<CfOwned> {
        if element.is_null() {
            return None;
        }
        let cf_attr = make_cf_string(attr_name)?;
        let mut out: CFTypeRef = std::ptr::null();
        let err = unsafe { AXUIElementCopyAttributeValue(element, cf_attr.as_ptr(), &mut out) };
        if err == K_AX_ERROR_SUCCESS {
            CfOwned::new(out)
        } else {
            None
        }
    }

    pub fn copy_string_attr(element: AXUIElementRef, attr_name: &str) -> Option<String> {
        let val = copy_attribute(element, attr_name)?;
        cf_string_to_rust(val.as_ptr())
    }

    pub fn copy_element_attr(element: AXUIElementRef, attr_name: &str) -> Option<CfOwned> {
        let val = copy_attribute(element, attr_name)?;
        let is_ax = unsafe { CFGetTypeID(val.as_ptr()) == AXUIElementGetTypeID() };
        if is_ax {
            Some(val)
        } else {
            None
        }
    }

    pub fn is_secure_field(element: AXUIElementRef) -> bool {
        let role = copy_string_attr(element, "AXRole").unwrap_or_default();
        if role == "AXSecureTextField" {
            return true;
        }
        let subrole = copy_string_attr(element, "AXSubrole").unwrap_or_default();
        subrole == "AXSecureTextField"
    }

    /// Iterate up to `limit` AXUIElement children of `parent` (borrowed pointers valid for
    /// the duration of `visit`, since `arr` owns the underlying CFArray).
    pub fn visit_children(
        parent: AXUIElementRef,
        limit: usize,
        mut visit: impl FnMut(AXUIElementRef) -> bool,
    ) {
        let Some(arr) = copy_attribute(parent, "AXChildren") else {
            return;
        };
        unsafe {
            if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID() {
                return;
            }
            let ax_type_id = AXUIElementGetTypeID();
            let count = (CFArrayGetCount(arr.as_ptr()).max(0) as usize).min(limit);
            for i in 0..count {
                let item = CFArrayGetValueAtIndex(arr.as_ptr(), i as CFIndex);
                if !item.is_null() && CFGetTypeID(item) == ax_type_id && !visit(item) {
                    break;
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn capture_frontmost_app_macos() -> Option<MacosAppSnapshot> {
    use objc2_app_kit::NSWorkspace;

    let workspace = NSWorkspace::sharedWorkspace();
    let app = workspace.frontmostApplication()?;
    let pid = app.processIdentifier();
    let app_name = app
        .localizedName()
        .map(|s| s.to_string())
        .unwrap_or_default();
    let bundle_id = app
        .bundleIdentifier()
        .map(|s| s.to_string())
        .unwrap_or_default();
    Some(MacosAppSnapshot {
        pid,
        app_name,
        bundle_id,
    })
}

/// Safe macOS clipboard selection fallback: snapshots NSPasteboard changeCount + text,
/// sends Cmd+C via Enigo on the main thread, checks if changeCount actually incremented,
/// reads the copied selection, and restores the prior clipboard text.
#[cfg(target_os = "macos")]
fn try_clipboard_selection_fallback_macos(app: &tauri::AppHandle) -> Option<String> {
    use enigo::{Direction, Key, Keyboard};
    use objc2_app_kit::NSPasteboard;
    use tauri::Manager;
    use tauri_plugin_clipboard_manager::ClipboardExt;

    let clipboard = app.clipboard();
    let original_text = clipboard.read_text().ok();
    let change_before = NSPasteboard::generalPasteboard().changeCount();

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
                    .key(Key::Meta, Direction::Press)
                    .map_err(|e| e.to_string())?;
                let click_res = enigo
                    .key(Key::Unicode('c'), Direction::Click)
                    .map_err(|e| e.to_string());
                let _ = enigo.key(Key::Meta, Direction::Release);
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

    std::thread::sleep(Duration::from_millis(55));
    let change_after = NSPasteboard::generalPasteboard().changeCount();
    if change_after == change_before {
        return None;
    }

    let copied = clipboard
        .read_text()
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(&s, MAX_SELECTED_TEXT_CHARS));

    if let Some(prev) = original_text {
        let _ = clipboard.write_text(prev);
    }

    copied
}

#[cfg(target_os = "macos")]
fn capture_for_snapshot(
    snapshot: ForegroundSnapshot,
    config: &ContextConfig,
    app_handle: Option<&tauri::AppHandle>,
) -> ContextCapture {
    use std::time::Instant;

    let Some(app_info) = snapshot.macos_app.or_else(capture_frontmost_app_macos) else {
        return ContextCapture::empty();
    };

    let app_name = if !app_info.app_name.is_empty() {
        app_info.app_name
    } else {
        app_info.bundle_id.clone()
    };
    let bundle_id = app_info.bundle_id;
    let is_terminal = is_terminal_app(&app_name) || is_terminal_app(&bundle_id);

    let started = Instant::now();
    let deadline = started + Duration::from_millis(A11Y_BUDGET_MS);

    let trusted = macos_a11y::is_trusted();
    let app_elem = if trusted && app_info.pid > 0 {
        macos_a11y::create_app_element(app_info.pid)
    } else {
        None
    };

    // 1. Active window title via AXFocusedWindow
    let window_title = app_elem
        .as_ref()
        .and_then(|elem| macos_a11y::copy_element_attr(elem.as_ptr(), "AXFocusedWindow"))
        .and_then(|win| macos_a11y::copy_string_attr(win.as_ptr(), "AXTitle"))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    // 2. Privacy denylist check BEFORE touching focused field text or selection
    if is_privacy_redacted(&app_name, &window_title, &config.privacy_denylist)
        || (!bundle_id.is_empty()
            && is_privacy_redacted(&bundle_id, &window_title, &config.privacy_denylist))
    {
        return ContextCapture::redacted(is_terminal);
    }

    let mut category = classify_app(&app_name, &window_title);
    if category == AppCategory::Default && !bundle_id.is_empty() {
        category = classify_app(&bundle_id, &window_title);
    }

    let (resolved_tone, resolved_profile_name, resolved_custom_instructions) = {
        let primary = resolve_style_profile(&app_name, &window_title, category, config);
        if primary.1.is_some() || bundle_id.is_empty() {
            primary
        } else {
            resolve_style_profile(&bundle_id, &window_title, category, config)
        }
    };

    let mut screen_context: Option<String> = None;
    let mut selected_text: Option<String> = None;
    let mut password_focused = false;

    // 3. Bounded macOS Accessibility (AXUIElement) probe
    if let Some(ref elem) = app_elem {
        if (config.screen_context_enabled || config.command_mode_enabled)
            && Instant::now() < deadline
        {
            if let Some(focused) =
                macos_a11y::copy_element_attr(elem.as_ptr(), "AXFocusedUIElement")
            {
                if macos_a11y::is_secure_field(focused.as_ptr()) {
                    password_focused = true;
                } else {
                    // 3a. Silent selected text for Command/Edit Mode
                    if config.command_mode_enabled {
                        if let Some(sel) =
                            macos_a11y::copy_string_attr(focused.as_ptr(), "AXSelectedText")
                        {
                            let trimmed = sel.trim();
                            if !trimmed.is_empty() {
                                selected_text =
                                    Some(truncate_chars(trimmed, MAX_SELECTED_TEXT_CHARS));
                            }
                        }
                    }

                    // 3b. Focused field text value
                    if config.screen_context_enabled && Instant::now() < deadline {
                        if let Some(val) = macos_a11y::copy_string_attr(focused.as_ptr(), "AXValue")
                        {
                            screen_context = normalize_snippet(&val, MAX_SCREEN_CONTEXT_CHARS);
                        }
                    }

                    // 3c. Nearby visible labels & sibling text (walk up 3 parent levels)
                    if config.screen_context_enabled
                        && screen_context.as_ref().map(|s| s.len()).unwrap_or(0) < 200
                        && Instant::now() < deadline
                    {
                        let mut collected = Vec::<String>::new();
                        if let Some(existing) = &screen_context {
                            collected.push(existing.clone());
                        }
                        let mut visited = 0usize;
                        let mut current: Option<macos_a11y::CfOwned> = Some(focused);

                        for _depth in 0..3 {
                            if visited >= A11Y_MAX_NODES || Instant::now() >= deadline {
                                break;
                            }
                            let Some(node) = current.take() else {
                                break;
                            };
                            let parent = macos_a11y::copy_element_attr(node.as_ptr(), "AXParent");
                            if let Some(ref p) = parent {
                                macos_a11y::visit_children(p.as_ptr(), 16, |child| {
                                    if visited >= A11Y_MAX_NODES || Instant::now() >= deadline {
                                        return false;
                                    }
                                    visited += 1;
                                    if !macos_a11y::is_secure_field(child) {
                                        let candidate =
                                            macos_a11y::copy_string_attr(child, "AXTitle")
                                                .filter(|s| !s.trim().is_empty())
                                                .or_else(|| {
                                                    macos_a11y::copy_string_attr(child, "AXValue")
                                                        .filter(|s| !s.trim().is_empty())
                                                })
                                                .or_else(|| {
                                                    macos_a11y::copy_string_attr(
                                                        child,
                                                        "AXDescription",
                                                    )
                                                });
                                        if let Some(text) = candidate {
                                            let trimmed = text.trim();
                                            if trimmed.len() >= 3
                                                && !collected.iter().any(|c| c == trimmed)
                                            {
                                                collected.push(trimmed.to_string());
                                            }
                                        }
                                    }
                                    true
                                });
                            }
                            current = parent;
                        }

                        if !collected.is_empty() {
                            let joined = collected.join(" | ");
                            screen_context = normalize_snippet(&joined, MAX_SCREEN_CONTEXT_CHARS);
                        }
                    }
                }
            }
        }
    }

    if password_focused {
        return ContextCapture::redacted(is_terminal);
    }

    // 4. Optional safe Cmd+C clipboard fallback when AXSelectedText is unavailable
    if config.command_mode_enabled
        && config.clipboard_selection_fallback
        && selected_text.is_none()
        && !is_terminal
    {
        if let Some(app) = app_handle {
            selected_text = try_clipboard_selection_fallback_macos(app);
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
        full_screen_text: None,
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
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
            full_screen_text: None,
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

    #[test]
    fn classifies_linux_and_macos_apps_and_terminals() {
        // Linux WM classes & process names
        assert_eq!(
            classify_app("com.t3tools.T3Code", "T3 Code (Beta)"),
            AppCategory::Code
        );
        assert_eq!(classify_app("alacritty", "zsh"), AppCategory::Code);
        assert_eq!(classify_app("org.kde.konsole", "bash"), AppCategory::Code);
        assert_eq!(
            classify_app("firefox", "Gmail - Mozilla Firefox"),
            AppCategory::Email
        );
        assert_eq!(classify_app("thunderbird", "Inbox"), AppCategory::Email);
        assert_eq!(classify_app("vesktop", "#general"), AppCategory::Chat);
        assert_eq!(classify_app("obsidian", "Notes"), AppCategory::Docs);

        // macOS app names & bundle IDs
        assert_eq!(classify_app("Terminal", "zsh"), AppCategory::Code);
        assert_eq!(classify_app("com.apple.Terminal", "zsh"), AppCategory::Code);
        assert_eq!(
            classify_app("com.googlecode.iterm2", "vim"),
            AppCategory::Code
        );
        assert_eq!(classify_app("Xcode", "Mandy.xcodeproj"), AppCategory::Code);
        assert_eq!(classify_app("com.apple.mail", "Inbox"), AppCategory::Email);
        assert_eq!(
            classify_app("com.apple.MobileSMS", "Messages"),
            AppCategory::Chat
        );
        assert_eq!(
            classify_app("Safari", "Pull Requests · Axyl07/Mandy - GitHub"),
            AppCategory::Code
        );
        assert_eq!(classify_app("com.apple.Notes", "Ideas"), AppCategory::Docs);

        // Terminal safety guard across Linux & macOS
        assert!(is_terminal_app("kitty"));
        assert!(is_terminal_app("ghostty"));
        assert!(is_terminal_app("org.gnome.Terminal"));
        assert!(is_terminal_app("foot"));
        assert!(is_terminal_app("com.apple.Terminal"));
        assert!(is_terminal_app("Terminal.app"));
        assert!(is_terminal_app("iTerm2"));
        assert!(!is_terminal_app("Safari"));
        assert!(!is_terminal_app("firefox"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parses_hyprland_sway_and_atspi_state_bits() {
        let hypr = parse_hyprland_active_window_json(
            r#"{"class":"com.t3tools.T3Code","title":"T3 Code (Beta)","pid":986097}"#,
        )
        .unwrap();
        assert_eq!(hypr.app_name, "com.t3tools.T3Code");
        assert_eq!(hypr.window_title, "T3 Code (Beta)");
        assert_eq!(hypr.pid, Some(986097));

        let sway_tree: serde_json::Value = serde_json::json!({
            "type": "root",
            "focused": false,
            "nodes": [{
                "type": "workspace",
                "focused": false,
                "nodes": [{
                    "type": "con",
                    "focused": true,
                    "app_id": "firefox",
                    "name": "Inbox - Gmail - Mozilla Firefox",
                    "pid": 12345
                }]
            }]
        });
        let sway = find_focused_sway_node(&sway_tree).unwrap();
        assert_eq!(sway.app_name, "firefox");
        assert_eq!(sway.window_title, "Inbox - Gmail - Mozilla Firefox");
        assert_eq!(sway.pid, Some(12345));

        let states = vec![
            (1u32 << ATSPI_STATE_ACTIVE) | (1u32 << ATSPI_STATE_FOCUSED),
            0,
        ];
        assert!(atspi_has_state(&states, ATSPI_STATE_ACTIVE));
        assert!(atspi_has_state(&states, ATSPI_STATE_FOCUSED));
        assert!(!atspi_has_state(&states, 5));
    }

    #[test]
    fn matches_phonetic_and_fuzzy_terms_from_full_screen_ocr() {
        let ocr_corpus = "\
File Edit Selection View Go Run Terminal Help
Top Window: Tripo3D Studio — 3D Mesh Generator
Running Gemma 3 4B Instruct on RTX 3070
Deploying with kubectl apply -f deployment.yaml
Reviewer: Kaelith Vance
";
        let matched_tripod =
            match_screen_terms_for_transcript("like i said tripod is open on top", ocr_corpus);
        assert!(
            matched_tripod.iter().any(|t| t == "Tripo3D"),
            "expected Tripo3D in matched terms, got {:?}",
            matched_tripod
        );

        let matched_gemma =
            match_screen_terms_for_transcript("testing jama three on my computer", ocr_corpus);
        assert!(
            matched_gemma.iter().any(|t| t == "Gemma 3" || t == "Gemma"),
            "expected Gemma 3 in matched terms, got {:?}",
            matched_gemma
        );

        let matched_kaelith =
            match_screen_terms_for_transcript("send the review to kaylith please", ocr_corpus);
        assert!(
            matched_kaelith.iter().any(|t| t == "Kaelith"),
            "expected Kaelith in matched terms, got {:?}",
            matched_kaelith
        );

        let matched_kubectl =
            match_screen_terms_for_transcript("run cube ctl apply on staging", ocr_corpus);
        assert!(
            matched_kubectl.iter().any(|t| t == "kubectl"),
            "expected kubectl in matched terms, got {:?}",
            matched_kubectl
        );

        let ctx = ContextCapture {
            app_name: "chrome.exe".into(),
            window_title: "Chat".into(),
            full_screen_text: Some(ocr_corpus.to_string()),
            ..Default::default()
        };
        let msg = format_user_message_with_context("I opened tripod and jama three", Some(&ctx));
        assert!(msg.contains("On-screen terms matching spoken words"));
        assert!(msg.contains("Tripo3D"));
        assert!(msg.contains("Gemma 3"));
    }
}
