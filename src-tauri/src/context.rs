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
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use specta::Type;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const MAX_SCREEN_CONTEXT_CHARS: usize = 350;
const MAX_FULL_SCREEN_TEXT_CHARS: usize = 48_000;
const MAX_MATCHED_SCREEN_TERMS: usize = 8;
const MAX_REPEATED_SCREEN_TERMS: usize = 8;
const MAX_SCREEN_CANDIDATES: usize = 12_000;
const MAX_SELECTED_TEXT_CHARS: usize = 4000;
const MAX_WINDOW_TITLE_CHARS: usize = 160;
#[cfg(windows)]
const OCR_MAX_WIDTH: i32 = 2560;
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
    /// Ephemeral, memory-only text extracted specifically from the active foreground window
    /// (UIA + active window title + active-window OCR lines), prioritized ahead of background windows.
    /// Never serialized across IPC or persisted to disk.
    #[serde(skip)]
    #[specta(skip)]
    pub active_screen_text: Option<String>,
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

/// Structured match pairing a spoken word/phrase from the raw ASR transcript to its
/// exact on-screen spelling (from OCR, visible window titles, or accessibility text).
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenTermMatch {
    /// Original spoken word or 2-3 word slice from `raw_transcript` (e.g. `"Cash OS"`, `"tripod"`).
    pub spoken: String,
    /// Exact on-screen spelling (e.g. `"cachy os"`, `"cachyos"`, `"Tripo3D"`, `"Gemma 3"`).
    pub screen_term: String,
    /// Composite phonetic/lexical + active-window + frequency score.
    pub score: f64,
    /// Safe to auto-replace deterministically if the LLM leaves `spoken` unchanged or
    /// when Stage-2 post-processing is disabled/unavailable.
    pub auto_replace: bool,
    /// Whether this term was observed inside the active foreground window.
    pub in_active_window: bool,
}

/// Build the deduplicated active-window text corpus without double-counting lines
/// when `active_screen_text` already includes `window_title` and/or `screen_context`.
/// Zero-copy (`Cow::Borrowed`) in the common case where `active_screen_text` already
/// contains both `window_title` and `screen_context`.
fn build_active_corpus<'a>(ctx: &'a ContextCapture) -> Cow<'a, str> {
    if let Some(ref active) = ctx.active_screen_text {
        let active_t = active.trim();
        if !active_t.is_empty() {
            let wt = ctx.window_title.trim();
            let need_wt = !wt.is_empty() && !active_t.contains(wt);
            let mut extra_segs: Vec<&str> = Vec::new();
            if let Some(ref s) = ctx.screen_context {
                let st = s.trim();
                if !st.is_empty() && !active_t.contains(st) {
                    for seg in st.split(" | ").flat_map(|chunk| chunk.lines()) {
                        let seg_t = seg.trim();
                        if !seg_t.is_empty() && !active_t.contains(seg_t) {
                            extra_segs.push(seg_t);
                        }
                    }
                }
            }
            if !need_wt && extra_segs.is_empty() {
                return Cow::Borrowed(active_t);
            }
            let mut owned = String::with_capacity(active_t.len() + wt.len() + 128);
            owned.push_str(active_t);
            if need_wt {
                owned.push('\n');
                owned.push_str(wt);
            }
            for seg in extra_segs {
                owned.push('\n');
                owned.push_str(seg);
            }
            return Cow::Owned(owned);
        }
    }

    let wt = ctx.window_title.trim();
    let sc = ctx.screen_context.as_deref().map(str::trim).unwrap_or("");
    match (wt.is_empty(), sc.is_empty()) {
        (true, true) => Cow::Borrowed(""),
        (false, true) => Cow::Borrowed(wt),
        (true, false) => Cow::Borrowed(sc),
        (false, false) => {
            if sc.contains(wt) {
                Cow::Borrowed(sc)
            } else {
                let mut owned = String::with_capacity(wt.len() + 1 + sc.len());
                owned.push_str(wt);
                owned.push('\n');
                owned.push_str(sc);
                Cow::Owned(owned)
            }
        }
    }
}

/// Combined single-pass OCR screen analysis result containing both direct phonetic
/// matches (`spoken -> screen_term`) and top repeated (`>= 2`) active-window topic terms
/// for Stage-2 LLM contextual nonsense rescue.
#[derive(Debug, Clone, Default)]
pub struct ScreenContextAnalysis {
    pub matches: Vec<ScreenTermMatch>,
    pub repeated_terms: Vec<String>,
}

/// Analyze `context` in a SINGLE corpus pass to produce both direct [`ScreenTermMatch`]es
/// and top repeated active-window terms, avoiding scanning 48KB screens twice per dictation.
pub fn analyze_screen_context(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
) -> ScreenContextAnalysis {
    let Some(ctx) = context else {
        return ScreenContextAnalysis::default();
    };
    if ctx.redacted_for_privacy {
        return ScreenContextAnalysis::default();
    }
    let active_corpus = build_active_corpus(ctx);
    let full_corpus = ctx.full_screen_text.as_deref().unwrap_or("");
    if active_corpus.is_empty() && full_corpus.is_empty() {
        return ScreenContextAnalysis::default();
    }
    match_screen_terms_and_repeated(raw_transcript, &active_corpus, full_corpus)
}

/// Extract detailed `(spoken -> on-screen term)` matches from a [`ContextCapture`].
pub fn match_screen_terms_for_context(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
) -> Vec<ScreenTermMatch> {
    let Some(ctx) = context else {
        return Vec::new();
    };
    if ctx.redacted_for_privacy {
        return Vec::new();
    }
    let active_corpus = build_active_corpus(ctx);
    let full_corpus = ctx.full_screen_text.as_deref().unwrap_or("");
    if active_corpus.is_empty() && full_corpus.is_empty() {
        return Vec::new();
    }
    match_screen_terms_detailed(raw_transcript, &active_corpus, full_corpus)
}

/// Returns true if any visible on-screen term phonetically/fuzzily matches
/// words in `raw_transcript` — used by the short-utterance fast-path so we never
/// skip Stage-2 LLM when an on-screen term (e.g. "Tripo3D", "cachyos") should be rescued.
pub fn has_matching_screen_terms(raw_transcript: &str, context: Option<&ContextCapture>) -> bool {
    !match_screen_terms_for_context(raw_transcript, context).is_empty()
        || has_potential_repeated_screen_term_rescue(raw_transcript, context)
}

/// Returns true when the active window has repeated (`>= 2` occurrences) non-common
/// topic terms AND `raw_transcript` contains either an out-of-vocabulary/gibberish word
/// or a word whose pronunciation loosely resembles one of those repeated screen terms
/// (e.g. `"cash"` when `"cachyos"` appears multiple times on screen), so the short-utterance
/// fast-path defers to Stage-2 LLM for context-aware judgment.
pub fn has_potential_repeated_screen_term_rescue(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
) -> bool {
    let repeated = extract_repeated_active_screen_terms(raw_transcript, context, &[]);
    if repeated.is_empty() {
        return false;
    }
    let repeated_prons: Vec<String> = repeated
        .iter()
        .map(|t| pronunciation_key(&voiced_class_key(&phonetic_key(t))))
        .filter(|p| p.len() >= 2)
        .collect();

    for raw in raw_transcript.split_whitespace() {
        let clean = clean_token_edges(raw);
        let lower = clean.to_ascii_lowercase();
        let norm = normalize_for_matching(clean);
        if norm.len() < 3
            || is_function_stopword(&lower)
            || is_function_stopword(&norm)
            || clean.chars().all(|c| c.is_ascii_digit())
        {
            continue;
        }
        if !is_common_english_word(&lower) && !is_common_english_word(&norm) {
            return true;
        }
        let pron = pronunciation_key(&voiced_class_key(&phonetic_key(clean)));
        if pron.len() >= 2
            && repeated_prons.iter().any(|rp| {
                pronunciation_starts_compatible(&pron, rp)
                    && weighted_phonetic_similarity(&pron, rp) >= 0.65
            })
        {
            return true;
        }
    }
    false
}

/// Deterministically replace unambiguous, high-confidence misheard spoken phrases
/// (marked `auto_replace = true`) that still remain in `text` with their exact
/// on-screen spellings. Safe as both a Stage-2 post-pass and a no-LLM rescue.
pub fn apply_screen_term_replacements(text: &str, context: Option<&ContextCapture>) -> String {
    let matches = match_screen_terms_for_context(text, context);
    apply_screen_term_matches(text, &matches)
}

/// Fast zero-regex whole-word case-insensitive phrase replacer for ASCII phrases
/// (supports arbitrary whitespace between words in multi-word phrases like `"Cash   OS"`).
fn replace_phrase_whole_word_ascii(
    text: &str,
    spoken: &str,
    replacement: &str,
    distinctive_repl: bool,
) -> Option<String> {
    let words: Vec<&[u8]> = spoken.split_whitespace().map(str::as_bytes).collect();
    if words.is_empty() || !spoken.is_ascii() {
        return None;
    }
    let bytes = text.as_bytes();
    let len = bytes.len();
    let starts_word = words[0][0].is_ascii_alphanumeric();
    let ends_word = words[words.len() - 1]
        .last()
        .is_some_and(u8::is_ascii_alphanumeric);
    let first_word = words[0];
    let first_len = first_word.len();
    if first_len == 0 || first_len > len {
        return Some(text.to_string());
    }
    let f0_lower = first_word[0].to_ascii_lowercase();
    let f0_upper = first_word[0].to_ascii_uppercase();

    let mut rebuilt: Option<String> = None;
    let mut last_end = 0usize;
    let mut i = 0usize;

    while i + first_len <= len {
        let b = bytes[i];
        if b != f0_lower && b != f0_upper {
            i += 1;
            continue;
        }
        if starts_word && i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        if !bytes[i..i + first_len].eq_ignore_ascii_case(first_word) {
            i += 1;
            continue;
        }

        // Match any remaining words separated by 1+ ASCII whitespace characters.
        let mut cursor = i + first_len;
        let mut matched_all = true;
        for &w in &words[1..] {
            let ws_start = cursor;
            while cursor < len && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            if cursor == ws_start
                || cursor + w.len() > len
                || !bytes[cursor..cursor + w.len()].eq_ignore_ascii_case(w)
            {
                matched_all = false;
                break;
            }
            cursor += w.len();
        }
        if !matched_all {
            i += 1;
            continue;
        }
        if ends_word && cursor < len && bytes[cursor].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }

        let buf = rebuilt.get_or_insert_with(|| String::with_capacity(text.len() + 16));
        buf.push_str(&text[last_end..i]);
        let prefix = text[..i].trim_end();
        let at_sentence_start = prefix.is_empty() || prefix.ends_with(['.', '!', '?', '\n']);
        let matched_starts_upper = bytes[i].is_ascii_uppercase();

        if !distinctive_repl && at_sentence_start && matched_starts_upper {
            let mut chars = replacement.chars();
            if let Some(first) = chars.next() {
                buf.extend(first.to_uppercase());
                buf.push_str(chars.as_str());
            }
        } else {
            buf.push_str(replacement);
        }
        last_end = cursor;
        i = cursor;
    }

    match rebuilt {
        Some(mut buf) => {
            buf.push_str(&text[last_end..]);
            Some(buf)
        }
        None => Some(text.to_string()),
    }
}

/// Apply a pre-computed slice of [`ScreenTermMatch`]es (using only `auto_replace == true`
/// entries) to `text` with whole-word boundaries and sentence-start casing preservation.
pub fn apply_screen_term_matches(text: &str, matches: &[ScreenTermMatch]) -> String {
    let mut auto_matches: Vec<&ScreenTermMatch> =
        matches.iter().filter(|m| m.auto_replace).collect();
    if auto_matches.is_empty() {
        return text.to_string();
    }
    // Apply longest spoken spans first so multi-word phrases ("Cash OS") win before unigrams.
    auto_matches.sort_by(|a, b| {
        b.spoken.len().cmp(&a.spoken.len()).then_with(|| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    let mut out = text.to_string();
    for m in auto_matches {
        let spoken = m.spoken.trim();
        let replacement = m.screen_term.trim();
        if spoken.is_empty()
            || replacement.is_empty()
            || spoken.eq_ignore_ascii_case(replacement) && !is_distinctive_term(replacement)
        {
            continue;
        }

        let distinctive_repl = is_distinctive_term(replacement);
        if let Some(fast_out) =
            replace_phrase_whole_word_ascii(&out, spoken, replacement, distinctive_repl)
        {
            out = fast_out;
            continue;
        }

        // Unicode fallback regex for non-ASCII spoken spans.
        let parts: Vec<String> = spoken.split_whitespace().map(regex::escape).collect();
        if parts.is_empty() {
            continue;
        }
        let body = parts.join(r"\s+");
        let starts_word = spoken
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric());
        let ends_word = spoken
            .chars()
            .last()
            .is_some_and(|c| c.is_ascii_alphanumeric());
        let pattern = format!(
            "(?i){}{}{}",
            if starts_word { r"\b" } else { "" },
            body,
            if ends_word { r"\b" } else { "" }
        );
        let Ok(re) = regex::Regex::new(&pattern) else {
            continue;
        };

        let mut rebuilt = String::with_capacity(out.len());
        let mut last_end = 0usize;
        let mut changed = false;

        for mat in re.find_iter(&out) {
            rebuilt.push_str(&out[last_end..mat.start()]);
            let prefix = out[..mat.start()].trim_end();
            let at_sentence_start = prefix.is_empty() || prefix.ends_with(['.', '!', '?', '\n']);
            let matched_starts_upper = mat
                .as_str()
                .chars()
                .next()
                .is_some_and(|c| c.is_uppercase());

            if !distinctive_repl && at_sentence_start && matched_starts_upper {
                let mut chars = replacement.chars();
                if let Some(first) = chars.next() {
                    rebuilt.extend(first.to_uppercase());
                    rebuilt.push_str(chars.as_str());
                }
            } else {
                rebuilt.push_str(replacement);
            }
            last_end = mat.end();
            changed = true;
        }

        if changed {
            rebuilt.push_str(&out[last_end..]);
            out = rebuilt;
        }
    }
    out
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
    format_user_message_with_precomputed_matches(
        raw_transcript,
        context,
        previous_cleaned_tail,
        style_mode,
        None,
    )
}

/// Same as [`format_user_message_with_context_and_style`], accepting precomputed
/// [`ScreenTermMatch`]es and optional precomputed repeated active-window terms
/// so dense 48KB OCR screens are scanned only ONCE per dictation.
pub fn format_user_message_with_precomputed_matches(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
    previous_cleaned_tail: Option<&str>,
    style_mode: StyleMode,
    precomputed_matches: Option<&[ScreenTermMatch]>,
) -> String {
    format_user_message_with_precomputed_analysis(
        raw_transcript,
        context,
        previous_cleaned_tail,
        style_mode,
        precomputed_matches,
        None,
    )
}

/// Same as [`format_user_message_with_precomputed_matches`], also accepting precomputed
/// repeated active-screen terms from [`analyze_screen_context`].
pub fn format_user_message_with_precomputed_analysis(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
    previous_cleaned_tail: Option<&str>,
    style_mode: StyleMode,
    precomputed_matches: Option<&[ScreenTermMatch]>,
    precomputed_repeated_terms: Option<&[String]>,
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

            let owned_analysis;
            let (detailed_matches, repeated_terms): (&[ScreenTermMatch], Vec<String>) =
                match (precomputed_matches, precomputed_repeated_terms) {
                    (Some(m), Some(r)) => (m, r.to_vec()),
                    (Some(m), None) => (
                        m,
                        extract_repeated_active_screen_terms(raw_transcript, Some(ctx), m),
                    ),
                    (None, Some(r)) => {
                        owned_analysis = ScreenContextAnalysis {
                            matches: match_screen_terms_for_context(raw_transcript, Some(ctx)),
                            repeated_terms: r.to_vec(),
                        };
                        (
                            &owned_analysis.matches,
                            owned_analysis.repeated_terms.clone(),
                        )
                    }
                    (None, None) => {
                        owned_analysis = analyze_screen_context(raw_transcript, Some(ctx));
                        (
                            &owned_analysis.matches,
                            owned_analysis.repeated_terms.clone(),
                        )
                    }
                };
            let matched_terms: Vec<String> = detailed_matches
                .iter()
                .map(|m| m.screen_term.clone())
                .collect();

            if !detailed_matches.is_empty() {
                // Keep a single compact non-bulleted line so small 4B models never confuse
                // this with the system prompt's Personal Dictionary bullet list and never
                // regurgitate prompt headers into the dictated output.
                let formatted_pairs: Vec<String> = detailed_matches
                    .iter()
                    .map(|m| format!("{} (heard as \"{}\")", m.screen_term, m.spoken))
                    .collect();
                lines.push(format!(
                    "On-screen terms matching spoken words (use ONLY if clearly misheard in <transcript>): {}",
                    formatted_pairs.join(", ")
                ));
            }

            if !repeated_terms.is_empty() {
                // Compact non-bulleted list of non-common terms that appear multiple times in
                // the active window so the LLM can rescue gibberish or contextually nonsensical
                // words (e.g., "installed cash" -> "installed cachyos") without touching normal English.
                lines.push(format!(
                    "Repeated terms on screen (use ONLY if a word in <transcript> is gibberish or makes no sense in context and sounds like one of these): {}",
                    repeated_terms.join(", ")
                ));
            }

            if let Some(snippet) = select_relevant_screen_snippet(
                ctx.screen_context.as_deref(),
                ctx.full_screen_text.as_deref(),
                &matched_terms,
                MAX_SCREEN_CONTEXT_CHARS,
            ) {
                lines.push(format!(
                    "Visible screen text (for spelling reference only; never copy into output): {}",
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

/// Pure function/glue words that should never start or end a multi-word spoken probe
/// (prevents bigrams like "with cash" or "the tripod" from eating prepositions/articles).
const FUNCTION_STOPWORDS: &[&str] = &[
    "a", "an", "am", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his",
    "how", "i", "if", "im", "in", "into", "is", "it", "its", "just", "me", "might", "my", "no",
    "nor", "not", "of", "off", "on", "onto", "or", "our", "ours", "out", "over", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "us", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "whose", "why",
    "will", "with", "would", "yet", "you", "your", "yours", "youre", "ive", "dont", "cant", "wont",
    "isnt", "arent", "wasnt", "werent", "didnt", "doesnt", "hadnt", "hasnt", "havent", "thats",
    "whats", "whos", "wheres", "heres", "theres", "lets", "hes", "shes", "theyre", "weve", "youve",
    "theyve", "ill", "youll", "theyll", "well", "id", "youd", "theyd",
];

/// High-frequency everyday English words & common UI chrome words.
/// Plain lowercase screen occurrences of these words are skipped as standalone rescue targets
/// (so e.g. on-screen "break" never falsely overwrites spoken "broke"), while rare/domain/
/// proper/chat words ("cachy", "cachyos", "ryoku", "nixos", "wireguard", "zustand", "Tripo3D")
/// are indexed even when written completely lowercase!
const COMMON_ENGLISH_WORDS: &[&str] = &[
    "about",
    "above",
    "accept",
    "access",
    "account",
    "across",
    "action",
    "active",
    "actual",
    "actually",
    "added",
    "adding",
    "address",
    "admin",
    "after",
    "again",
    "against",
    "aggressive",
    "agree",
    "ahead",
    "alert",
    "allow",
    "almost",
    "alone",
    "along",
    "already",
    "also",
    "always",
    "among",
    "amount",
    "another",
    "answer",
    "anyone",
    "anything",
    "anyway",
    "appear",
    "apply",
    "around",
    "asked",
    "asking",
    "attach",
    "audio",
    "auto",
    "automatically",
    "available",
    "avoid",
    "away",
    "awesome",
    "back",
    "background",
    "bad",
    "balance",
    "based",
    "basic",
    "basically",
    "because",
    "become",
    "before",
    "begin",
    "behind",
    "believe",
    "below",
    "best",
    "better",
    "between",
    "big",
    "bigger",
    "biggest",
    "bit",
    "black",
    "blank",
    "block",
    "blue",
    "board",
    "body",
    "book",
    "both",
    "bottom",
    "box",
    "break",
    "breaking",
    "breaks",
    "brief",
    "bring",
    "broke",
    "broken",
    "browser",
    "build",
    "building",
    "built",
    "button",
    "buttons",
    "buy",
    "call",
    "called",
    "calling",
    "came",
    "cancel",
    "cannot",
    "card",
    "care",
    "case",
    "cash",
    "catch",
    "cause",
    "center",
    "certain",
    "chance",
    "change",
    "changed",
    "changes",
    "changing",
    "channel",
    "channels",
    "chat",
    "check",
    "checked",
    "checking",
    "choice",
    "choose",
    "class",
    "clean",
    "clear",
    "click",
    "clicked",
    "client",
    "close",
    "closed",
    "closing",
    "cloud",
    "code",
    "coding",
    "color",
    "colors",
    "come",
    "comes",
    "coming",
    "command",
    "comment",
    "comments",
    "common",
    "company",
    "compare",
    "complete",
    "computer",
    "config",
    "confirm",
    "connect",
    "consider",
    "contact",
    "content",
    "continue",
    "control",
    "cool",
    "copy",
    "correct",
    "cost",
    "count",
    "couple",
    "course",
    "cover",
    "crash",
    "create",
    "created",
    "creating",
    "credit",
    "current",
    "currently",
    "custom",
    "cut",
    "daily",
    "dark",
    "data",
    "date",
    "day",
    "days",
    "dead",
    "deal",
    "debug",
    "decide",
    "default",
    "definitely",
    "delete",
    "deleted",
    "demo",
    "depend",
    "depends",
    "deploy",
    "describe",
    "design",
    "desktop",
    "detail",
    "details",
    "device",
    "different",
    "direct",
    "disable",
    "disabled",
    "display",
    "docs",
    "doing",
    "done",
    "door",
    "double",
    "down",
    "download",
    "draft",
    "drag",
    "draw",
    "drive",
    "driver",
    "drop",
    "due",
    "during",
    "each",
    "earlier",
    "early",
    "easier",
    "easily",
    "easy",
    "edit",
    "edited",
    "editing",
    "editor",
    "effect",
    "either",
    "else",
    "email",
    "empty",
    "enable",
    "enabled",
    "end",
    "ends",
    "energy",
    "engine",
    "enough",
    "enter",
    "entire",
    "entry",
    "equal",
    "error",
    "errors",
    "especially",
    "even",
    "evening",
    "event",
    "events",
    "ever",
    "every",
    "everyone",
    "everything",
    "exact",
    "exactly",
    "example",
    "examples",
    "except",
    "exist",
    "exists",
    "exit",
    "expect",
    "experience",
    "explain",
    "export",
    "extra",
    "face",
    "fact",
    "fail",
    "failed",
    "failing",
    "fair",
    "fall",
    "false",
    "family",
    "far",
    "fast",
    "faster",
    "fastest",
    "favorite",
    "feature",
    "features",
    "feedback",
    "feel",
    "feeling",
    "feels",
    "fell",
    "felt",
    "fetch",
    "few",
    "field",
    "fields",
    "figure",
    "file",
    "files",
    "fill",
    "filter",
    "final",
    "finally",
    "find",
    "finding",
    "fine",
    "finish",
    "finished",
    "fire",
    "first",
    "fit",
    "five",
    "fix",
    "fixed",
    "fixes",
    "fixing",
    "flag",
    "flags",
    "flow",
    "focus",
    "folder",
    "follow",
    "following",
    "font",
    "food",
    "force",
    "forget",
    "forgot",
    "form",
    "format",
    "forward",
    "found",
    "four",
    "frame",
    "free",
    "fresh",
    "friday",
    "friend",
    "friends",
    "front",
    "full",
    "fully",
    "fun",
    "function",
    "future",
    "game",
    "games",
    "gaming",
    "gave",
    "general",
    "generate",
    "get",
    "gets",
    "getting",
    "give",
    "given",
    "gives",
    "giving",
    "glad",
    "global",
    "goes",
    "going",
    "gone",
    "good",
    "google",
    "got",
    "gotta",
    "gotten",
    "grab",
    "great",
    "green",
    "grid",
    "group",
    "groups",
    "grow",
    "guess",
    "guide",
    "guy",
    "guys",
    "half",
    "hand",
    "handle",
    "happen",
    "happened",
    "happening",
    "happens",
    "happy",
    "hard",
    "harder",
    "hardware",
    "hate",
    "having",
    "head",
    "header",
    "health",
    "hear",
    "heard",
    "heart",
    "heavy",
    "height",
    "held",
    "hello",
    "help",
    "helped",
    "helpful",
    "helping",
    "here",
    "hey",
    "hide",
    "high",
    "higher",
    "highlight",
    "history",
    "hit",
    "hold",
    "holding",
    "home",
    "honest",
    "honestly",
    "hope",
    "hopefully",
    "host",
    "hot",
    "hotkey",
    "hour",
    "hours",
    "house",
    "however",
    "huge",
    "human",
    "hundred",
    "icon",
    "idea",
    "ideas",
    "ignore",
    "image",
    "images",
    "immediately",
    "import",
    "important",
    "improve",
    "include",
    "included",
    "including",
    "index",
    "info",
    "information",
    "input",
    "insert",
    "inside",
    "install",
    "installed",
    "installing",
    "instance",
    "instead",
    "interface",
    "internal",
    "internet",
    "invite",
    "issue",
    "issues",
    "item",
    "items",
    "itself",
    "job",
    "join",
    "joined",
    "jump",
    "keep",
    "keeping",
    "keeps",
    "kept",
    "key",
    "keyboard",
    "keys",
    "kill",
    "kind",
    "kinda",
    "knew",
    "know",
    "knowing",
    "known",
    "knows",
    "label",
    "lack",
    "land",
    "language",
    "large",
    "larger",
    "last",
    "late",
    "later",
    "latest",
    "launch",
    "layer",
    "layout",
    "lead",
    "learn",
    "least",
    "leave",
    "leaving",
    "left",
    "length",
    "less",
    "let",
    "lets",
    "letter",
    "level",
    "library",
    "license",
    "life",
    "light",
    "like",
    "liked",
    "likely",
    "limit",
    "limits",
    "line",
    "lines",
    "link",
    "links",
    "list",
    "listen",
    "little",
    "live",
    "load",
    "loaded",
    "loading",
    "local",
    "locally",
    "location",
    "lock",
    "log",
    "logged",
    "login",
    "logs",
    "long",
    "longer",
    "look",
    "looked",
    "looking",
    "looks",
    "loop",
    "lose",
    "loss",
    "lost",
    "lot",
    "lots",
    "loud",
    "love",
    "loved",
    "low",
    "lower",
    "luck",
    "lunch",
    "machine",
    "made",
    "mail",
    "main",
    "mainly",
    "major",
    "make",
    "makes",
    "making",
    "manage",
    "manager",
    "manual",
    "many",
    "map",
    "mark",
    "market",
    "match",
    "matches",
    "matching",
    "matter",
    "max",
    "maybe",
    "mean",
    "meaning",
    "means",
    "meant",
    "media",
    "meet",
    "meeting",
    "member",
    "members",
    "memory",
    "mention",
    "menu",
    "message",
    "messages",
    "method",
    "middle",
    "million",
    "min",
    "mind",
    "mine",
    "mini",
    "minimal",
    "minute",
    "minutes",
    "miss",
    "missed",
    "missing",
    "mistake",
    "mix",
    "mobile",
    "mode",
    "model",
    "models",
    "modern",
    "modify",
    "moment",
    "monday",
    "money",
    "monitor",
    "month",
    "months",
    "more",
    "morning",
    "most",
    "mostly",
    "mouse",
    "move",
    "moved",
    "moving",
    "much",
    "multi",
    "multiple",
    "music",
    "must",
    "mute",
    "name",
    "named",
    "names",
    "native",
    "natural",
    "near",
    "nearly",
    "necessary",
    "need",
    "needed",
    "needs",
    "neither",
    "network",
    "never",
    "new",
    "newer",
    "newest",
    "news",
    "next",
    "nice",
    "night",
    "nine",
    "nobody",
    "noise",
    "none",
    "normal",
    "normally",
    "note",
    "notes",
    "nothing",
    "notice",
    "notify",
    "now",
    "number",
    "numbers",
    "object",
    "obviously",
    "off",
    "offer",
    "office",
    "offline",
    "often",
    "okay",
    "old",
    "older",
    "once",
    "one",
    "ones",
    "online",
    "only",
    "open",
    "opened",
    "opening",
    "opens",
    "option",
    "options",
    "order",
    "original",
    "other",
    "others",
    "otherwise",
    "outside",
    "overall",
    "overlaid",
    "overlay",
    "own",
    "owner",
    "pack",
    "package",
    "packages",
    "page",
    "pages",
    "paid",
    "pair",
    "panel",
    "paper",
    "parent",
    "part",
    "parts",
    "party",
    "pass",
    "passed",
    "passing",
    "password",
    "past",
    "paste",
    "patch",
    "path",
    "paths",
    "pattern",
    "pause",
    "pay",
    "paying",
    "payment",
    "people",
    "per",
    "percent",
    "perfect",
    "perform",
    "performance",
    "perhaps",
    "period",
    "permission",
    "person",
    "personal",
    "phone",
    "photo",
    "phrase",
    "pick",
    "picked",
    "picture",
    "piece",
    "pin",
    "ping",
    "place",
    "plan",
    "platform",
    "play",
    "played",
    "player",
    "playing",
    "please",
    "plugin",
    "plus",
    "point",
    "points",
    "policy",
    "pop",
    "popup",
    "port",
    "position",
    "possible",
    "post",
    "posted",
    "posting",
    "posts",
    "power",
    "practice",
    "prefer",
    "prefix",
    "present",
    "press",
    "pressed",
    "pressing",
    "pretty",
    "prevent",
    "preview",
    "previous",
    "price",
    "pricing",
    "primary",
    "print",
    "private",
    "privacy",
    "probably",
    "problem",
    "problems",
    "process",
    "processing",
    "product",
    "profile",
    "program",
    "progress",
    "project",
    "projects",
    "prompt",
    "prompts",
    "pronounce",
    "pronunciation",
    "proper",
    "properly",
    "protect",
    "provide",
    "provider",
    "public",
    "publish",
    "published",
    "publishing",
    "pull",
    "push",
    "pushed",
    "put",
    "putting",
    "quality",
    "query",
    "question",
    "questions",
    "queue",
    "quick",
    "quickly",
    "quiet",
    "quit",
    "quite",
    "quote",
    "radio",
    "raise",
    "ran",
    "random",
    "range",
    "rate",
    "rather",
    "raw",
    "reach",
    "read",
    "reading",
    "ready",
    "real",
    "really",
    "reason",
    "receive",
    "recent",
    "recently",
    "recommend",
    "record",
    "recording",
    "red",
    "reduce",
    "reference",
    "refresh",
    "region",
    "register",
    "regular",
    "related",
    "release",
    "releases",
    "reload",
    "remain",
    "remember",
    "remote",
    "remove",
    "removed",
    "rename",
    "render",
    "repeat",
    "replace",
    "replaced",
    "replacement",
    "replied",
    "reply",
    "replying",
    "report",
    "repo",
    "repository",
    "repositories",
    "request",
    "require",
    "required",
    "requires",
    "research",
    "reset",
    "resize",
    "resolve",
    "resource",
    "respect",
    "respond",
    "response",
    "rest",
    "restart",
    "restore",
    "result",
    "results",
    "resume",
    "retry",
    "return",
    "returned",
    "returns",
    "review",
    "rewrite",
    "rich",
    "right",
    "ring",
    "role",
    "roles",
    "roll",
    "room",
    "root",
    "rough",
    "round",
    "route",
    "row",
    "rows",
    "rule",
    "rules",
    "run",
    "running",
    "runs",
    "runtime",
    "safe",
    "safely",
    "said",
    "same",
    "sample",
    "samples",
    "saturday",
    "save",
    "saved",
    "saving",
    "saw",
    "say",
    "saying",
    "says",
    "scale",
    "scan",
    "scene",
    "schedule",
    "schema",
    "school",
    "scope",
    "score",
    "screen",
    "screenshot",
    "script",
    "scroll",
    "search",
    "searching",
    "second",
    "seconds",
    "secret",
    "section",
    "secure",
    "security",
    "see",
    "seeing",
    "seem",
    "seems",
    "seen",
    "select",
    "selected",
    "selection",
    "self",
    "sell",
    "send",
    "sending",
    "sense",
    "sent",
    "sentence",
    "separate",
    "series",
    "serious",
    "serve",
    "server",
    "servers",
    "service",
    "services",
    "session",
    "set",
    "sets",
    "setting",
    "settings",
    "setup",
    "seven",
    "several",
    "shape",
    "share",
    "shared",
    "sharing",
    "sheet",
    "shell",
    "shift",
    "ship",
    "short",
    "shortcut",
    "shortcuts",
    "shorter",
    "shot",
    "show",
    "showed",
    "showing",
    "shown",
    "shows",
    "shut",
    "shutdown",
    "side",
    "sidebar",
    "sign",
    "signal",
    "signed",
    "silent",
    "similar",
    "simple",
    "simply",
    "since",
    "single",
    "site",
    "six",
    "size",
    "sizes",
    "skip",
    "skipped",
    "sleep",
    "slice",
    "slide",
    "slight",
    "slightly",
    "slow",
    "slower",
    "small",
    "smaller",
    "smart",
    "smooth",
    "snap",
    "snapshot",
    "snapshots",
    "snippet",
    "snippets",
    "software",
    "solid",
    "solve",
    "somebody",
    "somehow",
    "someone",
    "something",
    "sometimes",
    "somewhat",
    "somewhere",
    "soon",
    "sorry",
    "sort",
    "sorted",
    "sound",
    "sounds",
    "source",
    "sources",
    "space",
    "spaces",
    "speak",
    "speaker",
    "speaking",
    "special",
    "specific",
    "speech",
    "speed",
    "spell",
    "spelling",
    "spend",
    "spent",
    "split",
    "spoke",
    "spoken",
    "spot",
    "stable",
    "stack",
    "stage",
    "stand",
    "standard",
    "star",
    "start",
    "started",
    "starting",
    "starts",
    "state",
    "static",
    "status",
    "stay",
    "step",
    "steps",
    "stick",
    "still",
    "stock",
    "stop",
    "stopped",
    "stopping",
    "storage",
    "store",
    "stored",
    "story",
    "straight",
    "stream",
    "streaming",
    "strict",
    "string",
    "strip",
    "strong",
    "structure",
    "stuck",
    "studio",
    "study",
    "stuff",
    "style",
    "styles",
    "subject",
    "submit",
    "success",
    "suddenly",
    "suggest",
    "suggestion",
    "suggestions",
    "summary",
    "summer",
    "sunday",
    "super",
    "support",
    "supported",
    "supports",
    "sure",
    "surface",
    "swap",
    "switch",
    "switched",
    "switching",
    "symbol",
    "sync",
    "system",
    "systems",
    "tab",
    "table",
    "tabs",
    "tag",
    "tags",
    "tail",
    "take",
    "taken",
    "takes",
    "taking",
    "talk",
    "talked",
    "talking",
    "talks",
    "tap",
    "target",
    "targets",
    "task",
    "tasks",
    "team",
    "tech",
    "technical",
    "tell",
    "telling",
    "tells",
    "temp",
    "template",
    "temporary",
    "ten",
    "tend",
    "term",
    "terminal",
    "terms",
    "test",
    "tested",
    "testing",
    "tests",
    "text",
    "thank",
    "thanks",
    "theme",
    "thing",
    "things",
    "think",
    "thinking",
    "thinks",
    "third",
    "though",
    "thought",
    "thousand",
    "thread",
    "threads",
    "three",
    "throw",
    "thursday",
    "thus",
    "ticket",
    "tickets",
    "tier",
    "tight",
    "time",
    "timeout",
    "timer",
    "times",
    "tiny",
    "tip",
    "title",
    "titles",
    "today",
    "together",
    "toggle",
    "token",
    "tokens",
    "told",
    "tomorrow",
    "tone",
    "tonight",
    "tool",
    "tools",
    "top",
    "topic",
    "total",
    "totally",
    "touch",
    "toward",
    "track",
    "trade",
    "traffic",
    "train",
    "transfer",
    "transform",
    "tray",
    "treat",
    "tree",
    "trend",
    "tried",
    "trigger",
    "trim",
    "trip",
    "trouble",
    "true",
    "truly",
    "trust",
    "try",
    "trying",
    "tuesday",
    "tune",
    "turn",
    "turned",
    "turning",
    "turns",
    "twice",
    "two",
    "type",
    "typed",
    "types",
    "typical",
    "typing",
    "unable",
    "understand",
    "undo",
    "unit",
    "units",
    "unknown",
    "unless",
    "unlike",
    "unlock",
    "unmute",
    "unread",
    "unsigned",
    "update",
    "updated",
    "updates",
    "updating",
    "upgrade",
    "upload",
    "uploaded",
    "upper",
    "usage",
    "use",
    "used",
    "useful",
    "user",
    "username",
    "users",
    "uses",
    "using",
    "usual",
    "usually",
    "utilize",
    "valid",
    "value",
    "values",
    "vanilla",
    "variable",
    "various",
    "verify",
    "version",
    "versions",
    "versus",
    "via",
    "video",
    "view",
    "viewing",
    "views",
    "virtual",
    "visible",
    "visit",
    "visual",
    "voice",
    "volume",
    "wait",
    "waited",
    "waiting",
    "wake",
    "walk",
    "wall",
    "wanna",
    "want",
    "wanted",
    "wanting",
    "wants",
    "warm",
    "warn",
    "warning",
    "watch",
    "water",
    "way",
    "ways",
    "weak",
    "web",
    "website",
    "wednesday",
    "week",
    "weekend",
    "weeks",
    "weight",
    "weird",
    "welcome",
    "well",
    "went",
    "west",
    "whatever",
    "whenever",
    "wherever",
    "whether",
    "white",
    "whole",
    "wide",
    "width",
    "window",
    "windows",
    "winter",
    "wire",
    "wish",
    "within",
    "without",
    "woman",
    "won",
    "wonder",
    "word",
    "words",
    "work",
    "worked",
    "worker",
    "workflow",
    "workflows",
    "working",
    "workload",
    "workloads",
    "works",
    "workspace",
    "world",
    "worry",
    "worse",
    "worst",
    "worth",
    "wrap",
    "write",
    "writer",
    "writing",
    "written",
    "wrong",
    "wrote",
    "yeah",
    "year",
    "years",
    "yellow",
    "yep",
    "yes",
    "yesterday",
    "young",
    "zero",
    "zone",
];

static FUNCTION_STOPWORD_SET: Lazy<HashSet<&'static str>> =
    Lazy::new(|| FUNCTION_STOPWORDS.iter().copied().collect());

static COMMON_ENGLISH_WORD_SET: Lazy<HashSet<&'static str>> =
    Lazy::new(|| COMMON_ENGLISH_WORDS.iter().copied().collect());

static REPEATED_SCREEN_NOISE_SET: Lazy<HashSet<&'static str>> =
    Lazy::new(|| REPEATED_SCREEN_NOISE.iter().copied().collect());

/// Stack-allocated ASCII lowercase helper for hot corpus loops (zero heap allocations
/// for tokens up to 64 bytes).
#[inline]
fn to_ascii_lower_stack<'a>(s: &str, buf: &'a mut [u8; 64]) -> Option<&'a str> {
    let bytes = s.as_bytes();
    if bytes.len() > buf.len() || !s.is_ascii() {
        return None;
    }
    for (dst, &src) in buf[..bytes.len()].iter_mut().zip(bytes.iter()) {
        *dst = src.to_ascii_lowercase();
    }
    // SAFETY: all bytes are valid ASCII.
    Some(unsafe { std::str::from_utf8_unchecked(&buf[..bytes.len()]) })
}

#[inline]
fn is_function_stopword(lower: &str) -> bool {
    FUNCTION_STOPWORD_SET.contains(lower)
}

#[inline]
fn is_common_english_word(lower: &str) -> bool {
    if FUNCTION_STOPWORD_SET.contains(lower) || COMMON_ENGLISH_WORD_SET.contains(lower) {
        return true;
    }
    // Lightweight inflection check for regular English plurals, past/participle, and adverbs
    // (e.g. "builds", "clearly", "attaches", "causing", "randomly", "screenshots") without
    // ever matching domain/brand names like "cachy", "cachyos", "ryoku", "nixos", or "zustand".
    let bytes = lower.as_bytes();
    if bytes.len() >= 5 && bytes.len() <= 63 && lower.is_ascii() {
        let mut stack_buf = [0u8; 64];
        if let Some(stem) = lower.strip_suffix("ies") {
            let sb = stem.as_bytes();
            stack_buf[..sb.len()].copy_from_slice(sb);
            stack_buf[sb.len()] = b'y';
            // SAFETY: ASCII bytes.
            let y_form = unsafe { std::str::from_utf8_unchecked(&stack_buf[..=sb.len()]) };
            if COMMON_ENGLISH_WORD_SET.contains(y_form) {
                return true;
            }
        }
        for suffix in ["ing", "ed", "es", "ly", "er", "s", "d"] {
            if let Some(stem) = lower.strip_suffix(suffix) {
                if stem.len() >= 4 && COMMON_ENGLISH_WORD_SET.contains(stem) {
                    return true;
                }
                if matches!(suffix, "ing" | "ed" | "er") && stem.len() >= 3 {
                    let sb = stem.as_bytes();
                    stack_buf[..sb.len()].copy_from_slice(sb);
                    stack_buf[sb.len()] = b'e';
                    // SAFETY: ASCII bytes.
                    let e_form = unsafe { std::str::from_utf8_unchecked(&stack_buf[..=sb.len()]) };
                    if COMMON_ENGLISH_WORD_SET.contains(e_form) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[inline]
fn spoken_digit_word_to_byte(word: &[u8]) -> Option<u8> {
    match word {
        b"zero" => Some(b'0'),
        b"one" => Some(b'1'),
        b"two" => Some(b'2'),
        b"three" => Some(b'3'),
        b"four" => Some(b'4'),
        b"five" => Some(b'5'),
        b"six" => Some(b'6'),
        b"seven" => Some(b'7'),
        b"eight" => Some(b'8'),
        b"nine" => Some(b'9'),
        _ => None,
    }
}

/// Normalize text into ASCII lowercase alphanumerics with per-word spoken digits
/// converted (`"jama three"` -> `"jama3"`, `"phone"` -> `"phone"`) and leet-speak
/// `'0'` between letters mapped to `'o'` (`"Neur0map"` -> `"neuromap"`).
/// Single-pass zero-intermediate-allocation implementation.
fn normalize_for_matching(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut stack_word = [0u8; 64];
    let mut i = 0usize;

    while i < bytes.len() {
        while i < bytes.len() && !bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let wlen = i - start;
        if wlen == 0 {
            continue;
        }

        // Fast stack path for words <= 64 bytes (99.99% of tokens).
        let word_slice: &[u8] = if wlen <= stack_word.len() {
            for (dst, &src) in stack_word[..wlen].iter_mut().zip(&bytes[start..i]) {
                *dst = src.to_ascii_lowercase();
            }
            &stack_word[..wlen]
        } else {
            // Rare ultra-long alphanumeric token fallback.
            let lower_owned = input[start..i].to_ascii_lowercase().replace("three", "3");
            let lb = lower_owned.as_bytes();
            for j in 0..lb.len() {
                if lb[j] == b'0'
                    && j > 0
                    && j + 1 < lb.len()
                    && lb[j - 1].is_ascii_alphabetic()
                    && lb[j + 1].is_ascii_alphabetic()
                {
                    out.push('o');
                } else {
                    out.push(lb[j] as char);
                }
            }
            continue;
        };

        if let Some(d) = spoken_digit_word_to_byte(word_slice) {
            out.push(d as char);
            continue;
        }

        // Single-pass emit: replace embedded "three" -> '3' and leet '0' between letters -> 'o'.
        let mut j = 0usize;
        while j < word_slice.len() {
            if j + 5 <= word_slice.len() && &word_slice[j..j + 5] == b"three" {
                out.push('3');
                j += 5;
                continue;
            }
            let b = word_slice[j];
            if b == b'0'
                && j > 0
                && j + 1 < word_slice.len()
                && word_slice[j - 1].is_ascii_alphabetic()
                && word_slice[j + 1].is_ascii_alphabetic()
            {
                out.push('o');
            } else {
                out.push(b as char);
            }
            j += 1;
        }
    }
    out
}

/// Single-pass stack-buffered phonetic transducer from an already-normalized ASCII
/// string (`<= 64` bytes). Returns `None` only for rare tokens longer than 64 bytes.
fn phonetic_key_from_norm_buf<'a>(lower: &str, buf: &'a mut [u8; 64]) -> Option<&'a str> {
    let bytes = lower.as_bytes();
    if bytes.is_empty() {
        return Some("");
    }
    if bytes.len() > 48 || !lower.is_ascii() {
        return None;
    }

    let mut out_len = 0usize;
    let mut prev: u8 = 0;

    let mut emit = |b: u8| {
        if out_len == 0 {
            buf[0] = b;
            out_len = 1;
            prev = b;
            return;
        }
        let is_vowel = matches!(b, b'a' | b'e' | b'i' | b'o' | b'u');
        if is_vowel || b == b'h' {
            return;
        }
        if prev != b && out_len < buf.len() {
            buf[out_len] = b;
            out_len += 1;
            prev = b;
        }
    };

    let mut i = 0usize;
    let len = bytes.len();
    while i < len {
        let b = bytes[i];
        let next = if i + 1 < len { bytes[i + 1] } else { 0 };
        let next2 = if i + 2 < len { bytes[i + 2] } else { 0 };
        match b {
            b't' if next == b'c' && next2 == b'h' => {
                emit(b'X');
                i += 3;
            }
            b's' if next == b'h' => {
                emit(b'X');
                i += 2;
            }
            b'c' if next == b'h' => {
                emit(b'X');
                i += 2;
            }
            b'p' if next == b'h' => {
                emit(b'f');
                i += 2;
            }
            b'w' if next == b'h' => {
                emit(b'v');
                i += 2;
            }
            b'w' if next == b'r' => {
                emit(b'r');
                i += 2;
            }
            b'w' => {
                emit(b'v');
                i += 1;
            }
            b'k' if next == b'n' => {
                emit(b'n');
                i += 2;
            }
            b'g' if next == b'n' => {
                emit(b'n');
                i += 2;
            }
            b'g' if next == b'h' => {
                i += 2;
            }
            b'c' if next == b'k' => {
                emit(b'k');
                i += 2;
            }
            b'q' if next == b'u' => {
                emit(b'k');
                i += 2;
            }
            b'q' => {
                emit(b'k');
                i += 1;
            }
            b'd' if next == b'g' && next2 != b'h' => {
                emit(b'g');
                i += 2;
            }
            b'x' => {
                emit(b'k');
                emit(b's');
                i += 1;
            }
            b'c' if matches!(next, b'e' | b'i' | b'y') => {
                emit(b's');
                i += 1;
            }
            b'c' => {
                emit(b'k');
                i += 1;
            }
            b'j' => {
                emit(b'g');
                i += 1;
            }
            b'z' => {
                emit(b's');
                i += 1;
            }
            b'y' => {
                emit(b'i');
                i += 1;
            }
            other => {
                emit(other);
                i += 1;
            }
        }
    }
    // SAFETY: all emitted bytes are ASCII.
    Some(unsafe { std::str::from_utf8_unchecked(&buf[..out_len]) })
}

/// Stack-buffered voiced-class key collapse (`d->t`, `b->p`, `g->k`, `v->f`).
#[inline]
fn voiced_class_key_buf<'a>(phon: &str, buf: &'a mut [u8; 64]) -> Option<&'a str> {
    let bytes = phon.as_bytes();
    if bytes.len() > buf.len() || !phon.is_ascii() {
        return None;
    }
    let mut out_len = 0usize;
    let mut prev: u8 = 0;
    for &b in bytes {
        let mapped = match b {
            b'd' => b't',
            b'b' => b'p',
            b'g' => b'k',
            b'v' => b'f',
            other => other,
        };
        if out_len == 0 || prev != mapped {
            buf[out_len] = mapped;
            out_len += 1;
            prev = mapped;
        }
    }
    // SAFETY: ASCII bytes.
    Some(unsafe { std::str::from_utf8_unchecked(&buf[..out_len]) })
}

/// Single-pass zero-intermediate-allocation phonetic transducer from an already-normalized
/// lowercase ASCII alphanumeric string. Produces identical skeletons to the multi-replace
/// English digraph rules while eliminating 22 intermediate heap allocations per token.
fn phonetic_key_from_norm(lower: &str) -> String {
    let bytes = lower.as_bytes();
    if bytes.is_empty() {
        return String::new();
    }

    let mut out = String::with_capacity(bytes.len());
    let mut emitted_any = false;
    let mut prev: u8 = 0;

    let mut emit = |b: u8| {
        let is_vowel = matches!(b, b'a' | b'e' | b'i' | b'o' | b'u');
        if !emitted_any {
            emitted_any = true;
            out.push(b as char);
            prev = b;
            return;
        }
        if is_vowel || b == b'h' {
            return;
        }
        if prev != b {
            out.push(b as char);
            prev = b;
        }
    };

    let mut i = 0usize;
    let len = bytes.len();
    while i < len {
        let b = bytes[i];
        let next = if i + 1 < len { bytes[i + 1] } else { 0 };
        let next2 = if i + 2 < len { bytes[i + 2] } else { 0 };
        match b {
            b't' if next == b'c' && next2 == b'h' => {
                emit(b'X');
                i += 3;
            }
            b's' if next == b'h' => {
                emit(b'X');
                i += 2;
            }
            b'c' if next == b'h' => {
                emit(b'X');
                i += 2;
            }
            b'p' if next == b'h' => {
                emit(b'f');
                i += 2;
            }
            b'w' if next == b'h' => {
                emit(b'v');
                i += 2;
            }
            b'w' if next == b'r' => {
                emit(b'r');
                i += 2;
            }
            b'w' => {
                emit(b'v');
                i += 1;
            }
            b'k' if next == b'n' => {
                emit(b'n');
                i += 2;
            }
            b'g' if next == b'n' => {
                emit(b'n');
                i += 2;
            }
            b'g' if next == b'h' => {
                // Silent "gh" dropped cleanly before position-0 vowel retention.
                i += 2;
            }
            b'c' if next == b'k' => {
                emit(b'k');
                i += 2;
            }
            b'q' if next == b'u' => {
                emit(b'k');
                i += 2;
            }
            b'q' => {
                emit(b'k');
                i += 1;
            }
            b'd' if next == b'g' && next2 != b'h' => {
                emit(b'g');
                i += 2;
            }
            b'x' => {
                emit(b'k');
                emit(b's');
                i += 1;
            }
            b'c' if matches!(next, b'e' | b'i' | b'y') => {
                emit(b's');
                i += 1;
            }
            b'c' => {
                emit(b'k');
                i += 1;
            }
            b'j' => {
                emit(b'g');
                i += 1;
            }
            b'z' => {
                emit(b's');
                i += 1;
            }
            b'y' => {
                emit(b'i');
                i += 1;
            }
            other => {
                emit(other);
                i += 1;
            }
        }
    }
    out
}

/// Normalize a token into an English phonetic consonant skeleton so ASR homophones
/// and phonetic slips (e.g. `"cash os"` <-> `"cachy os"`/`"cachyos"`, `"jama three"`
/// <-> `"Gemma 3"`, `"tripod"` <-> `"Tripo3D"`, `"kaylith"` <-> `"Kaelith"`,
/// `"cube ctl"` <-> `"kubectl"`, `"roku"` <-> `"ryoku"`) match reliably.
pub fn phonetic_key(input: &str) -> String {
    let lower = normalize_for_matching(input);
    phonetic_key_from_norm(&lower)
}

/// 32-bit presence bitmask over ASCII letters (`a..=z` -> bits 0..25) and digits (`0..=9` -> bits 26..31).
#[inline]
fn ascii_char_mask(norm: &str) -> u32 {
    let mut mask = 0u32;
    for &b in norm.as_bytes() {
        if b.is_ascii_lowercase() {
            mask |= 1u32 << (b - b'a');
        } else if b.is_ascii_digit() {
            mask |= 1u32 << (26 + ((b - b'0') % 6));
        }
    }
    mask
}

/// Zero-allocation stack-buffered normalized Levenshtein similarity for short ASCII strings.
#[inline]
fn fast_normalized_levenshtein(a: &str, b: &str) -> f64 {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let m = ab.len();
    let n = bb.len();
    if m == 0 && n == 0 {
        return 1.0;
    }
    if m == 0 || n == 0 {
        return 0.0;
    }
    if ab == bb {
        return 1.0;
    }
    if m > 63 || n > 63 || !a.is_ascii() || !b.is_ascii() {
        return strsim::normalized_levenshtein(a, b);
    }

    let mut prev = [0usize; 64];
    let mut curr = [0usize; 64];
    for j in 0..=n {
        prev[j] = j;
    }
    for i in 1..=m {
        curr[0] = i;
        let ai = ab[i - 1];
        for j in 1..=n {
            let cost = usize::from(ai != bb[j - 1]);
            let del = prev[j] + 1;
            let ins = curr[j - 1] + 1;
            let sub = prev[j - 1] + cost;
            curr[j] = del.min(ins).min(sub);
        }
        prev[..=n].copy_from_slice(&curr[..=n]);
    }
    1.0 - (prev[n] as f64 / m.max(n) as f64)
}

/// Zero-allocation stack-buffered Jaro-Winkler similarity matching `strsim::jaro_winkler`
/// for short ASCII strings (`<= 64` bytes).
#[inline]
fn fast_jaro_winkler(a: &str, b: &str) -> f64 {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let m = ab.len();
    let n = bb.len();
    if m == 0 && n == 0 {
        return 1.0;
    }
    if m == 0 || n == 0 {
        return 0.0;
    }
    if ab == bb {
        return 1.0;
    }
    if m > 64 || n > 64 || !a.is_ascii() || !b.is_ascii() {
        return strsim::jaro_winkler(a, b);
    }

    let search_range = (m.max(n) / 2).saturating_sub(1);
    let mut a_matched = [false; 64];
    let mut b_matched = [false; 64];
    let mut matches = 0usize;

    for i in 0..m {
        let start = i.saturating_sub(search_range);
        let end = (i + search_range + 1).min(n);
        let ai = ab[i];
        for j in start..end {
            if !b_matched[j] && ai == bb[j] {
                a_matched[i] = true;
                b_matched[j] = true;
                matches += 1;
                break;
            }
        }
    }

    if matches == 0 {
        return 0.0;
    }

    let mut half_transpositions = 0usize;
    let mut k = 0usize;
    for i in 0..m {
        if a_matched[i] {
            while !b_matched[k] {
                k += 1;
            }
            if ab[i] != bb[k] {
                half_transpositions += 1;
            }
            k += 1;
        }
    }

    let mf = matches as f64;
    let jaro =
        (mf / m as f64 + mf / n as f64 + (mf - (half_transpositions as f64 / 2.0)) / mf) / 3.0;
    if jaro > 0.7 {
        let max_prefix = m.min(n).min(4);
        let mut prefix = 0usize;
        while prefix < max_prefix && ab[prefix] == bb[prefix] {
            prefix += 1;
        }
        (jaro + 0.1 * prefix as f64 * (1.0 - jaro)).min(1.0)
    } else {
        jaro
    }
}

/// Collapse voiced/unvoiced English consonant twins (`d->t`, `b->p`, `g->k`, `v->f`)
/// on top of [`phonetic_key`] so slips like `"wire card"` <-> `"wireguard"`,
/// `"curb bros"` <-> `"kerberos"`, and `"sub a base"` <-> `"supabase"` match cleanly.
fn voiced_class_key(phon: &str) -> String {
    let mut out = String::with_capacity(phon.len());
    let mut prev: Option<char> = None;
    for ch in phon.chars() {
        let mapped = match ch {
            'd' => 't',
            'b' => 'p',
            'g' => 'k',
            'v' => 'f',
            other => other,
        };
        if prev != Some(mapped) {
            out.push(mapped);
            prev = Some(mapped);
        }
    }
    out
}

/// Unify initial vowels (`a/e/i/o/u` -> `'V'`) on top of [`voiced_class_key`] so
/// vowel-initial ASR mishearings (`"alixer"` <-> `"elixir"`, `"amarchy"` <-> `"omarchy"`,
/// `"obuntu"` <-> `"ubuntu"`) share an identical pronunciation skeleton.
fn pronunciation_key(voiced: &str) -> String {
    let mut chars = voiced.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(voiced.len());
    if matches!(first, 'a' | 'e' | 'i' | 'o' | 'u') {
        out.push('V');
    } else {
        out.push(first);
    }
    out.push_str(chars.as_str());
    out
}

/// True when two pronunciation skeletons have compatible starting sounds for relaxed
/// repeated-screen-term gibberish rescue (allows vowel-initial slips, silent/dropped
/// leading `h` or unstressed vowel, hard/soft `ch`/`k`/`s`, and labial `f`/`p`).
fn pronunciation_starts_compatible(a_pron: &str, b_pron: &str) -> bool {
    let mut a_chars = a_pron.chars();
    let mut b_chars = b_pron.chars();
    let (Some(a0), Some(b0)) = (a_chars.next(), b_chars.next()) else {
        return false;
    };
    if a0 == b0 {
        return true;
    }
    if matches!(
        (a0, b0),
        ('V', 'h') | ('h', 'V') | ('X', 'k') | ('k', 'X') | ('X', 's') | ('s', 'X')
    ) {
        return true;
    }
    if matches!((a0, b0), ('f', 'p') | ('p', 'f')) && a_pron.len() >= 3 && b_pron.len() >= 3 {
        return true;
    }
    // Dropped leading unstressed vowel or 'h' (e.g. "alacritty" <-> "lacrity", "helix" <-> "elix").
    if matches!(a0, 'V' | 'h') && a_chars.next() == Some(b0) {
        return true;
    }
    if matches!(b0, 'V' | 'h') && b_chars.next() == Some(a0) {
        return true;
    }
    false
}

/// Weighted phonetic edit similarity in `[0.0, 1.0]` over short [`pronunciation_key`]
/// skeletons. Zero-allocation stack-buffered DP over ASCII bytes.
fn weighted_phonetic_similarity(a: &str, b: &str) -> f64 {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let m = ab.len().min(63);
    let n = bb.len().min(63);
    if m == 0 || n == 0 {
        return 0.0;
    }
    if ab[..m] == bb[..n] {
        return 1.0;
    }
    let ab = &ab[..m];
    let bb = &bb[..n];

    #[inline]
    fn sub_cost(ca: u8, cb: u8) -> f64 {
        if ca == cb {
            return 0.0;
        }
        match (ca, cb) {
            (b'V', b'h') | (b'h', b'V') => 0.25,
            (b'X', b'k')
            | (b'k', b'X')
            | (b'X', b's')
            | (b's', b'X')
            | (b'm', b'n')
            | (b'n', b'm') => 0.35,
            (b'f', b'p') | (b'p', b'f') | (b'l', b'r') | (b'r', b'l') => 0.45,
            _ => 1.0,
        }
    }

    #[inline]
    fn del_cost(chars: &[u8], idx: usize) -> f64 {
        let ch = chars[idx];
        if idx == 0 && matches!(ch, b'V' | b'h') {
            return 0.35;
        }
        if ch == b'X' {
            let prev_ks = idx > 0 && matches!(chars[idx - 1], b'k' | b's');
            let next_ks = idx + 1 < chars.len() && matches!(chars[idx + 1], b'k' | b's');
            if prev_ks || next_ks {
                return 0.40;
            }
        }
        if idx + 1 == chars.len() && chars.len() >= 3 && matches!(ch, b's' | b't' | b'n') {
            return 0.55;
        }
        1.0
    }

    let mut prev = [0.0_f64; 64];
    let mut curr = [0.0_f64; 64];
    for j in 1..=n {
        prev[j] = prev[j - 1] + del_cost(bb, j - 1);
    }
    for i in 1..=m {
        let dc_a = del_cost(ab, i - 1);
        curr[0] = prev[0] + dc_a;
        let ai = ab[i - 1];
        for j in 1..=n {
            let cost_sub = prev[j - 1] + sub_cost(ai, bb[j - 1]);
            let cost_del = prev[j] + dc_a;
            let cost_ins = curr[j - 1] + del_cost(bb, j - 1);
            curr[j] = cost_sub.min(cost_del).min(cost_ins);
        }
        prev[..=n].copy_from_slice(&curr[..=n]);
    }

    (1.0 - prev[n] / (m.max(n) as f64)).clamp(0.0, 1.0)
}

/// Short OCR/UI boilerplate tokens that should never be promoted into the LLM's
/// `Repeated terms on screen` list.
const REPEATED_SCREEN_NOISE: &[&str] = &[
    "am", "pm", "gif", "jpg", "jpeg", "png", "webp", "svg", "exe", "dll", "pdf", "json", "html",
    "css", "tsx", "jsx", "http", "https", "www", "com", "org", "net", "utf", "rgb", "px", "rem",
    "ms", "mb", "gb", "kb", "tb", "fps", "hz", "ghz", "utc", "est", "pst", "ist", "new", "edited",
    "replying",
];

/// Extract up to [`MAX_REPEATED_SCREEN_TERMS`] non-common domain/proper/chat terms that
/// appear multiple times (`>= 2` occurrences) in the active window and are NOT already
/// present verbatim in `raw_transcript` or `already_matched`.
pub fn extract_repeated_active_screen_terms(
    raw_transcript: &str,
    context: Option<&ContextCapture>,
    already_matched: &[ScreenTermMatch],
) -> Vec<String> {
    use std::collections::HashSet;

    let Some(ctx) = context else {
        return Vec::new();
    };
    if ctx.redacted_for_privacy {
        return Vec::new();
    }
    let active_corpus = build_active_corpus(ctx);
    if active_corpus.is_empty() {
        return Vec::new();
    }

    let mut transcript_norms: HashSet<String> = HashSet::new();
    for raw in raw_transcript.split_whitespace() {
        let norm = normalize_for_matching(clean_token_edges(raw));
        if norm.len() >= 3 {
            transcript_norms.insert(norm);
        }
    }
    for m in already_matched {
        let norm = normalize_for_matching(&m.screen_term);
        if norm.len() >= 3 {
            transcript_norms.insert(norm);
        }
    }

    struct RepCand {
        surface: String,
        count: u32,
        strongly_branded: bool,
        distinctive: bool,
    }

    let mut by_norm: HashMap<String, RepCand> = HashMap::new();

    for line in active_corpus.lines() {
        for clause in line.split(|c: char| {
            matches!(
                c,
                '|' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '<' | '>'
            )
        }) {
            let words: Vec<&str> = clause
                .split_whitespace()
                .map(clean_token_edges)
                .filter(|w| !w.is_empty() && w.chars().any(char::is_alphanumeric))
                .collect();

            for &w in &words {
                let char_len = w.chars().count();
                if !(3..=32).contains(&char_len) || !w.chars().any(char::is_alphabetic) {
                    continue;
                }
                let mut lower_buf = [0u8; 64];
                let lower_owned;
                let lower = match to_ascii_lower_stack(w, &mut lower_buf) {
                    Some(s) => s,
                    None => {
                        lower_owned = w.to_ascii_lowercase();
                        lower_owned.as_str()
                    }
                };
                if is_common_english_word(lower) || REPEATED_SCREEN_NOISE_SET.contains(lower) {
                    continue;
                }
                // Skip raw URLs/file paths with slashes (sub-tokens are handled separately if needed,
                // and raw URLs clutter `<context>`).
                if w.contains('/') || w.contains('\\') || w.contains("://") {
                    continue;
                }
                let norm = normalize_for_matching(w);
                if norm.len() < 3 || transcript_norms.contains(&norm) {
                    continue;
                }
                let strongly_branded = is_strongly_branded(w);
                let distinctive = is_distinctive_term(w);
                match by_norm.get_mut(&norm) {
                    Some(existing) => {
                        existing.count = existing.count.saturating_add(1);
                        if (strongly_branded && !existing.strongly_branded)
                            || (distinctive && !existing.distinctive)
                        {
                            existing.surface = w.to_string();
                            existing.strongly_branded |= strongly_branded;
                            existing.distinctive |= distinctive;
                        }
                    }
                    None => {
                        by_norm.insert(
                            norm,
                            RepCand {
                                surface: w.to_string(),
                                count: 1,
                                strongly_branded,
                                distinctive,
                            },
                        );
                    }
                }
            }

            // Also count repeated 2-word non-common phrases (e.g. "cachy os" folding into
            // the same `norm = "cachyos"` family as "cachyos").
            for pair in words.windows(2) {
                let p0 = pair[0];
                let p1 = pair[1];
                let mut l0_buf = [0u8; 64];
                let mut l1_buf = [0u8; 64];
                let l0_owned;
                let l1_owned;
                let l0 = match to_ascii_lower_stack(p0, &mut l0_buf) {
                    Some(s) => s,
                    None => {
                        l0_owned = p0.to_ascii_lowercase();
                        l0_owned.as_str()
                    }
                };
                let l1 = match to_ascii_lower_stack(p1, &mut l1_buf) {
                    Some(s) => s,
                    None => {
                        l1_owned = p1.to_ascii_lowercase();
                        l1_owned.as_str()
                    }
                };
                if p0.len() < 2
                    || (p1.len() < 2 && !p1.chars().all(|c| c.is_ascii_digit()))
                    || p0.len() + p1.len() > 28
                    || is_function_stopword(l0)
                    || is_function_stopword(l1)
                    || REPEATED_SCREEN_NOISE_SET.contains(l0)
                    || REPEATED_SCREEN_NOISE_SET.contains(l1)
                    || p0.contains('/')
                    || p1.contains('/')
                {
                    continue;
                }
                // Only count phrases where the first word is non-common (e.g. "cachy os",
                // "Gemma 3") so common pairs never pollute the repeated-terms list.
                if is_common_english_word(l0) {
                    continue;
                }
                let phrase = format!("{p0} {p1}");
                let norm = normalize_for_matching(&phrase);
                if norm.len() < 4 || transcript_norms.contains(&norm) {
                    continue;
                }
                let strongly_branded = is_strongly_branded(p0) || is_strongly_branded(p1);
                let distinctive = is_distinctive_term(p0) || is_distinctive_term(p1);
                match by_norm.get_mut(&norm) {
                    Some(existing) => {
                        existing.count = existing.count.saturating_add(1);
                    }
                    None => {
                        by_norm.insert(
                            norm,
                            RepCand {
                                surface: phrase,
                                count: 1,
                                strongly_branded,
                                distinctive,
                            },
                        );
                    }
                }
            }
        }
    }

    let mut ranked: Vec<RepCand> = by_norm.into_values().filter(|c| c.count >= 2).collect();
    ranked.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| b.strongly_branded.cmp(&a.strongly_branded))
            .then_with(|| b.distinctive.cmp(&a.distinctive))
            .then_with(|| b.surface.len().cmp(&a.surface.len()))
            .then_with(|| a.surface.cmp(&b.surface))
    });
    ranked
        .into_iter()
        .take(MAX_REPEATED_SCREEN_TERMS)
        .map(|c| c.surface)
        .collect()
}

/// True only for strongly branded technical identifiers with interior uppercase,
/// digits, or embedded tech symbols (e.g. `Tripo3D`, `CachyOS`, `Next.js`, `Neur0map`),
/// NEVER plain Title Case words like `Mandy`, `Aryan`, `Ticket`, `Builds`, or `Published`.
fn is_strongly_branded(term: &str) -> bool {
    let mut has_digit = false;
    let mut has_interior_upper = false;
    let mut has_symbol = false;
    let mut has_lower = false;
    for (i, ch) in term.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                has_interior_upper = true;
            }
        } else if ch.is_ascii_lowercase() {
            has_lower = true;
        } else if ch.is_ascii_digit() {
            has_digit = true;
        } else if matches!(ch, '.' | '+' | '#' | '_') {
            has_symbol = true;
        }
    }
    has_digit || has_symbol || (has_interior_upper && has_lower)
}

fn is_distinctive_term(term: &str) -> bool {
    let mut upper_count = 0usize;
    let mut has_lower = false;
    let mut has_digit = false;
    let mut has_symbol = false;
    for (i, ch) in term.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            upper_count += 1;
            if i > 0 {
                // Interior uppercase (CamelCase / PascalCase / acronyms like Tripo3D, CachyOS, RTX)
                // is strongly distinctive.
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
    if has_digit || has_symbol || upper_count >= 2 {
        return true;
    }
    if upper_count == 1 && has_lower {
        // Plain sentence-start or menu-bar Title Case of a common everyday English word
        // (e.g. "Run", "File", "Edit", "Check", "You") is NOT a distinctive proper noun.
        return !is_common_english_word(&term.to_ascii_lowercase());
    }
    upper_count > 0
}

fn clean_token_edges(raw: &str) -> &str {
    // Strip leading '@'/'#' (Discord mentions/channels) and edge punctuation,
    // while keeping trailing '+'/'#' for names like C++ or C#.
    let trimmed_start = raw.trim_start_matches(|c: char| !c.is_alphanumeric());
    trimmed_start.trim_end_matches(|c: char| !c.is_alphanumeric() && !matches!(c, '+' | '#'))
}

/// Convenience wrapper returning just the matched on-screen term strings for a single corpus.
pub fn match_screen_terms_for_transcript(raw_transcript: &str, screen_corpus: &str) -> Vec<String> {
    match_screen_terms_detailed(raw_transcript, screen_corpus, "")
        .into_iter()
        .map(|m| m.screen_term)
        .collect()
}

/// Extract candidate terms (1-word, sub-tokens from URLs/paths/compounds, and 2-word phrases)
/// across the ENTIRE captured display corpus and return ranked [`ScreenTermMatch`] pairs
/// mapping misheard spoken spans to their exact on-screen spellings.
pub fn match_screen_terms_detailed(
    raw_transcript: &str,
    active_corpus: &str,
    full_corpus: &str,
) -> Vec<ScreenTermMatch> {
    match_screen_terms_core(raw_transcript, active_corpus, full_corpus, false).matches
}

fn match_screen_terms_and_repeated(
    raw_transcript: &str,
    active_corpus: &str,
    full_corpus: &str,
) -> ScreenContextAnalysis {
    match_screen_terms_core(raw_transcript, active_corpus, full_corpus, true)
}

fn match_screen_terms_core(
    raw_transcript: &str,
    active_corpus: &str,
    full_corpus: &str,
    compute_repeated: bool,
) -> ScreenContextAnalysis {
    use std::collections::HashSet;

    // 1. Collect spoken unigrams, bigrams, and trigrams with original surface text.
    // Track whether each token ended with clause-breaking punctuation (comma/period/semicolon/etc.)
    // so bigrams & trigrams never span across separate clauses or list items.
    struct SpokenTok {
        clean: String,
        breaks_after: bool,
    }

    let spoken_tokens: Vec<SpokenTok> = raw_transcript
        .split_whitespace()
        .filter_map(|raw| {
            let breaks_after = raw
                .chars()
                .last()
                .is_some_and(|c| matches!(c, ',' | '.' | ';' | ':' | '!' | '?'));
            let clean = clean_token_edges(raw);
            if clean.is_empty() {
                None
            } else {
                Some(SpokenTok {
                    clean: clean.to_string(),
                    breaks_after,
                })
            }
        })
        .collect();

    if spoken_tokens.is_empty() {
        return ScreenContextAnalysis::default();
    }

    struct SpokenProbe {
        spoken_orig: String,
        norm: String,
        alpha: String,
        phon: String,
        voiced: String,
        pron: String,
        mask: u32,
        first_voiced: u8,
        word_start: usize,
        word_count: usize,
        is_common: bool,
        edges_common: bool,
    }

    let mut probes: Vec<SpokenProbe> = Vec::new();
    let mut seen_probes: HashSet<(String, usize)> = HashSet::new();

    for (idx, tok) in spoken_tokens.iter().enumerate() {
        let w = &tok.clean;
        let lower = w.to_ascii_lowercase();
        let norm = normalize_for_matching(w);
        if norm.len() < 3
            || is_function_stopword(&lower)
            || is_function_stopword(&norm)
            || w.chars().all(|c| c.is_ascii_digit())
        {
            continue;
        }
        if seen_probes.insert((norm.clone(), 1)) {
            let phon = phonetic_key_from_norm(&norm);
            let voiced = voiced_class_key(&phon);
            let pron = pronunciation_key(&voiced);
            let first_voiced = voiced.as_bytes().first().copied().unwrap_or(0);
            let mask = ascii_char_mask(&norm);
            let alpha: String = norm.chars().filter(|c| c.is_ascii_alphabetic()).collect();
            let is_common = is_common_english_word(&lower) || is_common_english_word(&norm);
            probes.push(SpokenProbe {
                spoken_orig: w.clone(),
                norm,
                alpha,
                phon,
                voiced,
                pron,
                mask,
                first_voiced,
                word_start: idx,
                word_count: 1,
                is_common,
                edges_common: is_common,
            });
        }
    }

    for (idx, pair) in spoken_tokens.windows(2).enumerate() {
        if pair[0].breaks_after {
            continue;
        }
        let l0 = pair[0].clean.to_ascii_lowercase();
        let l1 = pair[1].clean.to_ascii_lowercase();
        let n0 = normalize_for_matching(&pair[0].clean);
        let n1 = normalize_for_matching(&pair[1].clean);
        if is_function_stopword(&l0)
            || is_function_stopword(&l1)
            || is_function_stopword(&n0)
            || is_function_stopword(&n1)
        {
            continue;
        }
        let orig = format!("{} {}", pair[0].clean, pair[1].clean);
        let norm = normalize_for_matching(&orig);
        if norm.len() >= 4 && seen_probes.insert((norm.clone(), 2)) {
            let phon = phonetic_key_from_norm(&norm);
            let voiced = voiced_class_key(&phon);
            let pron = pronunciation_key(&voiced);
            let first_voiced = voiced.as_bytes().first().copied().unwrap_or(0);
            let mask = ascii_char_mask(&norm);
            let alpha: String = norm.chars().filter(|c| c.is_ascii_alphabetic()).collect();
            let c0 = is_common_english_word(&l0) || is_common_english_word(&n0);
            let c1 = is_common_english_word(&l1) || is_common_english_word(&n1);
            probes.push(SpokenProbe {
                spoken_orig: orig,
                norm,
                alpha,
                phon,
                voiced,
                pron,
                mask,
                first_voiced,
                word_start: idx,
                word_count: 2,
                is_common: c0 && c1,
                edges_common: c0 || c1,
            });
        }
    }

    for (idx, tri) in spoken_tokens.windows(3).enumerate() {
        if tri[0].breaks_after || tri[1].breaks_after {
            continue;
        }
        let l0 = tri[0].clean.to_ascii_lowercase();
        let l2 = tri[2].clean.to_ascii_lowercase();
        let n0 = normalize_for_matching(&tri[0].clean);
        let n2 = normalize_for_matching(&tri[2].clean);
        // Allow short connectors like "a" or "of" in the middle (e.g. "sub a base" -> "supabase"),
        // but never start or end a trigram on a pure function stopword.
        if is_function_stopword(&l0)
            || is_function_stopword(&l2)
            || is_function_stopword(&n0)
            || is_function_stopword(&n2)
        {
            continue;
        }
        let orig = format!("{} {} {}", tri[0].clean, tri[1].clean, tri[2].clean);
        if orig.len() > 30 {
            continue;
        }
        let norm = normalize_for_matching(&orig);
        if norm.len() >= 5 && seen_probes.insert((norm.clone(), 3)) {
            let phon = phonetic_key_from_norm(&norm);
            let voiced = voiced_class_key(&phon);
            let pron = pronunciation_key(&voiced);
            let first_voiced = voiced.as_bytes().first().copied().unwrap_or(0);
            let mask = ascii_char_mask(&norm);
            let alpha: String = norm.chars().filter(|c| c.is_ascii_alphabetic()).collect();
            let l1 = tri[1].clean.to_ascii_lowercase();
            let n1 = normalize_for_matching(&tri[1].clean);
            let c0 = is_common_english_word(&l0) || is_common_english_word(&n0);
            let c1 = is_common_english_word(&l1) || is_common_english_word(&n1);
            let c2 = is_common_english_word(&l2) || is_common_english_word(&n2);
            probes.push(SpokenProbe {
                spoken_orig: orig,
                norm,
                alpha,
                phon,
                voiced,
                pron,
                mask,
                first_voiced,
                word_start: idx,
                word_count: 3,
                is_common: c0 && c1 && c2,
                edges_common: c0 || c2,
            });
        }
    }

    if probes.is_empty() {
        return ScreenContextAnalysis::default();
    }

    // Pre-bucket probes by their first voiced ASCII byte so candidate scoring visits only
    // ~1/20th of probes instead of an O(|candidates| * |probes|) Cartesian scan.
    let mut probes_by_first_voiced: [Vec<usize>; 128] = std::array::from_fn(|_| Vec::new());
    for (idx, p) in probes.iter().enumerate() {
        let b = p.first_voiced as usize;
        if b < 128 {
            probes_by_first_voiced[b].push(idx);
        }
    }

    // 2. Collect ALL candidate terms (unigrams, URL/path sub-tokens, and 2-word phrases)
    // across active window first, then full monitor, tracking frequency + active-window origin.
    struct CandidateInfo {
        surface: String,
        norm: String,
        count: u32,
        active_count: u32,
        in_active: bool,
        is_phrase: bool,
        distinctive: bool,
        is_common: bool,
    }

    let mut cand_map: HashMap<String, CandidateInfo> = HashMap::with_capacity(2048);

    let mut register_candidate = |raw_term: &str, in_active: bool, is_phrase: bool| {
        let mut key_buf = [0u8; 64];
        let key_owned;
        let key_str = match to_ascii_lower_stack(raw_term, &mut key_buf) {
            Some(s) => s,
            None => {
                key_owned = raw_term.to_ascii_lowercase();
                key_owned.as_str()
            }
        };

        if let Some(existing) = cand_map.get_mut(key_str) {
            existing.count = existing.count.saturating_add(1);
            if in_active {
                existing.active_count = existing.active_count.saturating_add(1);
            }
            existing.in_active |= in_active;
            if !existing.distinctive && is_distinctive_term(raw_term) {
                existing.surface = raw_term.to_string();
                existing.distinctive = true;
            }
            return;
        }

        if cand_map.len() >= MAX_SCREEN_CANDIDATES {
            return;
        }

        let norm = normalize_for_matching(raw_term);
        if norm.len() < 3 {
            return;
        }
        let distinctive = is_distinctive_term(raw_term);
        let is_common = !is_phrase && is_common_english_word(key_str);
        cand_map.insert(
            key_str.to_string(),
            CandidateInfo {
                surface: raw_term.to_string(),
                norm,
                count: 1,
                active_count: u32::from(in_active),
                in_active,
                is_phrase,
                distinctive,
                is_common,
            },
        );
    };

    let mut index_corpus = |corpus: &str, in_active: bool| {
        let mut lower_buf = [0u8; 64];
        let mut l0_buf = [0u8; 64];
        let mut l1_buf = [0u8; 64];
        let mut seg_buf = [0u8; 64];
        let mut phrase_buf = String::with_capacity(48);
        let mut words: Vec<&str> = Vec::with_capacity(32);

        for line in corpus.lines() {
            // Split each line on clause/list separators first so 2-word phrases never glue
            // unrelated comma-separated tokens (e.g. "wireguard, zustand") together.
            for clause in line.split(|c: char| {
                matches!(
                    c,
                    '|' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '<' | '>'
                )
            }) {
                words.clear();
                for raw in clause.split_whitespace() {
                    let w = clean_token_edges(raw);
                    if !w.is_empty() && w.chars().any(char::is_alphanumeric) {
                        words.push(w);
                    }
                }

                for &w in &words {
                    let char_len = if w.is_ascii() {
                        w.len()
                    } else {
                        w.chars().count()
                    };
                    if (3..=36).contains(&char_len) && w.chars().any(char::is_alphabetic) {
                        let distinctive = is_distinctive_term(w);
                        if distinctive {
                            register_candidate(w, in_active, false);
                        } else {
                            let owned;
                            let lower = match to_ascii_lower_stack(w, &mut lower_buf) {
                                Some(s) => s,
                                None => {
                                    owned = w.to_ascii_lowercase();
                                    owned.as_str()
                                }
                            };
                            if !is_common_english_word(lower) {
                                register_candidate(w, in_active, false);
                            }
                        }
                    }

                    // Also extract sub-tokens from URLs, file paths, mentions, and compound tokens
                    // (e.g. "https://tripo3d.ai/app", "github.com/Axyl07/Mandy", "cachy-os").
                    if w.contains(['/', ':', '=', '?', '&', '-', '_', '.']) {
                        for seg in w.split(['/', ':', '=', '?', '&', '-', '_', '.']) {
                            let clean_seg = clean_token_edges(seg);
                            let seg_len = if clean_seg.is_ascii() {
                                clean_seg.len()
                            } else {
                                clean_seg.chars().count()
                            };
                            if (3..=32).contains(&seg_len)
                                && clean_seg.chars().any(char::is_alphabetic)
                            {
                                let owned;
                                let seg_lower = match to_ascii_lower_stack(clean_seg, &mut seg_buf)
                                {
                                    Some(s) => s,
                                    None => {
                                        owned = clean_seg.to_ascii_lowercase();
                                        owned.as_str()
                                    }
                                };
                                if seg_lower != "http"
                                    && seg_lower != "https"
                                    && seg_lower != "www"
                                    && seg_lower != "com"
                                    && seg_lower != "org"
                                    && seg_lower != "net"
                                    && (is_distinctive_term(clean_seg)
                                        || !is_common_english_word(seg_lower))
                                {
                                    register_candidate(clean_seg, in_active, false);
                                }
                            }
                        }
                    }
                }

                // Index 2-word phrases within the same clause where neither word is a pure
                // function stopword AND at least one word is distinctive OR a non-common domain
                // word (captures "cachy os", "Gemma 3", "RTX 3070", "T3 Code", "Tripo 3D").
                for pair in words.windows(2) {
                    let p0 = pair[0];
                    let p1 = pair[1];
                    let len0 = if p0.is_ascii() {
                        p0.len()
                    } else {
                        p0.chars().count()
                    };
                    let len1 = if p1.is_ascii() {
                        p1.len()
                    } else {
                        p1.chars().count()
                    };
                    let p1_is_digit = p1.bytes().all(|b| b.is_ascii_digit());
                    if len0 < 2 || (len1 < 2 && !p1_is_digit) || len0 + len1 > 36 {
                        continue;
                    }
                    if !p0.chars().any(char::is_alphabetic) && !p1.chars().any(char::is_alphabetic)
                    {
                        continue;
                    }
                    let l0_owned;
                    let l1_owned;
                    let l0 = match to_ascii_lower_stack(p0, &mut l0_buf) {
                        Some(s) => s,
                        None => {
                            l0_owned = p0.to_ascii_lowercase();
                            l0_owned.as_str()
                        }
                    };
                    let l1 = match to_ascii_lower_stack(p1, &mut l1_buf) {
                        Some(s) => s,
                        None => {
                            l1_owned = p1.to_ascii_lowercase();
                            l1_owned.as_str()
                        }
                    };
                    if is_function_stopword(l0) || is_function_stopword(l1) {
                        continue;
                    }
                    let interesting = is_distinctive_term(p0)
                        || is_distinctive_term(p1)
                        || !is_common_english_word(l0)
                        || !is_common_english_word(l1);
                    if interesting {
                        phrase_buf.clear();
                        phrase_buf.push_str(p0);
                        phrase_buf.push(' ');
                        phrase_buf.push_str(p1);
                        register_candidate(&phrase_buf, in_active, true);
                    }
                }
            }
        }
    };

    if !active_corpus.is_empty() {
        index_corpus(active_corpus, true);
    }
    if !full_corpus.is_empty() {
        // Only scan lines not already counted in active_corpus (active lines are a prefix of full_corpus).
        if !active_corpus.is_empty() && full_corpus.starts_with(active_corpus) {
            index_corpus(&full_corpus[active_corpus.len()..], false);
        } else {
            index_corpus(full_corpus, false);
        }
    }

    if cand_map.is_empty() {
        return ScreenContextAnalysis::default();
    }

    // Aggregate active-window occurrence counts by normalized family (so e.g. "cachy os",
    // "cachyos", and "CachyOS" combine their repetition evidence cleanly) and collect exact
    // on-screen normalized words so real on-screen words are never treated as gibberish.
    let mut active_family_counts: HashMap<&str, u32> = HashMap::with_capacity(cand_map.len());
    let mut screen_exact_norms: HashSet<&str> = HashSet::with_capacity(cand_map.len());
    for cand in cand_map.values() {
        screen_exact_norms.insert(cand.norm.as_str());
        if cand.active_count > 0 {
            let entry = active_family_counts.entry(cand.norm.as_str()).or_insert(0);
            *entry = entry.saturating_add(cand.active_count);
        }
    }

    // Pre-filter the tiny subset of probes eligible for the relaxed repeated-screen-term
    // OOV/gibberish rescue tier (typically 0-15 probes instead of 200+).
    let gibberish_probes: Vec<usize> = probes
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| {
            if !p.is_common
                && p.norm.len() >= 4
                && !screen_exact_norms.contains(p.norm.as_str())
                && !(p.word_count >= 2 && p.edges_common)
            {
                Some(idx)
            } else {
                None
            }
        })
        .collect();

    // 3. Score each candidate against ONLY compatible bucketed probes.
    struct RawMatch {
        spoken: String,
        screen_term: String,
        score: f64,
        word_start: usize,
        word_count: usize,
        auto_replace: bool,
        in_active_window: bool,
    }

    let mut raw_matches: Vec<RawMatch> = Vec::new();
    let mut phon_buf = [0u8; 64];
    let mut voiced_buf = [0u8; 64];

    for cand in cand_map.values() {
        let cand_norm = cand.norm.as_str();
        let cand_phon_owned;
        let cand_phon: &str = match phonetic_key_from_norm_buf(cand_norm, &mut phon_buf) {
            Some(s) => s,
            None => {
                cand_phon_owned = phonetic_key_from_norm(cand_norm);
                cand_phon_owned.as_str()
            }
        };
        let cand_voiced_owned;
        let cand_voiced: &str = match voiced_class_key_buf(cand_phon, &mut voiced_buf) {
            Some(s) => s,
            None => {
                cand_voiced_owned = voiced_class_key(cand_phon);
                cand_voiced_owned.as_str()
            }
        };
        let cand_first_voiced = cand_voiced.as_bytes().first().copied().unwrap_or(0);
        let cand_active_family_count = active_family_counts.get(cand_norm).copied().unwrap_or(0);
        let cand_is_common = cand.is_common;
        let cand_repeated_eligible =
            cand.in_active && cand_active_family_count >= 2 && !cand_is_common;

        let normal_bucket: &[usize] = if (cand_first_voiced as usize) < 128 {
            &probes_by_first_voiced[cand_first_voiced as usize]
        } else {
            &[]
        };
        if normal_bucket.is_empty() && (!cand_repeated_eligible || gibberish_probes.is_empty()) {
            continue;
        }

        let cand_pron = if cand_repeated_eligible {
            pronunciation_key(cand_voiced)
        } else {
            String::new()
        };
        let mut cand_alpha_cache: Option<String> = None;
        let cand_mask = ascii_char_mask(cand_norm);
        let distinctive = cand.distinctive;
        let strongly_branded = is_strongly_branded(&cand.surface);
        let effective_count = cand.count.max(cand_active_family_count);
        let cand_words = cand.surface.split_whitespace().count();

        let mut best: Option<(f64, usize, bool)> = None;

        // Helper closure to finalize a positive `base_score` for `probe_idx`.
        let mut consider = |probe_idx: usize, probe: &SpokenProbe, base_score: f64| {
            if base_score <= 0.0 {
                return;
            }
            let mut total = base_score;
            if distinctive {
                total += 0.04;
            }
            if cand.in_active {
                total += 0.04;
            }
            if effective_count >= 3 {
                total += 0.05;
            } else if effective_count >= 2 {
                total += 0.03;
            }
            if probe.word_count >= 3 && !probe.edges_common && distinctive && !cand.is_phrase {
                total += 0.07;
            } else if probe.word_count >= 2 && !(probe.word_count >= 3 && probe.edges_common) {
                total += 0.03;
            }
            if cand_words == probe.word_count {
                total += 0.01;
            }

            let threshold = if distinctive || cand.in_active || effective_count >= 2 {
                0.88
            } else {
                0.92
            };

            if total >= threshold {
                let auto_replace = !cand_is_common
                    && base_score >= 0.87
                    && total >= 0.93
                    && (probe.word_count >= 2
                        || !probe.is_common
                        || (strongly_branded && cand.in_active));

                if best.is_none_or(|(s, _, _)| total > s) {
                    best = Some((total, probe_idx, auto_replace));
                }
            }
        };

        // 3a. Normal path: ONLY probes sharing the exact same starting voiced sound.
        for &probe_idx in normal_bucket {
            let probe = &probes[probe_idx];

            // 1. Never expand a single spoken word into a 2-word screen phrase unless the
            // normalized letters are literally identical (prevents "work" -> "QA Work" and
            // "replaced" -> "release ID").
            if probe.word_count == 1 && cand.is_phrase && probe.norm != cand_norm {
                continue;
            }

            let max_len = probe.norm.len().max(cand_norm.len()) as f64;
            let min_len = probe.norm.len().min(cand_norm.len()) as f64;
            let exact_3phon = probe.phon == cand_phon && probe.phon.len() >= 3;
            let min_ratio = if exact_3phon {
                0.55
            } else if probe.word_count == 1 {
                0.70
            } else {
                0.62
            };
            if min_len / max_len < min_ratio {
                continue;
            }

            // 3. Protect common everyday spoken English words ("work", "around", "meant",
            // "take", "also", "reason", "build", "published", "workflow", "clearly", "replaced"):
            // NEVER match a common spoken unigram to a random screen word — ONLY allow an exact
            // normalized casing upgrade or a near-identical strongly branded identifier (e.g. "tripod" -> "Tripo3D").
            if probe.word_count == 1 && probe.is_common {
                if probe.norm == cand_norm {
                    if strongly_branded && probe.spoken_orig != cand.surface {
                        consider(probe_idx, probe, 1.0);
                    }
                } else if strongly_branded && (probe.mask & cand_mask).count_ones() >= 2 {
                    let jw_guard = fast_jaro_winkler(&probe.norm, cand_norm);
                    if jw_guard >= 0.90 {
                        let lev_guard = fast_normalized_levenshtein(&probe.norm, cand_norm);
                        if lev_guard >= 0.70 {
                            let alpha_jw = if probe.alpha.len() >= 4 {
                                let ca = cand_alpha_cache.get_or_insert_with(|| {
                                    cand_norm
                                        .chars()
                                        .filter(|c| c.is_ascii_alphabetic())
                                        .collect()
                                });
                                if ca.len() >= 4 {
                                    fast_jaro_winkler(&probe.alpha, ca)
                                } else {
                                    0.0
                                }
                            } else {
                                0.0
                            };
                            let phon_score = if !probe.phon.is_empty()
                                && probe.phon == cand_phon
                                && ((probe.phon.len() >= 3
                                    && (jw_guard >= 0.62 || lev_guard >= 0.45))
                                    || (probe.phon.len() == 2
                                        && jw_guard >= 0.78
                                        && lev_guard >= 0.60))
                            {
                                0.90 + 0.08 * lev_guard
                            } else {
                                0.0
                            };
                            let lexical =
                                if jw_guard >= 0.88 && lev_guard >= 0.70 && !cand.is_phrase {
                                    jw_guard * 0.6 + lev_guard * 0.4
                                } else if alpha_jw >= 0.90 && lev_guard >= 0.65 {
                                    alpha_jw * 0.90
                                } else {
                                    0.0
                                };
                            consider(probe_idx, probe, lexical.max(phon_score));
                        }
                    }
                }
                continue;
            }

            if probe.norm == cand_norm {
                if strongly_branded && probe.spoken_orig != cand.surface {
                    consider(probe_idx, probe, 1.0);
                } else if distinctive
                    && !cand_is_common
                    && !probe.is_common
                    && probe.spoken_orig != cand.surface
                {
                    consider(probe_idx, probe, 1.0);
                } else if cand.is_phrase && !probe.spoken_orig.eq_ignore_ascii_case(&cand.surface) {
                    consider(probe_idx, probe, 0.98);
                }
                continue;
            }

            // Ultra-cheap 32-bit char overlap pre-filter before running JW/Levenshtein.
            if probe.phon != cand_phon && (probe.mask & cand_mask).count_ones() < 2 {
                continue;
            }

            let jw = fast_jaro_winkler(&probe.norm, cand_norm);
            let lev = fast_normalized_levenshtein(&probe.norm, cand_norm);

            let alpha_jw = if strongly_branded && probe.alpha.len() >= 4 {
                let ca = cand_alpha_cache.get_or_insert_with(|| {
                    cand_norm
                        .chars()
                        .filter(|c| c.is_ascii_alphabetic())
                        .collect()
                });
                if ca.len() >= 4 {
                    fast_jaro_winkler(&probe.alpha, ca)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let phon_score = if !probe.phon.is_empty() && !cand_phon.is_empty() {
                let exact_phon_ok = if probe.phon == cand_phon {
                    if probe.phon.len() >= 3 {
                        jw >= 0.62 || lev >= 0.45
                    } else if probe.phon.len() == 2 {
                        jw >= 0.78 && lev >= 0.60
                    } else {
                        false
                    }
                } else {
                    false
                };
                if exact_phon_ok {
                    0.90 + 0.08 * lev
                } else if !probe.is_common && !cand.is_phrase && jw >= 0.74 && lev >= 0.65 {
                    let p_jw = fast_jaro_winkler(&probe.phon, &cand_phon);
                    if p_jw >= 0.88 {
                        let p_lev = fast_normalized_levenshtein(&probe.phon, &cand_phon);
                        let jw_floor = if p_jw >= 0.92 && p_lev >= 0.80 {
                            0.74
                        } else {
                            0.80
                        };
                        if p_lev >= 0.75 && jw >= jw_floor {
                            0.88
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let voiced_score = if probe.phon.len() >= 3
                && !cand_voiced.is_empty()
                && probe.voiced == cand_voiced
                && jw >= 0.82
                && lev >= 0.65
            {
                0.91
            } else {
                0.0
            };

            let soundex_boost = if probe.word_count == 1
                && !probe.is_common
                && !cand.is_phrase
                && jw >= 0.82
                && lev >= 0.65
            {
                let ca = cand_alpha_cache.get_or_insert_with(|| {
                    cand_norm
                        .chars()
                        .filter(|c| c.is_ascii_alphabetic())
                        .collect()
                });
                if ca.len() >= 4 && natural::phonetics::soundex(&probe.norm, ca) {
                    0.88
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let lexical = if jw >= 0.88 && lev >= 0.70 && !(cand.is_phrase && probe.is_common) {
                jw * 0.6 + lev * 0.4
            } else if alpha_jw >= 0.90 && strongly_branded && lev >= 0.65 {
                alpha_jw * 0.90
            } else {
                0.0
            };

            consider(
                probe_idx,
                probe,
                lexical.max(phon_score).max(voiced_score).max(soundex_boost),
            );
        }

        // 3b. Repeated active-screen OOV/gibberish phonetic rescue tier:
        // ONLY runs for candidates appearing >= 2 times in the active window against the tiny
        // `gibberish_probes` subset (typically 0-15 probes).
        if cand_repeated_eligible && !gibberish_probes.is_empty() {
            for &probe_idx in &gibberish_probes {
                let probe = &probes[probe_idx];
                if (probe.word_count == 1 && cand.is_phrase) || probe.norm == cand_norm {
                    continue;
                }
                let max_len = probe.norm.len().max(cand_norm.len()) as f64;
                let min_len = probe.norm.len().min(cand_norm.len()) as f64;
                if min_len / max_len < 0.62 || (probe.mask & cand_mask).count_ones() < 2 {
                    continue;
                }

                let jw = fast_jaro_winkler(&probe.norm, cand_norm);
                if jw < 0.72 {
                    continue;
                }
                let lev = fast_normalized_levenshtein(&probe.norm, cand_norm);
                if lev < 0.55 {
                    continue;
                }
                let phon_sim = weighted_phonetic_similarity(&probe.pron, &cand_pron);

                let p_min = probe.pron.len().min(cand_pron.len());
                let p_max = probe.pron.len().max(cand_pron.len());
                let path_a = pronunciation_starts_compatible(&probe.pron, &cand_pron)
                    && ((p_min >= 3 && phon_sim >= 0.82 && lev >= 0.55)
                        || (p_min == 2 && p_max >= 3 && phon_sim >= 0.82 && lev >= 0.65)
                        || (p_min == 2 && p_max == 2 && phon_sim >= 0.99 && lev >= 0.58));

                let single_leading_drop = (cand_norm.len() == probe.norm.len() + 1
                    && cand_norm.ends_with(&probe.norm))
                    || (probe.norm.len() == cand_norm.len() + 1 && probe.norm.ends_with(cand_norm));
                let same_tail_pron = probe.pron.len() >= 3
                    && cand_pron.len() >= 3
                    && probe.pron.as_bytes()[1..] == cand_pron.as_bytes()[1..];
                let path_b = min_len >= 4.0
                    && ((single_leading_drop && lev >= 0.74) || (same_tail_pron && lev >= 0.71));

                if path_a || path_b {
                    let repeat_bonus = if cand_active_family_count >= 3 {
                        0.02
                    } else {
                        0.0
                    };
                    consider(probe_idx, probe, 0.88 + 0.04 * phon_sim + repeat_bonus);
                }
            }
        }

        if let Some((score, probe_idx, auto_replace)) = best {
            let probe = &probes[probe_idx];
            raw_matches.push(RawMatch {
                spoken: probe.spoken_orig.clone(),
                screen_term: cand.surface.clone(),
                score,
                word_start: probe.word_start,
                word_count: probe.word_count,
                auto_replace,
                in_active_window: cand.in_active,
            });
        }
    }

    // 4. Resolve overlapping spoken spans cleanly: prefer highest score first (multi-word
    // matches already get a +0.03 bonus so "Cash OS" -> "cachy os" beats bare "Cash" -> "cachy",
    // while weak trigrams can never shadow exact high-confidence matches).
    raw_matches.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.word_count.cmp(&a.word_count))
            .then_with(|| b.screen_term.len().cmp(&a.screen_term.len()))
    });

    let mut out: Vec<ScreenTermMatch> = Vec::new();
    let mut covered_words: HashSet<usize> = HashSet::new();
    let mut seen_terms: HashSet<String> = HashSet::new();
    let mut seen_spoken: HashSet<String> = HashSet::new();

    for m in raw_matches {
        let span_indices: Vec<usize> = (m.word_start..m.word_start + m.word_count).collect();
        if span_indices.iter().any(|idx| covered_words.contains(idx)) {
            continue;
        }
        let spoken_key = m.spoken.to_ascii_lowercase();
        let term_key = m.screen_term.to_ascii_lowercase();
        if !seen_spoken.insert(spoken_key) || !seen_terms.insert(term_key) {
            continue;
        }
        for idx in span_indices {
            covered_words.insert(idx);
        }
        out.push(ScreenTermMatch {
            spoken: m.spoken,
            screen_term: m.screen_term,
            score: m.score,
            auto_replace: m.auto_replace,
            in_active_window: m.in_active_window,
        });
        if out.len() >= MAX_MATCHED_SCREEN_TERMS {
            break;
        }
    }

    // Present highest-confidence matches first.
    out.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.spoken.len().cmp(&a.spoken.len()))
    });

    let repeated_terms = if compute_repeated {
        let mut excluded_norms: HashSet<String> =
            HashSet::with_capacity(spoken_tokens.len() + out.len());
        for tok in &spoken_tokens {
            let n = normalize_for_matching(&tok.clean);
            if n.len() >= 3 {
                excluded_norms.insert(n);
            }
        }
        for m in &out {
            let n = normalize_for_matching(&m.screen_term);
            if n.len() >= 3 {
                excluded_norms.insert(n);
            }
        }

        struct RepPick<'a> {
            surface: &'a str,
            count: u32,
            strongly_branded: bool,
            distinctive: bool,
        }

        let mut best_by_norm: HashMap<&str, RepPick<'_>> = HashMap::new();
        for cand in cand_map.values() {
            if cand.active_count == 0 || cand.is_common {
                continue;
            }
            let total_active = active_family_counts
                .get(cand.norm.as_str())
                .copied()
                .unwrap_or(0);
            if total_active < 2 || excluded_norms.contains(cand.norm.as_str()) {
                continue;
            }
            let s = cand.surface.as_str();
            if s.len() > 32 || s.contains('/') || s.contains('\\') || s.contains("://") {
                continue;
            }
            if cand.is_phrase {
                let first_w = s.split_whitespace().next().unwrap_or("");
                let mut fbuf = [0u8; 64];
                let f_owned;
                let fl = match to_ascii_lower_stack(first_w, &mut fbuf) {
                    Some(v) => v,
                    None => {
                        f_owned = first_w.to_ascii_lowercase();
                        f_owned.as_str()
                    }
                };
                if is_common_english_word(fl) || REPEATED_SCREEN_NOISE_SET.contains(fl) {
                    continue;
                }
            } else {
                let mut lbuf = [0u8; 64];
                let l_owned;
                let low = match to_ascii_lower_stack(s, &mut lbuf) {
                    Some(v) => v,
                    None => {
                        l_owned = s.to_ascii_lowercase();
                        l_owned.as_str()
                    }
                };
                if REPEATED_SCREEN_NOISE_SET.contains(low) {
                    continue;
                }
            }
            let sb = is_strongly_branded(s);
            match best_by_norm.get_mut(cand.norm.as_str()) {
                Some(existing) => {
                    if (sb && !existing.strongly_branded)
                        || (cand.distinctive && !existing.distinctive)
                        || (!cand.is_phrase && existing.surface.contains(' '))
                    {
                        existing.surface = s;
                        existing.strongly_branded |= sb;
                        existing.distinctive |= cand.distinctive;
                    }
                }
                None => {
                    best_by_norm.insert(
                        cand.norm.as_str(),
                        RepPick {
                            surface: s,
                            count: total_active,
                            strongly_branded: sb,
                            distinctive: cand.distinctive,
                        },
                    );
                }
            }
        }

        let mut ranked: Vec<RepPick<'_>> = best_by_norm.into_values().collect();
        ranked.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| b.strongly_branded.cmp(&a.strongly_branded))
                .then_with(|| b.distinctive.cmp(&a.distinctive))
                .then_with(|| b.surface.len().cmp(&a.surface.len()))
                .then_with(|| a.surface.cmp(b.surface))
        });
        ranked
            .into_iter()
            .take(MAX_REPEATED_SCREEN_TERMS)
            .map(|r| r.surface.to_string())
            .collect()
    } else {
        Vec::new()
    };

    ScreenContextAnalysis {
        matches: out,
        repeated_terms,
    }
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
    // Electron/browser panes, PDFs, and canvases) while prioritizing the active window
    // and Z-order-masking any privacy-denylisted windows black before OCR.
    let mut active_screen_text: Option<String> = None;
    let mut full_screen_text: Option<String> = None;
    if config.screen_context_enabled {
        let mut active_lines: Vec<String> = Vec::new();
        let mut background_lines: Vec<String> = Vec::new();

        if !window_title.trim().is_empty() {
            active_lines.push(window_title.trim().to_string());
        }
        if let Some(ref uia_text) = screen_context {
            if !uia_text.trim().is_empty() {
                active_lines.push(uia_text.trim().to_string());
            }
        }
        if let Some((visible_titles, active_ocr_lines, other_ocr_lines)) =
            capture_display_ocr_windows(hwnd, &config.privacy_denylist)
        {
            // Keep ALL active-window OCR lines (including repeated chat terms) so frequency
            // boosting accurately reflects topics discussed multiple times on screen.
            active_lines.extend(active_ocr_lines);
            for t in visible_titles {
                if !background_lines.iter().any(|c| c.eq_ignore_ascii_case(&t)) {
                    background_lines.push(t);
                }
            }
            background_lines.extend(other_ocr_lines);
        }

        if !active_lines.is_empty() {
            active_screen_text = Some(truncate_chars(
                &active_lines.join("\n"),
                MAX_FULL_SCREEN_TEXT_CHARS,
            ));
        }

        let mut all_lines = active_lines;
        all_lines.extend(background_lines);
        if !all_lines.is_empty() {
            let full = truncate_chars(&all_lines.join("\n"), MAX_FULL_SCREEN_TEXT_CHARS);
            if screen_context.as_ref().map(|s| s.len()).unwrap_or(0) < 200 {
                screen_context =
                    normalize_snippet(&all_lines.join(" | "), MAX_SCREEN_CONTEXT_CHARS);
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
        active_screen_text: if config.screen_context_enabled {
            active_screen_text
        } else {
            None
        },
        full_screen_text: if config.screen_context_enabled {
            full_screen_text
        } else {
            None
        },
    }
}

/// Subtract an occluding rectangle (`occ`) from `target`, returning up to 4 non-overlapping
/// visible strips of `target` outside `occ`. Used so privacy-denylisted windows strictly
/// behind the active foreground window never black out text in the active window.
#[cfg(windows)]
fn subtract_rect(
    target: windows::Win32::Foundation::RECT,
    occ: windows::Win32::Foundation::RECT,
) -> Vec<windows::Win32::Foundation::RECT> {
    use windows::Win32::Foundation::RECT;
    let ox0 = target.left.max(occ.left);
    let oy0 = target.top.max(occ.top);
    let ox1 = target.right.min(occ.right);
    let oy1 = target.bottom.min(occ.bottom);
    if ox1 <= ox0 || oy1 <= oy0 {
        return vec![target];
    }
    let mut out = Vec::with_capacity(4);
    if oy0 > target.top {
        out.push(RECT {
            left: target.left,
            top: target.top,
            right: target.right,
            bottom: oy0,
        });
    }
    if target.bottom > oy1 {
        out.push(RECT {
            left: target.left,
            top: oy1,
            right: target.right,
            bottom: target.bottom,
        });
    }
    if ox0 > target.left {
        out.push(RECT {
            left: target.left,
            top: oy0,
            right: ox0,
            bottom: oy1,
        });
    }
    if target.right > ox1 {
        out.push(RECT {
            left: ox1,
            top: oy0,
            right: target.right,
            bottom: oy1,
        });
    }
    out
}

/// Capture the active monitor containing `fg_hwnd`, Z-order black-mask any visible
/// privacy-denylisted windows on that monitor, and run Windows built-in offline
/// `Windows.Media.Ocr.OcrEngine` to extract all visible display text, splitting lines
/// inside the active foreground window ahead of background windows.
#[cfg(windows)]
fn capture_display_ocr_windows(
    fg_hwnd: windows::Win32::Foundation::HWND,
    privacy_denylist: &[String],
) -> Option<(Vec<String>, Vec<String>, Vec<String>)> {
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

    // Capture foreground window bounds clipped to the active monitor so we can both
    // avoid over-masking it with background denylisted windows AND prioritize its OCR text.
    let fg_rel_rect: Option<RECT> = {
        let mut r = RECT::default();
        if unsafe { GetWindowRect(fg_hwnd, &mut r) }.is_ok() {
            let fx0 = r.left.max(mon.left) - mon.left;
            let fy0 = r.top.max(mon.top) - mon.top;
            let fx1 = r.right.min(mon.right) - mon.left;
            let fy1 = r.bottom.min(mon.bottom) - mon.top;
            if fx1 > fx0 && fy1 > fy0 {
                Some(RECT {
                    left: fx0,
                    top: fy0,
                    right: fx1,
                    bottom: fy1,
                })
            } else {
                None
            }
        } else {
            None
        }
    };

    // 2. Enumerate visible top-level windows top-to-bottom (Z-order) on this monitor:
    // collect safe titles and privacy-denylisted rectangles to black-mask before OCR.
    struct EnumCtx<'a> {
        mon: RECT,
        fg_hwnd: HWND,
        fg_rel_rect: Option<RECT>,
        seen_fg: bool,
        denylist: &'a [String],
        visible_titles: Vec<String>,
        masked_rects: Vec<RECT>,
    }

    unsafe extern "system" fn enum_windows_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = &mut *(lparam.0 as *mut EnumCtx<'_>);
        if hwnd == ctx.fg_hwnd {
            ctx.seen_fg = true;
        }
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
            let rel = RECT {
                left: ix0 - ctx.mon.left,
                top: iy0 - ctx.mon.top,
                right: ix1 - ctx.mon.left,
                bottom: iy1 - ctx.mon.top,
            };
            if ctx.seen_fg {
                // Denylisted window is behind the active window: only mask exposed strips
                // outside the active window so we never black out the user's active chat/editor.
                if let Some(fg_r) = ctx.fg_rel_rect {
                    ctx.masked_rects.extend(subtract_rect(rel, fg_r));
                } else {
                    ctx.masked_rects.push(rel);
                }
            } else {
                ctx.masked_rects.push(rel);
            }
        } else if ctx.visible_titles.len() < 16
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
        fg_hwnd,
        fg_rel_rect,
        seen_fg: false,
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

    // 3. Preserve crisp 1:1 native pixels up to OCR_MAX_WIDTH (2560px) so 1080p/1440p
    // Discord/IDE fonts stay razor-sharp; only downscale 4K+ monitors.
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
            return Some((enum_ctx.visible_titles, Vec::new(), Vec::new()));
        }
        let mem_dc = CreateCompatibleDC(Some(screen_dc));
        if mem_dc.0.is_null() {
            ReleaseDC(None, screen_dc);
            return Some((enum_ctx.visible_titles, Vec::new(), Vec::new()));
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
                    return Some((enum_ctx.visible_titles, Vec::new(), Vec::new()));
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
        return Some((enum_ctx.visible_titles, Vec::new(), Vec::new()));
    }

    let sx = (dst_w as f64) / (mon_w as f64);
    let sy = (dst_h as f64) / (mon_h as f64);

    // 5. Black-mask every privacy-denylisted window rectangle in the captured BGRA buffer!
    let mut masked_bgra = bgra_bytes;
    if !enum_ctx.masked_rects.is_empty() {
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

    // Active window bounds in scaled OCR bitmap coordinates so we can tag lines inside
    // the active window (e.g. Discord) ahead of unrelated background windows.
    let fg_scaled: Option<(f32, f32, f32, f32)> = fg_rel_rect.map(|r| {
        (
            (r.left as f64 * sx) as f32,
            (r.top as f64 * sy) as f32,
            (r.right as f64 * sx) as f32,
            (r.bottom as f64 * sy) as f32,
        )
    });

    // 6. Run Windows built-in offline WinRT OcrEngine on the BGRA SoftwareBitmap.
    let mut active_ocr_lines: Vec<String> = Vec::new();
    let mut other_ocr_lines: Vec<String> = Vec::new();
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
                let in_active = fg_scaled.is_none_or(|(fx0, fy0, fx1, fy1)| {
                    if let Ok(words) = line.Words() {
                        if let Some(first_word) = words.into_iter().next() {
                            if let Ok(br) = first_word.BoundingRect() {
                                let cx = br.X + br.Width * 0.5;
                                let cy = br.Y + br.Height * 0.5;
                                return cx >= fx0 && cx <= fx1 && cy >= fy0 && cy <= fy1;
                            }
                        }
                    }
                    true
                });
                if in_active {
                    active_ocr_lines.push(trimmed.to_string());
                } else {
                    other_ocr_lines.push(trimmed.to_string());
                }
            }
        }
        Ok(())
    })();

    if let Err(e) = ocr_res {
        log::warn!("Windows display OCR unavailable/failed: {e}");
    } else {
        log::debug!(
            "Windows display OCR extracted {} active + {} background lines ({} titles, {} masked rects, {}x{}) in {:?}",
            active_ocr_lines.len(),
            other_ocr_lines.len(),
            enum_ctx.visible_titles.len(),
            enum_ctx.masked_rects.len(),
            dst_w,
            dst_h,
            started.elapsed()
        );
    }

    Some((enum_ctx.visible_titles, active_ocr_lines, other_ocr_lines))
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
            screen_context.clone()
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
        active_screen_text: if config.screen_context_enabled {
            screen_context
        } else {
            None
        },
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
            screen_context.clone()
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
        active_screen_text: if config.screen_context_enabled {
            screen_context
        } else {
            None
        },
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
            active_screen_text: None,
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
            matched_kubectl
                .iter()
                .any(|t| t == "kubectl" || t == "kubectl apply"),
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
        assert!(msg.contains("Tripo3D (heard as \"tripod\")"));
        assert!(msg.contains("Gemma 3"));
    }

    #[test]
    fn never_corrupts_everyday_english_speech_with_noisy_ide_sidebar_terms() {
        // Real T3 Code UI screen text that previously caused false positives in Rows 284-288.
        let ide_ocr = "\
personal-work QAWork ltsi Handy portfolio ppp-killer
Ask anything...
Published Possible Builds latest Neon High release ID Aryan Mandy All
Workload Ticket Repositories GitHub GH Actions screenshots queue clears Let
";
        let ctx = ContextCapture {
            app_name: "T3 Code (Nightly).exe".into(),
            window_title: "T3 Code".into(),
            active_screen_text: Some(ide_ocr.to_string()),
            full_screen_text: Some(ide_ocr.to_string()),
            ..Default::default()
        };

        // Row 288: "Mindy" SHOULD match "Mandy", and "QA work" SHOULD match "QAWork",
        // while "work", "Also", "screen thing", and "it's" MUST NOT be corrupted!
        let row_288 = "I think due to the last step, Mindy is completely broken. Also, I think the screen thing has become a bit too strong. I say work, but it attaches it as QA work. With it, it's also writing its own thoughts.";
        let m288 = match_screen_terms_for_context(row_288, Some(&ctx));
        assert!(
            m288.iter()
                .any(|m| m.spoken == "Mindy" && m.screen_term == "Mandy"),
            "expected Mindy -> Mandy, got {:?}",
            m288
        );
        for forbidden in ["QAWork", "ltsi", "Ask anything", "All"] {
            assert!(
                !m288.iter().any(|m| {
                    m.screen_term == forbidden && !m.spoken.eq_ignore_ascii_case("QA work")
                }),
                "must NOT falsely match {forbidden} in row 288, got {:?}",
                m288
            );
        }

        // Row 285: "reason" must NOT match "personal-work" / "personal"!
        let row_285 = "What is the reason why is it causing this to fail? It did not fail before.";
        let m285 = match_screen_terms_for_context(row_285, Some(&ctx));
        assert!(
            m285.is_empty(),
            "expected zero OCR matches for plain English row 285, got {:?}",
            m285
        );

        // Row 284: "workflow", "take", "repositories", "work" must NOT match Workload/Ticket/QAWork!
        let row_284 = "Can you let me know where can I use Google Colab in my workflow? If not as a replacement for GitHub actions, then you can take a look at my repositories and let me know where can I utilize Google Colab for the work that I do.";
        let m284 = match_screen_terms_for_context(row_284, Some(&ctx));
        assert!(
            !m284.iter().any(|m| matches!(
                m.screen_term.as_str(),
                "QAWork" | "Workload" | "Ticket" | "Repositories"
            )),
            "must NOT corrupt workflow/take/repositories/work in row 284, got {:?}",
            m284
        );

        // Row 287: "published", "it's", "clearly", "work", "build", "possible", "around", "meant", "replaced"
        let row_287 = "Okay, so now that it has been published, I want to say something that I think it's a bit too aggressive. Even the words I speak clearly are overlaid. If I say work, what we should really build is possible around what they actually meant when replaced.";
        let m287 = match_screen_terms_for_context(row_287, Some(&ctx));
        assert!(
            m287.is_empty(),
            "expected zero OCR matches for plain English row 287, got {:?}",
            m287
        );

        // Right-panel git branch rescue: "Sentry oni 3GS" and "Santoni 3js" -> "santioni-threejs"
        let branch_ocr = "Handy main\nportfolio santioni-threejs\naudio-interface master\n";
        let branch_ctx = ContextCapture {
            app_name: "T3 Code (Nightly).exe".into(),
            window_title: "T3 Code".into(),
            active_screen_text: Some(branch_ocr.to_string()),
            full_screen_text: Some(branch_ocr.to_string()),
            ..Default::default()
        };
        let m_sentry = match_screen_terms_for_context(
            "We are still working in the Handy main branch, and the Sentry oni 3GS project.",
            Some(&branch_ctx),
        );
        assert!(
            m_sentry
                .iter()
                .any(|m| m.spoken == "Sentry oni 3GS" && m.screen_term == "santioni-threejs"),
            "expected Sentry oni 3GS -> santioni-threejs, got {:?}",
            m_sentry
        );
        let m_santoni = match_screen_terms_for_context(
            "In the portfolio section it says Santoni 3js.",
            Some(&branch_ctx),
        );
        assert!(
            m_santoni
                .iter()
                .any(|m| m.spoken == "Santoni 3js" && m.screen_term == "santioni-threejs"),
            "expected Santoni 3js -> santioni-threejs, got {:?}",
            m_santoni
        );
    }

    #[test]
    fn rescues_discord_cachy_os_and_lowercase_chat_terms_without_false_positives() {
        let discord_ocr = "\
Axyl RUBY 01:57 AM
Yo guys I wanna install ryoku for both gaming and coding work, should I go with cachy os version or arch. I'd prefer it to be stable, I know arch is known to break things with updates
@Axyl RUBY Yo guys I wanna install ryoku for both gaming and coding work, should I go with cachy os version or arch
elite ball knower FMHY 02:18 AM
they're both arch
Fyt RYKU 02:26 AM
cachy is just arch with a few more features
Kranczson COS 02:43 AM
I've been using vanilla cachyos on kde for over a year, I never had any stability issues, everything always worked and it automatically takes snapshots of the system so you can always go back
Ryoku does it too, and I love cachyos so I use the cachy version
Prime_79 TQQ 02:51 AM
You can try out nixos if you want a really stable system, but you gotta learn some things for that so..
Neur0map RYKU 03:11 AM
Check https://tripo3d.ai/app and wireguard, zustand, kerberos, supabase
";
        let ctx = ContextCapture {
            app_name: "Discord.exe".into(),
            window_title: "Discord".into(),
            active_screen_text: Some(discord_ocr.to_string()),
            full_screen_text: Some(discord_ocr.to_string()),
            ..Default::default()
        };

        // 1. Exact user scenario: "Cash OS" -> "cachy os"/"cachyos", while "broke" must NOT become "break".
        let transcript = "Thank you guys for your helpful suggestions. I think I'm going to go with Cash OS for now because I already have a system with Arch Linux installed and it broke multiple times itself due to updates. So I think I'm going to try Cash OS for now.";
        let matches = match_screen_terms_for_context(transcript, Some(&ctx));
        assert!(
            matches
                .iter()
                .any(|m| m.spoken.eq_ignore_ascii_case("Cash OS")
                    && (m.screen_term.eq_ignore_ascii_case("cachy os")
                        || m.screen_term.eq_ignore_ascii_case("cachyos"))
                    && m.auto_replace),
            "expected auto_replace match for Cash OS -> cachy os/cachyos, got {:?}",
            matches
        );
        assert!(
            !matches
                .iter()
                .any(|m| m.spoken.eq_ignore_ascii_case("broke")
                    || m.screen_term.eq_ignore_ascii_case("break")),
            "must NOT match common word broke -> break, got {:?}",
            matches
        );

        let rescued = apply_screen_term_replacements(transcript, Some(&ctx));
        assert!(
            !rescued.contains("Cash OS"),
            "expected all occurrences of Cash OS to be replaced, got: {rescued}"
        );
        assert!(
            rescued.contains("cachy os") || rescued.contains("cachyos"),
            "expected cachy os/cachyos in rescued output, got: {rescued}"
        );
        assert!(
            rescued.contains("it broke multiple times itself due to updates"),
            "expected normal English clause untouched, got: {rescued}"
        );

        // 2. Other lowercase chat terms, voiced/unvoiced slips, trigrams, leet-speak & URL sub-tokens.
        let chat_transcript =
            "I want roku, nick sauce, wire card, zoo stand, curb bros, sub a base, neuro map, and tripod";
        let chat_rescued = apply_screen_term_replacements(chat_transcript, Some(&ctx));
        assert!(
            chat_rescued.contains("ryoku") || chat_rescued.contains("Ryoku"),
            "expected ryoku in: {chat_rescued}"
        );
        assert!(
            chat_rescued.contains("nixos"),
            "expected nixos in: {chat_rescued}"
        );
        assert!(
            chat_rescued.contains("wireguard"),
            "expected wireguard in: {chat_rescued}"
        );
        assert!(
            chat_rescued.contains("zustand"),
            "expected zustand in: {chat_rescued}"
        );
        assert!(
            chat_rescued.contains("kerberos"),
            "expected kerberos in: {chat_rescued}"
        );
        assert!(
            chat_rescued.contains("supabase"),
            "expected supabase in: {chat_rescued}"
        );
        assert!(
            chat_rescued.contains("Neur0map"),
            "expected Neur0map in: {chat_rescued}"
        );
        assert!(
            chat_rescued.contains("tripo3d"),
            "expected URL sub-token tripo3d in: {chat_rescued}"
        );

        // 3. Common spoken unigram ("cash") must NOT be blindly force-replaced without LLM context.
        let money_sentence = "I paid in cash for lunch today.";
        let money_rescued = apply_screen_term_replacements(money_sentence, Some(&ctx));
        assert_eq!(
            money_rescued, money_sentence,
            "common spoken unigram 'cash' should not be deterministically overwritten"
        );
    }

    #[test]
    fn scans_dense_screen_beyond_previous_1800_candidate_limit() {
        let mut dense = String::new();
        for i in 0..2400 {
            dense.push_str(&format!("MemberName{i} channeltopic{i}\n"));
        }
        dense.push_str("Final message at bottom: try cachyos today\n");

        let ctx = ContextCapture {
            app_name: "Discord.exe".into(),
            window_title: "Discord".into(),
            active_screen_text: Some(dense.clone()),
            full_screen_text: Some(dense),
            ..Default::default()
        };
        let rescued = apply_screen_term_replacements("I will try Cash OS today", Some(&ctx));
        assert!(
            rescued.contains("cachyos"),
            "expected bottom-of-screen cachyos to be rescued even after 2400+ terms, got: {rescued}"
        );
    }

    #[test]
    fn rescues_oov_gibberish_matching_repeated_active_screen_terms_and_guards_singletons() {
        let repeated_discord = "\
u1: Anyone tried omarchy with hyprland and waybar?
u2: Yeah omarchy on hyprland is great, I pair waybar with alacritty and neovim
u3: I switched from bazzite to cachyos, also testing ghostty and zellij
u4: bazzite is solid too, cachyos + ghostty + zellij + alacritty + neovim works awesome
u5: Also check ryoku, archcraft, and elixir on arch
u6: ryoku and archcraft with elixir are super nice
";
        let ctx = ContextCapture {
            app_name: "Discord.exe".into(),
            window_title: "Discord".into(),
            screen_context: Some(
                "u1: Anyone tried omarchy with hyprland and waybar? | u2: Yeah omarchy on hyprland is great"
                    .into(),
            ),
            active_screen_text: Some(repeated_discord.to_string()),
            full_screen_text: Some(repeated_discord.to_string()),
            ..Default::default()
        };

        // 1. OOV / gibberish spoken words with starting-letter slips, vowel mangling, nasal/labial
        //    swaps, and hard-ch /k/ splits MUST rescue to the repeated active-screen terms!
        let cases = [
            ("I want to try omarki tonight", "omarchy"),
            ("I want to try amarchy tonight", "omarchy"),
            ("I want to try oh marky tonight", "omarchy"),
            ("my iperland config broke", "hyprland"),
            ("I switched to lacrity terminal", "alacritty"),
            ("editing code in neovin daily", "neovim"),
            ("gaming on baside is smooth", "bazzite"),
            ("testing costy terminal emulator", "ghostty"),
            ("customizing my wayfar setup", "waybar"),
            ("running sellich multiplexer", "zellij"),
            ("installing reoko on my laptop", "ryoku"),
            ("installing yoku on my laptop", "ryoku"),
            ("trying kacyos this weekend", "cachyos"),
            ("trying ashy os this weekend", "cachyos"),
            ("booting ark raft live iso", "archcraft"),
            ("learning alixer backend", "elixir"),
        ];
        for (spoken, expected) in cases {
            let rescued = apply_screen_term_replacements(spoken, Some(&ctx));
            assert!(
                rescued.to_ascii_lowercase().contains(expected),
                "expected '{spoken}' -> contain '{expected}', got: '{rescued}'"
            );
        }

        // 2. Verbatim on-screen word ("arch") MUST NEVER be treated as gibberish and turned into "omarchy".
        let arch_sentence = "I already use arch on my desktop.";
        assert_eq!(
            apply_screen_term_replacements(arch_sentence, Some(&ctx)),
            arch_sentence
        );

        // 3. Normal English words (both common and less-common non-list words) MUST NEVER be corrupted!
        let normal_sentence = "My brother drank coffee on his laptop in the garden near a plastic basket, mirror, barber, rodeo, tokyo, kiosk, and banana.";
        assert_eq!(
            apply_screen_term_replacements(normal_sentence, Some(&ctx)),
            normal_sentence,
            "everyday English words must stay untouched even with many repeated Discord terms"
        );

        // 4. Single-occurrence guard (including deduplication when `screen_context` echoes
        //    `active_screen_text`!): words appearing ONLY ONCE on screen MUST NOT trigger
        //    the relaxed gibberish tier.
        let single_line = "Only once: omarchy hyprland zellij bazzite ryoku alacritty cachyos";
        let single_ctx = ContextCapture {
            app_name: "Discord.exe".into(),
            window_title: "Discord".into(),
            screen_context: Some(single_line.to_string()),
            active_screen_text: Some(single_line.to_string()),
            full_screen_text: Some(single_line.to_string()),
            ..Default::default()
        };
        for untouched in [
            "my iperland config",
            "running sellich",
            "gaming on baside",
            "installing yoku",
            "try amarchy",
            "switched to lacrity",
            "trying ashy os",
        ] {
            let out = apply_screen_term_replacements(untouched, Some(&single_ctx));
            assert_eq!(
                out, untouched,
                "single-occurrence screen term must NOT trigger relaxed gibberish rescue for '{untouched}', got '{out}'"
            );
        }

        // 5. Layer 2: `<context>` injects compact `Repeated terms on screen` for Stage-2 LLM
        //    contextual nonsense rescue (e.g. "I installed cash on my laptop") without including
        //    common English words or single-occurrence terms.
        let msg = format_user_message_with_context("I installed cash on my laptop", Some(&ctx));
        assert!(
            msg.contains("Repeated terms on screen"),
            "expected Repeated terms on screen line in <context>, got:\n{msg}"
        );
        assert!(
            msg.contains("cachyos") && msg.contains("omarchy"),
            "expected repeated Discord topic terms in <context>, got:\n{msg}"
        );
        assert!(
            !msg.contains("Repeated terms on screen (use ONLY if a word in <transcript> is gibberish or makes no sense in context and sounds like one of these): updates"),
            "common English words must not be listed in Repeated terms on screen:\n{msg}"
        );

        let single_msg =
            format_user_message_with_context("I installed cash on my laptop", Some(&single_ctx));
        assert!(
            !single_msg.contains("Repeated terms on screen"),
            "single-occurrence words (even mirrored in screen_context) must NOT produce Repeated terms on screen:\n{single_msg}"
        );

        // 6. Single-pass `analyze_screen_context` matches `match_screen_terms_for_context`
        //    and produces repeated active-window terms without a second corpus pass.
        let analysis = analyze_screen_context("I installed cash and omarki today", Some(&ctx));
        assert!(
            analysis
                .matches
                .iter()
                .any(|m| m.screen_term.eq_ignore_ascii_case("omarchy") && m.auto_replace),
            "expected omarchy in single-pass analysis, got {:?}",
            analysis.matches
        );
        assert!(
            analysis
                .repeated_terms
                .iter()
                .any(|t| t.eq_ignore_ascii_case("cachyos")),
            "expected cachyos in single-pass repeated_terms, got {:?}",
            analysis.repeated_terms
        );
        // Verify single-pass phonetic_key matches all digraph rules cleanly.
        assert_eq!(phonetic_key("cachyos"), "kXs");
        assert_eq!(phonetic_key("cash os"), "kXs");
        assert_eq!(phonetic_key("ghostty"), "ost");
        assert_eq!(phonetic_key("santioni-threejs"), "sntn3gs");
        assert_eq!(phonetic_key("Neur0map"), "nrmp");
    }
}
