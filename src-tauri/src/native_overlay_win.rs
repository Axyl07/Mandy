//! Pure-Rust native Win32 layered recording overlay.
//!
//! Renders Mandy's recording pill, Live streaming transcript card, working
//! spinner, and notices directly onto a hardware-composited `WS_EX_LAYERED`
//! window via `UpdateLayeredWindow`, eliminating the background Chromium
//! WebView2 renderer + GPU/browser/network/storage helper processes when
//! Settings is closed (~0.3 MB RAM, 0 MB VRAM, 0.00% idle CPU, <0.5 ms reveal).
//!
//! Set `HANDY_WEBVIEW_OVERLAY=1` to fall back to the upstream WebView2 overlay.

#![cfg(target_os = "windows")]

use crate::managers::transcription::{StreamPhase, StreamWorkKind};
use crate::notices::{Notice, NoticeLevel};
use crate::overlay::{
    get_monitor_with_cursor_for_native, windows_overlay_bounds_pub, windows_text_scale_factor_pub,
};
use crate::settings::{self, AppTheme, OverlayPosition};
use crate::tray_i18n::get_tray_translations;
use crate::TranscriptionCoordinator;
use log::{debug, error};
use once_cell::sync::OnceCell;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{
    COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DeleteDC, DeleteObject, DrawTextW, GetDC,
    ReleaseDC, SelectObject, SetBkMode, SetTextColor, AC_SRC_ALPHA, AC_SRC_OVER,
    ANTIALIASED_QUALITY, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, CLIP_DEFAULT_PRECIS,
    DEFAULT_CHARSET, DIB_RGB_COLORS, DRAW_TEXT_FORMAT, DT_CALCRECT, DT_CENTER, DT_END_ELLIPSIS,
    DT_LEFT, DT_NOPREFIX, DT_SINGLELINE, DT_TOP, DT_VCENTER, DT_WORDBREAK, FW_MEDIUM, FW_NORMAL,
    HBITMAP, HDC, HFONT, HGDIOBJ, OUT_DEFAULT_PRECIS, TRANSPARENT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetCursorPos, GetMessageW,
    GetWindowLongPtrW, KillTimer, LoadCursorW, PostMessageW, RegisterClassW, SetCursor, SetTimer,
    SetWindowLongPtrW, SetWindowPos, ShowWindow, UpdateLayeredWindow, GWLP_USERDATA, HWND_TOPMOST,
    IDC_ARROW, IDC_HAND, MA_NOACTIVATE, MSG, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
    SWP_SHOWWINDOW, SW_HIDE, ULW_ALPHA, WM_APP, WM_LBUTTONUP, WM_MOUSEACTIVATE, WM_SETCURSOR,
    WM_TIMER, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_POPUP,
};

const CLASS_NAME: PCWSTR = w!("MandyNativeOverlayWindow");
const WM_APP_SYNC: u32 = WM_APP + 1;
const ANIM_TIMER_ID: usize = 1;
const ANIM_INTERVAL_MS: u32 = 16; // ~60 FPS while visible, 0 Hz while hidden

const COMPACT_WIN_W: f64 = 266.0;
const COMPACT_WIN_H: f64 = 50.0;
const STREAM_WIN_W: f64 = 400.0;
const STREAM_WIN_H: f64 = 120.0;

const REST_PILL_W: f32 = 172.0;
const LIVE_PILL_W: f32 = 184.0;
const WORK_PILL_W: f32 = 216.0;
const OPEN_CARD_W: f32 = 392.0;
const BASE_ROW_H: f32 = 40.0;
const TEXT_AREA_H: f32 = 68.0;
const WAVE_BARS: usize = 9;
const SLOW_MODEL_LOAD: Duration = Duration::from_secs(2);
const FADE_OUT_MS: f32 = 220.0;

pub fn is_enabled() -> bool {
    !crate::utils::env_flag_enabled("HANDY_WEBVIEW_OVERLAY")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OverlayMode {
    Recording,
    Streaming,
    Transcribing,
    Processing,
    Notice,
    LiveNotice,
}

impl OverlayMode {
    fn from_str(s: &str) -> Self {
        match s {
            "streaming" => Self::Streaming,
            "transcribing" => Self::Transcribing,
            "processing" => Self::Processing,
            "notice" => Self::Notice,
            "live_notice" => Self::LiveNotice,
            _ => Self::Recording,
        }
    }

    fn is_live(self) -> bool {
        matches!(self, Self::Streaming | Self::LiveNotice)
    }

    fn is_notice(self) -> bool {
        matches!(self, Self::Notice | Self::LiveNotice)
    }
}

#[derive(Clone, Copy)]
struct RectF {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl RectF {
    fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

#[derive(Clone, Copy)]
struct Palette {
    bg: [u8; 4],     // RGBA
    border: [u8; 4], // RGBA
    accent: [u8; 4], // RGBA
    accent_soft: [u8; 4],
    text: [u8; 4],    // RGBA
    muted: [u8; 4],   // RGBA
    warning: [u8; 4], // RGBA
    error: [u8; 4],   // RGBA
    hover_wash: [u8; 4],
}

fn dark_palette() -> Palette {
    Palette {
        bg: [0x19, 0x1f, 0x20, 250],
        border: [0xf4, 0xf8, 0xf8, 36],
        accent: [0x38, 0x89, 0x89, 255],
        accent_soft: [0x38, 0x89, 0x89, 56],
        text: [0xf4, 0xf8, 0xf8, 255],
        muted: [0x9c, 0xa9, 0xaa, 255],
        warning: [0xfb, 0xbf, 0x24, 255],
        error: [0xf8, 0x71, 0x71, 255],
        hover_wash: [0xf4, 0xf8, 0xf8, 26],
    }
}

fn light_palette() -> Palette {
    Palette {
        bg: [0xf7, 0xfb, 0xfb, 250],
        border: [0x0d, 0x15, 0x16, 32],
        accent: [0x26, 0x7d, 0x7f, 255],
        accent_soft: [0x26, 0x7d, 0x7f, 52],
        text: [0x0d, 0x15, 0x16, 255],
        muted: [0x55, 0x64, 0x65, 255],
        warning: [0xd9, 0x77, 0x06, 255],
        error: [0xdc, 0x26, 0x26, 255],
        hover_wash: [0x0d, 0x15, 0x16, 20],
    }
}

fn resolve_palette(theme: AppTheme) -> Palette {
    match theme {
        AppTheme::Light => light_palette(),
        AppTheme::Dark => dark_palette(),
        AppTheme::System => {
            let is_light = winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER)
                .open_subkey(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
                .and_then(|key| key.get_value::<u32, _>("AppsUseLightTheme"))
                .map(|v| v != 0)
                .unwrap_or(false);
            if is_light {
                light_palette()
            } else {
                dark_palette()
            }
        }
    }
}

struct OverlayState {
    visible: bool,
    hiding: bool,
    hide_started: Option<Instant>,
    shown_at: Instant,
    mode: OverlayMode,
    position: OverlayPosition,
    palette: Palette,
    capture_ready: bool,
    ready_at: Option<Instant>,
    phase: StreamPhase,
    work_kind: StreamWorkKind,
    model_loading: bool,
    model_load_started: Option<Instant>,
    load_notice_shown: bool,
    levels: [f32; WAVE_BARS],
    target_levels: [f32; WAVE_BARS],
    committed: String,
    tentative: String,
    notice: Option<Notice>,
    notice_title: String,
    // Window geometry in physical screen pixels (kept in sync with monitor/DPI).
    win_x: i32,
    win_y: i32,
    win_w: i32,
    win_h: i32,
    scale: f32,
    // Smooth animated geometry (logical px)
    cur_card_w: f32,
    cur_open_t: f32,
    cur_opacity: f32,
    // Interactive hit-test regions (physical px relative to window)
    stop_rect: Option<RectF>,
    cancel_rect: Option<RectF>,
    hover_stop: bool,
    hover_cancel: bool,
    needs_bounds_update: bool,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            visible: false,
            hiding: false,
            hide_started: None,
            shown_at: Instant::now(),
            mode: OverlayMode::Recording,
            position: OverlayPosition::Bottom,
            palette: dark_palette(),
            capture_ready: false,
            ready_at: None,
            phase: StreamPhase::Listening,
            work_kind: StreamWorkKind::Transcribing,
            model_loading: false,
            model_load_started: None,
            load_notice_shown: false,
            levels: [0.0; WAVE_BARS],
            target_levels: [0.0; WAVE_BARS],
            committed: String::new(),
            tentative: String::new(),
            notice: None,
            notice_title: String::new(),
            win_x: 0,
            win_y: 0,
            win_w: 266,
            win_h: 50,
            scale: 1.0,
            cur_card_w: REST_PILL_W,
            cur_open_t: 0.0,
            cur_opacity: 0.0,
            stop_rect: None,
            cancel_rect: None,
            hover_stop: false,
            hover_cancel: false,
            needs_bounds_update: true,
        }
    }
}

struct Shared {
    app: AppHandle,
    state: Mutex<OverlayState>,
    /// Raw HWND as `isize` so cross-thread `PostMessageW` is Send+Sync.
    hwnd: std::sync::atomic::AtomicIsize,
}

static INSTANCE: OnceCell<Arc<Shared>> = OnceCell::new();

fn wake_overlay(shared: &Shared) {
    let raw = shared.hwnd.load(std::sync::atomic::Ordering::Acquire);
    if raw != 0 {
        unsafe {
            let _ = PostMessageW(
                Some(HWND(raw as *mut std::ffi::c_void)),
                WM_APP_SYNC,
                WPARAM(0),
                LPARAM(0),
            );
        }
    }
}

/// Initialize the native overlay window thread once.
pub fn init(app: &AppHandle) {
    if !is_enabled() {
        return;
    }
    INSTANCE.get_or_init(|| {
        let shared = Arc::new(Shared {
            app: app.clone(),
            state: Mutex::new(OverlayState::default()),
            hwnd: std::sync::atomic::AtomicIsize::new(0),
        });
        let thread_shared = Arc::clone(&shared);
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let _ = std::thread::Builder::new()
            .name("mandy-native-overlay".into())
            .spawn(move || run_window_thread(thread_shared, tx));
        // Wait briefly for window creation so immediate show calls have a valid HWND.
        let _ = rx.recv_timeout(Duration::from_secs(2));
        shared
    });
}

fn compute_target_bounds(app: &AppHandle, mode: OverlayMode) -> (i32, i32, i32, i32, f32) {
    let (logical_w, logical_h) = if mode.is_live() {
        (STREAM_WIN_W, STREAM_WIN_H)
    } else {
        (COMPACT_WIN_W, COMPACT_WIN_H)
    };
    let text_scale = windows_text_scale_factor_pub();
    let position = settings::get_settings(app).overlay_position;
    if let Some(monitor) = get_monitor_with_cursor_for_native(app) {
        let scale = monitor.scale_factor();
        let (x, y, w, h) = windows_overlay_bounds_pub(
            *monitor.position(),
            *monitor.size(),
            scale,
            text_scale,
            logical_w,
            logical_h,
            position,
        );
        return (x, y, w, h, (scale * text_scale) as f32);
    }
    (
        100,
        100,
        logical_w.round() as i32,
        logical_h.round() as i32,
        text_scale as f32,
    )
}

pub fn show(app: &AppHandle, state_str: &str) {
    init(app);
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    let mode = OverlayMode::from_str(state_str);
    let app_settings = settings::get_settings(app);
    let (x, y, w, h, scale) = compute_target_bounds(app, mode);
    let palette = resolve_palette(app_settings.theme);

    if let Ok(mut st) = shared.state.lock() {
        let was_visible = st.visible && !st.hiding;
        st.visible = true;
        st.hiding = false;
        st.hide_started = None;
        if !was_visible {
            st.shown_at = Instant::now();
            st.cur_opacity = 0.0;
        }
        st.mode = mode;
        st.position = app_settings.overlay_position;
        st.palette = palette;
        if !mode.is_notice() {
            st.notice = None;
            st.notice_title.clear();
        }
        if matches!(mode, OverlayMode::Recording | OverlayMode::Streaming) {
            st.capture_ready = false;
            st.ready_at = None;
            st.levels = [0.0; WAVE_BARS];
            st.target_levels = [0.0; WAVE_BARS];
            st.committed.clear();
            st.tentative.clear();
            st.phase = StreamPhase::Listening;
            st.work_kind = StreamWorkKind::Transcribing;
            st.load_notice_shown = false;
            st.cur_open_t = 0.0;
            st.cur_card_w = if mode == OverlayMode::Streaming {
                LIVE_PILL_W
            } else {
                REST_PILL_W
            };
        }
        st.win_x = x;
        st.win_y = y;
        st.win_w = w;
        st.win_h = h;
        st.scale = scale;
        st.needs_bounds_update = true;
    }
    wake_overlay(shared);
}

pub fn hide() {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    if let Ok(mut st) = shared.state.lock() {
        if !st.visible || st.hiding {
            return;
        }
        st.hiding = true;
        st.hide_started = Some(Instant::now());
        st.capture_ready = false;
    }
    wake_overlay(shared);
}

pub fn set_recording_ready() {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    if let Ok(mut st) = shared.state.lock() {
        st.capture_ready = true;
        st.ready_at = Some(Instant::now());
    }
    wake_overlay(shared);
}

pub fn set_levels(levels: &[f32]) {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    if let Ok(mut st) = shared.state.lock() {
        if !st.visible {
            return;
        }
        for i in 0..WAVE_BARS {
            st.target_levels[i] = levels.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        }
    }
}

pub fn set_stream_text(committed: String, tentative: String) {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    if let Ok(mut st) = shared.state.lock() {
        st.committed = committed;
        st.tentative = tentative;
    }
    wake_overlay(shared);
}

pub fn set_stream_phase(phase: StreamPhase, kind: Option<StreamWorkKind>) {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    if let Ok(mut st) = shared.state.lock() {
        st.phase = phase;
        if let Some(k) = kind {
            st.work_kind = k;
        }
    }
    wake_overlay(shared);
}

pub fn set_model_loading(loading: bool) {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    if let Ok(mut st) = shared.state.lock() {
        st.model_loading = loading;
        st.model_load_started = loading.then(Instant::now);
        if !loading {
            // Keep `load_notice_shown` latched for the active session just like React UI.
        }
    }
    wake_overlay(shared);
}

pub fn set_notice(app: &AppHandle, notice: Notice) {
    init(app);
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    let locale = settings::get_settings(app).app_language;
    let strings = get_tray_translations(Some(locale));
    let title = notice.code.tray_title(&strings).to_string();
    if let Ok(mut st) = shared.state.lock() {
        st.notice = Some(notice);
        st.notice_title = title;
    }
    wake_overlay(shared);
}

pub fn update_position(app: &AppHandle) {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    let (mode, visible) = match shared.state.lock() {
        Ok(st) => (st.mode, st.visible),
        Err(_) => return,
    };
    if !visible {
        return;
    }
    let app_settings = settings::get_settings(app);
    let (x, y, w, h, scale) = compute_target_bounds(app, mode);
    if let Ok(mut st) = shared.state.lock() {
        st.position = app_settings.overlay_position;
        st.palette = resolve_palette(app_settings.theme);
        st.win_x = x;
        st.win_y = y;
        st.win_w = w;
        st.win_h = h;
        st.scale = scale;
        st.needs_bounds_update = true;
    }
    wake_overlay(shared);
}

// ============================================================================
// Win32 window thread + message loop
// ============================================================================

struct Canvas {
    dc: HDC,
    bmp: HBITMAP,
    old_obj: HGDIOBJ,
    bits: *mut u8,
    w: i32,
    h: i32,
}

impl Canvas {
    unsafe fn new(screen_dc: HDC, w: i32, h: i32) -> Option<Self> {
        let w = w.max(1);
        let h = h.max(1);
        let dc = CreateCompatibleDC(Some(screen_dc));
        if dc.0.is_null() {
            return None;
        }
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let Ok(bmp) = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0)
        else {
            let _ = DeleteDC(dc);
            return None;
        };
        if bmp.0.is_null() || bits_ptr.is_null() {
            let _ = DeleteDC(dc);
            return None;
        }
        let old_obj = SelectObject(dc, HGDIOBJ(bmp.0));
        Some(Self {
            dc,
            bmp,
            old_obj,
            bits: bits_ptr as *mut u8,
            w,
            h,
        })
    }

    fn clear(&mut self) {
        unsafe {
            std::ptr::write_bytes(self.bits, 0, (self.w * self.h * 4) as usize);
        }
    }

    fn pixels_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.bits, (self.w * self.h * 4) as usize) }
    }

    fn pixels(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.bits, (self.w * self.h * 4) as usize) }
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old_obj);
            let _ = DeleteObject(HGDIOBJ(self.bmp.0));
            let _ = DeleteDC(self.dc);
        }
    }
}

struct WindowRuntime {
    shared: Arc<Shared>,
    timer_running: bool,
    canvas: Option<Canvas>,
    text_scratch: Option<Canvas>,
    cached_scale_key: i32,
    font_label: Option<HFONT>,
    font_stream: Option<HFONT>,
    font_timer: Option<HFONT>,
}

impl WindowRuntime {
    fn ensure_canvases(&mut self, screen_dc: HDC, w: i32, h: i32) -> bool {
        let needs_alloc = self
            .canvas
            .as_ref()
            .map(|c| c.w != w || c.h != h)
            .unwrap_or(true);
        if needs_alloc {
            self.canvas = unsafe { Canvas::new(screen_dc, w, h) };
            self.text_scratch = unsafe { Canvas::new(screen_dc, w, h) };
        }
        self.canvas.is_some() && self.text_scratch.is_some()
    }

    fn ensure_fonts(&mut self, scale: f32) {
        let key = (scale * 100.0).round() as i32;
        if self.cached_scale_key == key && self.font_label.is_some() {
            return;
        }
        unsafe {
            for f in [
                self.font_label.take(),
                self.font_stream.take(),
                self.font_timer.take(),
            ]
            .into_iter()
            .flatten()
            {
                let _ = DeleteObject(HGDIOBJ(f.0));
            }
            let make_font = |px: f32, weight: i32, italic: bool| -> HFONT {
                CreateFontW(
                    -(px * scale).round().max(9.0) as i32,
                    0,
                    0,
                    0,
                    weight,
                    u32::from(italic),
                    0,
                    0,
                    DEFAULT_CHARSET.0 as u32,
                    OUT_DEFAULT_PRECIS.0 as u32,
                    CLIP_DEFAULT_PRECIS.0 as u32,
                    ANTIALIASED_QUALITY.0 as u32,
                    0,
                    w!("Segoe UI"),
                )
            };
            self.font_label = Some(make_font(12.5, FW_MEDIUM.0 as i32, false));
            self.font_stream = Some(make_font(14.5, FW_NORMAL.0 as i32, true));
            self.font_timer = Some(make_font(11.5, FW_MEDIUM.0 as i32, false));
        }
        self.cached_scale_key = key;
    }

    fn release_surfaces(&mut self) {
        self.canvas = None;
        self.text_scratch = None;
    }
}

impl Drop for WindowRuntime {
    fn drop(&mut self) {
        unsafe {
            for f in [
                self.font_label.take(),
                self.font_stream.take(),
                self.font_timer.take(),
            ]
            .into_iter()
            .flatten()
            {
                let _ = DeleteObject(HGDIOBJ(f.0));
            }
        }
    }
}

fn run_window_thread(shared: Arc<Shared>, ready: std::sync::mpsc::Sender<()>) {
    unsafe {
        let hinstance = match GetModuleHandleW(PCWSTR::null()) {
            Ok(h) => HINSTANCE(h.0),
            Err(e) => {
                error!("Native overlay GetModuleHandleW failed: {e}");
                let _ = ready.send(());
                return;
            }
        };

        let wc = WNDCLASSW {
            lpfnWndProc: Some(overlay_wnd_proc),
            hInstance: hinstance,
            lpszClassName: CLASS_NAME,
            ..Default::default()
        };
        RegisterClassW(&wc);

        let ex_style = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
        let hwnd = match CreateWindowExW(
            ex_style,
            CLASS_NAME,
            w!("Recording"),
            WS_POPUP,
            0,
            0,
            266,
            50,
            None,
            None,
            Some(hinstance),
            None,
        ) {
            Ok(hwnd) => hwnd,
            Err(e) => {
                error!("Native overlay CreateWindowExW failed: {e}");
                let _ = ready.send(());
                return;
            }
        };

        let runtime = Box::new(WindowRuntime {
            shared: Arc::clone(&shared),
            timer_running: false,
            canvas: None,
            text_scratch: None,
            cached_scale_key: 0,
            font_label: None,
            font_stream: None,
            font_timer: None,
        });
        let raw_rt = Box::into_raw(runtime);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, raw_rt as isize);

        shared
            .hwnd
            .store(hwnd.0 as isize, std::sync::atomic::Ordering::Release);
        debug!("Native Win32 layered overlay initialized (zero WebView2)");
        let _ = ready.send(());

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            DispatchMessageW(&msg);
        }

        // Cleanup if message loop ever terminates.
        let _ = Box::from_raw(raw_rt);
    }
}

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let rt_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut WindowRuntime;
    match msg {
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_SETCURSOR => {
            let over_interactive = if !rt_ptr.is_null() {
                let rt = &*rt_ptr;
                rt.shared
                    .state
                    .lock()
                    .map(|st| st.hover_stop || st.hover_cancel || st.mode.is_notice())
                    .unwrap_or(false)
            } else {
                false
            };
            let cursor_id = if over_interactive {
                IDC_HAND
            } else {
                IDC_ARROW
            };
            if let Ok(cursor) = LoadCursorW(None, cursor_id) {
                SetCursor(Some(cursor));
            }
            LRESULT(1)
        }
        WM_LBUTTONUP => {
            if !rt_ptr.is_null() {
                handle_click(&*rt_ptr, lparam);
            }
            LRESULT(0)
        }
        WM_APP_SYNC | WM_TIMER => {
            if !rt_ptr.is_null() {
                tick_and_render(hwnd, &mut *rt_ptr);
            }
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn handle_click(rt: &WindowRuntime, lparam: LPARAM) {
    let x = (lparam.0 & 0xffff) as i16 as f32;
    let y = ((lparam.0 >> 16) & 0xffff) as i16 as f32;
    let action = match rt.shared.state.lock() {
        Ok(st) => {
            if !st.visible || st.hiding {
                None
            } else if st.mode.is_notice() {
                Some("dismiss_notice")
            } else if st.stop_rect.is_some_and(|r| r.contains(x, y)) {
                Some("finish")
            } else if st.cancel_rect.is_some_and(|r| r.contains(x, y)) {
                Some("cancel")
            } else {
                None
            }
        }
        Err(_) => None,
    };

    let app = rt.shared.app.clone();
    match action {
        Some("dismiss_notice") => {
            crate::overlay::dismiss_overlay_notice(&app);
        }
        Some("finish") => {
            if let Some(coordinator) = app.try_state::<TranscriptionCoordinator>() {
                coordinator.finish_recording();
            }
        }
        Some("cancel") => {
            crate::utils::cancel_current_operation(&app);
        }
        _ => {}
    }
}

fn tick_and_render(hwnd: HWND, rt: &mut WindowRuntime) {
    let now = Instant::now();
    let mut should_hide = false;
    let mut should_be_visible = false;
    let mut bounds_update = None;

    // 1. Update animations & snapshot render data under lock.
    let snap = {
        let Ok(mut st) = rt.shared.state.lock() else {
            return;
        };

        if !st.visible {
            should_hide = true;
            None
        } else {
            // Smooth opacity fade-in / fade-out
            if st.hiding {
                let elapsed_ms = st
                    .hide_started
                    .map(|t| t.elapsed().as_secs_f32() * 1000.0)
                    .unwrap_or(FADE_OUT_MS);
                let t = (1.0 - elapsed_ms / FADE_OUT_MS).clamp(0.0, 1.0);
                st.cur_opacity = t;
                if t <= 0.001 {
                    st.visible = false;
                    st.hiding = false;
                    st.hide_started = None;
                    st.notice = None;
                    st.notice_title.clear();
                    st.committed.clear();
                    st.tentative.clear();
                    st.stop_rect = None;
                    st.cancel_rect = None;
                    st.hover_stop = false;
                    st.hover_cancel = false;
                    should_hide = true;
                    None
                } else {
                    Some(advance_and_snapshot(&mut st, now, &mut bounds_update))
                }
            } else {
                let fade_in =
                    (st.shown_at.elapsed().as_secs_f32() * 1000.0 / 140.0).clamp(0.0, 1.0);
                st.cur_opacity = fade_in;
                should_be_visible = true;
                Some(advance_and_snapshot(&mut st, now, &mut bounds_update))
            }
        }
    };

    if should_hide {
        unsafe {
            if rt.timer_running {
                let _ = KillTimer(Some(hwnd), ANIM_TIMER_ID);
                rt.timer_running = false;
            }
            let _ = ShowWindow(hwnd, SW_HIDE);
        }
        // Release offscreen DIBs when hidden so idle memory stays near zero.
        rt.release_surfaces();
        return;
    }

    let Some(frame) = snap else {
        return;
    };

    // Start 60 FPS animation timer while visible.
    if !rt.timer_running {
        unsafe {
            SetTimer(Some(hwnd), ANIM_TIMER_ID, ANIM_INTERVAL_MS, None);
        }
        rt.timer_running = true;
    }

    // Update cursor hover state without needing TrackMouseEvent.
    let mut pt = POINT::default();
    let (hover_stop, hover_cancel) = if unsafe { GetCursorPos(&mut pt) }.is_ok() {
        let rx = (pt.x - frame.win_x) as f32;
        let ry = (pt.y - frame.win_y) as f32;
        (
            frame.stop_rect.is_some_and(|r| r.contains(rx, ry)),
            frame.cancel_rect.is_some_and(|r| r.contains(rx, ry)),
        )
    } else {
        (false, false)
    };

    if let Ok(mut st) = rt.shared.state.lock() {
        st.stop_rect = frame.stop_rect;
        st.cancel_rect = frame.cancel_rect;
        st.hover_stop = hover_stop;
        st.hover_cancel = hover_cancel;
    }

    unsafe {
        let screen_dc = GetDC(None);
        if screen_dc.0.is_null() {
            return;
        }
        rt.ensure_fonts(frame.scale);
        if rt.ensure_canvases(screen_dc, frame.win_w, frame.win_h) {
            let canvas = rt.canvas.as_mut().unwrap();
            let scratch = rt.text_scratch.as_mut().unwrap();
            render_frame(
                canvas,
                scratch,
                &frame,
                hover_stop,
                hover_cancel,
                rt.font_label.unwrap(),
                rt.font_stream.unwrap(),
                rt.font_timer.unwrap(),
            );

            let dst = POINT {
                x: frame.win_x,
                y: frame.win_y,
            };
            let size = SIZE {
                cx: frame.win_w,
                cy: frame.win_h,
            };
            let src = POINT { x: 0, y: 0 };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: (frame.opacity * 255.0).round().clamp(0.0, 255.0) as u8,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };

            let _ = UpdateLayeredWindow(
                hwnd,
                Some(screen_dc),
                Some(&dst),
                Some(&size),
                Some(canvas.dc),
                Some(&src),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            );

            if should_be_visible && bounds_update.is_some() {
                let _ = SetWindowPos(
                    hwnd,
                    Some(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            }
        }
        ReleaseDC(None, screen_dc);
    }
}

struct RenderFrame {
    mode: OverlayMode,
    position: OverlayPosition,
    palette: Palette,
    capture_ready: bool,
    working: bool,
    work_label: String,
    loading_notice: bool,
    notice_level: Option<NoticeLevel>,
    notice_title: String,
    notice_detail: Option<String>,
    stream_text: String,
    show_caret: bool,
    elapsed_secs: u64,
    levels: [f32; WAVE_BARS],
    win_x: i32,
    win_y: i32,
    win_w: i32,
    win_h: i32,
    scale: f32,
    card_w: f32,
    open_t: f32,
    opacity: f32,
    anim_secs: f32,
    stop_rect: Option<RectF>,
    cancel_rect: Option<RectF>,
}

fn advance_and_snapshot(
    st: &mut OverlayState,
    now: Instant,
    bounds_update: &mut Option<()>,
) -> RenderFrame {
    if st.needs_bounds_update {
        st.needs_bounds_update = false;
        *bounds_update = Some(());
    }

    // Smooth waveform bars (0.7 / 0.3 exponential smoothing matching React UI)
    for i in 0..WAVE_BARS {
        st.levels[i] = st.levels[i] * 0.7 + st.target_levels[i] * 0.3;
    }

    let model_load_slow = st.model_loading
        && st
            .model_load_started
            .is_some_and(|t| t.elapsed() >= SLOW_MODEL_LOAD);
    if model_load_slow && st.mode == OverlayMode::Streaming {
        st.load_notice_shown = true;
    }

    let has_text = !st.committed.is_empty() || !st.tentative.is_empty();
    let live_notice = st.mode == OverlayMode::LiveNotice && st.notice.is_some();
    let working = match st.mode {
        OverlayMode::Transcribing | OverlayMode::Processing => true,
        OverlayMode::Streaming => st.phase == StreamPhase::Working,
        _ => false,
    };
    let loading_notice =
        st.mode == OverlayMode::Streaming && model_load_slow && !working && !has_text;

    let notice_detail = if live_notice && !has_text {
        st.notice.as_ref().and_then(|n| n.detail.clone())
    } else {
        None
    };

    let target_open = if st.mode.is_live() {
        if live_notice {
            has_text || notice_detail.is_some()
        } else {
            has_text || loading_notice || (st.load_notice_shown && !working)
        }
    } else {
        false
    };

    let target_w = if st.mode.is_notice() {
        if target_open {
            OPEN_CARD_W
        } else {
            let est = (st.notice_title.chars().count() as f32 * 6.8 + 54.0).clamp(150.0, 260.0);
            est
        }
    } else if st.mode == OverlayMode::Streaming {
        if target_open {
            OPEN_CARD_W
        } else if working {
            WORK_PILL_W
        } else {
            LIVE_PILL_W
        }
    } else if working {
        WORK_PILL_W
    } else {
        REST_PILL_W
    };

    // Exponential spring lerp (~60 FPS)
    st.cur_card_w += (target_w - st.cur_card_w) * 0.24;
    if (target_w - st.cur_card_w).abs() < 0.3 {
        st.cur_card_w = target_w;
    }
    let open_goal = if target_open { 1.0 } else { 0.0 };
    st.cur_open_t += (open_goal - st.cur_open_t) * 0.24;
    if (open_goal - st.cur_open_t).abs() < 0.005 {
        st.cur_open_t = open_goal;
    }

    let work_label = if (st.mode == OverlayMode::Processing)
        || (st.mode == OverlayMode::Streaming
            && working
            && st.work_kind == StreamWorkKind::Polishing)
    {
        "Polishing...".to_string()
    } else if st.model_loading {
        "Loading model...".to_string()
    } else {
        "Transcribing...".to_string()
    };

    let stream_text = match (st.committed.is_empty(), st.tentative.is_empty()) {
        (true, true) => String::new(),
        (false, true) => st.committed.clone(),
        (true, false) => st.tentative.clone(),
        (false, false) => format!("{} {}", st.committed, st.tentative),
    };

    let elapsed_secs = st.ready_at.map(|t| t.elapsed().as_secs()).unwrap_or(0);
    let anim_secs = now.saturating_duration_since(st.shown_at).as_secs_f32();

    // Precompute button hit-test rects in physical pixels.
    let s = st.scale;
    let card_w_px = (st.cur_card_w * s).min(st.win_w as f32 - 2.0);
    let extra_h_px = (TEXT_AREA_H * st.cur_open_t) * s;
    let base_h_px = BASE_ROW_H * s;
    let card_h_px = (base_h_px + extra_h_px).min(st.win_h as f32 - 2.0);
    let card_x = (st.win_w as f32 - card_w_px) * 0.5;
    let card_y = match st.position {
        OverlayPosition::Top => 1.0,
        OverlayPosition::Bottom => (st.win_h as f32 - card_h_px - 1.0).max(1.0),
    };
    let row_y = match st.position {
        OverlayPosition::Top => card_y,
        OverlayPosition::Bottom => card_y + card_h_px - base_h_px,
    };

    let btn_sz = 24.0 * s;
    let pad = 9.0 * s;
    let stop_rect = (!st.mode.is_notice() && !working).then_some(RectF {
        x: card_x + pad,
        y: row_y + (base_h_px - btn_sz) * 0.5,
        w: btn_sz,
        h: btn_sz,
    });
    let cancel_rect = (!st.mode.is_notice()).then_some(RectF {
        x: card_x + card_w_px - pad - btn_sz,
        y: row_y + (base_h_px - btn_sz) * 0.5,
        w: btn_sz,
        h: btn_sz,
    });

    RenderFrame {
        mode: st.mode,
        position: st.position,
        palette: st.palette,
        capture_ready: st.capture_ready,
        working,
        work_label,
        loading_notice,
        notice_level: st.notice.as_ref().map(|n| n.level),
        notice_title: st.notice_title.clone(),
        notice_detail,
        stream_text,
        show_caret: st.mode == OverlayMode::Streaming && !working && !loading_notice,
        elapsed_secs,
        levels: st.levels,
        win_x: st.win_x,
        win_y: st.win_y,
        win_w: st.win_w,
        win_h: st.win_h,
        scale: s,
        card_w: st.cur_card_w,
        open_t: st.cur_open_t,
        opacity: st.cur_opacity,
        anim_secs,
        stop_rect,
        cancel_rect,
    }
}

// ============================================================================
// Pure-Rust SDF anti-aliased RGBA renderer + GDI alpha-masked text compositing
// ============================================================================

#[inline]
fn blend_pixel(buf: &mut [u8], idx: usize, rgba: [u8; 4], cov: f32) {
    let a = (rgba[3] as f32 / 255.0) * cov.clamp(0.0, 1.0);
    if a <= 0.0005 {
        return;
    }
    let inv_a = 1.0 - a;
    // Buffer holds premultiplied BGRA.
    let dst_b = buf[idx] as f32;
    let dst_g = buf[idx + 1] as f32;
    let dst_r = buf[idx + 2] as f32;
    let dst_a = buf[idx + 3] as f32;

    let src_b = rgba[2] as f32 * a;
    let src_g = rgba[1] as f32 * a;
    let src_r = rgba[0] as f32 * a;
    let src_a = 255.0 * a;

    buf[idx] = (src_b + dst_b * inv_a).clamp(0.0, 255.0) as u8;
    buf[idx + 1] = (src_g + dst_g * inv_a).clamp(0.0, 255.0) as u8;
    buf[idx + 2] = (src_r + dst_r * inv_a).clamp(0.0, 255.0) as u8;
    buf[idx + 3] = (src_a + dst_a * inv_a).clamp(0.0, 255.0) as u8;
}

#[inline]
fn sd_rounded_box(px: f32, py: f32, bx: f32, by: f32, r: f32) -> f32 {
    let qx = px.abs() - bx + r;
    let qy = py.abs() - by + r;
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

fn fill_rounded_rect_with_border(
    buf: &mut [u8],
    w: i32,
    h: i32,
    rect: RectF,
    radius: f32,
    fill: [u8; 4],
    border: [u8; 4],
    border_w: f32,
) {
    let cx = rect.x + rect.w * 0.5;
    let cy = rect.y + rect.h * 0.5;
    let bx = rect.w * 0.5;
    let by = rect.h * 0.5;
    let r = radius.min(bx).min(by);

    let x0 = (rect.x.floor() as i32 - 2).max(0);
    let y0 = (rect.y.floor() as i32 - 2).max(0);
    let x1 = ((rect.x + rect.w).ceil() as i32 + 2).min(w);
    let y1 = ((rect.y + rect.h).ceil() as i32 + 2).min(h);

    for py in y0..y1 {
        let fy = py as f32 + 0.5 - cy;
        for px in x0..x1 {
            let fx = px as f32 + 0.5 - cx;
            let d = sd_rounded_box(fx, fy, bx, by, r);
            if d > 1.0 {
                continue;
            }
            let outer_cov = (0.5 - d).clamp(0.0, 1.0);
            let idx = ((py * w + px) * 4) as usize;
            blend_pixel(buf, idx, fill, outer_cov);

            if border_w > 0.0 && d > -border_w - 1.0 {
                let inner_cov = (0.5 - (d + border_w)).clamp(0.0, 1.0);
                let ring_cov = (outer_cov - inner_cov).clamp(0.0, 1.0);
                if ring_cov > 0.0 {
                    blend_pixel(buf, idx, border, ring_cov);
                }
            }
        }
    }
}

fn fill_circle(buf: &mut [u8], w: i32, h: i32, cx: f32, cy: f32, radius: f32, rgba: [u8; 4]) {
    let x0 = ((cx - radius).floor() as i32 - 1).max(0);
    let y0 = ((cy - radius).floor() as i32 - 1).max(0);
    let x1 = ((cx + radius).ceil() as i32 + 2).min(w);
    let y1 = ((cy + radius).ceil() as i32 + 2).min(h);
    for py in y0..y1 {
        let dy = py as f32 + 0.5 - cy;
        for px in x0..x1 {
            let dx = px as f32 + 0.5 - cx;
            let d = (dx * dx + dy * dy).sqrt() - radius;
            if d < 1.0 {
                let cov = (0.5 - d).clamp(0.0, 1.0);
                let idx = ((py * w + px) * 4) as usize;
                blend_pixel(buf, idx, rgba, cov);
            }
        }
    }
}

fn draw_line_segment(
    buf: &mut [u8],
    w: i32,
    h: i32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    half_thickness: f32,
    rgba: [u8; 4],
) {
    let min_x = (x0.min(x1) - half_thickness - 2.0).floor().max(0.0) as i32;
    let max_x = (x0.max(x1) + half_thickness + 2.0).ceil().min(w as f32) as i32;
    let min_y = (y0.min(y1) - half_thickness - 2.0).floor().max(0.0) as i32;
    let max_y = (y0.max(y1) + half_thickness + 2.0).ceil().min(h as f32) as i32;

    let vx = x1 - x0;
    let vy = y1 - y0;
    let len_sq = (vx * vx + vy * vy).max(1e-6);

    for py in min_y..max_y {
        let fy = py as f32 + 0.5;
        for px in min_x..max_x {
            let fx = px as f32 + 0.5;
            let t = (((fx - x0) * vx + (fy - y0) * vy) / len_sq).clamp(0.0, 1.0);
            let proj_x = x0 + vx * t;
            let proj_y = y0 + vy * t;
            let dist = ((fx - proj_x).powi(2) + (fy - proj_y).powi(2)).sqrt() - half_thickness;
            if dist < 1.0 {
                let cov = (0.5 - dist).clamp(0.0, 1.0);
                let idx = ((py * w + px) * 4) as usize;
                blend_pixel(buf, idx, rgba, cov);
            }
        }
    }
}

fn draw_spinner(
    buf: &mut [u8],
    w: i32,
    h: i32,
    cx: f32,
    cy: f32,
    radius: f32,
    stroke: f32,
    angle_rad: f32,
    track: [u8; 4],
    arc: [u8; 4],
) {
    let half_s = stroke * 0.5;
    let outer = radius + half_s + 2.0;
    let x0 = (cx - outer).floor().max(0.0) as i32;
    let x1 = (cx + outer).ceil().min(w as f32) as i32;
    let y0 = (cy - outer).floor().max(0.0) as i32;
    let y1 = (cy + outer).ceil().min(h as f32) as i32;
    let tau = std::f32::consts::TAU;
    let start = angle_rad.rem_euclid(tau);
    let sweep = std::f32::consts::PI * 1.35;

    for py in y0..y1 {
        let dy = py as f32 + 0.5 - cy;
        for px in x0..x1 {
            let dx = px as f32 + 0.5 - cx;
            let r = (dx * dx + dy * dy).sqrt();
            let ring_d = (r - radius).abs() - half_s;
            if ring_d >= 1.0 {
                continue;
            }
            let ring_cov = (0.5 - ring_d).clamp(0.0, 1.0);
            let idx = ((py * w + px) * 4) as usize;
            blend_pixel(buf, idx, track, ring_cov);

            let theta = dy.atan2(dx).rem_euclid(tau);
            let rel = (theta - start).rem_euclid(tau);
            if rel <= sweep {
                blend_pixel(buf, idx, arc, ring_cov);
            }
        }
    }
}

/// Render crisp grayscale anti-aliased GDI text onto `scratch` and composite
/// into `canvas` using pixel luminance as alpha coverage (fixes Win32
/// `UpdateLayeredWindow` zero-alpha GDI text rendering without external crates).
unsafe fn draw_text_masked(
    canvas: &mut Canvas,
    scratch: &mut Canvas,
    font: HFONT,
    text: &str,
    rect: RECT,
    flags: DRAW_TEXT_FORMAT,
    rgba: [u8; 4],
    top_fade_px: i32,
) {
    if text.is_empty() || rect.right <= rect.left || rect.bottom <= rect.top {
        return;
    }
    scratch.clear();
    let old_font = SelectObject(scratch.dc, HGDIOBJ(font.0));
    SetBkMode(scratch.dc, TRANSPARENT);
    SetTextColor(scratch.dc, COLORREF(0x00FF_FFFF)); // pure white on black

    let mut utf16: Vec<u16> = text.encode_utf16().collect();
    let mut draw_rect = rect;
    DrawTextW(scratch.dc, &mut utf16, &mut draw_rect, flags | DT_NOPREFIX);
    SelectObject(scratch.dc, old_font);

    let x0 = rect.left.max(0);
    let y0 = rect.top.max(0);
    let x1 = rect.right.min(canvas.w);
    let y1 = rect.bottom.min(canvas.h);
    let w = canvas.w;
    let src = scratch.pixels();
    let dst = canvas.pixels_mut();

    for py in y0..y1 {
        let fade = if top_fade_px > 0 && (py - y0) < top_fade_px {
            (py - y0) as f32 / top_fade_px as f32
        } else {
            1.0
        };
        if fade <= 0.001 {
            continue;
        }
        let row = (py * w) as usize;
        for px in x0..x1 {
            let idx = (row + px as usize) * 4;
            // Grayscale AA writes identical R/G/B; use green channel as coverage.
            let lum = src[idx + 1];
            if lum > 0 {
                blend_pixel(dst, idx, rgba, (lum as f32 / 255.0) * fade);
            }
        }
    }
}

unsafe fn measure_wrapped_text_height(
    scratch: &Canvas,
    font: HFONT,
    text: &str,
    width: i32,
) -> i32 {
    if text.is_empty() || width <= 4 {
        return 0;
    }
    let old_font = SelectObject(scratch.dc, HGDIOBJ(font.0));
    let mut utf16: Vec<u16> = text.encode_utf16().collect();
    let mut rc = RECT {
        left: 0,
        top: 0,
        right: width,
        bottom: 0,
    };
    DrawTextW(
        scratch.dc,
        &mut utf16,
        &mut rc,
        DT_CALCRECT | DT_WORDBREAK | DT_LEFT | DT_NOPREFIX,
    );
    SelectObject(scratch.dc, old_font);
    (rc.bottom - rc.top).max(0)
}

#[allow(clippy::too_many_arguments)]
unsafe fn render_frame(
    canvas: &mut Canvas,
    scratch: &mut Canvas,
    f: &RenderFrame,
    hover_stop: bool,
    hover_cancel: bool,
    font_label: HFONT,
    font_stream: HFONT,
    font_timer: HFONT,
) {
    canvas.clear();
    let w = canvas.w;
    let h = canvas.h;
    let s = f.scale;

    let card_w = (f.card_w * s).min(w as f32 - 2.0);
    let extra_h = (TEXT_AREA_H * f.open_t) * s;
    let base_h = BASE_ROW_H * s;
    let card_h = (base_h + extra_h).min(h as f32 - 2.0);
    let card_x = (w as f32 - card_w) * 0.5;
    let card_y = match f.position {
        OverlayPosition::Top => 1.0,
        OverlayPosition::Bottom => (h as f32 - card_h - 1.0).max(1.0),
    };
    let radius = if f.open_t > 0.2 {
        16.0 * s
    } else if f.working {
        18.0 * s
    } else {
        (base_h * 0.5).min(24.0 * s)
    };

    let card_rect = RectF {
        x: card_x,
        y: card_y,
        w: card_w,
        h: card_h,
    };

    fill_rounded_rect_with_border(
        canvas.pixels_mut(),
        w,
        h,
        card_rect,
        radius,
        f.palette.bg,
        f.palette.border,
        (1.0 * s).max(1.0),
    );

    let row_y = match f.position {
        OverlayPosition::Top => card_y,
        OverlayPosition::Bottom => card_y + card_h - base_h,
    };

    // --- Live text region (when open) ---
    if f.open_t > 0.15 {
        let text_y = match f.position {
            OverlayPosition::Top => card_y + base_h,
            OverlayPosition::Bottom => card_y,
        };
        let text_h = (card_h - base_h).max(0.0);
        let pad_x = (14.0 * s).round() as i32;
        let pad_top = (10.0 * s).round() as i32;
        let pad_bot = (4.0 * s).round() as i32;
        let box_left = card_x.round() as i32 + pad_x;
        let box_right = (card_x + card_w).round() as i32 - pad_x;
        let box_top = text_y.round() as i32 + pad_top;
        let box_bottom = (text_y + text_h).round() as i32 - pad_bot;
        let avail_h = (box_bottom - box_top).max(0);
        let avail_w = (box_right - box_left).max(0);

        let (display_text, text_color) = if f.loading_notice {
            ("Loading model...".to_string(), f.palette.muted)
        } else if let Some(detail) = &f.notice_detail {
            (detail.clone(), f.palette.muted)
        } else {
            let mut s_txt = f.stream_text.clone();
            if f.show_caret && ((f.anim_secs * 1.9) as u32) % 2 == 0 {
                s_txt.push('│');
            }
            (s_txt, f.palette.text)
        };

        if !display_text.is_empty() && avail_h > 6 && avail_w > 12 {
            // Trim leading words if wrapped text exceeds the visible viewport
            // so the newest words always stay visible (auto-scroll to bottom).
            let mut shown = display_text.as_str();
            let mut measured = measure_wrapped_text_height(scratch, font_stream, shown, avail_w);
            let overflowing = measured > avail_h;
            if overflowing {
                let mut trimmed = shown;
                while measured > avail_h {
                    if let Some(pos) = trimmed.find(' ') {
                        trimmed = trimmed[pos + 1..].trim_start();
                        if trimmed.is_empty() {
                            break;
                        }
                        measured =
                            measure_wrapped_text_height(scratch, font_stream, trimmed, avail_w);
                    } else {
                        break;
                    }
                }
                if !trimmed.is_empty() {
                    shown = trimmed;
                }
            }

            let draw_top = if f.position == OverlayPosition::Bottom && measured < avail_h {
                box_bottom - measured
            } else {
                box_top
            };
            let fade_px = if overflowing {
                (14.0 * s).round() as i32
            } else {
                0
            };
            draw_text_masked(
                canvas,
                scratch,
                font_stream,
                shown,
                RECT {
                    left: box_left,
                    top: draw_top,
                    right: box_right,
                    bottom: box_bottom,
                },
                DT_LEFT | DT_TOP | DT_WORDBREAK,
                text_color,
                fade_px,
            );
        }
    }

    // --- Control row ---
    let row_mid_y = row_y + base_h * 0.5;

    if f.mode.is_notice() {
        let badge_color = match f.notice_level {
            Some(NoticeLevel::Warning) => f.palette.warning,
            _ => f.palette.error,
        };
        let badge_cx = card_x + 20.0 * s;
        fill_circle(
            canvas.pixels_mut(),
            w,
            h,
            badge_cx,
            row_mid_y,
            6.5 * s,
            badge_color,
        );
        // Inner exclamation mark
        draw_line_segment(
            canvas.pixels_mut(),
            w,
            h,
            badge_cx,
            row_mid_y - 3.2 * s,
            badge_cx,
            row_mid_y + 0.6 * s,
            0.9 * s,
            f.palette.bg,
        );
        fill_circle(
            canvas.pixels_mut(),
            w,
            h,
            badge_cx,
            row_mid_y + 3.0 * s,
            0.95 * s,
            f.palette.bg,
        );

        draw_text_masked(
            canvas,
            scratch,
            font_label,
            &f.notice_title,
            RECT {
                left: (card_x + 33.0 * s).round() as i32,
                top: row_y.round() as i32,
                right: (card_x + card_w - 12.0 * s).round() as i32,
                bottom: (row_y + base_h).round() as i32,
            },
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            f.palette.text,
            0,
        );
        return;
    }

    // Cancel `×` button (right)
    if let Some(cr) = f.cancel_rect {
        let cx = cr.x + cr.w * 0.5;
        let cy = cr.y + cr.h * 0.5;
        if hover_cancel {
            fill_circle(
                canvas.pixels_mut(),
                w,
                h,
                cx,
                cy,
                cr.w * 0.48,
                f.palette.hover_wash,
            );
        }
        let arm = 4.0 * s;
        let stroke = 0.85 * s;
        let color = if hover_cancel {
            f.palette.text
        } else {
            f.palette.muted
        };
        draw_line_segment(
            canvas.pixels_mut(),
            w,
            h,
            cx - arm,
            cy - arm,
            cx + arm,
            cy + arm,
            stroke,
            color,
        );
        draw_line_segment(
            canvas.pixels_mut(),
            w,
            h,
            cx + arm,
            cy - arm,
            cx - arm,
            cy + arm,
            stroke,
            color,
        );
    }

    if f.working {
        // Left: smooth rotating spinner
        let sp_cx = card_x + 21.0 * s;
        draw_spinner(
            canvas.pixels_mut(),
            w,
            h,
            sp_cx,
            row_mid_y,
            6.5 * s,
            1.8 * s,
            f.anim_secs * 5.2,
            f.palette.accent_soft,
            f.palette.accent,
        );

        // Center: working label ("Transcribing..." / "Polishing..." / "Loading model...")
        draw_text_masked(
            canvas,
            scratch,
            font_label,
            &f.work_label,
            RECT {
                left: (card_x + 34.0 * s).round() as i32,
                top: row_y.round() as i32,
                right: (card_x + card_w - 34.0 * s).round() as i32,
                bottom: (row_y + base_h).round() as i32,
            },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            f.palette.text,
            0,
        );
    } else {
        // Left: clickable Stop dot
        if let Some(sr) = f.stop_rect {
            let cx = sr.x + sr.w * 0.5;
            let cy = sr.y + sr.h * 0.5;
            if hover_stop {
                fill_circle(
                    canvas.pixels_mut(),
                    w,
                    h,
                    cx,
                    cy,
                    sr.w * 0.48,
                    f.palette.accent_soft,
                );
            }
            let pulse = if f.capture_ready {
                1.0
            } else {
                0.55 + 0.45 * (f.anim_secs * 5.0).sin().abs()
            };
            let mut dot_col = f.palette.accent;
            dot_col[3] = (dot_col[3] as f32 * pulse) as u8;
            fill_circle(canvas.pixels_mut(), w, h, cx, cy, 5.0 * s, dot_col);
        }

        // Center: 9-bar reactive waveform
        let bar_w = 3.0 * s;
        let gap = 3.5 * s;
        let total_w = WAVE_BARS as f32 * bar_w + (WAVE_BARS - 1) as f32 * gap;
        let start_x = card_x + (card_w - total_w) * 0.5;
        let mut bar_col = f.palette.accent;
        if !f.capture_ready {
            bar_col[3] = 115;
        }
        for i in 0..WAVE_BARS {
            let v = f.levels[i];
            let bh = (3.0 + v.powf(0.7) * 15.0).clamp(3.0, 18.0) * s;
            let bx = start_x + i as f32 * (bar_w + gap);
            let by = row_mid_y - bh * 0.5;
            fill_rounded_rect_with_border(
                canvas.pixels_mut(),
                w,
                h,
                RectF {
                    x: bx,
                    y: by,
                    w: bar_w,
                    h: bh,
                },
                bar_w * 0.5,
                bar_col,
                [0, 0, 0, 0],
                0.0,
            );
        }

        // Optional elapsed timer in expanded Live panel
        if f.mode == OverlayMode::Streaming && f.open_t > 0.35 {
            let timer_str = format!("{}:{:02}", f.elapsed_secs / 60, f.elapsed_secs % 60);
            let right_edge = f
                .cancel_rect
                .map(|r| r.x - 6.0 * s)
                .unwrap_or(card_x + card_w - 14.0 * s);
            draw_text_masked(
                canvas,
                scratch,
                font_timer,
                &timer_str,
                RECT {
                    left: (right_edge - 44.0 * s).round() as i32,
                    top: row_y.round() as i32,
                    right: right_edge.round() as i32,
                    bottom: (row_y + base_h).round() as i32,
                },
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                f.palette.muted,
                0,
            );
        }
    }
}
