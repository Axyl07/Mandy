//! Pure-Rust native AppKit (`NSPanel` + `CALayer` + `NSTextField`) recording
//! overlay for macOS.
//!
//! Renders Mandy's non-activating floating recording pill, 9-bar reactive
//! waveform, Live streaming text card, working spinner label, and notices using
//! native Cocoa views — eliminating the always-resident hidden `WKWebView`
//! subprocess (~40-80 MB RAM) whenever Settings is closed.
//!
//! Set `HANDY_WEBVIEW_OVERLAY=1` to fall back to the upstream WKWebView overlay.

#![cfg(target_os = "macos")]

use crate::managers::transcription::{StreamPhase, StreamWorkKind};
use crate::notices::{Notice, NoticeLevel};
use crate::overlay::calculate_overlay_position_for_native;
use crate::settings::{self, OverlayPosition, Theme};
use crate::tray_i18n::get_tray_translations;
use log::{debug, error};
use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject, Bool};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
use once_cell::sync::OnceCell;
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::AppHandle;

const COMPACT_W: f64 = 266.0;
const COMPACT_H: f64 = 50.0;
const STREAM_W: f64 = 400.0;
const STREAM_H: f64 = 120.0;

const REST_PILL_W: f64 = 172.0;
const LIVE_PILL_W: f64 = 184.0;
const WORK_PILL_W: f64 = 216.0;
const OPEN_CARD_W: f64 = 392.0;
const BASE_ROW_H: f64 = 40.0;
const TEXT_AREA_H: f64 = 68.0;
const WAVE_BARS: usize = 9;
const SLOW_MODEL_LOAD: Duration = Duration::from_secs(2);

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

struct OverlayState {
    visible: bool,
    mode: OverlayMode,
    position: OverlayPosition,
    dark: bool,
    capture_ready: bool,
    phase: StreamPhase,
    work_kind: StreamWorkKind,
    model_loading: bool,
    model_load_started: Option<Instant>,
    load_notice_shown: bool,
    levels: [f64; WAVE_BARS],
    target_levels: [f64; WAVE_BARS],
    committed: String,
    tentative: String,
    notice: Option<Notice>,
    notice_title: String,
    shown_at: Instant,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            visible: false,
            mode: OverlayMode::Recording,
            position: OverlayPosition::Bottom,
            dark: true,
            capture_ready: false,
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
            shown_at: Instant::now(),
        }
    }
}

struct Shared {
    app: AppHandle,
    state: Mutex<OverlayState>,
}

/// Raw retained AppKit object pointers owned exclusively on the macOS main thread.
struct CocoaOverlay {
    panel: *mut AnyObject,
    card_view: *mut AnyObject,
    dot_view: *mut AnyObject,
    bars: [*mut AnyObject; WAVE_BARS],
    status_label: *mut AnyObject,
    stream_label: *mut AnyObject,
    cancel_label: *mut AnyObject,
    timer_running: bool,
}

thread_local! {
    static COCOA_OVERLAY: RefCell<Option<CocoaOverlay>> = const { RefCell::new(None) };
}

static INSTANCE: OnceCell<Arc<Shared>> = OnceCell::new();

fn ensure_shared(app: &AppHandle) -> Arc<Shared> {
    Arc::clone(INSTANCE.get_or_init(|| {
        Arc::new(Shared {
            app: app.clone(),
            state: Mutex::new(OverlayState::default()),
        })
    }))
}

fn resolve_dark(theme: Theme) -> bool {
    match theme {
        Theme::Light => false,
        Theme::Dark => true,
        Theme::System => unsafe {
            let Some(ns_app_cls) = AnyClass::get(c"NSApplication") else {
                return true;
            };
            let ns_app: *mut AnyObject = msg_send![ns_app_cls, sharedApplication];
            if ns_app.is_null() {
                return true;
            }
            let appearance: *mut AnyObject = msg_send![ns_app, effectiveAppearance];
            if appearance.is_null() {
                return true;
            }
            let name: *mut AnyObject = msg_send![appearance, name];
            if name.is_null() {
                return true;
            }
            let utf8: *const std::ffi::c_char = msg_send![name, UTF8String];
            if utf8.is_null() {
                return true;
            }
            let s = std::ffi::CStr::from_ptr(utf8).to_string_lossy();
            s.contains("Dark")
        },
    }
}

unsafe fn ns_color(r: f64, g: f64, b: f64, a: f64) -> *mut AnyObject {
    let cls = AnyClass::get(c"NSColor").expect("NSColor class");
    msg_send![cls, colorWithSRGBRed: r, green: g, blue: b, alpha: a]
}

unsafe fn cg_color_from_ns(color: *mut AnyObject) -> *mut c_void {
    msg_send![color, CGColor]
}

unsafe fn make_label(frame: NSRect, size: f64, italic: bool, align_center: bool) -> *mut AnyObject {
    let cls = AnyClass::get(c"NSTextField").expect("NSTextField class");
    let alloc: *mut AnyObject = msg_send![cls, alloc];
    let tf: *mut AnyObject = msg_send![alloc, initWithFrame: frame];
    let _: () = msg_send![tf, setBezeled: Bool::NO];
    let _: () = msg_send![tf, setDrawsBackground: Bool::NO];
    let _: () = msg_send![tf, setEditable: Bool::NO];
    let _: () = msg_send![tf, setSelectable: Bool::NO];
    let font_cls = AnyClass::get(c"NSFont").expect("NSFont class");
    let font: *mut AnyObject = msg_send![font_cls, systemFontOfSize: size];
    if italic {
        if let Some(mgr_cls) = AnyClass::get(c"NSFontManager") {
            let mgr: *mut AnyObject = msg_send![mgr_cls, sharedFontManager];
            let italic_font: *mut AnyObject =
                msg_send![mgr, convertFont: font, toHaveTrait: 1usize];
            if !italic_font.is_null() {
                let _: () = msg_send![tf, setFont: italic_font];
            } else {
                let _: () = msg_send![tf, setFont: font];
            }
        }
    } else {
        let _: () = msg_send![tf, setFont: font];
    }
    if align_center {
        // NSTextAlignmentCenter = 1
        let _: () = msg_send![tf, setAlignment: 1isize];
    }
    tf
}

unsafe fn ensure_cocoa_panel() {
    COCOA_OVERLAY.with(|slot| {
        if slot.borrow().is_some() {
            return;
        }
        let Some(panel_cls) = AnyClass::get(c"NSPanel") else {
            return;
        };
        let Some(view_cls) = AnyClass::get(c"NSView") else {
            return;
        };

        let frame = NSRect::new(NSPoint::new(100.0, 100.0), NSSize::new(COMPACT_W, COMPACT_H));
        // Borderless (0) | NonactivatingPanel (1 << 7 = 128)
        let style_mask: usize = 1 << 7;
        // NSBackingStoreBuffered = 2
        let alloc: *mut AnyObject = msg_send![panel_cls, alloc];
        let panel: *mut AnyObject = msg_send![
            alloc,
            initWithContentRect: frame,
            styleMask: style_mask,
            backing: 2usize,
            defer: Bool::NO
        ];
        if panel.is_null() {
            return;
        }

        let clear = ns_color(0.0, 0.0, 0.0, 0.0);
        let _: () = msg_send![panel, setOpaque: Bool::NO];
        let _: () = msg_send![panel, setBackgroundColor: clear];
        let _: () = msg_send![panel, setHasShadow: Bool::NO];
        // NSStatusWindowLevel = 25
        let _: () = msg_send![panel, setLevel: 25isize];
        // CanJoinAllSpaces (1 << 0) | FullScreenAuxiliary (1 << 8)
        let _: () = msg_send![panel, setCollectionBehavior: (1usize | (1usize << 8))];
        let _: () = msg_send![panel, setIgnoresMouseEvents: Bool::YES];
        let _: () = msg_send![panel, setReleasedWhenClosed: Bool::NO];

        let content_view: *mut AnyObject = msg_send![panel, contentView];
        let _: () = msg_send![content_view, setWantsLayer: Bool::YES];

        // Card container view
        let card_alloc: *mut AnyObject = msg_send![view_cls, alloc];
        let card_view: *mut AnyObject = msg_send![card_alloc, initWithFrame: NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(REST_PILL_W, BASE_ROW_H))];
        let _: () = msg_send![card_view, setWantsLayer: Bool::YES];
        let _: () = msg_send![content_view, addSubview: card_view];

        // Left dot indicator
        let dot_alloc: *mut AnyObject = msg_send![view_cls, alloc];
        let dot_view: *mut AnyObject = msg_send![dot_alloc, initWithFrame: NSRect::new(NSPoint::new(15.0, 15.0), NSSize::new(10.0, 10.0))];
        let _: () = msg_send![dot_view, setWantsLayer: Bool::YES];
        let _: () = msg_send![card_view, addSubview: dot_view];

        // 9 waveform bars
        let mut bars = [std::ptr::null_mut(); WAVE_BARS];
        for bar in &mut bars {
            let b_alloc: *mut AnyObject = msg_send![view_cls, alloc];
            let bv: *mut AnyObject = msg_send![b_alloc, initWithFrame: NSRect::new(NSPoint::new(0.0, 18.0), NSSize::new(3.0, 4.0))];
            let _: () = msg_send![bv, setWantsLayer: Bool::YES];
            let _: () = msg_send![card_view, addSubview: bv];
            *bar = bv;
        }

        let status_label = make_label(
            NSRect::new(NSPoint::new(32.0, 11.0), NSSize::new(140.0, 18.0)),
            12.5,
            false,
            true,
        );
        let _: () = msg_send![card_view, addSubview: status_label];

        let stream_label = make_label(
            NSRect::new(NSPoint::new(14.0, 44.0), NSSize::new(364.0, 60.0)),
            14.0,
            true,
            false,
        );
        let _: () = msg_send![card_view, addSubview: stream_label];

        let cancel_label = make_label(
            NSRect::new(NSPoint::new(146.0, 11.0), NSSize::new(18.0, 18.0)),
            13.0,
            false,
            true,
        );
        let x_str = NSString::from_str("×");
        let _: () = msg_send![cancel_label, setStringValue: &*x_str];
        let _: () = msg_send![card_view, addSubview: cancel_label];

        debug!("Native macOS NSPanel/CALayer overlay initialized (zero WKWebView)");

        *slot.borrow_mut() = Some(CocoaOverlay {
            panel,
            card_view,
            dot_view,
            bars,
            status_label,
            stream_label,
            cancel_label,
            timer_running: false,
        });
    });
}

unsafe fn render_cocoa(app: &AppHandle, shared: &Arc<Shared>) {
    ensure_cocoa_panel();

    let (
        visible,
        mode,
        position,
        dark,
        capture_ready,
        phase,
        work_kind,
        model_loading,
        model_load_slow,
        levels,
        committed,
        tentative,
        notice_level,
        notice_title,
    ) = match shared.state.lock() {
        Ok(mut st) => {
            for i in 0..WAVE_BARS {
                st.levels[i] = st.levels[i] * 0.7 + st.target_levels[i] * 0.3;
            }
            let slow = st.model_loading
                && st
                    .model_load_started
                    .is_some_and(|t| t.elapsed() >= SLOW_MODEL_LOAD);
            if slow && st.mode == OverlayMode::Streaming {
                st.load_notice_shown = true;
            }
            (
                st.visible,
                st.mode,
                st.position,
                st.dark,
                st.capture_ready,
                st.phase,
                st.work_kind,
                st.model_loading,
                slow,
                st.levels,
                st.committed.clone(),
                st.tentative.clone(),
                st.notice.as_ref().map(|n| n.level),
                st.notice_title.clone(),
            )
        }
        Err(_) => return,
    };

    COCOA_OVERLAY.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(ov) = borrow.as_mut() else {
            return;
        };

        if !visible {
            let _: () = msg_send![ov.panel, orderOut: std::ptr::null::<AnyObject>()];
            ov.timer_running = false;
            return;
        }

        let (win_w, win_h) = if mode.is_live() {
            (STREAM_W, STREAM_H)
        } else {
            (COMPACT_W, COMPACT_H)
        };

        // Position panel in Cocoa screen coordinates (origin bottom-left).
        if let Some((lx, ly)) = calculate_overlay_position_for_native(app, win_w, win_h) {
            let mut cocoa_y = ly;
            if let Some(screen_cls) = AnyClass::get(c"NSScreen") {
                let main_screen: *mut AnyObject = msg_send![screen_cls, mainScreen];
                if !main_screen.is_null() {
                    let sframe: NSRect = msg_send![main_screen, frame];
                    cocoa_y = sframe.size.height - ly - win_h;
                }
            }
            let rect = NSRect::new(NSPoint::new(lx, cocoa_y), NSSize::new(win_w, win_h));
            let _: () = msg_send![ov.panel, setFrame: rect, display: Bool::YES];
        }

        let has_text = !committed.is_empty() || !tentative.is_empty();
        let working = match mode {
            OverlayMode::Transcribing | OverlayMode::Processing => true,
            OverlayMode::Streaming => phase == StreamPhase::Working,
            _ => false,
        };
        let open = mode.is_live() && (has_text || (model_load_slow && !working));
        let card_w = if mode.is_notice() {
            (notice_title.chars().count() as f64 * 6.8 + 54.0).clamp(150.0, 260.0)
        } else if open {
            OPEN_CARD_W
        } else if working {
            WORK_PILL_W
        } else if mode == OverlayMode::Streaming {
            LIVE_PILL_W
        } else {
            REST_PILL_W
        };
        let card_h = if open {
            BASE_ROW_H + TEXT_AREA_H
        } else {
            BASE_ROW_H
        };
        let card_x = (win_w - card_w) * 0.5;
        let card_y = match position {
            OverlayPosition::Top => (win_h - card_h - 1.0).max(1.0),
            OverlayPosition::Bottom => 1.0,
        };

        let _: () = msg_send![
            ov.card_view,
            setFrame: NSRect::new(NSPoint::new(card_x, card_y), NSSize::new(card_w, card_h))
        ];

        let (bg, border, accent, text_col, muted_col) = if dark {
            (
                ns_color(0.098, 0.122, 0.125, 0.98),
                ns_color(0.957, 0.973, 0.973, 0.14),
                ns_color(0.220, 0.537, 0.537, 1.0),
                ns_color(0.957, 0.973, 0.973, 1.0),
                ns_color(0.612, 0.663, 0.667, 1.0),
            )
        } else {
            (
                ns_color(0.969, 0.984, 0.984, 0.98),
                ns_color(0.051, 0.082, 0.086, 0.13),
                ns_color(0.149, 0.490, 0.498, 1.0),
                ns_color(0.051, 0.082, 0.086, 1.0),
                ns_color(0.333, 0.392, 0.396, 1.0),
            )
        };

        let card_layer: *mut AnyObject = msg_send![ov.card_view, layer];
        if !card_layer.is_null() {
            let r = if open { 16.0 } else { 20.0 };
            let _: () = msg_send![card_layer, setCornerRadius: r];
            let _: () = msg_send![card_layer, setBackgroundColor: cg_color_from_ns(bg)];
            let _: () = msg_send![card_layer, setBorderColor: cg_color_from_ns(border)];
            let _: () = msg_send![card_layer, setBorderWidth: 1.0f64];
        }

        let row_y = match position {
            OverlayPosition::Top => card_h - BASE_ROW_H,
            OverlayPosition::Bottom => 0.0,
        };

        // Dot / badge
        let dot_col = if mode.is_notice() {
            match notice_level {
                Some(NoticeLevel::Warning) => ns_color(0.984, 0.749, 0.141, 1.0),
                _ => ns_color(0.973, 0.443, 0.443, 1.0),
            }
        } else {
            accent
        };
        let _: () = msg_send![
            ov.dot_view,
            setFrame: NSRect::new(NSPoint::new(15.0, row_y + 15.0), NSSize::new(10.0, 10.0))
        ];
        let dot_layer: *mut AnyObject = msg_send![ov.dot_view, layer];
        if !dot_layer.is_null() {
            let _: () = msg_send![dot_layer, setCornerRadius: 5.0f64];
            let _: () = msg_send![dot_layer, setBackgroundColor: cg_color_from_ns(dot_col)];
        }

        // Cancel label
        let _: () = msg_send![ov.cancel_label, setHidden: Bool::new(mode.is_notice())];
        let _: () = msg_send![ov.cancel_label, setTextColor: muted_col];
        let _: () = msg_send![
            ov.cancel_label,
            setFrame: NSRect::new(NSPoint::new(card_w - 28.0, row_y + 10.0), NSSize::new(18.0, 20.0))
        ];

        // Waveform bars vs status label
        let show_bars = !working && !mode.is_notice();
        let bar_w = 3.0;
        let gap = 3.5;
        let total_w = WAVE_BARS as f64 * bar_w + (WAVE_BARS - 1) as f64 * gap;
        let start_x = (card_w - total_w) * 0.5;
        let bar_color = if capture_ready {
            accent
        } else {
            ns_color(0.220, 0.537, 0.537, 0.45)
        };
        for (i, bar) in ov.bars.iter().enumerate() {
            let _: () = msg_send![*bar, setHidden: Bool::new(!show_bars)];
            if show_bars {
                let bh = (3.0 + levels[i].powf(0.7) * 15.0).clamp(3.0, 18.0);
                let bx = start_x + i as f64 * (bar_w + gap);
                let by = row_y + (BASE_ROW_H - bh) * 0.5;
                let _: () = msg_send![
                    *bar,
                    setFrame: NSRect::new(NSPoint::new(bx, by), NSSize::new(bar_w, bh))
                ];
                let bl: *mut AnyObject = msg_send![*bar, layer];
                if !bl.is_null() {
                    let _: () = msg_send![bl, setCornerRadius: 1.5f64];
                    let _: () = msg_send![bl, setBackgroundColor: cg_color_from_ns(bar_color)];
                }
            }
        }

        let _: () = msg_send![ov.status_label, setHidden: Bool::new(show_bars)];
        if !show_bars {
            let text = if mode.is_notice() {
                notice_title
            } else if mode == OverlayMode::Processing
                || (mode == OverlayMode::Streaming && work_kind == StreamWorkKind::Polishing)
            {
                "Polishing...".to_string()
            } else if model_loading {
                "Loading model...".to_string()
            } else {
                "Transcribing...".to_string()
            };
            let ns = NSString::from_str(&text);
            let _: () = msg_send![ov.status_label, setStringValue: &*ns];
            let _: () = msg_send![ov.status_label, setTextColor: text_col];
            let _: () = msg_send![
                ov.status_label,
                setFrame: NSRect::new(NSPoint::new(32.0, row_y + 10.0), NSSize::new(card_w - 64.0, 20.0))
            ];
        }

        // Stream live text label
        let _: () = msg_send![ov.stream_label, setHidden: Bool::new(!open)];
        if open {
            let body = match (committed.is_empty(), tentative.is_empty()) {
                (true, true) => "Loading model...".to_string(),
                (false, true) => committed,
                (true, false) => tentative,
                (false, false) => format!("{committed} {tentative}"),
            };
            let ns = NSString::from_str(&body);
            let _: () = msg_send![ov.stream_label, setStringValue: &*ns];
            let _: () = msg_send![ov.stream_label, setTextColor: text_col];
            let text_y = match position {
                OverlayPosition::Top => 6.0,
                OverlayPosition::Bottom => BASE_ROW_H + 4.0,
            };
            let _: () = msg_send![
                ov.stream_label,
                setFrame: NSRect::new(NSPoint::new(14.0, text_y), NSSize::new(card_w - 28.0, TEXT_AREA_H - 10.0))
            ];
        }

        let _: () = msg_send![ov.panel, orderFrontRegardless];

        if !ov.timer_running {
            ov.timer_running = true;
            let app_clone = app.clone();
            let shared_clone = Arc::clone(shared);
            std::thread::spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(33));
                    let active = shared_clone
                        .state
                        .lock()
                        .map(|s| s.visible)
                        .unwrap_or(false);
                    let app_inner = app_clone.clone();
                    let sh_inner = Arc::clone(&shared_clone);
                    let _ = app_clone.run_on_main_thread(move || unsafe {
                        render_cocoa(&app_inner, &sh_inner);
                    });
                    if !active {
                        break;
                    }
                }
            });
        }
    });
}

pub fn init(app: &AppHandle) {
    if !is_enabled() {
        return;
    }
    let _ = ensure_shared(app);
    let _ = app.run_on_main_thread(|| unsafe {
        ensure_cocoa_panel();
    });
}

pub fn show(app: &AppHandle, state_str: &str) {
    let shared = ensure_shared(app);
    let mode = OverlayMode::from_str(state_str);
    let app_settings = settings::get_settings(app);
    let dark = resolve_dark(app_settings.theme);

    if let Ok(mut st) = shared.state.lock() {
        st.visible = true;
        st.mode = mode;
        st.position = app_settings.overlay_position;
        st.dark = dark;
        st.shown_at = Instant::now();
        if !mode.is_notice() {
            st.notice = None;
            st.notice_title.clear();
        }
        if matches!(mode, OverlayMode::Recording | OverlayMode::Streaming) {
            st.capture_ready = false;
            st.levels = [0.0; WAVE_BARS];
            st.target_levels = [0.0; WAVE_BARS];
            st.committed.clear();
            st.tentative.clear();
            st.phase = StreamPhase::Listening;
            st.work_kind = StreamWorkKind::Transcribing;
            st.load_notice_shown = false;
        }
    }

    let handle = app.clone();
    let shared_clone = Arc::clone(&shared);
    if let Err(e) = app.run_on_main_thread(move || unsafe {
        render_cocoa(&handle, &shared_clone);
    }) {
        error!("Native macOS overlay dispatch failed: {e}");
    }
}

pub fn hide() {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    let app = shared.app.clone();
    if let Ok(mut st) = shared.state.lock() {
        st.visible = false;
        st.capture_ready = false;
        st.notice = None;
        st.notice_title.clear();
        st.committed.clear();
        st.tentative.clear();
    }
    let shared_clone = Arc::clone(shared);
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || unsafe {
        render_cocoa(&handle, &shared_clone);
    });
}

pub fn set_recording_ready() {
    if let Some(shared) = INSTANCE.get() {
        if let Ok(mut st) = shared.state.lock() {
            st.capture_ready = true;
        }
    }
}

pub fn set_levels(levels: &[f32]) {
    if let Some(shared) = INSTANCE.get() {
        if let Ok(mut st) = shared.state.lock() {
            if !st.visible {
                return;
            }
            for i in 0..WAVE_BARS {
                st.target_levels[i] = levels.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f64;
            }
        }
    }
}

pub fn set_stream_text(committed: String, tentative: String) {
    if let Some(shared) = INSTANCE.get() {
        if let Ok(mut st) = shared.state.lock() {
            st.committed = committed;
            st.tentative = tentative;
        }
    }
}

pub fn set_stream_phase(phase: StreamPhase, kind: Option<StreamWorkKind>) {
    if let Some(shared) = INSTANCE.get() {
        if let Ok(mut st) = shared.state.lock() {
            st.phase = phase;
            if let Some(k) = kind {
                st.work_kind = k;
            }
        }
    }
}

pub fn set_model_loading(loading: bool) {
    if let Some(shared) = INSTANCE.get() {
        if let Ok(mut st) = shared.state.lock() {
            st.model_loading = loading;
            st.model_load_started = loading.then(Instant::now);
        }
    }
}

pub fn set_notice(app: &AppHandle, notice: Notice) {
    let shared = ensure_shared(app);
    let locale = settings::get_settings(app).app_language;
    let strings = get_tray_translations(Some(locale));
    let title = notice.code.tray_title(&strings).to_string();
    if let Ok(mut st) = shared.state.lock() {
        st.notice = Some(notice);
        st.notice_title = title;
    };
}

pub fn update_position(app: &AppHandle) {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    let app_settings = settings::get_settings(app);
    let dark = resolve_dark(app_settings.theme);
    let visible = match shared.state.lock() {
        Ok(mut st) => {
            st.position = app_settings.overlay_position;
            st.dark = dark;
            st.visible
        }
        Err(_) => return,
    };
    if visible {
        let handle = app.clone();
        let shared_clone = Arc::clone(shared);
        let _ = app.run_on_main_thread(move || unsafe {
            render_cocoa(&handle, &shared_clone);
        });
    }
}
