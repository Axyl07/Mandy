//! Pure-Rust native GTK3 + Cairo (+ gtk-layer-shell) recording overlay for Linux.
//!
//! Renders Mandy's recording pill, Live streaming transcript card, working
//! spinner, and notices directly via Cairo vector graphics on a transparent
//! GTK window, eliminating the hidden WebKitGTK subprocess (~60-100 MB RAM)
//! even when overlays are enabled (`Minimal` or `Live`).
//!
//! Set `HANDY_WEBVIEW_OVERLAY=1` to fall back to the upstream WebKitGTK overlay.

#![cfg(target_os = "linux")]

use crate::managers::transcription::{StreamPhase, StreamWorkKind};
use crate::notices::{Notice, NoticeLevel};
use crate::overlay::calculate_overlay_position_for_native;
use crate::settings::{self, OverlayPosition, Theme};
use crate::tray_i18n::get_tray_translations;
use crate::TranscriptionCoordinator;
use gtk::cairo::{Context, FontSlant, FontWeight, Operator};
use gtk::gdk::EventMask;
use gtk::glib::{self, ControlFlow, Propagation};
use gtk::prelude::*;
use gtk_layer_shell::{Edge, KeyboardMode, Layer, LayerShell};
use log::{debug, error};
use once_cell::sync::OnceCell;
use std::cell::RefCell;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

const COMPACT_W: i32 = 266;
const COMPACT_H: i32 = 50;
const STREAM_W: i32 = 400;
const STREAM_H: i32 = 120;

const REST_PILL_W: f64 = 172.0;
const LIVE_PILL_W: f64 = 184.0;
const WORK_PILL_W: f64 = 216.0;
const OPEN_CARD_W: f64 = 392.0;
const BASE_ROW_H: f64 = 40.0;
const TEXT_AREA_H: f64 = 68.0;
const WAVE_BARS: usize = 9;
const TOP_OFFSET: i32 = 4;
const BOTTOM_OFFSET: i32 = 40;
const SLOW_MODEL_LOAD: Duration = Duration::from_secs(2);
const FADE_OUT_MS: f64 = 220.0;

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
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

impl RectF {
    fn contains(self, px: f64, py: f64) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

#[derive(Clone, Copy)]
struct Palette {
    bg: (f64, f64, f64, f64),
    border: (f64, f64, f64, f64),
    accent: (f64, f64, f64, f64),
    accent_soft: (f64, f64, f64, f64),
    text: (f64, f64, f64, f64),
    muted: (f64, f64, f64, f64),
    warning: (f64, f64, f64, f64),
    error: (f64, f64, f64, f64),
    hover_wash: (f64, f64, f64, f64),
}

fn dark_palette() -> Palette {
    Palette {
        bg: (0.098, 0.122, 0.125, 0.98),
        border: (0.957, 0.973, 0.973, 0.14),
        accent: (0.220, 0.537, 0.537, 1.0),
        accent_soft: (0.220, 0.537, 0.537, 0.22),
        text: (0.957, 0.973, 0.973, 1.0),
        muted: (0.612, 0.663, 0.667, 1.0),
        warning: (0.984, 0.749, 0.141, 1.0),
        error: (0.973, 0.443, 0.443, 1.0),
        hover_wash: (0.957, 0.973, 0.973, 0.10),
    }
}

fn light_palette() -> Palette {
    Palette {
        bg: (0.969, 0.984, 0.984, 0.98),
        border: (0.051, 0.082, 0.086, 0.13),
        accent: (0.149, 0.490, 0.498, 1.0),
        accent_soft: (0.149, 0.490, 0.498, 0.20),
        text: (0.051, 0.082, 0.086, 1.0),
        muted: (0.333, 0.392, 0.396, 1.0),
        warning: (0.851, 0.467, 0.024, 1.0),
        error: (0.863, 0.149, 0.149, 1.0),
        hover_wash: (0.051, 0.082, 0.086, 0.08),
    }
}

fn resolve_palette(theme: Theme) -> Palette {
    match theme {
        Theme::Light => light_palette(),
        Theme::Dark | Theme::System => dark_palette(),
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
    levels: [f64; WAVE_BARS],
    target_levels: [f64; WAVE_BARS],
    committed: String,
    tentative: String,
    notice: Option<Notice>,
    notice_title: String,
    win_w: i32,
    win_h: i32,
    cur_card_w: f64,
    cur_open_t: f64,
    cur_opacity: f64,
    stop_rect: Option<RectF>,
    cancel_rect: Option<RectF>,
    hover_stop: bool,
    hover_cancel: bool,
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
            win_w: COMPACT_W,
            win_h: COMPACT_H,
            cur_card_w: REST_PILL_W,
            cur_open_t: 0.0,
            cur_opacity: 0.0,
            stop_rect: None,
            cancel_rect: None,
            hover_stop: false,
            hover_cancel: false,
        }
    }
}

struct Shared {
    app: AppHandle,
    state: Mutex<OverlayState>,
}

struct GtkOverlayHandles {
    window: gtk::Window,
    area: gtk::DrawingArea,
    layer_shell: bool,
    timer_active: bool,
}

thread_local! {
    static GTK_OVERLAY: RefCell<Option<GtkOverlayHandles>> = const { RefCell::new(None) };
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

pub fn init(app: &AppHandle) {
    if !is_enabled() {
        return;
    }
    let shared = ensure_shared(app);
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        ensure_gtk_window(&handle, &shared);
    });
}

fn ensure_gtk_window(app: &AppHandle, shared: &Arc<Shared>) {
    GTK_OVERLAY.with(|slot| {
        if slot.borrow().is_some() {
            return;
        }

        let window = gtk::Window::new(gtk::WindowType::Toplevel);
        window.set_title("Recording");
        window.set_decorated(false);
        window.set_resizable(true);
        window.set_app_paintable(true);
        window.set_skip_taskbar_hint(true);
        window.set_skip_pager_hint(true);
        window.set_keep_above(true);
        window.set_accept_focus(false);
        window.set_focus_on_map(false);
        window.set_type_hint(gtk::gdk::WindowTypeHint::Notification);

        if let Some(screen) = GtkWindowExt::screen(&window) {
            if let Some(visual) = screen.rgba_visual() {
                window.set_visual(Some(&visual));
            }
        }

        let use_layer_shell = !crate::utils::env_flag_enabled("HANDY_NO_GTK_LAYER_SHELL")
            && gtk_layer_shell::is_supported();
        let layer_shell = if use_layer_shell {
            window.init_layer_shell();
            window.set_layer(Layer::Overlay);
            window.set_keyboard_mode(KeyboardMode::None);
            window.set_exclusive_zone(0);
            configure_layer_shell(
                &window,
                settings::get_settings(app).overlay_position,
                COMPACT_W,
                COMPACT_H,
            );
            window.is_layer_window()
        } else {
            false
        };

        let area = gtk::DrawingArea::new();
        area.set_app_paintable(true);
        area.add_events(
            EventMask::BUTTON_RELEASE_MASK
                | EventMask::POINTER_MOTION_MASK
                | EventMask::LEAVE_NOTIFY_MASK,
        );

        let draw_shared = Arc::clone(shared);
        area.connect_draw(move |_, cr| {
            draw_overlay(cr, &draw_shared);
            Propagation::Stop
        });

        let motion_shared = Arc::clone(shared);
        area.connect_motion_notify_event(move |widget, ev| {
            let (mx, my) = ev.position();
            if let Ok(mut st) = motion_shared.state.lock() {
                st.hover_stop = st.stop_rect.is_some_and(|r| r.contains(mx, my));
                st.hover_cancel = st.cancel_rect.is_some_and(|r| r.contains(mx, my));
            }
            widget.queue_draw();
            Propagation::Proceed
        });

        let leave_shared = Arc::clone(shared);
        area.connect_leave_notify_event(move |widget, _| {
            if let Ok(mut st) = leave_shared.state.lock() {
                st.hover_stop = false;
                st.hover_cancel = false;
            }
            widget.queue_draw();
            Propagation::Proceed
        });

        let click_shared = Arc::clone(shared);
        area.connect_button_release_event(move |_, ev| {
            let (cx, cy) = ev.position();
            let action = match click_shared.state.lock() {
                Ok(st) => {
                    if !st.visible || st.hiding {
                        None
                    } else if st.mode.is_notice() {
                        Some("dismiss")
                    } else if st.stop_rect.is_some_and(|r| r.contains(cx, cy)) {
                        Some("finish")
                    } else if st.cancel_rect.is_some_and(|r| r.contains(cx, cy)) {
                        Some("cancel")
                    } else {
                        None
                    }
                }
                Err(_) => None,
            };
            let app_clone = click_shared.app.clone();
            match action {
                Some("dismiss") => crate::overlay::dismiss_overlay_notice(&app_clone),
                Some("finish") => {
                    if let Some(c) = app_clone.try_state::<TranscriptionCoordinator>() {
                        c.finish_recording();
                    }
                }
                Some("cancel") => crate::utils::cancel_current_operation(&app_clone),
                _ => {}
            }
            Propagation::Stop
        });

        window.add(&area);
        area.show();
        window.hide();

        debug!(
            "Native Linux GTK/Cairo overlay initialized (zero WebKitGTK, layer_shell={})",
            layer_shell
        );

        *slot.borrow_mut() = Some(GtkOverlayHandles {
            window,
            area,
            layer_shell,
            timer_active: false,
        });
    });
}

fn configure_layer_shell(window: &gtk::Window, position: OverlayPosition, w: i32, h: i32) {
    let (edge, opp, margin) = match position {
        OverlayPosition::Top => (Edge::Top, Edge::Bottom, TOP_OFFSET),
        OverlayPosition::Bottom => (Edge::Bottom, Edge::Top, BOTTOM_OFFSET),
    };
    window.set_anchor(edge, true);
    window.set_anchor(opp, false);
    window.set_layer_shell_margin(edge, margin);
    window.set_layer_shell_margin(opp, 0);
    window.set_size_request(w.max(1), h.max(1));
    window.resize(1, 1);
}

fn sync_on_main(app: &AppHandle, shared: &Arc<Shared>) {
    ensure_gtk_window(app, shared);

    let (visible, mode, position, w, h) = match shared.state.lock() {
        Ok(st) => (st.visible, st.mode, st.position, st.win_w, st.win_h),
        Err(_) => return,
    };

    let mut need_timer = false;
    GTK_OVERLAY.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(handles) = borrow.as_mut() else {
            return;
        };

        if !visible {
            handles.window.hide();
            handles.timer_active = false;
            return;
        }

        if handles.layer_shell {
            configure_layer_shell(&handles.window, position, w, h);
        } else {
            handles.window.set_size_request(w, h);
            handles.window.resize(w, h);
            if let Some((x, y)) = calculate_overlay_position_for_native(app, w as f64, h as f64) {
                handles.window.move_(x.round() as i32, y.round() as i32);
            }
        }
        let _ = mode;
        handles.window.show();
        handles.area.queue_draw();

        if !handles.timer_active {
            handles.timer_active = true;
            need_timer = true;
        }
    });

    if need_timer {
        let timer_shared = Arc::clone(shared);
        glib::timeout_add_local(Duration::from_millis(16), move || {
            let still_active = tick_state(&timer_shared);
            GTK_OVERLAY.with(|slot| {
                let mut borrow = slot.borrow_mut();
                if let Some(handles) = borrow.as_mut() {
                    if still_active {
                        handles.area.queue_draw();
                    } else {
                        handles.window.hide();
                        handles.timer_active = false;
                    }
                }
            });
            if still_active {
                ControlFlow::Continue
            } else {
                ControlFlow::Break
            }
        });
    }
}

fn tick_state(shared: &Arc<Shared>) -> bool {
    let Ok(mut st) = shared.state.lock() else {
        return false;
    };
    if !st.visible {
        return false;
    }

    if st.hiding {
        let elapsed_ms = st
            .hide_started
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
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
            return false;
        }
    } else {
        st.cur_opacity = (st.shown_at.elapsed().as_secs_f64() * 1000.0 / 140.0).clamp(0.0, 1.0);
    }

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
    let target_open = if st.mode.is_live() {
        if live_notice {
            has_text || st.notice.as_ref().and_then(|n| n.detail.as_ref()).is_some()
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
            (st.notice_title.chars().count() as f64 * 6.8 + 54.0).clamp(150.0, 260.0)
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

    st.cur_card_w += (target_w - st.cur_card_w) * 0.24;
    if (target_w - st.cur_card_w).abs() < 0.3 {
        st.cur_card_w = target_w;
    }
    let open_goal = if target_open { 1.0 } else { 0.0 };
    st.cur_open_t += (open_goal - st.cur_open_t) * 0.24;
    if (open_goal - st.cur_open_t).abs() < 0.005 {
        st.cur_open_t = open_goal;
    }
    true
}

fn rounded_rect_path(cr: &Context, x: f64, y: f64, w: f64, h: f64, r: f64) {
    let r = r.min(w * 0.5).min(h * 0.5);
    let pi = std::f64::consts::PI;
    cr.new_sub_path();
    cr.arc(x + w - r, y + r, r, -pi * 0.5, 0.0);
    cr.arc(x + w - r, y + h - r, r, 0.0, pi * 0.5);
    cr.arc(x + r, y + h - r, r, pi * 0.5, pi);
    cr.arc(x + r, y + r, r, pi, pi * 1.5);
    cr.close_path();
}

fn draw_overlay(cr: &Context, shared: &Arc<Shared>) {
    cr.set_operator(Operator::Clear);
    let _ = cr.paint();
    cr.set_operator(Operator::Over);

    let Ok(mut st) = shared.state.lock() else {
        return;
    };
    if !st.visible || st.cur_opacity <= 0.001 {
        return;
    }

    let op = st.cur_opacity;
    let pal = st.palette;
    let win_w = st.win_w as f64;
    let win_h = st.win_h as f64;
    let card_w = st.cur_card_w.min(win_w - 2.0);
    let extra_h = TEXT_AREA_H * st.cur_open_t;
    let card_h = (BASE_ROW_H + extra_h).min(win_h - 2.0);
    let card_x = (win_w - card_w) * 0.5;
    let card_y = match st.position {
        OverlayPosition::Top => 1.0,
        OverlayPosition::Bottom => (win_h - card_h - 1.0).max(1.0),
    };
    let working = match st.mode {
        OverlayMode::Transcribing | OverlayMode::Processing => true,
        OverlayMode::Streaming => st.phase == StreamPhase::Working,
        _ => false,
    };
    let radius = if st.cur_open_t > 0.2 {
        16.0
    } else if working {
        18.0
    } else {
        20.0
    };

    // Card background + hairline border
    rounded_rect_path(cr, card_x, card_y, card_w, card_h, radius);
    cr.set_source_rgba(pal.bg.0, pal.bg.1, pal.bg.2, pal.bg.3 * op);
    let _ = cr.fill_preserve();
    cr.set_source_rgba(pal.border.0, pal.border.1, pal.border.2, pal.border.3 * op);
    cr.set_line_width(1.0);
    let _ = cr.stroke();

    let row_y = match st.position {
        OverlayPosition::Top => card_y,
        OverlayPosition::Bottom => card_y + card_h - BASE_ROW_H,
    };
    let row_mid_y = row_y + BASE_ROW_H * 0.5;

    // Interactive rects
    let btn_sz = 24.0;
    let pad = 9.0;
    st.stop_rect = (!st.mode.is_notice() && !working).then_some(RectF {
        x: card_x + pad,
        y: row_y + (BASE_ROW_H - btn_sz) * 0.5,
        w: btn_sz,
        h: btn_sz,
    });
    st.cancel_rect = (!st.mode.is_notice()).then_some(RectF {
        x: card_x + card_w - pad - btn_sz,
        y: row_y + (BASE_ROW_H - btn_sz) * 0.5,
        w: btn_sz,
        h: btn_sz,
    });

    let anim_secs = st.shown_at.elapsed().as_secs_f64();

    // Live text region
    if st.cur_open_t > 0.15 {
        let text_y = match st.position {
            OverlayPosition::Top => card_y + BASE_ROW_H,
            OverlayPosition::Bottom => card_y,
        };
        let text_h = (card_h - BASE_ROW_H).max(0.0);
        let full_text = match (st.committed.is_empty(), st.tentative.is_empty()) {
            (true, true) => {
                if st.model_loading {
                    "Loading model...".to_string()
                } else {
                    st.notice
                        .as_ref()
                        .and_then(|n| n.detail.clone())
                        .unwrap_or_default()
                }
            }
            (false, true) => st.committed.clone(),
            (true, false) => st.tentative.clone(),
            (false, false) => format!("{} {}", st.committed, st.tentative),
        };
        if !full_text.is_empty() && text_h > 14.0 {
            let col = if st.committed.is_empty() && st.tentative.is_empty() {
                pal.muted
            } else {
                pal.text
            };
            cr.select_font_face("Sans", FontSlant::Italic, FontWeight::Normal);
            cr.set_font_size(14.0);
            cr.set_source_rgba(col.0, col.1, col.2, col.3 * op);
            let max_chars = ((card_w - 28.0) / 7.5).max(16.0) as usize;
            let mut lines: Vec<String> = Vec::new();
            let mut cur = String::new();
            for word in full_text.split_whitespace() {
                if !cur.is_empty() && cur.len() + 1 + word.len() > max_chars {
                    lines.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(word);
            }
            if !cur.is_empty() {
                lines.push(cur);
            }
            let max_lines = ((text_h - 10.0) / 18.0).floor().max(1.0) as usize;
            let start_idx = lines.len().saturating_sub(max_lines);
            let visible_lines = &lines[start_idx..];
            let base_y = if st.position == OverlayPosition::Bottom {
                text_y + text_h - 6.0 - (visible_lines.len().saturating_sub(1) as f64) * 18.0
            } else {
                text_y + 18.0
            };
            for (idx, line) in visible_lines.iter().enumerate() {
                cr.move_to(card_x + 14.0, base_y + idx as f64 * 18.0);
                let _ = cr.show_text(line);
            }
        }
    }

    // Notice row
    if st.mode.is_notice() {
        let badge = match st.notice.as_ref().map(|n| n.level) {
            Some(NoticeLevel::Warning) => pal.warning,
            _ => pal.error,
        };
        let cx = card_x + 20.0;
        cr.arc(cx, row_mid_y, 6.5, 0.0, std::f64::consts::TAU);
        cr.set_source_rgba(badge.0, badge.1, badge.2, badge.3 * op);
        let _ = cr.fill();

        cr.select_font_face("Sans", FontSlant::Normal, FontWeight::Normal);
        cr.set_font_size(12.0);
        cr.set_source_rgba(pal.text.0, pal.text.1, pal.text.2, pal.text.3 * op);
        cr.move_to(card_x + 33.0, row_mid_y + 4.0);
        let _ = cr.show_text(&st.notice_title);
        return;
    }

    // Cancel X button
    if let Some(cr_rect) = st.cancel_rect {
        let cx = cr_rect.x + cr_rect.w * 0.5;
        let cy = cr_rect.y + cr_rect.h * 0.5;
        if st.hover_cancel {
            cr.arc(cx, cy, cr_rect.w * 0.48, 0.0, std::f64::consts::TAU);
            cr.set_source_rgba(
                pal.hover_wash.0,
                pal.hover_wash.1,
                pal.hover_wash.2,
                pal.hover_wash.3 * op,
            );
            let _ = cr.fill();
        }
        let col = if st.hover_cancel { pal.text } else { pal.muted };
        cr.set_source_rgba(col.0, col.1, col.2, col.3 * op);
        cr.set_line_width(1.6);
        let arm = 4.0;
        cr.move_to(cx - arm, cy - arm);
        cr.line_to(cx + arm, cy + arm);
        cr.move_to(cx + arm, cy - arm);
        cr.line_to(cx - arm, cy + arm);
        let _ = cr.stroke();
    }

    if working {
        // Spinner
        let sp_cx = card_x + 21.0;
        cr.set_line_width(1.8);
        cr.arc(sp_cx, row_mid_y, 6.5, 0.0, std::f64::consts::TAU);
        cr.set_source_rgba(
            pal.accent_soft.0,
            pal.accent_soft.1,
            pal.accent_soft.2,
            pal.accent_soft.3 * op,
        );
        let _ = cr.stroke();

        let start = (anim_secs * 5.2).rem_euclid(std::f64::consts::TAU);
        cr.arc(
            sp_cx,
            row_mid_y,
            6.5,
            start,
            start + std::f64::consts::PI * 1.35,
        );
        cr.set_source_rgba(pal.accent.0, pal.accent.1, pal.accent.2, pal.accent.3 * op);
        let _ = cr.stroke();

        let label = if st.mode == OverlayMode::Processing
            || (st.mode == OverlayMode::Streaming && st.work_kind == StreamWorkKind::Polishing)
        {
            "Polishing..."
        } else if st.model_loading {
            "Loading model..."
        } else {
            "Transcribing..."
        };
        cr.select_font_face("Sans", FontSlant::Normal, FontWeight::Normal);
        cr.set_font_size(12.5);
        if let Ok(ext) = cr.text_extents(label) {
            cr.set_source_rgba(pal.text.0, pal.text.1, pal.text.2, pal.text.3 * op);
            cr.move_to(card_x + (card_w - ext.width()) * 0.5, row_mid_y + 4.5);
            let _ = cr.show_text(label);
        }
    } else {
        // Stop dot
        if let Some(sr) = st.stop_rect {
            let cx = sr.x + sr.w * 0.5;
            let cy = sr.y + sr.h * 0.5;
            if st.hover_stop {
                cr.arc(cx, cy, sr.w * 0.48, 0.0, std::f64::consts::TAU);
                cr.set_source_rgba(
                    pal.accent_soft.0,
                    pal.accent_soft.1,
                    pal.accent_soft.2,
                    pal.accent_soft.3 * op,
                );
                let _ = cr.fill();
            }
            let pulse = if st.capture_ready {
                1.0
            } else {
                0.55 + 0.45 * (anim_secs * 5.0).sin().abs()
            };
            cr.arc(cx, cy, 5.0, 0.0, std::f64::consts::TAU);
            cr.set_source_rgba(
                pal.accent.0,
                pal.accent.1,
                pal.accent.2,
                pal.accent.3 * pulse * op,
            );
            let _ = cr.fill();
        }

        // 9-bar waveform
        let bar_w = 3.0;
        let gap = 3.5;
        let total_w = WAVE_BARS as f64 * bar_w + (WAVE_BARS - 1) as f64 * gap;
        let start_x = card_x + (card_w - total_w) * 0.5;
        let alpha = if st.capture_ready { 1.0 } else { 0.45 } * op;
        cr.set_source_rgba(pal.accent.0, pal.accent.1, pal.accent.2, alpha);
        for i in 0..WAVE_BARS {
            let bh = (3.0 + st.levels[i].powf(0.7) * 15.0).clamp(3.0, 18.0);
            let bx = start_x + i as f64 * (bar_w + gap);
            let by = row_mid_y - bh * 0.5;
            rounded_rect_path(cr, bx, by, bar_w, bh, bar_w * 0.5);
            let _ = cr.fill();
        }
    }
}

pub fn show(app: &AppHandle, state_str: &str) {
    let shared = ensure_shared(app);
    let mode = OverlayMode::from_str(state_str);
    let app_settings = settings::get_settings(app);
    let (w, h) = if mode.is_live() {
        (STREAM_W, STREAM_H)
    } else {
        (COMPACT_W, COMPACT_H)
    };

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
        st.palette = resolve_palette(app_settings.theme);
        st.win_w = w;
        st.win_h = h;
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
    }

    let handle = app.clone();
    let shared_clone = Arc::clone(&shared);
    if let Err(e) = app.run_on_main_thread(move || sync_on_main(&handle, &shared_clone)) {
        error!("Native Linux overlay main-thread dispatch failed: {e}");
    }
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
}

pub fn set_recording_ready() {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    if let Ok(mut st) = shared.state.lock() {
        st.capture_ready = true;
        st.ready_at = Some(Instant::now());
    }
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
            st.target_levels[i] = levels.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f64;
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
}

pub fn set_model_loading(loading: bool) {
    let Some(shared) = INSTANCE.get() else {
        return;
    };
    if let Ok(mut st) = shared.state.lock() {
        st.model_loading = loading;
        st.model_load_started = loading.then(Instant::now);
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
    let visible = match shared.state.lock() {
        Ok(mut st) => {
            st.position = app_settings.overlay_position;
            st.palette = resolve_palette(app_settings.theme);
            st.visible
        }
        Err(_) => return,
    };
    if visible {
        let handle = app.clone();
        let shared_clone = Arc::clone(shared);
        let _ = app.run_on_main_thread(move || sync_on_main(&handle, &shared_clone));
    }
}
