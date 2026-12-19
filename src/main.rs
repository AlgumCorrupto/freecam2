// Release builds on Windows use the GUI subsystem so no console window opens next to the app.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod camera;
mod config;
mod game;
mod keybinds;
mod mem;
mod opponents;
mod theme;
mod winput;
mod worker;

use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;

use eframe::egui::{self, CursorGrab, Key, ViewportCommand};
use tokio::sync::mpsc::UnboundedSender;

use camera::{Frame3, FreeCam, Input, Matrix12, OrbitCam, RelativeCam, TripodCam};
use config::Config;
use keybinds::{Action, Keybinds};
use opponents::Racer;
use worker::{Cmd, Pose, Shared, TICK_DT};

/// "Place racer at camera" (hotkey and button). Set to `true` to bring it back.
const PLACE_RACER_ENABLED: bool = false;

/// True when winit will pick its Wayland backend: it does so whenever WAYLAND_DISPLAY (or, failing that,
/// WAYLAND_SOCKET) is set and non-empty, so this mirrors that check. Wayland apps can't choose their own
/// stacking order, and can lock the pointer where X11 can only confine it.
fn on_wayland() -> bool {
    if !cfg!(all(unix, not(target_os = "macos"))) {
        return false;
    }
    let set = |k: &str| std::env::var(k).map_or(false, |v| !v.is_empty());
    set("WAYLAND_DISPLAY") || set("WAYLAND_SOCKET")
}

/// Windows and X11 can only confine the pointer to the window (raw motion events still drive the look);
/// Wayland and macOS can lock it.
fn confine_pointer() -> bool {
    cfg!(windows) || (cfg!(all(unix, not(target_os = "macos"))) && !on_wayland())
}

/// Size of the HUD window while compacted (points). There is no title bar in this mode, so this is the
/// whole window: one row of label + buttons. Widen it if the buttons get clipped on your setup.
const COMPACT_SIZE: egui::Vec2 = egui::vec2(256.0, 30.0);

/// A window size/position to apply over a few frames. Toggling the title bar changes the client area
/// and the OS/window manager applies that asynchronously, so a single resize sent in the same frame
/// can be overridden by it (that is what left the window stuck at the small size).
struct PendingGeom {
    size: egui::Vec2,
    pos: Option<egui::Pos2>,
    /// Lock the window to this size once applied (the HUD isn't meant to be dragged to another size).
    lock: bool,
    frames: u8,
}
const GEOM_FRAMES: u8 = 6;

/// Top-left outer position for the HUD in the chosen corner of a monitor of the given size. A
/// taskbar/panel isn't known, so the bottom edge keeps a generous margin.
fn corner_pos(corner: &str, monitor: egui::Vec2) -> egui::Pos2 {
    let (mx, top, bottom) = (16.0, 12.0, 64.0);
    let right_x = (monitor.x - COMPACT_SIZE.x - mx).max(0.0);
    let bottom_y = (monitor.y - COMPACT_SIZE.y - bottom).max(0.0);
    match corner {
        "top-right" => egui::pos2(right_x, top),
        "bottom-left" => egui::pos2(mx, bottom_y),
        "bottom-right" => egui::pos2(right_x, bottom_y),
        _ => egui::pos2(mx, top),
    }
}

/// A binding resolved to something egui can query.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bind {
    None,
    Key(Key),
    Shift,
    Ctrl,
    Alt,
}

/// Where key state is read from: this window's egui input, or the system-wide snapshot (Windows
/// "global input", which works while another program has the focus).
enum KeySrc<'a> {
    Egui(&'a egui::InputState),
    Global(&'a winput::Snapshot),
}

impl Bind {
    fn down(self, s: &KeySrc) -> bool {
        match (self, s) {
            (Bind::None, _) => false,
            (Bind::Key(k), KeySrc::Egui(i)) => i.key_down(k),
            (Bind::Key(k), KeySrc::Global(g)) => winput::vk(k).map_or(false, |v| g.down[v as usize]),
            (Bind::Shift, KeySrc::Egui(i)) => i.modifiers.shift,
            (Bind::Ctrl, KeySrc::Egui(i)) => i.modifiers.ctrl,
            (Bind::Alt, KeySrc::Egui(i)) => i.modifiers.alt,
            (Bind::Shift, KeySrc::Global(g)) => g.down[winput::VK_SHIFT],
            (Bind::Ctrl, KeySrc::Global(g)) => g.down[winput::VK_CONTROL],
            (Bind::Alt, KeySrc::Global(g)) => g.down[winput::VK_MENU],
        }
    }

    /// Edge-triggered; only real keys (modifiers are only used as the held "boost").
    fn pressed(self, s: &KeySrc) -> bool {
        match (self, s) {
            (Bind::Key(k), KeySrc::Egui(i)) => i.key_pressed(k),
            (Bind::Key(k), KeySrc::Global(g)) => winput::vk(k).map_or(false, |v| g.pressed[v as usize]),
            _ => false,
        }
    }
}

/// Name (as stored in the config) -> egui key. Tries egui's own parser, then an exact match against
/// `Key::name()` (which is what rebinding stores, so it always round-trips), then a few aliases.
fn parse_key(name: &str) -> Option<Key> {
    if name.is_empty() {
        return None;
    }
    if let Some(k) = Key::from_name(name) {
        return Some(k);
    }
    if let Some(k) = Key::ALL.iter().copied().find(|k| k.name() == name) {
        return Some(k);
    }
    let alias = match name {
        "OpenBracket" => "[",
        "CloseBracket" => "]",
        n => n.strip_prefix("Num").unwrap_or(n),
    };
    Key::from_name(alias)
}

fn resolve(name: &str) -> Bind {
    match name {
        "Shift" => Bind::Shift,
        "Ctrl" => Bind::Ctrl,
        "Alt" => Bind::Alt,
        n => parse_key(n).map_or(Bind::None, Bind::Key),
    }
}

fn resolve_all(k: &Keybinds) -> Vec<Bind> {
    Action::ALL.iter().map(|&a| resolve(k.get(a))).collect()
}

fn sanitize_keys(k: &mut Keybinds) {
    k.sanitize(&|n| parse_key(n).is_some());
}

/// Result of polling for a new binding while the dialog is listening.
enum Listen {
    Waiting,
    Cancel,
    Bound(String),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// Plain freecam.
    Free,
    /// Sphere around the target racer, always looking at it.
    Orbit,
    /// Rides along with the target racer, pose stored in the racer's own space.
    Relative,
    /// Stays where it is and turns to follow the target racer.
    Tripod,
}

/// Something that needs a fresh read of the target racer before it can be applied
/// (so the camera starts exactly where it already is, with no jump).
#[derive(Clone, Copy, Debug)]
enum Pending {
    Switch(Mode),
    ToggleRotate,
    ResetChase,
}

struct App {
    shared: Arc<Shared>,
    tx: UnboundedSender<Cmd>,
    worker: Option<JoinHandle<()>>,
    /// The freecam. Also holds the settings shared by every mode (FOV, mouse sensitivity, smoothing).
    cam: FreeCam,
    orbit: OrbitCam,
    rel: RelativeCam,
    tripod: TripodCam,
    mode: Mode,
    /// Racer slot that Orbit / Relative follow.
    target: Option<u32>,
    pending: Option<Pending>,
    /// Loaded from `config_path`; the sliders edit the live cameras, "Save settings" writes them back.
    config: Config,
    config_path: PathBuf,
    config_msg: String,
    /// `config.keys` resolved to egui keys, indexed by `Action::index()`.
    binds: Vec<Bind>,
    keys_open: bool,
    about_open: bool,
    /// The action waiting for its new key (the dialog is "listening").
    listening: Option<Action>,
    /// A modifier seen while listening for Boost; bound when released without another key.
    held_mod: Option<&'static str>,
    /// Freecam running (we're streaming frames).
    active: bool,
    waiting_seed: bool,
    mouse_captured: bool,
    /// Global input was in effect at the previous frame (to notice the setting being switched).
    global_applied: bool,
    /// This frame's system-wide key/mouse state, when global input is on.
    gsnap: Option<winput::Snapshot>,
    /// The window is currently shrunk to the HUD.
    compact: bool,
    /// Outer position and inner size from before the shrink, restored afterwards (each can be unknown,
    /// e.g. the position on Wayland). Kept until the restore has finished.
    saved_geom: Option<(Option<egui::Pos2>, Option<egui::Vec2>)>,
    /// A resize/move still being applied over the next few frames.
    pending_geom: Option<PendingGeom>,
    /// `UiState::vblanks` at the previous UI frame: the difference is how much game time has passed.
    last_vblanks: u64,
}

impl App {
    fn new(
        cc: &eframe::CreationContext<'_>,
        config: Config,
        config_path: PathBuf,
        config_msg: String,
    ) -> Self {
        let shared = Arc::new(Shared::default());
        theme::apply(&cc.egui_ctx);
        let (tx, worker) = worker::spawn(shared.clone(), cc.egui_ctx.clone());
        let _ = tx.send(Cmd::Connect);
        let binds = resolve_all(&config.keys);
        Self {
            shared,
            tx,
            worker: Some(worker),
            cam: FreeCam::from_cfg(&config.camera),
            orbit: OrbitCam::from_cfg(&config),
            rel: RelativeCam::from_cfg(&config),
            tripod: TripodCam::from_cfg(&config),
            mode: Mode::Free,
            target: None,
            pending: None,
            config,
            config_path,
            config_msg,
            binds,
            keys_open: false,
            about_open: false,
            listening: None,
            held_mod: None,
            active: false,
            waiting_seed: false,
            mouse_captured: false,
            global_applied: false,
            gsnap: None,
            compact: false,
            saved_geom: None,
            pending_geom: None,
            last_vblanks: 0,
        }
    }

    /// Re-read the config file and apply it to the live cameras (the current pose is kept).
    fn reload_config(&mut self) {
        match Config::load(&self.config_path) {
            Ok(c) => {
                self.cam.apply_cfg(&c.camera);
                self.orbit.apply_cfg(&c);
                self.rel.apply_cfg(&c);
                self.config = c;
                self.apply_keys();
                self.config_msg = format!("Reloaded {}", self.config_path.display());
            }
            Err(e) => self.config_msg = format!("Reload failed (keeping current settings): {e}"),
        }
    }

    /// Write the current slider values back into the config and save it.
    /// Tuning that has no slider (accel, friction, limits, ...) is preserved as loaded.
    fn save_config(&mut self) {
        self.config.camera = self.cam.tune.clone();
        self.config.camera.fov = self.cam.fov;
        self.config.camera.speed = self.cam.speed;
        self.config.camera.sensitivity = self.cam.sensitivity;
        self.config.camera.smoothing = self.cam.smoothing;
        self.config.orbit = self.orbit.cfg.clone();
        self.config.orbit.distance = self.orbit.distance;
        self.config.orbit.focus_height = self.orbit.focus_height;
        self.config.relative.speed = self.rel.local.speed;
        self.config.relative.rotate_with_vehicle = self.rel.rotate_with_vehicle;
        self.config.relative.chase_offset = self.rel.chase_offset;
        self.config.sanitize();
        self.config_msg = match self.config.save(&self.config_path) {
            Ok(()) => format!("Saved {}", self.config_path.display()),
            Err(e) => format!("Save failed: {e}"),
        };
    }

    fn bind(&self, a: Action) -> Bind {
        self.binds[a.index()]
    }

    /// Display name of an action's key, for labels.
    fn kn(&self, a: Action) -> String {
        keybinds::pretty(self.config.keys.get(a))
    }

    /// Validate `config.keys` and refresh the resolved binds.
    fn apply_keys(&mut self) {
        sanitize_keys(&mut self.config.keys);
        self.binds = resolve_all(&self.config.keys);
    }

    /// While the dialog is listening: look for the next key press (Esc cancels). Boost may also take
    /// a modifier, bound when it is released without any other key. The key events are removed so the
    /// press doesn't also activate a focused button or fire a hotkey.
    fn poll_listen(&mut self, ctx: &egui::Context, a: Action) {
        let held_before = self.held_mod;
        let (res, held) = ctx.input(|i| {
            for ev in &i.events {
                if let egui::Event::Key {
                    key,
                    pressed: true,
                    repeat: false,
                    ..
                } = ev
                {
                    return if *key == Key::Escape {
                        (Listen::Cancel, None)
                    } else {
                        (Listen::Bound(key.name().to_string()), None)
                    };
                }
            }
            if a != Action::Boost {
                return (Listen::Waiting, None);
            }
            let m = i.modifiers;
            let cur = if m.shift {
                Some("Shift")
            } else if m.ctrl {
                Some("Ctrl")
            } else if m.alt {
                Some("Alt")
            } else {
                None
            };
            match (held_before, cur) {
                (None, c) => (Listen::Waiting, c),
                (Some(h), None) => (Listen::Bound(h.to_string()), None),
                (Some(h), Some(_)) => (Listen::Waiting, Some(h)),
            }
        });
        self.held_mod = held;
        ctx.input_mut(|i| i.events.retain(|e| !matches!(e, egui::Event::Key { .. })));
        match res {
            Listen::Waiting => {}
            Listen::Cancel => {
                self.listening = None;
                self.held_mod = None;
            }
            Listen::Bound(name) => {
                self.listening = None;
                self.held_mod = None;
                if !keybinds::allowed(a, &name, &|n| parse_key(n).is_some()) {
                    self.config_msg = format!("Can't bind {name} to \"{}\"", a.label());
                    return;
                }
                let swapped = self.config.keys.rebind(a, &name);
                self.binds = resolve_all(&self.config.keys);
                self.config_msg = match swapped {
                    Some(b) => format!(
                        "{} -> {}; {} now uses {} (Save settings to keep)",
                        a.label(),
                        keybinds::pretty(&name),
                        b.label(),
                        self.kn(b)
                    ),
                    None => format!(
                        "{} -> {} (Save settings to keep)",
                        a.label(),
                        keybinds::pretty(&name)
                    ),
                };
            }
        }
    }

    /// The Keybinds dialog: a grid of every action; click a button, then press the new key.
    fn keys_window(&mut self, ctx: &egui::Context) {
        if !self.keys_open {
            self.listening = None;
            self.held_mod = None;
            return;
        }
        let mut click: Option<Action> = None;
        let mut reset_one: Option<Action> = None;
        let mut reset_all = false;
        let mut close = false;
        let listening = self.listening;
        let modal = egui::Modal::new(egui::Id::new("keybinds_modal")).show(ctx, |ui| {
            ui.heading("Keybinds");
            ui.add_space(4.0);
            ui.small("Click a binding, then press the new key (Esc cancels).\nIf the key is already used, the two actions swap.");
            ui.add_space(4.0);
            egui::Grid::new("keybind_grid").striped(true).num_columns(3).spacing([12.0, 4.0]).show(ui, |ui| {
                let mut group = "";
                for &a in Action::ALL {
                    if a == Action::PlaceRacer && !PLACE_RACER_ENABLED {
                        continue;
                    }
                    if a.group() != group {
                        group = a.group();
                        ui.strong(group);
                        ui.label("");
                        ui.label("");
                        ui.end_row();
                    }
                    ui.label(a.label());
                    let text = if listening == Some(a) {
                        if a == Action::Boost { "Press a key or modifier…".to_string() } else { "Press a key…".to_string() }
                    } else {
                        keybinds::pretty(self.config.keys.get(a))
                    };
                    if ui.add_sized([170.0, 20.0], egui::Button::new(text)).clicked() {
                        click = Some(a);
                    }
                    if ui.small_button("↺").on_hover_text("Reset to default").clicked() {
                        reset_one = Some(a);
                    }
                    ui.end_row();
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Reset all to defaults").clicked() {
                    reset_all = true;
                }
                if ui.button("Close").clicked() {
                    close = true;
                }
            });
            ui.small("Use \"Save settings\" in the main window to write these to the config file.");
        });
        // Backdrop click / Esc close the dialog (Esc is eaten by `poll_listen` while rebinding, so it
        // only cancels the rebind in that case).
        if close || modal.should_close() {
            self.keys_open = false;
            self.listening = None;
            self.held_mod = None;
        }
        if let Some(a) = click {
            self.listening = Some(a);
            self.held_mod = None;
        }
        if let Some(a) = reset_one {
            let d = Keybinds::default().get(a).to_string();
            self.config.keys.rebind(a, &d);
            self.binds = resolve_all(&self.config.keys);
            self.listening = None;
        }
        if reset_all {
            self.config.keys = Keybinds::default();
            self.binds = resolve_all(&self.config.keys);
            self.listening = None;
        }
    }

    /// The About dialog: a modal, always drawn on top like the Keybinds one.
    fn about_window(&mut self, ctx: &egui::Context) {
        if !self.about_open {
            return;
        }
        let mut close = false;
        let modal = egui::Modal::new(egui::Id::new("about_modal")).show(ctx, |ui| {
            ui.set_max_width(360.0);
            ui.heading("cc-freecam");
            ui.small("By AlgumCorrupto (rato.jpg)");
            ui.add_space(6.0);
            ui.label(env!("CARGO_PKG_DESCRIPTION"));
            ui.add_space(8.0);
            if ui.button("Close").clicked() {
                close = true;
            }
        });
        if close || modal.should_close() {
            self.about_open = false;
        }
    }

    /// Windows "global input" is on: keys and mouse come from the whole system, not just this window.
    fn global_on(&self) -> bool {
        cfg!(windows) && self.config.ui.global_input
    }

    /// Key state from the active source (system-wide snapshot, else this window's input).
    fn with_keys<R>(&self, ctx: &egui::Context, f: impl FnOnce(&KeySrc) -> R) -> R {
        match &self.gsnap {
            Some(g) => f(&KeySrc::Global(g)),
            None => ctx.input(|i| f(&KeySrc::Egui(i))),
        }
    }

    fn set_capture(&mut self, ctx: &egui::Context, on: bool) {
        if self.mouse_captured == on {
            return;
        }
        self.mouse_captured = on;
        if self.global_on() {
            // The emulator has the focus: the pointer is read system-wide instead of being grabbed by
            // this window (grabbing from an unfocused window would trap it in our small window).
            winput::set_mouse_capture(on);
            return;
        }
        // winit can't "Lock" on Windows or X11; Confined + raw motion events works there.
        let grab = match (on, confine_pointer()) {
            (false, _) => CursorGrab::None,
            (true, true) => CursorGrab::Confined,
            (true, false) => CursorGrab::Locked,
        };
        ctx.send_viewport_cmd(ViewportCommand::CursorGrab(grab));
        ctx.send_viewport_cmd(ViewportCommand::CursorVisible(!on));
    }

    /// Optionally shrink the window to a small, title-bar-less HUD in a screen corner while the freecam
    /// runs, so on a single monitor it doesn't cover the game, and restore it afterwards. The window
    /// stays the focused one (keyboard and mouse input come from it), it just takes up far less room.
    fn sync_compact(&mut self, ctx: &egui::Context) {
        let want = self.config.ui.compact;
        if want != self.compact {
            self.compact = want;
            if want {
                // Remember the normal window only once: toggling again before a restore has finished
                // must not save the HUD's size as the "original".
                if self.saved_geom.is_none() {
                    self.saved_geom = Some(ctx.input(|i| {
                        let v = i.viewport();
                        (v.outer_rect.map(|r| r.min), v.inner_rect.map(|r| r.size()))
                    }));
                }
                ctx.send_viewport_cmd(ViewportCommand::Decorations(false));
                // Unknown (and ignored by the compositor) on Wayland; then the window just shrinks in place.
                let pos = ctx
                    .input(|i| i.viewport().monitor_size)
                    .map(|m| corner_pos(&self.config.ui.compact_corner, m));
                self.pending_geom = Some(PendingGeom { size: COMPACT_SIZE, pos, lock: true, frames: GEOM_FRAMES });
            } else {
                // Unlock and bring the title bar back first; the size follows a few frames later.
                ctx.send_viewport_cmd(ViewportCommand::Resizable(true));
                ctx.send_viewport_cmd(ViewportCommand::Decorations(true));
                let (pos, size) = self.saved_geom.unwrap_or((None, None));
                let size = size.unwrap_or_else(|| {
                    egui::vec2(self.config.ui.window_width, self.config.ui.window_height)
                });
                self.pending_geom = Some(PendingGeom { size, pos, lock: false, frames: GEOM_FRAMES });
            }
        }
        self.apply_pending_geom(ctx);
    }

    /// Sends the pending size/position twice (once the title-bar change has settled, and again to win
    /// against a late window-manager adjustment), then locks the HUD's size if asked.
    fn apply_pending_geom(&mut self, ctx: &egui::Context) {
        let Some(p) = self.pending_geom.as_mut() else {
            return;
        };
        p.frames -= 1;
        if p.frames == 4 || p.frames == 1 {
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(p.size));
            if let Some(pos) = p.pos {
                ctx.send_viewport_cmd(ViewportCommand::OuterPosition(pos));
            }
        }
        if p.frames == 1 && p.lock {
            ctx.send_viewport_cmd(ViewportCommand::Resizable(false));
        }
        if p.frames == 0 {
            self.pending_geom = None;
            if !self.compact {
                self.saved_geom = None;
            }
        } else {
            ctx.request_repaint();
        }
    }

    /// The tiny panel shown instead of the full window while compacted. With no title bar, the grip on
    /// the left edge is what moves the window.
    fn compact_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, connected: bool) {
        let mode = match self.mode {
            Mode::Free => "Free",
            Mode::Orbit => "Orbit",
            Mode::Relative => "Relative",
            Mode::Tripod => "Tripod",
        };
        let running = self.active || self.waiting_seed;
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            // Drag handle: a column of dots; dragging it moves the window.
            let (rect, grip) = ui.allocate_exact_size(
                egui::vec2(12.0, ui.available_height()),
                egui::Sense::drag(),
            );
            let grip = grip.on_hover_cursor(egui::CursorIcon::Grab).on_hover_text("Drag to move");
            if grip.drag_started() {
                ctx.send_viewport_cmd(ViewportCommand::StartDrag);
            }
            let color = if grip.hovered() || grip.dragged() {
                ui.visuals().strong_text_color()
            } else {
                ui.visuals().weak_text_color()
            };
            for dx in [-2.5, 2.5] {
                for dy in [-6.0, 0.0, 6.0] {
                    ui.painter().circle_filled(rect.center() + egui::vec2(dx, dy), 1.3, color);
                }
            }

            ui.label(if self.active { format!("🟢 {mode}") } else { "⚪ Off".to_string() });
            let tip = format!("{} restores the full window", self.kn(Action::ToggleCompact));
            if ui.small_button("Expand").on_hover_text(tip).clicked() {
                self.config.ui.compact = false;
            }
            let tip = format!("{} toggles the freecam", self.kn(Action::Toggle));
            if running {
                if ui.small_button("Off").on_hover_text(tip).clicked() {
                    self.toggle_freecam(ctx);
                }
            } else if connected && ui.small_button("On").on_hover_text(tip).clicked() {
                self.toggle_freecam(ctx);
            }
            if self.active
                && !self.mouse_captured
                && ui.small_button("Mouse").on_hover_text("Esc releases the mouse").clicked()
            {
                self.set_capture(ctx, true);
            }
        });
    }

    fn toggle_freecam(&mut self, ctx: &egui::Context) {
        if self.active || self.waiting_seed {
            let _ = self.tx.send(Cmd::Disable);
            self.active = false;
            self.waiting_seed = false;
            self.pending = None;
            self.set_capture(ctx, false);
        } else {
            let _ = self.tx.send(Cmd::Enable);
            self.waiting_seed = true;
        }
    }

    fn set_status(&self, msg: impl Into<String>) {
        self.shared.0.lock().unwrap().status = msg.into();
    }

    /// Ask for a fresh matrix of the target racer; `finish_pending` runs when it arrives.
    fn request_target_op(&mut self, op: Pending) {
        if !self.active || self.pending.is_some() {
            return;
        }
        match self.target {
            Some(slot) => {
                self.pending = Some(op);
                let _ = self.tx.send(Cmd::ReadTarget { slot });
            }
            None => self.set_status("No racer to follow (is a race loaded?)"),
        }
    }

    fn request_mode(&mut self, mode: Mode) {
        if !self.active || mode == self.mode || self.pending.is_some() {
            return;
        }
        if self.target.is_none() && mode == Mode::Free {
            // Nothing to read: carry on from the last pose we wrote.
            let last = self.shared.0.lock().unwrap().last_pose;
            self.finish_pending(Pending::Switch(mode), Err("no racer".into()), last);
        } else {
            self.request_target_op(Pending::Switch(mode));
        }
    }

    fn cycle_target(&mut self, racers: &[Racer], dir: i32) {
        if racers.is_empty() {
            return;
        }
        let n = racers.len() as i32;
        let cur = self
            .target
            .and_then(|t| racers.iter().position(|r| r.slot == t))
            .unwrap_or(0) as i32;
        self.target = Some(racers[(cur + dir).rem_euclid(n) as usize].slot);
    }

    /// Apply a mode change / re-anchor now that the target racer's matrix is known.
    /// Every path re-expresses the CURRENT world pose in the new mode, so the view never jumps.
    fn finish_pending(
        &mut self,
        op: Pending,
        res: Result<Matrix12, String>,
        last_pose: Option<Matrix12>,
    ) {
        let target = res.as_ref().ok().map(Frame3::from_matrix);
        let err = res.err().unwrap_or_default();
        match op {
            Pending::Switch(mode) => {
                // Where the camera is in the world right now, whichever mode we're leaving.
                let world = match (self.mode, target) {
                    (Mode::Free, _) => Some(self.cam.to_matrix()),
                    (Mode::Orbit, Some(t)) => Some(self.orbit.to_matrix(&t)),
                    (Mode::Relative, Some(t)) => Some(self.rel.to_matrix(&t)),
                    (Mode::Tripod, Some(t)) => {
                        Some(self.tripod.to_matrix(&t, self.cam.tune.max_pitch()))
                    }
                    (_, None) => last_pose,
                };
                let Some(world) = world else {
                    self.set_status(format!("Can't switch mode: {err}"));
                    return;
                };
                match mode {
                    Mode::Free => self.cam.set_from_matrix(&world),
                    Mode::Orbit | Mode::Relative | Mode::Tripod => {
                        let Some(t) = target else {
                            self.set_status(format!("Can't follow racer: {err}"));
                            return;
                        };
                        if mode == Mode::Orbit {
                            self.orbit.look_from(Frame3::from_matrix(&world).p, &t);
                        } else if mode == Mode::Relative {
                            self.rel.attach(&world, &t);
                        } else {
                            // plant the tripod where the camera is now
                            self.tripod.pos = Frame3::from_matrix(&world).p;
                            self.tripod.roll = 0.0;
                        }
                    }
                }
                self.mode = mode;
            }
            Pending::ToggleRotate | Pending::ResetChase => {
                let Some(t) = target else {
                    self.set_status(format!("Can't read racer: {err}"));
                    return;
                };
                if let Pending::ToggleRotate = op {
                    let on = !self.rel.rotate_with_vehicle;
                    self.rel.set_rotate_with_vehicle(on, &t);
                } else {
                    self.rel.reset_chase(&t);
                }
            }
        }
    }

    /// Free mode: move the target racer to where the camera is.
    fn place_racer(&mut self) {
        if !PLACE_RACER_ENABLED || !self.active || self.mode != Mode::Free {
            return;
        }
        match self.target {
            Some(slot) => {
                let _ = self.tx.send(Cmd::Teleport { slot, matrix: self.cam.car_matrix() });
            }
            None => self.set_status("No racer to move (is a race loaded?)"),
        }
    }

    fn gather_input(&mut self, ctx: &egui::Context) -> Input {
        let captured = self.mouse_captured;
        let b = &self.binds;
        self.with_keys(ctx, |s| {
            let axis = |pos: Action, neg: Action| {
                b[pos.index()].down(s) as i32 as f32 - b[neg.index()].down(s) as i32 as f32
            };
            let mut look = (0.0f32, 0.0f32);
            if captured {
                look = match s {
                    KeySrc::Global(g) => g.mouse,
                    KeySrc::Egui(i) => {
                        let mut raw = egui::Vec2::ZERO;
                        for ev in &i.raw.events {
                            if let egui::Event::MouseMoved(d) = ev {
                                raw += *d;
                            }
                        }
                        if raw == egui::Vec2::ZERO {
                            raw = i.pointer.delta(); // fallback when the backend sends no raw motion
                        }
                        (raw.x, raw.y)
                    }
                };
            }
            Input {
                look,
                forward: axis(Action::Forward, Action::Back),
                strafe: axis(Action::Right, Action::Left),
                vertical: axis(Action::Up, Action::Down),
                roll: axis(Action::RollRight, Action::RollLeft),
                fov: axis(Action::FovWider, Action::FovNarrower),
                boost: b[Action::Boost.index()].down(s),
            }
        })
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Pick up results from the worker.
        let (
            connected,
            frozen,
            status,
            enable_result,
            target_result,
            last_pose,
            racers,
            vblanks,
            synced,
        ) = {
            let mut s = self.shared.0.lock().unwrap();
            (
                s.connected,
                s.frozen,
                s.status.clone(),
                s.enable_result.take(),
                s.target_result.take(),
                s.last_pose,
                s.racers.clone(),
                s.vblanks,
                s.synced,
            )
        };
        // Game time since the previous UI frame, in vblanks. While the worker is locked to the game's
        // vblank, the camera advances by game time (so it stays smooth at any emulation speed and never
        // beats against the host's refresh rate); otherwise by the host's frame time.
        let ticks = vblanks.saturating_sub(self.last_vblanks);
        self.last_vblanks = vblanks;
        // Key/mouse source: this window's input, or (Windows "global input") the whole system's.
        let g_on = self.global_on();
        if g_on != self.global_applied {
            // Switched while a capture was held the other way: drop it with the mode that made it.
            if self.mouse_captured {
                if self.global_applied {
                    winput::set_mouse_capture(false);
                } else {
                    ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::None));
                    ctx.send_viewport_cmd(ViewportCommand::CursorVisible(true));
                }
                self.mouse_captured = false;
            }
            if !g_on {
                winput::release_all();
            }
            self.global_applied = g_on;
        }
        if g_on {
            winput::start();
            self.gsnap = Some(winput::snapshot());
            // Keep polling even when this window is idle or in the background.
            ctx.request_repaint_after(std::time::Duration::from_millis(if self.active { 8 } else { 30 }));
        } else {
            self.gsnap = None;
        }
        if let Some(res) = enable_result {
            self.waiting_seed = false;
            match res {
                Ok(m) => {
                    self.cam.set_from_matrix(&m);
                    self.mode = Mode::Free;
                    self.pending = None;
                    self.active = true;
                    self.set_capture(ctx, true);
                }
                Err(e) => self.shared.0.lock().unwrap().status = e,
            }
        }
        if self.active && !connected {
            self.active = false;
            self.pending = None;
            self.set_capture(ctx, false);
        }
        self.sync_compact(ctx);

        // Keep the follow target valid: default to the player, else the first racer.
        if !racers.is_empty()
            && !self
                .target
                .map_or(false, |t| racers.iter().any(|r| r.slot == t))
        {
            self.target = racers
                .iter()
                .find(|r| r.is_player)
                .or(racers.first())
                .map(|r| r.slot);
        }
        if let Some(res) = target_result {
            if let Some(op) = self.pending.take() {
                self.finish_pending(op, res, last_pose);
            }
        }

        if let Some(a) = self.listening {
            self.poll_listen(ctx, a);
        }
        let typing = ctx.wants_keyboard_input()
            || self.listening.is_some()
            || self.keys_open
            || self.about_open;
        let toggle = self.bind(Action::Toggle);
        if !typing && self.with_keys(ctx, |s| toggle.pressed(s)) && connected {
            self.toggle_freecam(ctx);
        }
        let small = self.bind(Action::ToggleCompact);
        if !typing && self.with_keys(ctx, |s| small.pressed(s)) {
            // Flips the live setting (the checkbox follows; "Save settings" makes it stick).
            self.config.ui.compact = !self.config.ui.compact;
        }
        let esc = match &self.gsnap {
            Some(g) => g.pressed[winput::VK_ESCAPE],
            None => ctx.input(|i| i.key_pressed(Key::Escape) || !i.focused),
        };
        if self.mouse_captured && esc {
            self.set_capture(ctx, false);
        }
        if self.gsnap.is_some() {
            // While the freecam runs, its keys (and Esc, while the pointer is captured) don't reach the
            // emulator. Not while typing into this window's own fields.
            let mut vks: Vec<u8> = Action::ALL
                .iter()
                .filter_map(|&a| match self.binds[a.index()] {
                    Bind::Key(k) => winput::vk(k),
                    _ => None,
                })
                .collect();
            if self.mouse_captured {
                vks.push(winput::VK_ESCAPE as u8);
            }
            winput::set_swallow(self.active && !typing, &vks);
        }

        if self.active {
            if !typing {
                let (k1, k2, k3, prev, next, g) = self.with_keys(ctx, |s| {
                    let p = |a: Action| self.binds[a.index()].pressed(s);
                    (
                        p(Action::ModeFree),
                        p(Action::ModeOrbit),
                        p(Action::ModeRelative),
                        p(Action::PrevRacer),
                        p(Action::NextRacer),
                        p(Action::RotateWithVehicle),
                    )
                });
                let (k4, place) = self.with_keys(ctx, |s| {
                    let p = |a: Action| self.binds[a.index()].pressed(s);
                    (p(Action::ModeTripod), p(Action::PlaceRacer))
                });
                if k4 {
                    self.request_mode(Mode::Tripod);
                }
                if place {
                    self.place_racer();
                }
                if k1 {
                    self.request_mode(Mode::Free);
                }
                if k2 {
                    self.request_mode(Mode::Orbit);
                }
                if k3 {
                    self.request_mode(Mode::Relative);
                }
                if prev {
                    self.cycle_target(&racers, -1);
                }
                if next {
                    self.cycle_target(&racers, 1);
                }
                if g && self.mode == Mode::Relative {
                    self.request_target_op(Pending::ToggleRotate);
                }
            }

            let mut inp = if typing {
                Input::default()
            } else {
                self.gather_input(ctx)
            };
            if typing {
                inp.look = (0.0, 0.0);
            }
            let reset_roll = self.bind(Action::ResetRoll);
            let host_dt = ctx.input(|i| i.stable_dt);
            let o = self.with_keys(ctx, |s| reset_roll.pressed(s));
            let scroll = match &self.gsnap {
                Some(g) => g.wheel * 50.0, // egui counts one wheel notch as 50 points
                None => ctx.input(|i| i.smooth_scroll_delta.y),
            };
            let dt = if synced {
                (ticks as f32 * TICK_DT).min(0.1)
            } else {
                host_dt
            };
            let wheel = scroll != 0.0 && self.mouse_captured;

            let pose = match (self.mode, self.target) {
                (Mode::Free, _) => {
                    if o {
                        self.cam.reset_roll();
                    }
                    if wheel {
                        self.cam.speed = (self.cam.speed
                            * (1.0 + scroll * self.cam.tune.wheel_speed_step))
                            .clamp(self.cam.tune.min_speed, self.cam.tune.max_speed);
                    }
                    self.cam.update(dt, &inp);
                    Some(Pose::Fixed(self.cam.to_matrix()))
                }
                (Mode::Orbit, Some(slot)) => {
                    if o {
                        self.orbit.reset_roll();
                    }
                    if wheel {
                        self.orbit
                            .zoom_by((-scroll * self.orbit.cfg.wheel_zoom_step).exp());
                        // wheel up = closer
                    }
                    self.orbit
                        .update(dt, &inp, self.cam.sensitivity, self.cam.smoothing);
                    self.cam.fov = self.cam.tune.step_fov(self.cam.fov, inp.fov, dt);
                    Some(Pose::Orbit {
                        cam: self.orbit.clone(),
                        slot,
                    })
                }
                (Mode::Relative, Some(slot)) => {
                    if o {
                        self.rel.local.reset_roll();
                    }
                    if wheel {
                        self.rel.local.speed = (self.rel.local.speed
                            * (1.0 + scroll * self.cam.tune.wheel_speed_step))
                            .clamp(self.cam.tune.min_speed, self.cam.tune.max_speed);
                    }
                    self.rel.sync_look(&self.cam);
                    self.rel.update(dt, &inp);
                    self.cam.fov = self.rel.local.fov;
                    Some(Pose::Relative {
                        cam: self.rel.clone(),
                        slot,
                    })
                }
                (Mode::Tripod, Some(slot)) => {
                    if o {
                        self.tripod.roll = 0.0;
                    }
                    self.tripod.roll += inp.roll * self.cam.tune.roll_rate * dt;
                    self.cam.fov = self.cam.tune.step_fov(self.cam.fov, inp.fov, dt);
                    Some(Pose::Tripod {
                        cam: self.tripod.clone(),
                        max_pitch: self.cam.tune.max_pitch(),
                        slot,
                    })
                }
                _ => None, // follow mode but no racer known: leave the camera where it is
            };
            if let Some(pose) = pose {
                let _ = self.tx.send(Cmd::Frame {
                    pose,
                    fov: self.cam.fov,
                });
            }
            ctx.request_repaint(); // run at display rate while active
        }

        let panel = if self.compact {
            // Tight margins and an outline, since there is no title bar to mark the window's edge.
            egui::CentralPanel::default().frame(
                egui::Frame::central_panel(&ctx.style())
                    .inner_margin(egui::Margin::symmetric(6, 2))
                    .stroke(ctx.style().visuals.widgets.noninteractive.bg_stroke),
            )
        } else {
            egui::CentralPanel::default()
        };
        panel.show(ctx, |ui| {
            if self.compact {
                self.compact_ui(ui, ctx, connected);
                return;
            }
            ui.heading("Cinematic Club: FreeCam");
            ui.horizontal(|ui| {
                ui.label(if connected { "🟢" } else { "🔴" });
                ui.label(if connected { "Connected" } else { "Not connected" });
                if !connected && ui.button("Connect").clicked() {
                    let _ = self.tx.send(Cmd::Connect);
                }
            });
            // The status can be a long error (PINE socket errors etc.), so it gets its own full-width,
            // wrapping line instead of sharing a row with the button.
            let status_text = if !connected && !status.starts_with("Connecting") {
                egui::RichText::new(&status)
            } else {
                egui::RichText::new(&status)
            };
            ui.add(egui::Label::new(status_text).wrap_mode(egui::TextWrapMode::Wrap));
            ui.separator();

            ui.add_enabled_ui(connected, |ui| {
                let label = format!("{} freecam ({})", if self.active { "Disable" } else { "Enable" }, self.kn(Action::Toggle));
                if ui.button(label).clicked() {
                    self.toggle_freecam(ctx);
                }
            });
            if self.active {
                if self.mouse_captured {
                    ui.label("Mouse captured. Esc releases it.");
                } else if ui.button("Capture mouse").clicked() {
                    self.set_capture(ctx, true);
                }
            }
            ui.label(if frozen { "Game camera: FROZEN (ours)" } else { "Game camera: normal" });
            if self.active {
                ui.label(if synced { "Vblank sync: on" } else { "Vblank sync: off (writing every UI frame)" });
            }
            ui.separator();

            ui.horizontal(|ui| {
                ui.label("Mode:");
                let mode_labels = [
                    (Mode::Free, format!("Free ({})", self.kn(Action::ModeFree))),
                    (Mode::Orbit, format!("Orbit ({})", self.kn(Action::ModeOrbit))),
                    (Mode::Relative, format!("Relative ({})", self.kn(Action::ModeRelative))),
                    (Mode::Tripod, format!("Tripod ({})", self.kn(Action::ModeTripod))),
                ];
                for (m, label) in mode_labels {
                    let usable = self.active && (m == Mode::Free || self.target.is_some());
                    ui.add_enabled_ui(usable, |ui| {
                        if ui.selectable_label(self.mode == m, label).clicked() {
                            self.request_mode(m);
                        }
                    });
                }
            });
            {
                ui.horizontal(|ui| {
                    if ui.small_button("◀").clicked() {
                        self.cycle_target(&racers, -1);
                    }
                    let who = racers
                        .iter()
                        .find(|r| Some(r.slot) == self.target)
                        .map(|r| format!("#{} {}", r.slot, if r.is_player { "player" } else { "AI" }))
                        .unwrap_or_else(|| "none".into());
                    let verb = if self.mode == Mode::Free { "Racer" } else { "Following" };
                    ui.label(format!("{verb} {who}"));
                    if ui.small_button("▶").clicked() {
                        self.cycle_target(&racers, 1);
                    }
                    ui.small(format!("( {} and {} )", self.kn(Action::PrevRacer), self.kn(Action::NextRacer)));
                });
            }
            match self.mode {
                Mode::Free => {
                    ui.add(egui::Slider::new(&mut self.cam.speed, self.cam.tune.min_speed..=self.cam.tune.max_speed).logarithmic(true).text("Speed (u/s)"));
                    if PLACE_RACER_ENABLED {
                        ui.add_enabled_ui(self.active && self.target.is_some(), |ui| {
                            let label = format!("Place racer here ({})", self.kn(Action::PlaceRacer));
                            if ui.button(label).clicked() {
                                self.place_racer();
                            }
                        });
                    }
                }
                Mode::Orbit => {
                    ui.add(egui::Slider::new(&mut self.orbit.distance, self.orbit.cfg.min_distance..=self.orbit.cfg.max_distance).logarithmic(true).text("Distance"));
                    ui.add(egui::Slider::new(&mut self.orbit.focus_height, -2.0..=10.0).text("Look-at height"));
                }
                Mode::Relative => {
                    ui.add(egui::Slider::new(&mut self.rel.local.speed, self.cam.tune.min_speed..=self.cam.tune.max_speed).logarithmic(true).text("Speed (u/s)"));
                    let mut rot = self.rel.rotate_with_vehicle;
                    if ui.checkbox(&mut rot, format!("Rotate with vehicle ({})", self.kn(Action::RotateWithVehicle))).changed() {
                        self.request_target_op(Pending::ToggleRotate);
                    }
                    if ui.button("Reset to chase position").clicked() {
                        self.request_target_op(Pending::ResetChase);
                    }
                }
                Mode::Tripod => {
                    ui.add(egui::Slider::new(&mut self.tripod.focus_height, -2.0..=10.0).text("Look-at height"));
                    ui.small("To move the tripod: switch to Free, fly there, switch back.");
                }
            }
            let mut sens_milli = self.cam.sensitivity * 1000.0;
            if ui.add(egui::Slider::new(&mut sens_milli, 0.2..=10.0).text("Mouse sens (mrad/px)")).changed() {
                self.cam.sensitivity = sens_milli / 1000.0;
            }
            ui.add(egui::Slider::new(&mut self.cam.fov, self.cam.tune.min_fov..=self.cam.tune.max_fov).text("FOV"));
            ui.checkbox(&mut self.cam.smoothing, "Cinematic smoothing");
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.config.ui.compact, "Small window")
                    .on_hover_text(
                        "Shrinks this window to a small HUD (no title bar) so it stays out of the game's way on a \
                         single monitor. It stays focused (input comes from it). The small-window key toggles it \
                         too; drag the HUD by its left edge.",
                    );
                if self.config.ui.compact {
                    egui::ComboBox::from_id_salt("compact_corner")
                        .selected_text(self.config.ui.compact_corner.clone())
                        .show_ui(ui, |ui| {
                            for c in config::CORNERS {
                                ui.selectable_value(&mut self.config.ui.compact_corner, c.to_string(), c);
                            }
                        });
                }
            });
            if cfg!(windows) {
                ui.checkbox(&mut self.config.ui.global_input, "Global input (fly with the emulator focused / fullscreen)")
                    .on_hover_text(
                        "Reads the keys and mouse from the whole system, so this window doesn't need the focus. \
                         While the freecam is on, the keys it uses are not passed to the emulator, the mouse \
                         pointer is re-centred every frame and Esc releases it. This window must stay open (it \
                         can be behind the emulator).",
                    );
            }
            ui.horizontal(|ui| {
                if ui.button("Save settings").clicked() {
                    self.save_config();
                }
                if ui.button("Reload config").clicked() {
                    self.reload_config();
                }
                if ui.button("Keybinds…").clicked() {
                    self.keys_open = true;
                    self.set_capture(ctx, false);
                }
                if ui.button("About…").clicked() {
                    self.about_open = true;
                    self.set_capture(ctx, false);
                }
            });
            if !self.config_msg.is_empty() {
                ui.add(egui::Label::new(egui::RichText::new(&self.config_msg).small()).wrap_mode(egui::TextWrapMode::Wrap));
            }
            ui.separator();

            match self.mode {
                Mode::Free => ui.monospace(format!(
                    "pos  {:9.2} {:9.2} {:9.2}\nyaw {:7.1}°  pitch {:6.1}°  roll {:6.1}°",
                    self.cam.pos.x,
                    self.cam.pos.y,
                    self.cam.pos.z,
                    self.cam.yaw.to_degrees(),
                    self.cam.pitch.to_degrees(),
                    self.cam.roll.to_degrees()
                )),
                Mode::Orbit => ui.monospace(format!(
                    "dist {:7.2}\nyaw {:7.1}°  elev {:6.1}°  roll {:6.1}°",
                    self.orbit.distance,
                    self.orbit.yaw.to_degrees(),
                    self.orbit.elevation.to_degrees(),
                    self.orbit.roll.to_degrees()
                )),
                Mode::Relative => {
                    let l = &self.rel.local;
                    ui.monospace(format!(
                        "offset {:7.2} {:7.2} {:7.2}  ({})\nyaw {:7.1}°  pitch {:6.1}°  roll {:6.1}°",
                        l.pos.x,
                        l.pos.y,
                        l.pos.z,
                        if self.rel.rotate_with_vehicle { "car axes" } else { "world axes" },
                        l.yaw.to_degrees(),
                        l.pitch.to_degrees(),
                        l.roll.to_degrees()
                    ))
                }
                Mode::Tripod => ui.monospace(format!(
                    "tripod {:9.2} {:9.2} {:9.2}",
                    self.tripod.pos.x, self.tripod.pos.y, self.tripod.pos.z
                )),
            };
            ui.separator();
            ui.collapsing("Racers", |ui| {
                if racers.is_empty() {
                    ui.label("none (no race loaded?)");
                }
                for r in &racers {
                    ui.horizontal(|ui| {
                        ui.monospace(format!(
                            "#{:<2} {:<6} {:8.1} {:8.1} {:8.1}  d={:6.1}",
                            r.slot,
                            if r.is_player { "player" } else { "AI" },
                            r.pos.x,
                            r.pos.y,
                            r.pos.z,
                            (r.pos - self.cam.pos).length()
                        ));
                        if ui.selectable_label(self.target == Some(r.slot), "Target").clicked() {
                            self.target = Some(r.slot);
                        }
                        ui.add_enabled_ui(self.active && self.mode == Mode::Free, |ui| {
                            if ui.small_button("Look").clicked() {
                                self.cam.look_at(r.pos);
                            }
                            if ui.small_button("Go").clicked() {
                                self.cam.go_near(r.pos);
                            }
                        });
                    });
                }
            });
            ui.separator();
            let k = |a: Action| self.kn(a);
            let help = format!(
                "{}{}{}{} move · {}/{} up/down · {} boost · mouse look · wheel speed\n\
                 {}/{} roll · {} reset roll · {}/{} FOV · {} toggle · {} small window · Esc release mouse\n\
                 {}/{}/{}/{} Free/Orbit/Relative/Tripod · {}/{} previous/next racer · {} rotate-with-vehicle\n\
                 Orbit: mouse orbits, {}/{} or wheel = distance.  Relative: Free controls, in the car's space.\n\
                 {}",
                k(Action::Forward),
                k(Action::Left),
                k(Action::Back),
                k(Action::Right),
                k(Action::Up),
                k(Action::Down),
                k(Action::Boost),
                k(Action::RollLeft),
                k(Action::RollRight),
                k(Action::ResetRoll),
                k(Action::FovWider),
                k(Action::FovNarrower),
                k(Action::Toggle),
                k(Action::ToggleCompact),
                k(Action::ModeFree),
                k(Action::ModeOrbit),
                k(Action::ModeRelative),
                k(Action::ModeTripod),
                k(Action::PrevRacer),
                k(Action::NextRacer),
                k(Action::RotateWithVehicle),
                k(Action::Forward),
                k(Action::Back),
                if self.global_on() {
                    "Global input is on: the emulator can keep the focus."
                } else {
                    "Keep THIS window focused while flying."
                },
            );
            ui.small(help);
        });
        self.keys_window(ctx);
        self.about_window(ctx);
    }
}

impl Drop for App {
    fn drop(&mut self) {
        winput::release_all();
        // Restore the game's original code before the process exits.
        let _ = self.tx.send(Cmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn main() -> eframe::Result {
    let config_path = config::path_from_args(std::env::args());
    let (mut config, note) = Config::load_or_create(&config_path);
    sanitize_keys(&mut config.keys);
    let config_msg = match note {
        Some(e) => format!("Config problem, using defaults: {e}"),
        None => format!("Config: {}", config_path.display()),
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([config.ui.window_width, config.ui.window_height]),
        ..Default::default()
    };
    eframe::run_native(
        "cc-freecam",
        options,
        Box::new(move |cc| Ok(Box::new(App::new(cc, config, config_path, config_msg)))),
    )
}
