//! User configuration (serde + TOML).
//!
//! Every field has a default equal to the value that used to be hard-coded, and every section is
//! `#[serde(default)]`, so a config file may contain only the keys you want to change (or be empty).
//! Unknown keys are ignored. Out-of-range or non-finite values are repaired by `Config::sanitize`.

use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::keybinds::Keybinds;

pub const DEFAULT_FILE_NAME: &str = "freecam.toml";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub camera: CameraCfg,
    pub orbit: OrbitCfg,
    pub relative: RelativeCfg,
    pub ui: UiCfg,
    /// Key names per action; see `keybinds.rs`. Validated in `main.rs`, where real key names are known.
    pub keys: Keybinds,
}

/// Settings shared by every camera mode (free, orbit, relative).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraCfg {
    /// Starting field of view, degrees.
    pub fov: f32,
    pub min_fov: f32,
    pub max_fov: f32,
    /// Z/X FOV change speed, degrees per second.
    pub fov_rate: f32,

    /// Starting free-fly speed, units per second.
    pub speed: f32,
    pub min_speed: f32,
    pub max_speed: f32,
    /// Shift multiplier.
    pub boost: f32,
    /// Response rate while a movement key is held (higher = snappier).
    pub accel: f32,
    /// Response rate after release (higher = stops sooner).
    pub friction: f32,
    /// Mouse wheel speed change per scroll point (0.002 = 0.2 % per point).
    pub wheel_speed_step: f32,

    /// Radians per mouse pixel.
    pub sensitivity: f32,
    /// Start with cinematic look smoothing enabled.
    pub smoothing: bool,
    /// Smoothing rate (higher = less lag).
    pub look_smooth: f32,
    /// Q/E roll speed, radians per second.
    pub roll_rate: f32,
    /// Pitch / orbit elevation limit, degrees (kept below 90 to avoid flipping).
    pub max_pitch_deg: f32,
}

impl Default for CameraCfg {
    fn default() -> Self {
        Self {
            fov: 40.0,
            min_fov: 5.0,
            max_fov: 150.0,
            fov_rate: 25.0,
            speed: 25.0,
            min_speed: 0.1,
            max_speed: 2000.0,
            boost: 5.0,
            accel: 10.0,
            friction: 16.0,
            wheel_speed_step: 0.002,
            sensitivity: 0.0025,
            smoothing: false,
            look_smooth: 12.0,
            roll_rate: 0.5,
            max_pitch_deg: 89.0,
        }
    }
}

impl CameraCfg {
    pub fn max_pitch(&self) -> f32 {
        self.max_pitch_deg.to_radians()
    }

    /// One Z/X step of the FOV, clamped to the configured range.
    pub fn step_fov(&self, fov: f32, axis: f32, dt: f32) -> f32 {
        (fov + axis * self.fov_rate * dt).clamp(self.min_fov, self.max_fov)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrbitCfg {
    /// Starting distance from the racer.
    pub distance: f32,
    pub min_distance: f32,
    pub max_distance: f32,
    /// Starting angle above the horizon, degrees.
    pub elevation_deg: f32,
    /// The camera looks this far above the racer's origin.
    pub focus_height: f32,
    /// e-folds per second while W/S is held.
    pub zoom_rate: f32,
    /// Shift multiplier for W/S zoom.
    pub zoom_boost: f32,
    /// Mouse wheel zoom per scroll point.
    pub wheel_zoom_step: f32,
}

impl Default for OrbitCfg {
    fn default() -> Self {
        Self {
            distance: 20.0,
            min_distance: 0.5,
            max_distance: 300.0,
            elevation_deg: 0.2f32.to_degrees(),
            focus_height: 0.0,
            zoom_rate: 0.9,
            zoom_boost: 3.0,
            wheel_zoom_step: 0.002,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RelativeCfg {
    /// Starting free-fly speed in relative mode.
    pub speed: f32,
    /// Start with the shot rotating with the vehicle.
    pub rotate_with_vehicle: bool,
    /// "Reset to chase position" offset in the racer's axes: [right, up, back].
    pub chase_offset: [f32; 3],
}

impl Default for RelativeCfg {
    fn default() -> Self {
        Self { speed: 5.0, rotate_with_vehicle: true, chase_offset: [0.0, 2.0, 6.0] }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiCfg {
    pub window_width: f32,
    pub window_height: f32,
    /// Show the small, title-bar-less HUD instead of the full window (so it doesn't cover the game on a
    /// single monitor). Toggled by a checkbox or the `toggle_compact` key; independent of whether the
    /// freecam is running. The window stays focused, so the controls keep working.
    #[serde(alias = "compact_when_active")]
    pub compact: bool,
    /// Where the HUD goes: "top-left", "top-right", "bottom-left" or "bottom-right" (ignored on Wayland,
    /// where apps can't position their own windows).
    pub compact_corner: String,
    /// Windows only: read the keys and mouse from the whole system instead of this window, so the
    /// freecam can be flown while the emulator (e.g. fullscreen) has the focus.
    pub global_input: bool,
}

pub const CORNERS: [&str; 4] = ["top-left", "top-right", "bottom-left", "bottom-right"];

impl Default for UiCfg {
    fn default() -> Self {
        Self {
            window_width: 520.0,
            window_height: 640.0,
            compact: false,
            compact_corner: "top-left".into(),
            global_input: false,
        }
    }
}

#[derive(Debug)]
pub enum ConfigError {
    Io(std::io::Error),
    Parse(toml::de::Error),
    Serialize(toml::ser::Error),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Io(e) => write!(f, "{e}"),
            ConfigError::Parse(e) => write!(f, "{e}"),
            ConfigError::Serialize(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Replace non-finite values with the default, then clamp to something sane.
fn fin(v: &mut f32, default: f32) {
    if !v.is_finite() {
        *v = default;
    }
}

impl Config {
    /// Parse a TOML string (missing keys take their defaults) and repair bad values.
    pub fn from_toml(s: &str) -> Result<Self, ConfigError> {
        let mut c: Config = toml::from_str(s).map_err(ConfigError::Parse)?;
        c.sanitize();
        Ok(c)
    }

    pub fn to_toml(&self) -> Result<String, ConfigError> {
        toml::to_string_pretty(self).map_err(ConfigError::Serialize)
    }

    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let s = std::fs::read_to_string(path).map_err(ConfigError::Io)?;
        Self::from_toml(&s)
    }

    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        let s = self.to_toml()?;
        std::fs::write(path, s).map_err(ConfigError::Io)
    }

    /// Load `path`. If it doesn't exist, write a default file there (best effort) and use defaults.
    /// A file that exists but is broken is NOT overwritten: defaults are used and the error is returned
    /// alongside so the UI can show it.
    pub fn load_or_create(path: &Path) -> (Self, Option<String>) {
        match std::fs::metadata(path) {
            Ok(_) => match Self::load(path) {
                Ok(c) => (c, None),
                Err(e) => (Self::default(), Some(format!("{}: {e}", path.display()))),
            },
            Err(_) => {
                let c = Self::default();
                let note = c.save(path).err().map(|e| format!("couldn't write {}: {e}", path.display()));
                (c, note)
            }
        }
    }

    /// Make the config safe to use: finite numbers, min <= max, positive rates, ordered ranges,
    /// and starting values inside their own ranges.
    pub fn sanitize(&mut self) {
        let d = Config::default();

        let c = &mut self.camera;
        let dc = &d.camera;
        fin(&mut c.fov, dc.fov);
        fin(&mut c.min_fov, dc.min_fov);
        fin(&mut c.max_fov, dc.max_fov);
        fin(&mut c.fov_rate, dc.fov_rate);
        fin(&mut c.speed, dc.speed);
        fin(&mut c.min_speed, dc.min_speed);
        fin(&mut c.max_speed, dc.max_speed);
        fin(&mut c.boost, dc.boost);
        fin(&mut c.accel, dc.accel);
        fin(&mut c.friction, dc.friction);
        fin(&mut c.wheel_speed_step, dc.wheel_speed_step);
        fin(&mut c.sensitivity, dc.sensitivity);
        fin(&mut c.look_smooth, dc.look_smooth);
        fin(&mut c.roll_rate, dc.roll_rate);
        fin(&mut c.max_pitch_deg, dc.max_pitch_deg);

        c.min_fov = c.min_fov.clamp(1.0, 179.0);
        c.max_fov = c.max_fov.clamp(1.0, 179.0);
        if c.min_fov > c.max_fov {
            std::mem::swap(&mut c.min_fov, &mut c.max_fov);
        }
        c.fov = c.fov.clamp(c.min_fov, c.max_fov);
        c.fov_rate = c.fov_rate.max(0.0);

        c.min_speed = c.min_speed.max(1e-3);
        c.max_speed = c.max_speed.max(1e-3);
        if c.min_speed > c.max_speed {
            std::mem::swap(&mut c.min_speed, &mut c.max_speed);
        }
        c.speed = c.speed.clamp(c.min_speed, c.max_speed);
        c.boost = c.boost.max(0.0);
        c.accel = c.accel.max(0.0);
        c.friction = c.friction.max(0.0);
        c.wheel_speed_step = c.wheel_speed_step.max(0.0);
        c.sensitivity = c.sensitivity.max(0.0);
        c.look_smooth = c.look_smooth.max(0.0);
        c.roll_rate = c.roll_rate.max(0.0);
        c.max_pitch_deg = c.max_pitch_deg.clamp(1.0, 89.9);

        let o = &mut self.orbit;
        let dobit = &d.orbit;
        fin(&mut o.distance, dobit.distance);
        fin(&mut o.min_distance, dobit.min_distance);
        fin(&mut o.max_distance, dobit.max_distance);
        fin(&mut o.elevation_deg, dobit.elevation_deg);
        fin(&mut o.focus_height, dobit.focus_height);
        fin(&mut o.zoom_rate, dobit.zoom_rate);
        fin(&mut o.zoom_boost, dobit.zoom_boost);
        fin(&mut o.wheel_zoom_step, dobit.wheel_zoom_step);
        o.min_distance = o.min_distance.max(0.01);
        o.max_distance = o.max_distance.max(0.01);
        if o.min_distance > o.max_distance {
            std::mem::swap(&mut o.min_distance, &mut o.max_distance);
        }
        o.distance = o.distance.clamp(o.min_distance, o.max_distance);
        let max_pitch_deg = c.max_pitch_deg;
        o.elevation_deg = o.elevation_deg.clamp(-max_pitch_deg, max_pitch_deg);
        o.zoom_rate = o.zoom_rate.max(0.0);
        o.zoom_boost = o.zoom_boost.max(0.0);
        o.wheel_zoom_step = o.wheel_zoom_step.max(0.0);

        let r = &mut self.relative;
        fin(&mut r.speed, d.relative.speed);
        r.speed = r.speed.clamp(self.camera.min_speed, self.camera.max_speed);
        for (v, dv) in r.chase_offset.iter_mut().zip(d.relative.chase_offset) {
            fin(v, dv);
        }

        let u = &mut self.ui;
        fin(&mut u.window_width, d.ui.window_width);
        fin(&mut u.window_height, d.ui.window_height);
        u.window_width = u.window_width.clamp(300.0, 4000.0);
        u.window_height = u.window_height.clamp(300.0, 4000.0);
        u.compact_corner = u.compact_corner.trim().to_ascii_lowercase();
        if !CORNERS.contains(&u.compact_corner.as_str()) {
            u.compact_corner = d.ui.compact_corner.clone();
        }
    }
}

/// Where the config lives: `--config <path>` / `--config=<path>` if given, else `freecam.toml`
/// in the current directory.
pub fn path_from_args(args: impl IntoIterator<Item = String>) -> PathBuf {
    let mut it = args.into_iter().skip(1);
    while let Some(a) = it.next() {
        if a == "--config" || a == "-c" {
            if let Some(p) = it.next() {
                return PathBuf::from(p);
            }
        } else if let Some(p) = a.strip_prefix("--config=") {
            return PathBuf::from(p);
        }
    }
    PathBuf::from(DEFAULT_FILE_NAME)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_file_gives_defaults() {
        assert_eq!(Config::from_toml("").unwrap(), Config::default());
    }

    #[test]
    fn partial_file_overrides_only_what_it_names() {
        let c = Config::from_toml("[camera]\nfov = 60.0\nsensitivity = 0.004\n[orbit]\ndistance = 35.0").unwrap();
        assert_eq!(c.camera.fov, 60.0);
        assert_eq!(c.camera.sensitivity, 0.004);
        assert_eq!(c.camera.speed, CameraCfg::default().speed);
        assert_eq!(c.orbit.distance, 35.0);
        assert_eq!(c.relative, RelativeCfg::default());
    }

    #[test]
    fn roundtrips_through_toml() {
        let mut c = Config::default();
        c.camera.fov = 72.5;
        c.relative.chase_offset = [1.0, 3.0, 9.0];
        c.ui.window_width = 800.0;
        let back = Config::from_toml(&c.to_toml().unwrap()).unwrap();
        assert_eq!(back, c);
    }

    #[test]
    fn unknown_keys_are_ignored_but_bad_types_error() {
        assert!(Config::from_toml("[camera]\nsome_future_key = 1").is_ok());
        assert!(Config::from_toml("[camera]\nfov = \"wide\"").is_err());
    }

    #[test]
    fn bad_values_are_repaired() {
        let c = Config::from_toml(
            "[camera]\nmin_fov = 100.0\nmax_fov = 20.0\nfov = 500.0\nspeed = nan\nmax_pitch_deg = 120.0\n\
             [orbit]\nmin_distance = 50.0\nmax_distance = 5.0\ndistance = 1000.0\n",
        )
        .unwrap();
        assert!(c.camera.min_fov <= c.camera.max_fov);
        assert!((c.camera.min_fov..=c.camera.max_fov).contains(&c.camera.fov));
        assert_eq!(c.camera.speed, CameraCfg::default().speed);
        assert!(c.camera.max_pitch_deg < 90.0);
        assert!(c.orbit.min_distance <= c.orbit.max_distance);
        assert!((c.orbit.min_distance..=c.orbit.max_distance).contains(&c.orbit.distance));
    }

    #[test]
    fn keys_section_is_partial_and_roundtrips() {
        let c = Config::from_toml("[keys]\nforward = \"T\"\n").unwrap();
        assert_eq!(c.keys.forward, "T");
        assert_eq!(c.keys.back, "S");
        let mut c = Config::default();
        c.keys.rebind(crate::keybinds::Action::Toggle, "F5");
        assert_eq!(Config::from_toml(&c.to_toml().unwrap()).unwrap(), c);
    }

    #[test]
    fn default_orbit_elevation_matches_the_old_constant() {
        assert!((OrbitCfg::default().elevation_deg.to_radians() - 0.2).abs() < 1e-6);
    }

    #[test]
    fn config_path_argument() {
        let a = |v: &[&str]| path_from_args(v.iter().map(|s| s.to_string()));
        assert_eq!(a(&["x"]), PathBuf::from("freecam.toml"));
        assert_eq!(a(&["x", "--config", "a.toml"]), PathBuf::from("a.toml"));
        assert_eq!(a(&["x", "--config=b.toml"]), PathBuf::from("b.toml"));
    }

    #[test]
    fn compact_mode_defaults_off_parses_and_repairs() {
        let d = Config::from_toml("").unwrap();
        assert!(!d.ui.compact);
        assert!(!d.ui.global_input);
        assert_eq!(d.ui.compact_corner, "top-left");
        let c = Config::from_toml("[ui]\ncompact = true\ncompact_corner = \"Bottom-Right\"\n").unwrap();
        assert!(c.ui.compact);
        // The old key name still loads.
        let old = Config::from_toml("[ui]\ncompact_when_active = true\n").unwrap();
        assert!(old.ui.compact);
        assert_eq!(c.ui.compact_corner, "bottom-right");
        let bad = Config::from_toml("[ui]\ncompact_corner = \"middle\"\n").unwrap();
        assert_eq!(bad.ui.compact_corner, "top-left");
    }

    #[test]
    fn load_or_create_writes_defaults_and_keeps_broken_files() {
        let dir = std::env::temp_dir().join(format!("freecam-cfg-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("c.toml");
        let (c, note) = Config::load_or_create(&p);
        assert_eq!(c, Config::default());
        assert!(note.is_none() && p.exists());

        std::fs::write(&p, "[camera\nfov=").unwrap();
        let (c, note) = Config::load_or_create(&p);
        assert_eq!(c, Config::default());
        assert!(note.is_some());
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "[camera\nfov="); // not clobbered
        let _ = std::fs::remove_dir_all(&dir);
    }
}
