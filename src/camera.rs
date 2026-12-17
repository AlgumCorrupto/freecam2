//! Pure freecam math. No I/O, no egui, no PINE: easy to unit-test.
//!
//! Conventions are the same as the original C++ mod:
//! matrix rows = [right, up, forward, position], packed as 12 floats,
//! and "W" moves along -forward (the game's forward row points backwards).

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::config::{CameraCfg, Config, OrbitCfg};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
}
impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, k: f32) -> Vec3 {
        Vec3::new(self.x * k, self.y * k, self.z * k)
    }
}
impl Div<f32> for Vec3 {
    type Output = Vec3;
    fn div(self, k: f32) -> Vec3 {
        Vec3::new(self.x / k, self.y / k, self.z / k)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}

/// Packed 3x4 matrix as stored by the game: 4 rows of 3 floats.
pub type Matrix12 = [f32; 12];

// All tunables (rates, limits, boost, ...) live in `crate::config` and are carried by the cameras
// as `tune: CameraCfg`, so they can be changed from freecam.toml / the UI at runtime.

/// Rotate (right, up) around the view axis by `roll` radians.
fn apply_roll(r: Vec3, u: Vec3, roll: f32) -> (Vec3, Vec3) {
    if roll.abs() <= 1e-4 {
        return (r, u);
    }
    let (s, c) = roll.sin_cos();
    (r * c + u * s, u * c - r * s)
}

/// Per-frame input, already abstracted from the windowing layer.
#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    /// Raw mouse motion in pixels this frame (x right, y down).
    pub look: (f32, f32),
    /// +1 = W, -1 = S
    pub forward: f32,
    /// +1 = D, -1 = A
    pub strafe: f32,
    /// +1 = R (up), -1 = F (down)
    pub vertical: f32,
    /// +1 = Q (roll left), -1 = E (roll right)
    pub roll: f32,
    /// +1 = Z (widen), -1 = X (narrow)
    pub fov: f32,
    pub boost: bool,
}

#[derive(Clone, Debug)]
pub struct FreeCam {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub fov: f32,
    /// Units per second.
    pub speed: f32,
    /// Radians per mouse pixel.
    pub sensitivity: f32,
    pub smoothing: bool,
    /// Rates and limits (accel, friction, boost, FOV range, pitch limit, ...).
    pub tune: CameraCfg,
    target_yaw: f32,
    target_pitch: f32,
    vel: Vec3,
}

impl Default for FreeCam {
    fn default() -> Self {
        Self::from_cfg(&CameraCfg::default())
    }
}

impl FreeCam {
    /// A camera with the config's starting values (fov, speed, sensitivity, smoothing) and tuning.
    pub fn from_cfg(c: &CameraCfg) -> Self {
        Self {
            pos: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            fov: c.fov,
            speed: c.speed,
            sensitivity: c.sensitivity,
            smoothing: c.smoothing,
            tune: c.clone(),
            target_yaw: 0.0,
            target_pitch: 0.0,
            vel: Vec3::ZERO,
        }
    }

    /// Apply a (re)loaded config to a live camera: values AND tuning, keeping the pose.
    pub fn apply_cfg(&mut self, c: &CameraCfg) {
        self.fov = c.fov;
        self.speed = c.speed;
        self.sensitivity = c.sensitivity;
        self.smoothing = c.smoothing;
        self.tune = c.clone();
        self.pitch = self.pitch.clamp(-c.max_pitch(), c.max_pitch());
        self.target_pitch = self.target_pitch.clamp(-c.max_pitch(), c.max_pitch());
    }

    /// Start from the game's current camera matrix so enabling the freecam doesn't jump.
    pub fn set_from_matrix(&mut self, m: &Matrix12) {
        let f = Vec3::new(m[6], m[7], m[8]);
        self.pos = Vec3::new(m[9], m[10], m[11]);
        self.yaw = f.x.atan2(f.z);
        self.pitch = (-f.y).atan2((f.x * f.x + f.z * f.z).sqrt()).clamp(-self.tune.max_pitch(), self.tune.max_pitch());
        self.roll = 0.0;
        self.target_yaw = self.yaw;
        self.target_pitch = self.pitch;
        self.vel = Vec3::ZERO;
    }

    fn forward(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cp * sy, -sp, cp * cy)
    }

    /// (forward, right, up) without roll applied.
    fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let f = self.forward();
        let (sy, cy) = self.yaw.sin_cos();
        let r = Vec3::new(cy, 0.0, -sy);
        let u = f.cross(r);
        (f, r, u)
    }

    pub fn update(&mut self, dt: f32, inp: &Input) {
        let dt = dt.clamp(0.0, 0.1);

        // Mouse look: pure angle += pixels * sensitivity. No dt (the old mod scaled by dt).
        self.target_yaw -= inp.look.0 * self.sensitivity;
        self.target_pitch = (self.target_pitch - inp.look.1 * self.sensitivity).clamp(-self.tune.max_pitch(), self.tune.max_pitch());
        if self.smoothing {
            let a = 1.0 - (-self.tune.look_smooth * dt).exp();
            self.yaw += (self.target_yaw - self.yaw) * a;
            self.pitch += (self.target_pitch - self.pitch) * a;
        } else {
            self.yaw = self.target_yaw;
            self.pitch = self.target_pitch;
        }

        self.roll += inp.roll * self.tune.roll_rate * dt;
        self.fov = self.tune.step_fov(self.fov, inp.fov, dt);

        // Movement ignores roll, like the original.
        let (f, r, u) = self.basis();
        let wish_dir = (-f) * inp.forward + r * inp.strafe + u * inp.vertical;
        let len = wish_dir.length();
        let has_input = len > 1e-6;
        let wish = if has_input {
            wish_dir / len * (self.speed * if inp.boost { self.tune.boost } else { 1.0 })
        } else {
            Vec3::ZERO
        };
        let k = if has_input { self.tune.accel } else { self.tune.friction };
        let a = 1.0 - (-k * dt).exp();
        self.vel = self.vel + (wish - self.vel) * a;
        self.pos = self.pos + self.vel * dt;
    }

    pub fn to_matrix(&self) -> Matrix12 {
        let (f, r, u) = self.basis();
        let (r, u) = apply_roll(r, u, self.roll);
        [
            r.x, r.y, r.z, //
            u.x, u.y, u.z, //
            f.x, f.y, f.z, //
            self.pos.x, self.pos.y, self.pos.z,
        ]
    }

    /// Like `set_from_matrix` but also recovers the roll, so re-expressing a pose in another
    /// space (see `RelativeCam::attach`) doesn't visibly tilt the view.
    pub fn set_from_matrix_keep_roll(&mut self, m: &Matrix12) {
        self.set_from_matrix(m);
        let (_, r0, u0) = self.basis();
        let r = Vec3::new(m[0], m[1], m[2]);
        self.roll = r.dot(u0).atan2(r.dot(r0));
    }

    /// Point the view at `target`. The view direction is -forward (W moves along -forward).
    pub fn look_at(&mut self, target: Vec3) {
        let d = target - self.pos;
        let len = d.length();
        if len < 1e-4 {
            return;
        }
        let d = d / len;
        let f = -d;
        self.yaw = f.x.atan2(f.z);
        self.pitch = (-f.y).atan2((f.x * f.x + f.z * f.z).sqrt()).clamp(-self.tune.max_pitch(), self.tune.max_pitch());
        self.target_yaw = self.yaw;
        self.target_pitch = self.pitch;
    }

    /// Jump to a spot 10 units back / 3 up from `target` along the current view, then face it.
    pub fn go_near(&mut self, target: Vec3) {
        let view = -self.forward();
        self.pos = target + Vec3::new(0.0, 3.0, 0.0) - view * 10.0;
        self.vel = Vec3::ZERO;
        self.look_at(target);
    }

    pub fn reset_roll(&mut self) {
        self.roll = 0.0;
    }

    /// Where to put a car so that it stands at the camera, heading where the camera looks. Only the
    /// yaw is kept (the game takes the slope from the ground). Cars share the camera's convention:
    /// the forward row points backwards.
    pub fn car_matrix(&self) -> Matrix12 {
        let (s, c) = self.yaw.sin_cos();
        [c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c, self.pos.x, self.pos.y, self.pos.z]
    }
}

/// Tripod camera: stays where it was planted and turns to keep the racer in view.
#[derive(Clone, Debug)]
pub struct TripodCam {
    pub pos: Vec3,
    pub roll: f32,
    /// The camera looks at `racer origin + (0, focus_height, 0)`.
    pub focus_height: f32,
}

impl TripodCam {
    pub fn from_cfg(c: &Config) -> Self {
        Self { pos: Vec3::ZERO, roll: 0.0, focus_height: c.orbit.focus_height }
    }

    pub fn to_matrix(&self, target: &Frame3, max_pitch: f32) -> Matrix12 {
        // racer -> camera, which is the camera's forward row (it points away from the view)
        let d = self.pos - (target.p + Vec3::new(0.0, self.focus_height, 0.0));
        let len = d.length();
        let d = if len < 1e-4 { Vec3::new(0.0, 0.0, 1.0) } else { d / len };
        let (sy, cy) = d.x.atan2(d.z).sin_cos();
        let (se, ce) = d.y.clamp(-1.0, 1.0).asin().clamp(-max_pitch, max_pitch).sin_cos();
        let f = Vec3::new(ce * sy, se, ce * cy);
        let r = Vec3::new(cy, 0.0, -sy);
        let (r, u) = apply_roll(r, f.cross(r), self.roll);
        [r.x, r.y, r.z, u.x, u.y, u.z, f.x, f.y, f.z, self.pos.x, self.pos.y, self.pos.z]
    }
}

/// A game matrix split into its rows. Rows are [right, up, forward], then the position.
/// Used for the racer being followed: `dir_to_world` / `dir_to_local` convert between the
/// racer's own axes and world axes (valid because the rows are orthonormal).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame3 {
    pub r: Vec3,
    pub u: Vec3,
    pub f: Vec3,
    pub p: Vec3,
}

impl Frame3 {
    pub fn from_matrix(m: &Matrix12) -> Self {
        Self {
            r: Vec3::new(m[0], m[1], m[2]),
            u: Vec3::new(m[3], m[4], m[5]),
            f: Vec3::new(m[6], m[7], m[8]),
            p: Vec3::new(m[9], m[10], m[11]),
        }
    }

    pub fn to_matrix(&self) -> Matrix12 {
        [
            self.r.x, self.r.y, self.r.z, //
            self.u.x, self.u.y, self.u.z, //
            self.f.x, self.f.y, self.f.z, //
            self.p.x, self.p.y, self.p.z,
        ]
    }

    pub fn dir_to_world(&self, l: Vec3) -> Vec3 {
        self.r * l.x + self.u * l.y + self.f * l.z
    }

    pub fn dir_to_local(&self, w: Vec3) -> Vec3 {
        Vec3::new(w.dot(self.r), w.dot(self.u), w.dot(self.f))
    }
}

/// Orbital camera: sits on a sphere around a racer and always looks at it.
///
/// Port of the Cinematic Club `OrbitCam`. Differences: elevation is clamped to ±89° (the DLL
/// could flip over the pole), zoom is exponential (same feel at 2 and 200 units), mouse look
/// uses the same radians-per-pixel + optional smoothing as `FreeCam`, and the look-at point
/// can be raised above the car's origin with `focus_height`.
///
/// The orbit is world-aligned: it keeps its compass direction while the car turns.
/// Input used: mouse = orbit, W/S = zoom in/out, Q/E = roll. Strafe/vertical are ignored.
#[derive(Clone, Debug)]
pub struct OrbitCam {
    /// Direction of the camera around the racer, radians. 0 = +Z side.
    pub yaw: f32,
    /// Angle above the horizon, radians (positive = camera above the racer).
    pub elevation: f32,
    pub roll: f32,
    pub distance: f32,
    /// The camera looks at `racer origin + (0, focus_height, 0)`.
    pub focus_height: f32,
    /// Distance limits, zoom rates and the elevation limit come from here.
    pub cfg: OrbitCfg,
    /// Shared look/roll tuning (smoothing rate, roll rate, pitch limit).
    pub tune: CameraCfg,
    target_yaw: f32,
    target_elev: f32,
}

impl Default for OrbitCam {
    fn default() -> Self {
        Self::from_cfg(&Config::default())
    }
}

impl OrbitCam {
    pub fn from_cfg(c: &Config) -> Self {
        let elev = c.orbit.elevation_deg.to_radians();
        Self {
            yaw: 0.0,
            elevation: elev,
            roll: 0.0,
            distance: c.orbit.distance,
            focus_height: c.orbit.focus_height,
            cfg: c.orbit.clone(),
            tune: c.camera.clone(),
            target_yaw: 0.0,
            target_elev: elev,
        }
    }

    /// Apply a (re)loaded config to a live orbit camera: starting values and tuning.
    pub fn apply_cfg(&mut self, c: &Config) {
        self.cfg = c.orbit.clone();
        self.tune = c.camera.clone();
        self.distance = c.orbit.distance;
        self.focus_height = c.orbit.focus_height;
        let elev = c.orbit.elevation_deg.to_radians();
        self.elevation = elev;
        self.target_elev = elev;
    }

    fn focus(&self, target: &Frame3) -> Vec3 {
        target.p + Vec3::new(0.0, self.focus_height, 0.0)
    }

    /// Start the orbit from where the camera currently is, so switching modes doesn't jump.
    pub fn look_from(&mut self, cam_pos: Vec3, target: &Frame3) {
        let d = cam_pos - self.focus(target);
        let len = d.length();
        if len < 1e-3 {
            return;
        }
        self.distance = len.clamp(self.cfg.min_distance, self.cfg.max_distance);
        self.yaw = d.x.atan2(d.z);
        self.elevation = (d.y / len).clamp(-1.0, 1.0).asin().clamp(-self.tune.max_pitch(), self.tune.max_pitch());
        self.roll = 0.0;
        self.target_yaw = self.yaw;
        self.target_elev = self.elevation;
    }

    /// Multiply the distance (mouse wheel).
    pub fn zoom_by(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(self.cfg.min_distance, self.cfg.max_distance);
    }

    pub fn reset_roll(&mut self) {
        self.roll = 0.0;
    }

    pub fn update(&mut self, dt: f32, inp: &Input, sensitivity: f32, smoothing: bool) {
        let dt = dt.clamp(0.0, 0.1);

        // Same signs as FreeCam: moving the mouse right turns the view right (so the camera
        // swings left around the racer), moving it down looks down (camera rises).
        self.target_yaw -= inp.look.0 * sensitivity;
        self.target_elev = (self.target_elev + inp.look.1 * sensitivity).clamp(-self.tune.max_pitch(), self.tune.max_pitch());
        if smoothing {
            let a = 1.0 - (-self.tune.look_smooth * dt).exp();
            self.yaw += (self.target_yaw - self.yaw) * a;
            self.elevation += (self.target_elev - self.elevation) * a;
        } else {
            self.yaw = self.target_yaw;
            self.elevation = self.target_elev;
        }

        self.roll += inp.roll * self.tune.roll_rate * dt;

        let boost = if inp.boost { self.cfg.zoom_boost } else { 1.0 };
        self.zoom_by((-inp.forward * self.cfg.zoom_rate * boost * dt).exp());
    }

    pub fn to_matrix(&self, target: &Frame3) -> Matrix12 {
        let (se, ce) = self.elevation.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        // Unit vector racer -> camera. This is also the camera's forward row, because the
        // game's forward row points backwards (away from what the camera sees).
        let f = Vec3::new(ce * sy, se, ce * cy);
        let focus = self.focus(target);
        let pos = focus + f * self.distance;
        // right = worldUp x f, normalised. ce > 0 because elevation is clamped below 90°.
        let r = Vec3::new(cy, 0.0, -sy);
        let u = f.cross(r);
        let (r, u) = apply_roll(r, u, self.roll);
        [
            r.x, r.y, r.z, //
            u.x, u.y, u.z, //
            f.x, f.y, f.z, //
            pos.x, pos.y, pos.z,
        ]
    }
}

/// Where a freshly reset relative camera sits, in the racer's own axes (default: 2 up, 6 behind).
/// (The racer's forward row points backwards, so +Z is behind the car.)
fn chase_matrix(offset: [f32; 3]) -> Matrix12 {
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, offset[0], offset[1], offset[2]]
}

/// Relative ("parented") camera: a free camera whose pose is stored relative to a racer, so it
/// rides along with it. Port of the Cinematic Club `ParentedCam`.
///
/// `rotate_with_vehicle = true`: position AND orientation are in the racer's axes (the shot
/// turns, pitches and banks with the car, like a mounted camera).
/// `rotate_with_vehicle = false`: only the position follows the racer; the offset and view
/// directions stay world-aligned (like a crane tracking the car).
///
/// Controls are exactly FreeCam's (it is one, in the racer's space).
#[derive(Clone, Debug)]
pub struct RelativeCam {
    pub local: FreeCam,
    pub rotate_with_vehicle: bool,
    pub chase_offset: [f32; 3],
}

impl Default for RelativeCam {
    fn default() -> Self {
        Self::from_cfg(&Config::default())
    }
}

impl RelativeCam {
    pub fn from_cfg(c: &Config) -> Self {
        let mut local = FreeCam::from_cfg(&c.camera);
        local.speed = c.relative.speed; // you're working a few units from the car, not flying across the map
        local.set_from_matrix(&chase_matrix(c.relative.chase_offset));
        Self { local, rotate_with_vehicle: c.relative.rotate_with_vehicle, chase_offset: c.relative.chase_offset }
    }

    /// Apply a (re)loaded config to a live relative camera.
    /// Starting speed / chase offset / rotate flag are applied; the current pose is kept.
    pub fn apply_cfg(&mut self, c: &Config) {
        self.local.apply_cfg(&c.camera);
        self.local.speed = c.relative.speed;
        self.rotate_with_vehicle = c.relative.rotate_with_vehicle;
        self.chase_offset = c.relative.chase_offset;
    }

    /// Mouse sensitivity, smoothing and FOV are global settings kept on the main `FreeCam`.
    pub fn sync_look(&mut self, from: &FreeCam) {
        self.local.sensitivity = from.sensitivity;
        self.local.smoothing = from.smoothing;
        self.local.fov = from.fov;
        self.local.tune = from.tune.clone();
    }

    pub fn update(&mut self, dt: f32, inp: &Input) {
        self.local.update(dt, inp);
    }

    /// World-space camera matrix for the racer's current pose.
    pub fn to_matrix(&self, target: &Frame3) -> Matrix12 {
        let l = Frame3::from_matrix(&self.local.to_matrix());
        if self.rotate_with_vehicle {
            Frame3 {
                r: target.dir_to_world(l.r),
                u: target.dir_to_world(l.u),
                f: target.dir_to_world(l.f),
                p: target.p + target.dir_to_world(l.p),
            }
            .to_matrix()
        } else {
            Frame3 { p: target.p + l.p, ..l }.to_matrix()
        }
    }

    /// Re-express a world-space camera pose relative to the racer, so the view stays exactly
    /// where it is and simply starts following. Used when entering the mode.
    pub fn attach(&mut self, world: &Matrix12, target: &Frame3) {
        let w = Frame3::from_matrix(world);
        let l = if self.rotate_with_vehicle {
            Frame3 {
                r: target.dir_to_local(w.r),
                u: target.dir_to_local(w.u),
                f: target.dir_to_local(w.f),
                p: target.dir_to_local(w.p - target.p),
            }
        } else {
            Frame3 { p: w.p - target.p, ..w }
        };
        self.local.set_from_matrix_keep_roll(&l.to_matrix());
    }

    /// Flip between the two modes without the view moving.
    pub fn set_rotate_with_vehicle(&mut self, on: bool, target: &Frame3) {
        if on == self.rotate_with_vehicle {
            return;
        }
        let world = self.to_matrix(target);
        self.rotate_with_vehicle = on;
        self.attach(&world, target);
    }

    /// Back to the default chase position (behind and above the car, looking ahead).
    pub fn reset_chase(&mut self, target: &Frame3) {
        let keep = self.rotate_with_vehicle;
        self.rotate_with_vehicle = true;
        self.local.set_from_matrix(&chase_matrix(self.chase_offset));
        if !keep {
            let world = self.to_matrix(target);
            self.rotate_with_vehicle = false;
            self.attach(&world, target);
        }
    }
}

/// Sanity check for a matrix read from the game before we trust it as a starting pose.
pub fn plausible_matrix(m: &Matrix12) -> bool {
    if m.iter().any(|v| !v.is_finite()) {
        return false;
    }
    for row in 0..3 {
        let l = Vec3::new(m[row * 3], m[row * 3 + 1], m[row * 3 + 2]).length();
        if !(0.8..=1.2).contains(&l) {
            return false;
        }
    }
    m[9..12].iter().all(|v| v.abs() < 1.0e6)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_PITCH_T: f32 = 89.0 * std::f32::consts::PI / 180.0;

    #[test]
    fn matrix_roundtrip_keeps_forward_and_position() {
        let mut c = FreeCam::default();
        c.pos = Vec3::new(10.0, 2.0, -5.0);
        c.yaw = 0.7;
        c.pitch = -0.3;
        let m = c.to_matrix();
        assert!(plausible_matrix(&m));
        let mut d = FreeCam::default();
        d.set_from_matrix(&m);
        assert!((d.yaw - 0.7).abs() < 1e-5);
        assert!((d.pitch + 0.3).abs() < 1e-5);
        assert_eq!(d.pos, c.pos);
    }

    #[test]
    fn identity_orientation_has_up_plus_y() {
        let c = FreeCam::default();
        let m = c.to_matrix();
        assert_eq!(&m[3..6], &[0.0, 1.0, 0.0]);
        assert_eq!(&m[6..9], &[0.0, 0.0, 1.0]);
    }

    #[test]
    fn w_moves_along_minus_forward_row() {
        let mut c = FreeCam::default();
        let inp = Input { forward: 1.0, ..Default::default() };
        for _ in 0..120 {
            c.update(1.0 / 60.0, &inp);
        }
        assert!(c.pos.z < -10.0, "pos={:?}", c.pos);
        assert!(c.pos.x.abs() < 1e-3);
    }

    #[test]
    fn look_at_then_forward_closes_the_distance() {
        let mut c = FreeCam::default();
        let t = Vec3::new(30.0, 10.0, -20.0);
        c.look_at(t);
        let before = (t - c.pos).length();
        let go = Input { forward: 1.0, ..Default::default() };
        for _ in 0..30 {
            c.update(1.0 / 60.0, &go);
        }
        assert!((t - c.pos).length() < before - 5.0);
        // and we are still aimed at it: view direction (-forward) points at the target
        let m = c.to_matrix();
        let view = -Vec3::new(m[6], m[7], m[8]);
        let want = (t - c.pos) / (t - c.pos).length();
        assert!(view.dot(want) > 0.999);
    }

    #[test]
    fn go_near_ends_up_ten_units_away_facing_the_target() {
        let mut c = FreeCam::default();
        let t = Vec3::new(100.0, 0.0, 100.0);
        c.go_near(t);
        let d = (t - c.pos).length();
        assert!(d > 9.0 && d < 11.0, "d={d}");
    }

    #[test]
    fn pitch_is_clamped() {
        let mut c = FreeCam::default();
        c.update(0.016, &Input { look: (0.0, -100000.0), ..Default::default() });
        assert!(c.pitch <= MAX_PITCH_T + 1e-6);
    }

    #[test]
    fn mouse_look_is_frame_rate_independent() {
        let mut a = FreeCam::default();
        let mut b = FreeCam::default();
        a.update(0.001, &Input { look: (100.0, 0.0), ..Default::default() });
        b.update(0.050, &Input { look: (100.0, 0.0), ..Default::default() });
        assert!((a.yaw - b.yaw).abs() < 1e-6);
    }

    #[test]
    fn stops_when_input_released() {
        let mut c = FreeCam::default();
        let go = Input { forward: 1.0, ..Default::default() };
        for _ in 0..60 {
            c.update(1.0 / 60.0, &go);
        }
        for _ in 0..180 {
            c.update(1.0 / 60.0, &Input::default());
        }
        let p = c.pos;
        c.update(1.0 / 60.0, &Input::default());
        assert!((c.pos - p).length() < 0.01);
    }

    // ---- orbit / relative ---------------------------------------------------------------

    fn close(a: &Matrix12, b: &Matrix12, eps: f32) -> bool {
        a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < eps)
    }

    /// Compare only the three orientation rows.
    fn rot_close(a: &Matrix12, b: &Matrix12, eps: f32) -> bool {
        a[..9].iter().zip(b[..9].iter()).all(|(x, y)| (x - y).abs() < eps)
    }

    fn pos_of(m: &Matrix12) -> Vec3 {
        Vec3::new(m[9], m[10], m[11])
    }

    /// A car-like frame: yawed, pitched and banked, at `pos`.
    fn tilted_car(pos: Vec3) -> Frame3 {
        let mut c = FreeCam::default();
        c.pos = pos;
        c.yaw = 1.1;
        c.pitch = 0.25;
        c.roll = -0.3;
        Frame3::from_matrix(&c.to_matrix())
    }

    #[test]
    fn orbit_matches_freecam_look_at_conventions() {
        let car = Frame3::from_matrix(&{
            let mut m = [0.0; 12];
            m[0] = 1.0;
            m[4] = 1.0;
            m[8] = 1.0;
            m[9] = 10.0;
            m[10] = 1.0;
            m[11] = 5.0;
            m
        });
        let mut o = OrbitCam::default();
        o.yaw = 0.7;
        o.elevation = 0.3;
        o.distance = 20.0;
        let m = o.to_matrix(&car);

        let mut f = FreeCam::default();
        f.pos = Vec3::new(m[9], m[10], m[11]);
        f.look_at(car.p);
        assert!(close(&m, &f.to_matrix(), 1e-4), "orbit={m:?}\nfree={:?}", f.to_matrix());
        assert!(((pos_of(&m) - car.p).length() - 20.0).abs() < 1e-3);
    }

    #[test]
    fn orbit_mouse_signs_match_freecam() {
        let look = Input { look: (37.0, -21.0), ..Default::default() };
        let mut f = FreeCam::default();
        f.update(0.016, &look);
        let mut o = OrbitCam::default();
        o.update(0.016, &look, f.sensitivity, false);
        assert!((o.yaw - f.yaw).abs() < 1e-6);
        // the orbit camera's elevation is the freecam's pitch, mirrored
        assert!((o.elevation - (0.2 - f.pitch)).abs() < 1e-6);
    }

    #[test]
    fn orbit_elevation_and_distance_are_clamped() {
        let mut o = OrbitCam::default();
        o.update(0.016, &Input { look: (0.0, 1.0e6), ..Default::default() }, 0.0025, false);
        assert!(o.elevation <= MAX_PITCH_T + 1e-6);
        o.update(0.016, &Input { look: (0.0, -1.0e6), ..Default::default() }, 0.0025, false);
        assert!(o.elevation >= -MAX_PITCH_T - 1e-6);
        for _ in 0..600 {
            o.update(0.016, &Input { forward: 1.0, ..Default::default() }, 0.0025, false);
        }
        assert!((o.distance - OrbitCfg::default().min_distance).abs() < 1e-4);
        for _ in 0..2000 {
            o.update(0.016, &Input { forward: -1.0, ..Default::default() }, 0.0025, false);
        }
        assert!((o.distance - OrbitCfg::default().max_distance).abs() < 1e-3);
    }

    #[test]
    fn orbit_follows_the_racer_and_keeps_its_offset() {
        let o = OrbitCam::default();
        let a = o.to_matrix(&tilted_car(Vec3::new(0.0, 0.0, 0.0)));
        let b = o.to_matrix(&tilted_car(Vec3::new(100.0, 5.0, -40.0)));
        // world-aligned: orientation identical, position shifted by the racer's movement
        assert!(rot_close(&a, &b, 1e-6));
        let shift = pos_of(&b) - pos_of(&a);
        assert!((shift - Vec3::new(100.0, 5.0, -40.0)).length() < 1e-3);
    }

    #[test]
    fn orbit_look_from_does_not_jump() {
        let car = tilted_car(Vec3::new(30.0, 2.0, -10.0));
        let cam_pos = Vec3::new(41.0, 9.0, 3.0);
        let mut o = OrbitCam::default();
        o.focus_height = 1.0;
        o.look_from(cam_pos, &car);
        let m = o.to_matrix(&car);
        assert!((Vec3::new(m[9], m[10], m[11]) - cam_pos).length() < 1e-3);
    }

    #[test]
    fn relative_attach_roundtrips_in_both_modes() {
        let car = tilted_car(Vec3::new(30.0, 2.0, -10.0));
        let mut w = FreeCam::default();
        w.pos = Vec3::new(35.0, 4.0, -3.0);
        w.yaw = -0.4;
        w.pitch = 0.1;
        w.roll = 0.2;
        let world = w.to_matrix();
        for rotate in [true, false] {
            let mut r = RelativeCam::default();
            r.rotate_with_vehicle = rotate;
            r.attach(&world, &car);
            assert!(close(&r.to_matrix(&car), &world, 1e-3), "rotate={rotate}");
        }
    }

    #[test]
    fn relative_cam_rides_with_the_car() {
        let car1 = tilted_car(Vec3::new(0.0, 0.0, 0.0));
        let mut w = FreeCam::default();
        w.pos = Vec3::new(2.0, 3.0, 4.0);
        let world = w.to_matrix();

        // Moved and re-oriented car: a rotating camera keeps the same offset in the car's axes
        let mut c2 = FreeCam::default();
        c2.pos = Vec3::new(50.0, 1.0, 20.0);
        c2.yaw = -2.0;
        let car2 = Frame3::from_matrix(&c2.to_matrix());

        let mut r = RelativeCam::default();
        r.attach(&world, &car1);
        let l1 = car1.dir_to_local(pos_of(&r.to_matrix(&car1)) - car1.p);
        let l2 = car2.dir_to_local(pos_of(&r.to_matrix(&car2)) - car2.p);
        assert!((l1 - l2).length() < 1e-3);

        // Non-rotating: world offset is constant and the orientation never changes
        let mut r = RelativeCam::default();
        r.rotate_with_vehicle = false;
        r.attach(&world, &car1);
        let (a, b) = (r.to_matrix(&car1), r.to_matrix(&car2));
        assert!(rot_close(&a, &b, 1e-5));
        let off1 = pos_of(&a) - car1.p;
        let off2 = pos_of(&b) - car2.p;
        assert!((off1 - off2).length() < 1e-4);
    }

    #[test]
    fn toggling_rotate_keeps_the_view_in_place() {
        let car = tilted_car(Vec3::new(-8.0, 1.0, 60.0));
        let mut r = RelativeCam::default();
        let before = r.to_matrix(&car);
        r.set_rotate_with_vehicle(false, &car);
        assert!(close(&r.to_matrix(&car), &before, 1e-3));
        r.set_rotate_with_vehicle(true, &car);
        assert!(close(&r.to_matrix(&car), &before, 1e-3));
    }

    #[test]
    fn tripod_stays_put_and_keeps_looking_at_the_car() {
        let mut t = TripodCam::from_cfg(&Config::default());
        t.pos = Vec3::new(10.0, 8.0, -4.0);
        for p in [Vec3::new(0.0, 0.0, 0.0), Vec3::new(80.0, 2.0, 50.0)] {
            let m = t.to_matrix(&tilted_car(p), MAX_PITCH_T);
            assert!(plausible_matrix(&m));
            assert_eq!(pos_of(&m), t.pos);
            let want = p + Vec3::new(0.0, t.focus_height, 0.0) - t.pos;
            let view = -Vec3::new(m[6], m[7], m[8]);
            assert!(view.dot(want / want.length()) > 0.999);
        }
    }

    #[test]
    fn car_matrix_faces_where_the_camera_looks_and_stays_level() {
        let mut c = FreeCam::default();
        c.pos = Vec3::new(1.0, 2.0, 3.0);
        c.yaw = 0.8;
        c.pitch = 0.5;
        let (car, cam) = (c.car_matrix(), c.to_matrix());
        assert_eq!(pos_of(&car), c.pos);
        assert_eq!(&car[3..6], &[0.0, 1.0, 0.0]);
        assert!((car[6].atan2(car[8]) - cam[6].atan2(cam[8])).abs() < 1e-5);
    }

    #[test]
    fn default_chase_is_behind_and_above_looking_ahead() {
        // identity car at the origin: forward row +Z points backwards, so ahead is -Z
        let car = Frame3::from_matrix(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        let mut r = RelativeCam::default();
        r.reset_chase(&car);
        let m = r.to_matrix(&car);
        assert_eq!(&m[9..12], &[0.0, 2.0, 6.0]);
        let view = -Vec3::new(m[6], m[7], m[8]);
        assert!(view.dot(-car.f) > 0.999);
    }

    #[test]
    fn relative_cam_moves_in_the_cars_space() {
        let car = tilted_car(Vec3::new(0.0, 0.0, 0.0));
        let mut r = RelativeCam::default();
        let before = r.to_matrix(&car);
        let up = Input { vertical: 1.0, boost: true, ..Default::default() };
        for _ in 0..30 {
            r.update(1.0 / 60.0, &up);
        }
        let after = r.to_matrix(&car);
        let moved = pos_of(&after) - pos_of(&before);
        // "R" moved the camera along the car's up axis, wherever that points in the world
        assert!(moved.length() > 1.0);
        assert!(moved.dot(car.u) / moved.length() > 0.99);
    }
}
