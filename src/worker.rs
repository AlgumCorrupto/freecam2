//! Background thread that owns the PINE connection, so the UI never blocks on I/O.
//! The UI sends commands; stale `Frame`s are dropped so we always write the newest pose.
//!
//! Vblank sync: the worker watches the game's `gfxFrameCounter` (bumped by its VBLANK interrupt) and
//! publishes the pose exactly once per vblank, right after the counter changes, so the game always sees
//! one new pose per vblank at a fixed phase instead of whatever the host's clock happened to produce.
//! If the counter isn't advancing (wrong build, emulator stalled) it falls back to writing every frame.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::camera::{Frame3, Matrix12, OrbitCam, RelativeCam, TripodCam};
use crate::game::{blk, Addrs, Game};
use crate::mem::{Memory, Pine};
use crate::opponents::{self, Link, Racer};

const POLL: Duration = Duration::from_millis(100);
const RESOLVE_EVERY: Duration = Duration::from_secs(1);

/// One vblank of game time in seconds (NTSC: 60 / 1.001 Hz). The UI advances the camera by
/// `ticks * TICK_DT` so motion follows emulated time, not the host's clock.
pub const TICK_DT: f32 = 1.001 / 60.0;
/// No counter change for this long = not synced (emulator paused / stalled / wrong address).
const STALL: Duration = Duration::from_millis(100);
/// Wake this long before the next expected vblank and poll the counter tightly from there.
const SPIN_MARGIN: Duration = Duration::from_micros(2500);

/// What the UI wants the camera to be this frame.
/// For the follow modes the UI sends the camera *state* and the worker combines it with a
/// racer matrix read in the same step as the write, so the shot never lags the car by a frame.
pub enum Pose {
    /// Absolute world matrix (plain freecam).
    Fixed(Matrix12),
    Orbit { cam: OrbitCam, slot: u32 },
    Relative { cam: RelativeCam, slot: u32 },
    Tripod { cam: TripodCam, max_pitch: f32, slot: u32 },
}

pub enum Cmd {
    Connect,
    /// Ask for the game's current camera matrix, to seed the freecam.
    Enable,
    Disable,
    Frame { pose: Pose, fov: f32 },
    /// Fresh matrix of one racer (by slot), answered through `UiState::target_result`.
    /// Used when switching modes so the camera can start exactly where it is.
    ReadTarget { slot: u32 },
    /// Move a racer's car to this matrix.
    Teleport { slot: u32, matrix: Matrix12 },
    Shutdown,
}

#[derive(Default)]
pub struct UiState {
    pub connected: bool,
    pub frozen: bool,
    pub status: String,
    /// Latest player/opponent positions (refreshed ~10 Hz).
    pub racers: Vec<Racer>,
    /// Result of the last `Enable`: seed matrix or an error message. UI takes it.
    pub enable_result: Option<Result<Matrix12, String>>,
    /// Result of the last `ReadTarget`. UI takes it.
    pub target_result: Option<Result<Matrix12, String>>,
    /// The world matrix most recently written to the game (any mode).
    pub last_pose: Option<Matrix12>,
    /// Vblanks of game time seen since the app started (only advances while the freecam is on).
    pub vblanks: u64,
    /// True while the vblank counter is advancing and poses are written once per vblank.
    pub synced: bool,
}

#[derive(Default)]
pub struct Shared(pub Mutex<UiState>);

impl Shared {
    fn with(&self, f: impl FnOnce(&mut UiState)) {
        if let Ok(mut s) = self.0.lock() {
            f(&mut s)
        }
    }
}

pub fn spawn(shared: Arc<Shared>, ctx: eframe::egui::Context) -> (UnboundedSender<Cmd>, JoinHandle<()>) {
    let (tx, rx) = unbounded_channel();
    let handle = std::thread::Builder::new()
        .name("pine-worker".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio runtime");
            rt.block_on(run(rx, shared, ctx));
        })
        .expect("spawn worker");
    (tx, handle)
}

/// Follows `gfxFrameCounter` so poses can be written once per vblank.
struct Pacer {
    last: Option<u32>,
    last_change: Instant,
    /// Smoothed time between vblanks as measured on the host (follows emulation speed).
    period: Duration,
    ticks: u64,
}

impl Pacer {
    fn new() -> Self {
        Self { last: None, last_change: Instant::now(), period: Duration::from_micros(16_683), ticks: 0 }
    }

    fn reset(&mut self) {
        *self = Pacer::new();
    }

    /// The counter has moved recently, so poses can be paced by it.
    fn is_synced(&self) -> bool {
        self.ticks >= 3 && self.last_change.elapsed() < STALL
    }

    /// How long the worker may block on commands before it must look at the counter again: a coarse
    /// sleep until just before the next expected vblank, then zero (= tight poll, every iteration is one
    /// PINE round trip). Timers on Windows can be ~15 ms coarse, hence the spin at the end.
    fn next_wait(&self) -> Duration {
        let since = self.last_change.elapsed();
        if since >= STALL {
            return Duration::from_millis(5); // emulator paused / counter not moving: slow poll
        }
        match self.period.checked_sub(SPIN_MARGIN).and_then(|t| t.checked_sub(since)) {
            Some(d) if d > Duration::from_millis(1) => d,
            _ => Duration::ZERO,
        }
    }

    /// Reads the counter. Returns how many vblanks passed since the last call (0 = none yet).
    async fn poll(&mut self, g: &Game<Pine>) -> Result<u32, String> {
        let c = g.frame_counter().await.map_err(|e| e.to_string())?;
        let prev = self.last.replace(c);
        let Some(prev) = prev else {
            self.last_change = Instant::now();
            return Ok(0);
        };
        let mut delta = c.wrapping_sub(prev);
        if delta == 0 {
            return Ok(0);
        }
        if delta > 1000 {
            delta = 1; // the game reset its counter (e.g. a graphics re-init)
        }
        let now = Instant::now();
        let dt = now.duration_since(self.last_change);
        self.last_change = now;
        if delta == 1 && dt < STALL {
            self.period = self.period * 7 / 8 + dt / 8;
        }
        self.ticks += delta as u64;
        Ok(delta)
    }
}

/// Resolve the pending pose against the racer's *current* matrix and publish it.
async fn flush(
    g: &Game<Pine>,
    pending: &Option<(Pose, f32)>,
    poller: &mut Poller,
    shared: &Shared,
    armed: &mut bool,
) -> Result<(), String> {
    let Some((pose, fov)) = pending else { return Ok(()) };
    // No matrix (racer not resolved yet / mid-restart) = skip; the game keeps the last pose we wrote.
    let Some(m) = world_matrix(pose, g, poller).await? else { return Ok(()) };
    g.set_pose(&m, *fov).await.map_err(|e| e.to_string())?;
    if !*armed {
        g.freeze().await.map_err(|e| e.to_string())?;
        *armed = true;
        shared.with(|s| s.frozen = true);
    }
    shared.with(|s| s.last_pose = Some(m));
    Ok(())
}

async fn run(mut rx: UnboundedReceiver<Cmd>, shared: Arc<Shared>, ctx: eframe::egui::Context) {
    let mut game: Option<Game<Pine>> = None;
    let mut enabled = false; // UI wants the freecam on
    let mut armed = false; // game-side flag actually set
    let mut backlog: VecDeque<Cmd> = VecDeque::new();
    let mut poller = Poller::default();
    let mut pacer = Pacer::new();
    // Newest pose from the UI. Kept (not consumed) so follow modes are re-evaluated against the
    // racer's fresh matrix on every vblank even when the UI has sent nothing new.
    let mut pending: Option<(Pose, f32)> = None;
    let mut last_repaint = Instant::now();
    let mut last_synced = false;

    loop {
        // 1. Wait for a command, or for the next moment the vblank counter needs checking.
        let cmd = match backlog.pop_front() {
            Some(c) => Some(c),
            None => {
                let wait = if enabled && game.is_some() { pacer.next_wait() } else { POLL };
                match tokio::time::timeout(wait, rx.recv()).await {
                    Ok(Some(c)) => Some(c),
                    Ok(None) => break,
                    Err(_) => None,
                }
            }
        };

        // 2. Handle the command, if any.
        let mut frame_arrived = false;
        if let Some(cmd) = cmd {
            match cmd {
                Cmd::Connect => {
                    shared.with(|s| s.status = "Connecting…".into());
                    match connect().await {
                        Ok(g) => {
                            let note = g.garage_note.clone();
                            game = Some(g);
                            shared.with(|s| {
                                s.connected = true;
                                s.status = match note {
                                    None => "Connected, hook installed".into(),
                                    Some(n) => format!("Connected, hook installed (garage menu hide unavailable: {n})"),
                                };
                            });
                        }
                        Err(e) => shared.with(|s| {
                            s.connected = false;
                            s.status = format!("Connect failed: {e}");
                        }),
                    }
                }
                Cmd::Enable => {
                    let res = match &game {
                        None => Err("Not connected".to_string()),
                        Some(g) => wait_for_live_matrix(g).await,
                    };
                    enabled = res.is_ok();
                    // Say where the game's allocator put our data (handy in PCSX2's memory viewer).
                    let block = game.as_ref().and_then(|g| g.block_addr()).filter(|_| enabled);
                    shared.with(|s| {
                        s.enable_result = Some(res);
                        if let Some(b) = block {
                            if !s.status.contains("data block") {
                                s.status = format!("{} (freecam data block at {b:#x}, from the game's heap)", s.status);
                            }
                        }
                    });
                }
                Cmd::ReadTarget { slot } => {
                    let res = match &game {
                        None => Err("Not connected".to_string()),
                        Some(g) => read_target(g, &poller, slot).await,
                    };
                    shared.with(|s| s.target_result = Some(res));
                }
                Cmd::Teleport { slot, matrix } => {
                    let msg = match &game {
                        None => "Not connected".to_string(),
                        Some(g) => match teleport(g, slot, &matrix).await {
                            Ok(report) => format!("Teleport racer #{slot}: {report}"),
                            Err(e) => format!("Couldn't move racer #{slot}: {e}"),
                        },
                    };
                    shared.with(|s| s.status = msg);
                }
                Cmd::Disable => {
                    enabled = false;
                    if let (true, Some(g)) = (armed, &game) {
                        if let Err(e) = g.unfreeze().await {
                            fail(&shared, &mut game, &mut enabled, &mut armed, e.to_string());
                        }
                    }
                    armed = false;
                    shared.with(|s| {
                        s.frozen = false;
                        s.last_pose = None;
                    });
                }
                Cmd::Frame { mut pose, mut fov } => {
                    // Coalesce: keep only the newest frame, push other commands back in order.
                    while let Ok(next) = rx.try_recv() {
                        match next {
                            Cmd::Frame { pose: p2, fov: f2 } => {
                                pose = p2;
                                fov = f2;
                            }
                            other => backlog.push_back(other),
                        }
                    }
                    if enabled {
                        pending = Some((pose, fov));
                        frame_arrived = true;
                    }
                }
                Cmd::Shutdown => {
                    if let Some(g) = &game {
                        let _ = g.uninstall().await; // best effort: restore original code
                    }
                    break;
                }
            }
        }

        // 3. Vblank pacing. Poll the counter; on a new vblank (or, while not synced, on a new frame
        //    from the UI) resolve the pose against the racer's fresh matrix and publish it.
        if !enabled || game.is_none() {
            pending = None;
            pacer.reset();
        }
        let mut new_tick = false;
        let mut err: Option<String> = None;
        if enabled {
            if let Some(g) = &game {
                match pacer.poll(g).await {
                    Ok(n) => {
                        if n > 0 {
                            new_tick = true;
                            shared.with(|s| s.vblanks += n as u64);
                        }
                    }
                    Err(e) => err = Some(e),
                }
                if err.is_none() && (new_tick || (frame_arrived && !pacer.is_synced())) {
                    if let Err(e) = flush(g, &pending, &mut poller, &shared, &mut armed).await {
                        err = Some(e);
                    }
                }
            }
        }
        if let Some(e) = err {
            fail(&shared, &mut game, &mut enabled, &mut armed, e);
            pending = None;
            pacer.reset();
        }
        let synced = enabled && pacer.is_synced();
        if synced != last_synced {
            last_synced = synced;
            shared.with(|s| s.synced = synced);
        }

        // 4. Slow housekeeping (racer list, ~10 Hz) and UI wake-ups: right after every vblank, so the UI
        //    advances the camera by the game time that just passed; otherwise only every POLL.
        tick(&mut poller, &mut game, &shared, &mut enabled, &mut armed).await;
        if new_tick || last_repaint.elapsed() >= POLL {
            last_repaint = Instant::now();
            ctx.request_repaint();
        }
    }
}

/// Resolve a `Pose` to the world matrix to write. `Ok(None)` = can't right now.
async fn world_matrix(pose: &Pose, g: &Game<Pine>, poller: &mut Poller) -> Result<Option<Matrix12>, String> {
    let slot = match pose {
        Pose::Fixed(m) => return Ok(Some(*m)),
        Pose::Orbit { slot, .. } | Pose::Relative { slot, .. } | Pose::Tripod { slot, .. } => *slot,
    };
    let Some(link) = poller.links.iter().find(|l| l.slot == slot).copied() else {
        return Ok(None); // not resolved yet (the poller retries every second)
    };
    let tm = match opponents::read_matrix(g.mem(), link.instance).await.map_err(|e| e.to_string())? {
        Some(m) => m,
        None => {
            poller.invalidate(); // car object gone: force a re-resolve
            return Ok(None);
        }
    };
    let t = Frame3::from_matrix(&tm);
    Ok(Some(match pose {
        Pose::Fixed(m) => *m,
        Pose::Orbit { cam, .. } => cam.to_matrix(&t),
        Pose::Relative { cam, .. } => cam.to_matrix(&t),
        Pose::Tripod { cam, max_pitch, .. } => cam.to_matrix(&t, *max_pitch),
    }))
}

async fn teleport(g: &Game<Pine>, slot: u32, m: &Matrix12) -> Result<String, String> {
    // Resolve again right now: cached pointers may be from before a race restart.
    let links = opponents::resolve(g.mem()).await.map_err(|e| e.to_string())?;
    let link = links.iter().find(|l| l.slot == slot).ok_or("no such racer (is a race loaded?)")?;
    g.teleport(link.car, m).await.map_err(|e| e.to_string())?;
    for _ in 0..100 {
        if !g.teleport_pending().await.map_err(|e| e.to_string())? {
            // Diagnostic: where is the position right after the call, and half a second later?
            let block = g.block_addr().ok_or("no data block")?;
            let sent = read_pos(g, block + blk::TP_MATRIX + 36).await?;
            let sim = read_word(g, link.car + 4).await?;
            let collider = read_word(g, sim + 0x68).await?;
            let body = read_word(g, collider + 0x0C).await? + 0x84;
            let car = link.instance + 0x34;
            let (body0, car0) = (read_pos(g, body).await?, read_pos(g, car).await?);
            tokio::time::sleep(Duration::from_millis(500)).await;
            let (body1, car1) = (read_pos(g, body).await?, read_pos(g, car).await?);
            let report = format!(
                "\nsent {sent}\nphysics {body0} -> {body1}\nmodel {car0} -> {car1}"
            );
            eprintln!("teleport racer #{slot}: {report}");
            return Ok(report);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    g.cancel_teleport().await.map_err(|e| e.to_string())?;
    Err("the game didn't respond (is it paused in the emulator?)".into())
}

async fn read_word(g: &Game<Pine>, addr: u32) -> Result<u32, String> {
    g.mem().read_u32(addr).await.map_err(|e| e.to_string())
}

/// Three floats as "(x, y, z)".
async fn read_pos(g: &Game<Pine>, addr: u32) -> Result<String, String> {
    let mut v = [0.0f32; 3];
    for (i, x) in v.iter_mut().enumerate() {
        *x = f32::from_bits(read_word(g, addr + 4 * i as u32).await?);
    }
    Ok(format!("({:.1}, {:.1}, {:.1})", v[0], v[1], v[2]))
}

async fn read_target(g: &Game<Pine>, poller: &Poller, slot: u32) -> Result<Matrix12, String> {
    let link = poller
        .links
        .iter()
        .find(|l| l.slot == slot)
        .ok_or_else(|| format!("racer #{slot} isn't resolved (no race loaded?)"))?;
    opponents::read_matrix(g.mem(), link.instance)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("racer #{slot} isn't readable right now"))
}

async fn connect() -> Result<Game<Pine>, Box<dyn std::error::Error + Send + Sync>> {
    let pine = Pine::connect()?;
    Game::install(pine, Addrs::REMIX).await
}

async fn wait_for_live_matrix(g: &Game<Pine>) -> Result<Matrix12, String> {
    // The stub runs every frame (the first time it also gets the freecam's data block from the game's
    // allocator, which takes one more frame); give the game up to ~2 s (e.g. if paused or in a menu).
    for _ in 0..200 {
        match g.try_read_live_matrix().await {
            Ok(Some(m)) => return Ok(m),
            Ok(None) => tokio::time::sleep(Duration::from_millis(10)).await,
            Err(e) => return Err(e.to_string()),
        }
    }
    Err("The game hasn't asked for the camera yet. Is a race/scene running and unpaused?".into())
}

fn fail(
    shared: &Shared,
    game: &mut Option<Game<Pine>>,
    enabled: &mut bool,
    armed: &mut bool,
    msg: String,
) {
    *enabled = false;
    *armed = false;
    *game = None; // force a clean reconnect (which re-verifies and re-installs)
    shared.with(|s| {
        s.connected = false;
        s.frozen = false;
        s.last_pose = None;
        s.racers.clear();
        s.status = format!("Lost connection: {msg}");
    });
}

/// Keeps the racer list fresh without ever scanning memory: resolve the pointer chain once
/// (and again only if it goes stale or no race was loaded), then read 3 floats per car.
#[derive(Default)]
struct Poller {
    links: Vec<Link>,
    last_resolve: Option<Instant>,
    last_poll: Option<Instant>,
}

impl Poller {
    fn reset(&mut self) {
        *self = Poller::default();
    }

    /// A cached car object went away: drop the links so the next tick re-resolves them.
    fn invalidate(&mut self) {
        self.links.clear();
        self.last_resolve = None;
    }

    async fn tick<M: Memory>(&mut self, mem: &M, shared: &Shared) -> Result<(), String> {
        if self.last_poll.map_or(false, |t| t.elapsed() < POLL) {
            return Ok(());
        }
        self.last_poll = Some(Instant::now());
        if self.links.is_empty() && self.last_resolve.map_or(true, |t| t.elapsed() >= RESOLVE_EVERY) {
            self.last_resolve = Some(Instant::now());
            self.links = opponents::resolve(mem).await.map_err(|e| e.to_string())?;
        }
        let snap = opponents::positions(mem, &self.links).await.map_err(|e| e.to_string())?;
        if snap.stale {
            self.links.clear();
            self.last_resolve = None; // re-resolve on the next tick
        }
        shared.with(|s| s.racers = snap.racers);
        Ok(())
    }
}

async fn tick(
    poller: &mut Poller,
    game: &mut Option<Game<Pine>>,
    shared: &Shared,
    enabled: &mut bool,
    armed: &mut bool,
) {
    let r = match game.as_ref() {
        Some(g) => poller.tick(g.mem(), shared).await,
        None => {
            poller.reset();
            Ok(())
        }
    };
    if let Err(e) = r {
        poller.reset();
        fail(shared, game, enabled, armed, e);
    }
}
