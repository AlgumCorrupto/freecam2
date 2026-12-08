//! Background thread that owns the PINE connection, so the UI never blocks on I/O.
//! The UI sends commands; stale `Frame`s are dropped so we always write the newest pose.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::camera::{Frame3, Matrix12, OrbitCam, RelativeCam};
use crate::game::{Addrs, Game};
use crate::mem::{Memory, Pine};
use crate::opponents::{self, Link, Racer};

const POLL: Duration = Duration::from_millis(100);
const RESOLVE_EVERY: Duration = Duration::from_secs(1);

/// What the UI wants the camera to be this frame.
/// For the follow modes the UI sends the camera *state* and the worker combines it with a
/// racer matrix read in the same step as the write, so the shot never lags the car by a frame.
pub enum Pose {
    /// Absolute world matrix (plain freecam).
    Fixed(Matrix12),
    Orbit { cam: OrbitCam, slot: u32 },
    Relative { cam: RelativeCam, slot: u32 },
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

async fn run(mut rx: UnboundedReceiver<Cmd>, shared: Arc<Shared>, ctx: eframe::egui::Context) {
    let mut game: Option<Game<Pine>> = None;
    let mut enabled = false; // UI wants the freecam on
    let mut armed = false; // game-side flag actually set
    let mut backlog: VecDeque<Cmd> = VecDeque::new();
    let mut poller = Poller::default();

    loop {
        let cmd = match backlog.pop_front() {
            Some(c) => c,
            None => match tokio::time::timeout(POLL, rx.recv()).await {
                Ok(Some(c)) => c,
                Ok(None) => break,
                Err(_) => {
                    tick(&mut poller, &mut game, &shared, &mut enabled, &mut armed).await;
                    ctx.request_repaint();
                    continue;
                }
            },
        };

        match cmd {
            Cmd::Connect => {
                shared.with(|s| s.status = "Connecting…".into());
                match connect().await {
                    Ok(g) => {
                        game = Some(g);
                        shared.with(|s| {
                            s.connected = true;
                            s.status = "Connected, hook installed".into();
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
                shared.with(|s| s.enable_result = Some(res));
            }
            Cmd::ReadTarget { slot } => {
                let res = match &game {
                    None => Err("Not connected".to_string()),
                    Some(g) => read_target(g, &poller, slot).await,
                };
                shared.with(|s| s.target_result = Some(res));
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
                if !enabled {
                    continue;
                }
                if let Some(g) = &game {
                    let r = async {
                        // Follow modes: read the racer now, build the matrix from it, write it.
                        // No matrix (racer not resolved yet / mid-restart) = skip this frame;
                        // the game keeps showing the last pose we wrote.
                        let Some(m) = world_matrix(&pose, g, &mut poller).await? else {
                            return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(false);
                        };
                        g.set_pose(&m, fov).await?;
                        if !armed {
                            g.freeze().await?;
                        }
                        shared.with(|s| s.last_pose = Some(m));
                        Ok(true)
                    }
                    .await;
                    match r {
                        Ok(wrote) => {
                            if wrote && !armed {
                                armed = true;
                                shared.with(|s| s.frozen = true);
                            }
                        }
                        Err(e) => fail(&shared, &mut game, &mut enabled, &mut armed, e.to_string()),
                    }
                }
            }
            Cmd::Shutdown => {
                if let Some(g) = &game {
                    let _ = g.uninstall().await; // best effort: restore original code
                }
                break;
            }
        }
        tick(&mut poller, &mut game, &shared, &mut enabled, &mut armed).await;
        ctx.request_repaint();
    }
}

/// Resolve a `Pose` to the world matrix to write. `Ok(None)` = can't right now.
async fn world_matrix(pose: &Pose, g: &Game<Pine>, poller: &mut Poller) -> Result<Option<Matrix12>, String> {
    let slot = match pose {
        Pose::Fixed(m) => return Ok(Some(*m)),
        Pose::Orbit { slot, .. } | Pose::Relative { slot, .. } => *slot,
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
    }))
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
    // The stub runs every frame; give the game up to ~2 s (e.g. if paused or in a menu).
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
