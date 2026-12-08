# cc-freecam (Rust)

Freecam for Midnight Club 3 DUB Edition Remix on PCSX2, talking to the emulator over PINE.
Mouse look + keyboard come from this egui window (it must be focused), not from the game window.

## Run
1. PCSX2: Settings → Advanced → enable **PINE** (default slot 28011), boot the game, start a race/scene.
2. `cargo run --release`
3. **P** (or the button) toggles the freecam. Esc releases the mouse.

Controls: WASD move, R/F up/down, Shift boost, wheel = speed, Q/E roll, O reset roll, Z/X FOV.

## Configuration (`freecam.toml`)
Settings are read at startup from `freecam.toml` in the working directory (or `--config <path>`). If the file doesn't
exist a default one is written. Every key is optional: a file containing only `[camera]` / `fov = 60.0` is valid, unknown
keys are ignored, and bad values (NaN, min > max, out of range) are repaired. A file that fails to parse is never
overwritten; defaults are used and the error is shown in the window.

| Section | Keys |
|---|---|
| `[camera]` (all modes) | `fov`, `min_fov`, `max_fov`, `fov_rate`, `speed`, `min_speed`, `max_speed`, `boost`, `accel`, `friction`, `wheel_speed_step`, `sensitivity` (rad/px), `smoothing`, `look_smooth`, `roll_rate`, `max_pitch_deg` |
| `[orbit]` | `distance`, `min_distance`, `max_distance`, `elevation_deg`, `focus_height`, `zoom_rate`, `zoom_boost`, `wheel_zoom_step` |
| `[relative]` | `speed`, `rotate_with_vehicle`, `chase_offset = [right, up, back]` |
| `[ui]` | `window_width`, `window_height` |
| `[keys]` | one key name per action (see below) |

### Keybinds
Click **Keybinds…** in the main window to open a table of every action. Click a binding, press the new key
(Esc cancels); if that key is already used, the two actions swap, so nothing is ever double-bound. `↺` resets one
row, **Reset all to defaults** resets everything. Changes apply immediately; **Save settings** writes them to the
`[keys]` section of `freecam.toml`, e.g. `forward = "T"`, `mode_free = "F1"`, `boost = "Ctrl"`.
Names are egui key names (`W`, `Num1`, `F5`, `ArrowUp`, `OpenBracket`, `Space`, ...); `boost` may also be
`Shift`, `Ctrl` or `Alt` (bind a modifier by tapping it and releasing). An empty string leaves an action unbound.
Unknown names, duplicates and `Escape` (reserved) are repaired on load.

`freecam.example.toml` lists every key with its default. In the app, **Save settings** writes the current slider values
(speed, sensitivity, FOV, smoothing, orbit distance/height, ...) back to the file, and **Reload config** re-reads it
without moving the camera.

## Camera modes (ported from the Cinematic Club DLL)
Switch with **1 / 2 / 3** or the buttons. **[** and **]** (or the arrows / the Racers list) pick which racer Orbit and
Relative follow; it defaults to the player. Switching modes never makes the view jump: the current pose is re-expressed
in the new mode.

| Mode | What it does | Controls |
|---|---|---|
| **Free** | the original freecam | as above |
| **Orbit** (`OrbitCam`) | sits on a sphere around the racer and always looks at it; stays world-aligned while the car turns | mouse orbits, W/S or wheel = distance, Q/E roll, O reset roll, Z/X FOV; sliders for distance and look-at height |
| **Relative** (`ParentedCam`) | a freecam whose pose is stored in the racer's own space, so it rides along | same as Free. **G** (or checkbox) = rotate with vehicle: on = the shot turns/banks with the car, off = only the position follows and the axes stay world-aligned. "Reset to chase position" = 2 up / 6 behind |

Differences vs the DLL: orbit elevation is clamped to ±89° (the DLL could flip over the pole), orbit zoom is exponential
(1..300 units instead of 1..50), orbit/relative share the freecam's mouse sensitivity, smoothing and FOV, entering Relative
keeps your current spot instead of snapping to the default offset (use Reset for that), and cycling racers in Relative keeps
the offset instead of resetting it.

Implementation: `camera.rs` (`OrbitCam`, `RelativeCam`, `Frame3`; pure math, unit-tested). The UI sends the camera *state*
(`worker::Pose`) and the worker reads the racer's full matrix (`opponents::read_matrix`, 13 PINE reads) in the same step as
the pose write, so the shot never lags the car by a frame. The 10 Hz racer poll is only used for the list and for resolving
pointers. If the racer can't be read (race restarting) the frame is skipped and the camera holds its last pose.

## How it works (and what changed vs. the DLL)
| Old DLL | Now |
|---|---|
| 2 x 32 MB byte-by-byte scans with try/catch per byte | none: a 13-word stub saves the camera object pointer each frame |
| rewrote 5+ code words non-atomically on every freeze/unfreeze | one atomic 64-bit write at startup; freeze = a flag word |
| Win32 `GetAsyncKeyState` / `SetCursorPos` polling | egui input, raw mouse motion |
| mouse delta scaled by a clamped dt (frame-rate dependent) | radians per pixel, no dt; optional exponential smoothing |
| no pitch clamp | ±89° |
| left patched if the DLL died | worker restores original code on exit; re-running detects & resets a stale hook |

Safety checks before patching: the getter's 2nd word must be `lw $v1,0x30($v0)`, the 1st must not be a
branch/jump, FOV site must be `lwc1 $f12,0x88($v1)`. Otherwise it refuses.

Checked against the Remix 213.55 dump: `get_current_camera_pointer` @0x515790 (`lw v0,8(a0)` first, so relocatable),
`lwc1 $f12,0x88($v1)` @0x31F2A4 in `camViewCS::Draw`, whose `$ra` is already saved (so the FOV `jal` is safe).
The getter returns `cam+0x40` if byte `cam+0x7C` is non-zero, else `cam+0x10`; the seed read mirrors that.
Scratch RAM 0x1A0008..0x1A04C8 is the dead crt0 `ENTRYPOINT` code.

## Racers (player + opponents)
`src/opponents.rs` follows `mcRacerManager::sm_Instance` → racer → car → `mcCarInstance` (vtable `0x627630`, matrix at +0x10)
instead of scanning RAM for the vtable. Pointers are resolved once and then 3 floats per car are read at ~10 Hz;
a vtable re-check per poll detects a restarted race and re-resolves. In the UI: **Look** aims the freecam at a racer,
**Go** teleports it 10 units behind/3 up. The racer array start (+0x00) is inferred from callers (AddRacer is collapsed
in the dump), so if the list shows "none" during a race, that offset is the first thing to check.

## Unverified (I could not run any of this)
- Orbit/Relative: the new camera math was cross-checked against a line-for-line Python port (sign conventions vs `look_at`,
  attach/toggle round trips), but the Rust is **not compiled** either. Per-frame cost is ~20 PINE round trips (13 racer
  read + 7 pose write); if that's too slow on your machine, batching the reads is the first optimisation.
- **The full app is not compiled** (`main.rs` needs a recent toolchain for eframe 0.31). `camera.rs` and `config.rs` were compiled and their tests run standalone (26 pass); the egui wiring in `main.rs` for the config UI is unbuilt, so expect a compile error or two there.
- `src/mem.rs` assumes pine-client exposes `read_u32/write_u32/read_u64/write_u64`; adjust there if not.
- eframe is pinned to 0.31 (`MouseMoved`, `CursorGrab`, `ViewportCommand` names).
- Assumes PCSX2 invalidates recompiled blocks when PINE writes code. If the game crashes right after "Connected", that's the first suspect.
- The FOV stub is the old mod's, verbatim; reviewed against the dump and looks safe (`t0/t1` unused there, extra `lbu` is redundant).
- If this app is killed (not closed) while frozen, the camera stays frozen: just relaunch it; it resets the flag.
