# cc-freecam (Rust)

Freecam for Midnight Club 3 DUB Edition Remix on PCSX2, talking to the emulator over PINE.
Mouse look + keyboard come from this egui window (it must be focused), not from the game window.

## Run
1. PCSX2: Settings → Advanced → enable **PINE** (default slot 28011), boot the game, start a race/scene.
2. `cargo run --release`
3. **P** (or the button) toggles the freecam. Esc releases the mouse.

**Single monitor:** tick "Small window" (or set `compact = true` under `[ui]`), or press **H** (rebindable) to flip between the full window and a small HUD without a title bar. It goes to the chosen corner (`compact_corner`: `top-left`, `top-right`, `bottom-left`, `bottom-right`) so the game is visible, and it is independent of whether the freecam is running. Drag the HUD by the grip on its left edge; its Expand button (or **H** again) restores the full window. The window still has to stay focused, because keys and mouse come from it (unless you turn on global input, below). On Wayland apps can't position their own windows, so the HUD shrinks in place.

**Emulator fullscreen (Windows):** tick "Global input" (or set `global_input = true` under `[ui]`). Keys and mouse are then read from the whole system, so this window doesn't need the focus: leave it open (behind the emulator is fine, but don't minimize it) and fly with PCSX2 focused and fullscreen. The freecam hotkey (**P**) works from the emulator too. While the freecam is on, the keys it uses are not passed on to the emulator, the mouse pointer is parked in the middle of the screen and re-centred every frame (so you may see it there), the wheel adjusts speed, and **Esc** gives the pointer back (Esc is also kept from the emulator while it is captured). The original pointer position is restored on release. Not available on other platforms, where the window must stay focused.

Controls: WASD move, R/F up/down, Shift boost, wheel = speed, Q/E roll, O reset roll, Z/X FOV, H small/full window.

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
| `[ui]` | `window_width`, `window_height`, `compact`, `compact_corner` (small corner HUD instead of the full window; `compact_when_active` still loads as an alias), `global_input` (Windows: read keys/mouse system-wide) |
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
Switch with **1 / 2 / 3 / 4** or the buttons. **[** and **]** (or the arrows / the Racers list) pick which racer Orbit and
Relative follow; it defaults to the player. Switching modes never makes the view jump: the current pose is re-expressed
in the new mode.

| Mode | What it does | Controls |
|---|---|---|
| **Free** | the original freecam | as above |
| **Orbit** (`OrbitCam`) | sits on a sphere around the racer and always looks at it; stays world-aligned while the car turns | mouse orbits, W/S or wheel = distance, Q/E roll, O reset roll, Z/X FOV; sliders for distance and look-at height |
| **Relative** (`ParentedCam`) | a freecam whose pose is stored in the racer's own space, so it rides along | same as Free. **G** (or checkbox) = rotate with vehicle: on = the shot turns/banks with the car, off = only the position follows and the axes stay world-aligned. "Reset to chase position" = 2 up / 6 behind |
| **Tripod** | stays where it was planted and turns to keep the racer in view (switching to it plants it at the current spot) | Q/E roll, O reset roll, Z/X FOV, look-at height slider |

*Currently disabled (`PLACE_RACER_ENABLED` in `src/main.rs`).* In **Free** mode, **V** (or "Place racer here") moves the selected racer to the camera, facing where you look. The game's own
`mcCarSim::Reposition` does it (called from a stub on the game's thread), so the car snaps to the ground if it is close,
otherwise it drops from where the camera is, and it starts with zero speed.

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
Code stubs go in scratch RAM 0x1A0008..0x1A04C8 (the dead crt0 `ENTRYPOINT` code).

### Where the freecam's data lives (the game's own allocator)
The host doesn't pick an address for its data. Everything it writes while the freecam runs (pose buffers, flag, FOV, the saved camera
object pointer; the `blk` layout in `src/game.rs`, 0xC0 bytes) lives in one block that the *game's allocator* hands out. PINE can't call
game code, so the camera stub does the call, on the game's own thread:

1. `Game::install` checks the allocator without touching it: `0x1A0E60` (in `Main_void`) must be `jal 0x3B14D0 ; li $a0,0x408`, i.e. a real
   call of `__builtin_new` (`operator new`; collapsed in the dump, its address follows from `sub_3B14B0` ending at 0x3B14D0), and
   `memMemoryAllocator::sm_Current` (0x70E500) must hold a heap pointer. Otherwise it refuses and patches nothing.
2. When the freecam is first enabled, the host sets `REQ = 1` in a 4-word control block (`ctl`, 0x1A0100, with the stubs). The camera stub,
   the next time the game asks for the camera, sets `REQ = 2`, calls `__builtin_new(0xD0)` (0xC0 + 16 bytes so the host can align the
   base to 16), stores the result in `RESULT`, sets `REQ = 0` and starts over through the normal path. The call is ABI-clean (16-byte
   frame, `ra` and `a0` saved), and `__builtin_new` takes the game's memory critical section like any other allocation.
3. The host reads `RESULT`, checks it is a plausible RAM address, **zeroes the block** (the game fills new allocations with a debug pattern),
   writes the constants and only then publishes the aligned base in `ctl::BOOT`. All stubs ignore the block while `BOOT` is 0.
4. Per-vblank PINE writes now go to ordinary heap memory, not to a page that contains compiled code.

The control block is the only fixed data left: `BOOT`, `REQ`, `RESULT` and a magic word, written a handful of times per session.

Lifetime: nothing outside the game can safely call `__builtin_delete`, so the block is never freed (192 bytes). `RESULT` keeps pointing at it,
so the next run of the tool (also after a crash) re-initialises and reuses it instead of allocating again. A game reset reloads the stub RAM,
which drops the control block and the heap together, and the next run allocates a fresh block. Before every pose write the host re-reads
`BOOT`: if a savestate load or reset made it differ from the block the host knows, the host stops and asks you to reconnect instead of
writing into memory that the game may now own.

Assumption: the block comes from whichever heap is current (`sm_Current`) when the game next draws a camera. During a race, or in the garage, that is the main heap. The game only swaps it around loads (`mcHeap::PushHeap`/`PopHeap`), so enable the freecam once a scene is up, not on a loading screen.

## Garage menu
In the garage the right stick orbits the camera and hides the menu: `mcGarage::UpdateCameraRotate` sets the Flash variable
`RStick` (1 = stick in use) on the garage's two flash movies (`this+0x14`, `this+0x18` in the Remix build; the alpha build has
them at +0x18/+0x1C). While the freecam is on we want the same thing, so the `jal UpdateCameraRotate` at 0x3371EC (in
`sub_3371D0`, reached only in the garage's main state) is redirected to a stub in scratch RAM (`hide_stub_words`). The stub
calls the original function, then, if the freecam flag is set, calls `mcFlash::SetContextVariable(flash, "RStick", 1)` on both
movies (0x320848); once the freecam turns off it sets them back to 0 a single time. Doing it after the original call also
covers the idle auto-rotate state, where `UpdateCameraRotate` returns early without touching `RStick`.
Everything is verified before patching (the site is a `jal`, "RStick" is at 0x651580, a call to `SetContextVariable` exists at
0x3384F8..). If a check fails the freecam still works and the status line says the garage hide is unavailable.
`SetContextVariable` (0x320848) is collapsed in the dump; its address was derived from the neighbouring
`mcFlash::UpdateLoading` (0x320C60) and the sizes of the collapsed functions in between.

## Racers (player + opponents)
`src/opponents.rs` follows `mcRacerManager::sm_Instance` → racer → car → `mcCarInstance` (vtable `0x627630`, matrix at +0x10)
instead of scanning RAM for the vtable. Pointers are resolved once and then 3 floats per car are read at ~10 Hz;
a vtable re-check per poll detects a restarted race and re-resolves. In the UI: **Look** aims the freecam at a racer,
**Go** teleports it 10 units behind/3 up. The racer array start (+0x00) is inferred from callers (AddRacer is collapsed
in the dump), so if the list shows "none" during a race, that offset is the first thing to check.

## Vblank sync
The game's VBLANK interrupt handler (`gfxPipeline::VBLANK_int`) increments `gfxFrameCounter` (0x6F4860 in SLUS_213.55) once per
vblank, whatever the frame rate (30 fps games just see every second tick). The worker follows that counter:
* **One write per vblank.** It sleeps until ~2.5 ms before the next expected vblank (period measured from the counter itself, so it
  follows emulation speed), then polls the counter and publishes the newest pose the moment it changes. Follow modes read the racer's
  matrix in that same step, so the shot is always at the same phase of the game frame.
* **Game time, not host time.** The UI advances the camera by `vblanks * 1.001/60 s` (`worker::TICK_DT`) instead of egui's frame time, so
  motion is uniform per game frame, doesn't beat against the monitor refresh rate and slows down with the emulator instead of stuttering.
* **Atomic pose.** The pose has two buffers (`matrix`, `matrix_b`); the camera stub returns `*ptr_slot`, and the host fills the idle
  buffer and then flips `ptr_slot` with a single 32-bit store, so the game can't read a half-written matrix.
* **Fallback.** If the counter isn't advancing (wrong build, emulator paused) the status line says "Vblank sync: off" and every UI frame
  is written immediately, as before.
