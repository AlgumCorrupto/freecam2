//! Game-side hooks for Midnight Club 3 DUB Edition Remix.
//!
//! Design (differs from the old DLL on purpose):
//!  * The hook is installed ONCE, with a single atomic 64-bit write over the first two
//!    instructions of the camera-matrix getter, which is a `j` into a stub in unused RAM.
//!  * Freeze/unfreeze afterwards is just writing a flag word (+ one atomic 32-bit write for FOV).
//!    No code is rewritten while the game runs, and no 32 MB memory scans.
//!  * The stub also saves the camera object pointer, so we find the live matrix without scanning.
//!  * Before touching anything we verify the original instructions, and refuse otherwise.
//!
//! Addresses come from the old mod's `Game.cpp` and were checked against the Remix 213.55 dump:
//! 0x515790 = get_current_camera_pointer, 0x31F2A4 = lwc1 $f12,0x88($v1) in camViewCS::Draw.
//! Code stubs live in scratch RAM (0x1A0008..0x1A04C8, the dead crt0 ENTRYPOINT code, so it is NOT zero).
//! All *data* the host writes while the freecam runs (pose buffers, flag, FOV, pointers) lives on its own
//! 4 KB page, `DATA_BASE`, away from any code: PCSX2's recompiler guards pages that contain compiled code,
//! so frequent PINE writes into the stub page (which also holds real game code) are best avoided.
//!
//! Vblank sync: the game's VBLANK interrupt handler (`gfxPipeline::VBLANK_int`) increments the word
//! `gfxFrameCounter` (0x6F4860 in SLUS_213.55) once per vblank; `Game::frame_counter` reads it so the
//! worker can write the pose exactly once per vblank. The pose is double-buffered: the stub returns
//! whatever `ptr_slot` points at, and the host writes the *other* buffer first and then flips the pointer
//! with one aligned 32-bit store, so the game can never read a half-written matrix.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::camera::{plausible_matrix, Matrix12};
use crate::mem::{Memory, Result};

// ---- MIPS encoders --------------------------------------------------------------------------
pub const ZERO: u32 = 0;
pub const AT: u32 = 1;
pub const V0: u32 = 2;
pub const V1: u32 = 3;
pub const T0: u32 = 8;
pub const T1: u32 = 9;
pub const A0: u32 = 4;
pub const A1: u32 = 5;
pub const A2: u32 = 6;
pub const S0: u32 = 16;
pub const S1: u32 = 17;
pub const SP: u32 = 29;
pub const RA: u32 = 31;

const fn itype(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}
pub const NOP: u32 = 0;
pub const JR_RA: u32 = 0x03E0_0008;
pub const MTC1_T1_F12: u32 = 0x4489_6000;
pub const LWC1_F12_0X88_V1: u32 = 0xC46C_0088; // original FOV load
pub const LW_V1_0X30_V0: u32 = 0x8C43_0030; // original first real instruction of the getter

pub const fn lui(rt: u32, imm: u32) -> u32 { itype(0x0F, 0, rt, imm) }
pub const fn ori(rt: u32, rs: u32, imm: u32) -> u32 { itype(0x0D, rs, rt, imm) }
pub const fn lw(rt: u32, base: u32, off: u32) -> u32 { itype(0x23, base, rt, off) }
pub const fn lbu(rt: u32, base: u32, off: u32) -> u32 { itype(0x24, base, rt, off) }
pub const fn sw(rt: u32, base: u32, off: u32) -> u32 { itype(0x2B, base, rt, off) }
pub const fn beq(rs: u32, rt: u32, off_words: u32) -> u32 { itype(0x04, rs, rt, off_words) }
pub const fn addiu(rt: u32, rs: u32, imm: u32) -> u32 { itype(0x09, rs, rt, imm) }
pub const fn sd(rt: u32, base: u32, off: u32) -> u32 { itype(0x3F, base, rt, off) }
pub const fn ld(rt: u32, base: u32, off: u32) -> u32 { itype(0x37, base, rt, off) }
/// `or rd, rs, rt` (MIPS `move rd, rs` when rt = $zero)
pub const fn or(rd: u32, rs: u32, rt: u32) -> u32 { (rs << 21) | (rt << 16) | (rd << 11) | 0x25 }
pub const fn j(target: u32) -> u32 { (0x02 << 26) | ((target >> 2) & 0x03FF_FFFF) }
pub const fn jal(target: u32) -> u32 { (0x03 << 26) | ((target >> 2) & 0x03FF_FFFF) }
/// Target of a `jal` located in the low 256 MB (all of PS2 RAM), or None if `w` isn't a `jal`.
pub fn jal_target(w: u32) -> Option<u32> {
    if w >> 26 == 0x03 { Some((w & 0x03FF_FFFF) << 2) } else { None }
}

/// True for anything we must not relocate into a stub (branches, jumps, COP branches).
pub fn is_control_flow(w: u32) -> bool {
    let op = w >> 26;
    match op {
        0 => matches!(w & 0x3F, 0x08 | 0x09), // jr / jalr
        1..=7 | 0x14..=0x17 => true,
        0x10..=0x12 => (w >> 21) & 0x1F == 8, // COPz BC
        _ => false,
    }
}

// ---- Addresses ------------------------------------------------------------------------------
/// Start of the page of EE RAM used for our data. Both builds link the game at 0x1A0000, so RAM below it
/// (0x100000..0x1A0000, 640 KB) is outside the image and no code in the SLUS_213.55 dump addresses it.
/// `Game::install` refuses to use the page unless it reads as all zeros, so a clash is reported instead of
/// corrupting anything. If it ever trips, change this to another 4 KB-aligned page.
pub const DATA_BASE: u32 = 0x0018_0000;

#[derive(Clone, Copy, Debug)]
pub struct Addrs {
    /// Camera matrix getter. Words [0],[1] get replaced by `j cam_stub; nop`.
    pub cam_routine: u32,
    /// `lwc1 $f12, 0x88($v1)`, replaced by `jal fov_stub` while frozen.
    pub fov_instr: u32,
    pub cam_stub: u32,
    pub fov_stub: u32,
    /// Our 12-float matrix (what the getter returns while frozen).
    pub matrix: u32,
    /// Second pose buffer (same layout as `matrix`). Host writes the idle one, then flips `ptr_slot`.
    pub matrix_b: u32,
    /// Word holding the address of the pose buffer the stub returns while frozen.
    pub ptr_slot: u32,
    /// `gfxFrameCounter`: bumped by the game's VBLANK interrupt handler, once per vblank.
    pub frame_counter: u32,
    pub fov_slot: u32,
    /// Stub writes `*(this+0x30)` (the camera struct) here every call.
    pub obj_slot: u32,
    /// Non-zero = return our matrix.
    pub flag_slot: u32,
    // ---- garage menu -------------------------------------------------------------------------
    // In the garage, `mcGarage::UpdateCameraRotate` sets the Flash variable "RStick" (1 while the
    // stick orbits the camera, 0 otherwise) on the garage's two flash movies; "RStick"=1 is what hides
    // the menu. While the freecam is on we force it to 1 after that function ran, and clear it again
    // when the freecam goes off.
    /// The `jal mcGarage::UpdateCameraRotate` inside `mcGarage::UpdateInputsAndCameras` (sub_3371D0),
    /// only reached while the garage is in its main state (`*(this+0x734) == 0`). Replaced by `jal hide_stub`.
    pub hook_site: u32,
    /// `mcFlash::SetContextVariable(flash, const char *name, int value)`.
    pub set_ctx: u32,
    /// The string "RStick".
    pub rstick_str: u32,
    /// A call site of `set_ctx` (for verification only): one of the 4 words from here is `jal set_ctx`.
    pub set_ctx_site: u32,
    /// Offsets in the garage object of the two flash movies that get "RStick".
    pub flash_a: u32,
    pub flash_b: u32,
    pub hide_stub: u32,
    /// Stub remembers here whether it forced RStick to 1 last frame.
    pub hide_state: u32,
}

impl Addrs {
    pub const REMIX: Addrs = Addrs {
        cam_routine: 0x0051_5790,
        fov_instr: 0x0031_F2A4,
        cam_stub: 0x001A_0040,
        fov_stub: 0x001A_001C,
        matrix: DATA_BASE + 0x40,
        matrix_b: DATA_BASE + 0x80,
        ptr_slot: DATA_BASE + 0x08,
        frame_counter: 0x006F_4860,
        fov_slot: DATA_BASE + 0x0C,
        obj_slot: DATA_BASE,
        flag_slot: DATA_BASE + 0x04,
        hook_site: 0x0033_71EC,
        set_ctx: 0x0032_0848,
        rstick_str: 0x0065_1580,
        set_ctx_site: 0x0033_84F8,
        flash_a: 0x14,
        flash_b: 0x18,
        hide_stub: 0x001A_0200,
        hide_state: DATA_BASE + 0x10,
    };
}

pub fn cam_stub_words(a: &Addrs, orig0: u32) -> Vec<u32> {
    let page = a.obj_slot >> 16;
    debug_assert_eq!(page, a.flag_slot >> 16);
    vec![
        orig0,                                 // 0  relocated first instruction
        LW_V1_0X30_V0,                         // 1  original [1]
        lui(AT, page),                         // 2
        sw(V1, AT, a.obj_slot & 0xFFFF),       // 3  save camera object pointer
        lw(AT, AT, a.flag_slot & 0xFFFF),      // 4  at = flag
        beq(AT, ZERO, 5),                      // 5  flag==0 -> word 11 (original path)
        NOP,                                   // 6
        lui(V0, a.ptr_slot >> 16),             // 7  frozen: return the published pose buffer
        lw(V0, V0, a.ptr_slot & 0xFFFF),       // 8  v0 = *ptr_slot
        JR_RA,                                 // 9
        NOP,                                   // 10
        j(a.cam_routine + 8),                  // 11 not frozen: continue original at word [2]
        NOP,                                   // 12
    ]
}

/// Runs in place of `jal UpdateCameraRotate`: calls it, then, while the freecam is on, sets "RStick" = 1 on
/// both garage flash movies (and sets it back to 0 once, right after the freecam turns off).
/// `ucr` = the original jal target. Frame is 0x20 bytes; `$a0` (the garage `this`) reaches the callee untouched.
pub fn hide_stub_words(a: &Addrs, ucr: u32) -> Vec<u32> {
    let page = a.flag_slot >> 16;
    debug_assert_eq!(page, a.hide_state >> 16);
    vec![
        addiu(SP, SP, 0xFFE0),                      // 0
        sd(RA, SP, 0),                              // 1
        sd(S0, SP, 8),                              // 2
        sd(S1, SP, 0x10),                           // 3
        jal(ucr),                                   // 4  original call
        or(S0, A0, ZERO),                           // 5  delay slot: s0 = this
        lui(AT, page),                              // 6
        lw(S1, AT, a.flag_slot & 0xFFFF),           // 7  s1 = freecam on (0/1)
        lw(V1, AT, a.hide_state & 0xFFFF),          // 8  v1 = we forced it last frame
        or(V0, S1, V1),                             // 9
        beq(V0, ZERO, 12),                          // 10 nothing to do -> word 23
        NOP,                                        // 11
        sw(S1, AT, a.hide_state & 0xFFFF),          // 12
        lw(A0, S0, a.flash_a),                      // 13
        lui(A1, a.rstick_str >> 16),                // 14
        ori(A1, A1, a.rstick_str & 0xFFFF),         // 15
        jal(a.set_ctx),                             // 16
        or(A2, S1, ZERO),                           // 17 delay slot: value
        lw(A0, S0, a.flash_b),                      // 18
        lui(A1, a.rstick_str >> 16),                // 19
        ori(A1, A1, a.rstick_str & 0xFFFF),         // 20
        jal(a.set_ctx),                             // 21
        or(A2, S1, ZERO),                           // 22
        ld(RA, SP, 0),                              // 23
        ld(S0, SP, 8),                              // 24
        ld(S1, SP, 0x10),                           // 25
        JR_RA,                                      // 26
        addiu(SP, SP, 0x20),                        // 27 delay slot
    ]
}

/// Same words the old mod used for FOV (kept verbatim; see README "unverified").
pub fn fov_stub_words(a: &Addrs) -> Vec<u32> {
    vec![
        lui(T0, a.fov_slot >> 16),
        ori(T0, T0, a.fov_slot & 0xFFFF),
        lw(T1, T0, 0),
        MTC1_T1_F12,
        lbu(V0, S0, 0x48),
        JR_RA,
        NOP,
    ]
}

pub struct Game<M: Memory> {
    mem: M,
    a: Addrs,
    orig0: u32,
    /// Original `jal UpdateCameraRotate` word at `hook_site` (None = garage hook not installed).
    orig_site: Option<u32>,
    /// Why the garage-menu hide isn't available, if it isn't.
    pub garage_note: Option<String>,
    /// Which pose buffer `ptr_slot` currently points at (false = `matrix`, true = `matrix_b`).
    front_is_b: AtomicBool,
}

struct GarageCheck {
    orig_site: u32,
    ucr: u32,
    already: bool,
}

/// `Err(String)` inside = this build doesn't match (not fatal); the outer `Result` is a memory error.
async fn check_garage<M: Memory>(mem: &M, a: &Addrs) -> Result<std::result::Result<GarageCheck, String>> {
    let site = mem.read_u32(a.hook_site).await?;
    let already = site == jal(a.hide_stub);
    let orig_site = if already { mem.read_u32(a.hide_stub + 4 * 4).await? } else { site }; // our stub's own `jal ucr`
    let Some(ucr) = jal_target(orig_site) else {
        return Ok(Err(format!("garage hook site {:#x} holds {site:#010x}, not a jal", a.hook_site)));
    };
    if mem.read_u32(a.rstick_str).await? != u32::from_le_bytes(*b"RSti")
        || mem.read_u32(a.rstick_str + 4).await? & 0x00FF_FFFF != u32::from_le_bytes([b'c', b'k', 0, 0])
    {
        return Ok(Err(format!("no \"RStick\" string at {:#x}", a.rstick_str)));
    }
    let mut found = false;
    for i in 0..4 {
        found |= mem.read_u32(a.set_ctx_site + 4 * i).await? == jal(a.set_ctx);
    }
    if !found {
        return Ok(Err(format!("no call to SetContextVariable ({:#x}) near {:#x}", a.set_ctx, a.set_ctx_site)));
    }
    Ok(Ok(GarageCheck { orig_site, ucr, already }))
}

impl<M: Memory> Game<M> {
    /// Verify the game, install the (inactive) hook. Safe to call again after a crash:
    /// an already-installed hook is detected and reused.
    pub async fn install(mem: M, a: Addrs) -> Result<Self> {
        Self::install_with(mem, a, false).await
    }

    /// Like `install`, but with `force` the "data page must be empty" check is skipped and whatever
    /// the page holds gets overwritten (the "Connect anyway" button, for leftovers of a crashed run).
    pub async fn install_with(mem: M, a: Addrs, force: bool) -> Result<Self> {
        let head = mem.read_u64(a.cam_routine).await?;
        let (w0, w1) = (head as u32, (head >> 32) as u32);
        let fov_word = mem.read_u32(a.fov_instr).await?;
        let patched_head = j(a.cam_stub);

        let already = w0 == patched_head;
        let orig0 = if already {
            mem.read_u32(a.cam_stub).await?
        } else {
            if w1 != LW_V1_0X30_V0 {
                return Err(format!(
                    "camera routine at {:#x} doesn't match (word1={w1:#010x}, expected {LW_V1_0X30_V0:#010x}). Wrong game/build?",
                    a.cam_routine
                )
                .into());
            }
            if is_control_flow(w0) {
                return Err(format!("first instruction {w0:#010x} is a branch/jump; can't relocate it").into());
            }
            w0
        };
        if fov_word != LWC1_F12_0X88_V1 && fov_word != jal(a.fov_stub) {
            return Err(format!("FOV instruction at {:#x} is {fov_word:#010x}, unexpected", a.fov_instr).into());
        }

        let cam_stub = cam_stub_words(&a, orig0);
        let fov_stub = fov_stub_words(&a);

        // Garage-menu hook (best effort: if anything doesn't match, the freecam still works, just
        // without hiding the menu, and `garage_note` says why). The call site must be a `jal` (or
        // already ours), "RStick" must be where we think, and so must `mcFlash::SetContextVariable`.
        let garage = check_garage(&mem, &a).await?;

        // Our data page must be unused RAM (a previous run of this tool, i.e. `already`, left its own data there).
        if !already && !force {
            let page = a.obj_slot & !0xFFF;
            for off in (0..0x1000u32).step_by(8) {
                if mem.read_u64(page + off).await? != 0 {
                    return Err(format!(
                        "RAM page {page:#x} (freecam data) isn't empty (word at {:#x} is non-zero), so the game uses it. \
                         Pick another page: DATA_BASE in src/game.rs",
                        page + off
                    )
                    .into());
                }
            }
        }

        // Make sure we start inactive, then write stubs while nothing can jump to them yet.
        mem.write_u32(a.flag_slot, 0).await?;
        mem.write_u32(a.obj_slot, 0).await?;
        mem.write_u32(a.ptr_slot, a.matrix).await?;
        for (i, w) in cam_stub.iter().enumerate() {
            mem.write_u32(a.cam_stub + 4 * i as u32, *w).await?;
        }
        for (i, w) in fov_stub.iter().enumerate() {
            mem.write_u32(a.fov_stub + 4 * i as u32, *w).await?;
        }
        if let Ok(g) = &garage {
            mem.write_u32(a.hide_state, 0).await?;
            for (i, w) in hide_stub_words(&a, g.ucr).iter().enumerate() {
                mem.write_u32(a.hide_stub + 4 * i as u32, *w).await?;
            }
        }
        if !already {
            // Single aligned 64-bit store: `j stub ; nop`.
            mem.write_u64(a.cam_routine, (NOP as u64) << 32 | patched_head as u64).await?;
        }
        let (orig_site, garage_note) = match garage {
            Ok(g) => {
                if !g.already {
                    mem.write_u32(a.hook_site, jal(a.hide_stub)).await?;
                }
                (Some(g.orig_site), None)
            }
            Err(e) => (None, Some(e)),
        };
        Ok(Self { mem, a, orig0, orig_site, garage_note, front_is_b: AtomicBool::new(false) })
    }

    pub fn mem(&self) -> &M {
        &self.mem
    }

    /// Non-blocking: has the stub run yet? Returns the matrix the game is using right now.
    /// Mirrors the original getter: `v0 = byte[cam+0x7C] != 0 ? cam+0x40 : cam+0x10`.
    pub async fn try_read_live_matrix(&self) -> Result<Option<Matrix12>> {
        let cam = self.mem.read_u32(self.a.obj_slot).await?;
        if cam == 0 {
            return Ok(None);
        }
        let flag = self.mem.read_u32(cam + 0x7C).await? & 0xFF;
        let base = cam + if flag != 0 { 0x40 } else { 0x10 };
        let mut m = [0f32; 12];
        for i in 0..6u32 {
            let v = self.mem.read_u64(base + 8 * i).await?;
            m[2 * i as usize] = f32::from_bits(v as u32);
            m[2 * i as usize + 1] = f32::from_bits((v >> 32) as u32);
        }
        if !plausible_matrix(&m) {
            return Err(format!("camera struct at {cam:#x} doesn't hold a sane matrix").into());
        }
        Ok(Some(m))
    }

    /// The game's vblank counter (`gfxFrameCounter`). One round trip.
    pub async fn frame_counter(&self) -> Result<u32> {
        self.mem.read_u32(self.a.frame_counter).await
    }

    /// Our matrix + FOV, published atomically: the idle buffer is filled first and `ptr_slot` is flipped
    /// last with a single 32-bit store, so the game sees either the old pose or the new one, never a mix.
    /// 6 + 1 + 1 round trips.
    pub async fn set_pose(&self, m: &Matrix12, fov: f32) -> Result<()> {
        let to_b = !self.front_is_b.load(Ordering::Relaxed);
        let base = if to_b { self.a.matrix_b } else { self.a.matrix };
        for i in 0..6usize {
            let v = (m[2 * i].to_bits() as u64) | ((m[2 * i + 1].to_bits() as u64) << 32);
            self.mem.write_u64(base + 8 * i as u32, v).await?;
        }
        self.mem.write_u32(self.a.fov_slot, fov.to_bits()).await?;
        self.mem.write_u32(self.a.ptr_slot, base).await?;
        self.front_is_b.store(to_b, Ordering::Relaxed);
        Ok(())
    }

    /// Call after `set_pose` so the first frame already holds valid data.
    pub async fn freeze(&self) -> Result<()> {
        self.mem.write_u32(self.a.flag_slot, 1).await?;
        self.mem.write_u32(self.a.fov_instr, jal(self.a.fov_stub)).await
    }

    pub async fn unfreeze(&self) -> Result<()> {
        self.mem.write_u32(self.a.flag_slot, 0).await?;
        self.mem.write_u32(self.a.fov_instr, LWC1_F12_0X88_V1).await
    }

    /// Put the original code back (also unfreezes), then zero our data slots so the next run finds the
    /// page empty. Stubs stay in RAM, harmless: nothing jumps to them any more.
    pub async fn uninstall(&self) -> Result<()> {
        self.unfreeze().await?;
        if let Some(site) = self.orig_site {
            self.mem.write_u32(self.a.hook_site, site).await?;
        }
        self.mem
            .write_u64(self.a.cam_routine, (LW_V1_0X30_V0 as u64) << 32 | self.orig0 as u64)
            .await?;
        self.clear_data().await
    }

    /// Zero everything this tool keeps on its data page (slots + both pose buffers).
    async fn clear_data(&self) -> Result<()> {
        let a = &self.a;
        let end = [a.matrix + 48, a.matrix_b + 48, a.obj_slot + 4, a.flag_slot + 4, a.ptr_slot + 4, a.fov_slot + 4, a.hide_state + 4]
            .into_iter()
            .max()
            .unwrap();
        let start = a.obj_slot & !0xFFF; // the page base (DATA_BASE)
        let mut addr = start;
        while addr < end {
            self.mem.write_u64(addr, 0).await?;
            addr += 8;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn block_on<F: Future>(f: F) -> F::Output {
        fn noop(_: *const ()) {}
        fn clone(_: *const ()) -> RawWaker { RawWaker::new(std::ptr::null(), &VT) }
        static VT: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let w = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VT)) };
        let mut cx = Context::from_waker(&w);
        let mut f = pin!(f);
        loop {
            if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
                return v;
            }
        }
    }

    #[derive(Default)]
    struct Ram(RefCell<HashMap<u32, u32>>);
    impl Memory for &Ram {
        async fn read_u32(&self, a: u32) -> Result<u32> { Ok(*self.0.borrow().get(&a).unwrap_or(&0)) }
        async fn write_u32(&self, a: u32, v: u32) -> Result<()> { self.0.borrow_mut().insert(a, v); Ok(()) }
        async fn read_u64(&self, a: u32) -> Result<u64> {
            assert_eq!(a % 8, 0, "u64 access must be aligned for atomicity");
            Ok(self.read_u32(a).await? as u64 | (self.read_u32(a + 4).await? as u64) << 32)
        }
        async fn write_u64(&self, a: u32, v: u64) -> Result<()> {
            assert_eq!(a % 8, 0, "u64 access must be aligned for atomicity");
            self.write_u32(a, v as u32).await?;
            self.write_u32(a + 4, (v >> 32) as u32).await
        }
    }

    fn fresh(orig0: u32) -> Ram {
        let r = Ram::default();
        let a = Addrs::REMIX;
        r.0.borrow_mut().insert(a.cam_routine, orig0);
        r.0.borrow_mut().insert(a.cam_routine + 4, LW_V1_0X30_V0);
        r.0.borrow_mut().insert(a.fov_instr, LWC1_F12_0X88_V1);
        // garage menu: call site, "RStick", a call to SetContextVariable
        r.0.borrow_mut().insert(a.hook_site, jal(UCR));
        r.0.borrow_mut().insert(a.rstick_str, u32::from_le_bytes(*b"RSti"));
        r.0.borrow_mut().insert(a.rstick_str + 4, u32::from_le_bytes([b'c', b'k', 0, 0]));
        r.0.borrow_mut().insert(a.set_ctx_site + 4, jal(a.set_ctx));
        r
    }
    const UCR: u32 = 0x0033_66E0;

    #[test]
    fn encoders_match_the_old_mods_constants() {
        assert_eq!(lui(V0, 0x1A), 0x3C02_001A);
        assert_eq!(ori(V0, V0, 0x150), 0x3442_0150);
        assert_eq!(lw(V1, V0, 0x30), LW_V1_0X30_V0);
        assert_eq!(lui(T0, 0x1A), 0x3C08_001A);
        assert_eq!(ori(T0, T0, 0x190), 0x3508_0190);
        assert_eq!(lw(T1, T0, 0), 0x8D09_0000);
        assert_eq!(lbu(V0, S0, 0x48), 0x9202_0048);
        assert_eq!(jal(0x001A_001C), 0x0C06_8007);
        assert_eq!(j(0x001A_0040), 0x0806_8010);
        assert_eq!(sw(V1, AT, 0xF0), 0xAC23_00F0);
        assert_eq!(lw(AT, AT, 0xF4), 0x8C21_00F4);
        assert_eq!(beq(AT, ZERO, 5), 0x1020_0005);
    }

    #[test]
    fn stub_jump_back_targets_original_word_two() {
        let a = Addrs::REMIX;
        let w = cam_stub_words(&a, 0x1234_5678);
        assert_eq!(w[11], j(0x0051_5798));
        // frozen path returns *ptr_slot (lui v0,0x18 ; lw v0,8(v0))
        assert_eq!(w[7], lui(V0, 0x18));
        assert_eq!(w[8], lw(V0, V0, 0x08));
        assert_eq!(w[8], 0x8C42_0008);
        // beq at word 5, delay slot word 6, +5 words -> word 11
        assert_eq!(5 + 1 + 5, 11);
    }

    #[test]
    fn install_patches_once_and_unfreeze_never_touches_code_head() {
        let ram = fresh(0x8C82_0008);
        let a = Addrs::REMIX;
        let g = block_on(Game::install(&ram, a)).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.cam_routine)).unwrap(), j(a.cam_stub));
        assert_eq!(block_on((&ram).read_u32(a.cam_routine + 4)).unwrap(), NOP);
        assert_eq!(block_on((&ram).read_u32(a.cam_stub)).unwrap(), 0x8C82_0008);
        block_on(g.freeze()).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.flag_slot)).unwrap(), 1);
        assert_eq!(block_on((&ram).read_u32(a.fov_instr)).unwrap(), jal(a.fov_stub));
        block_on(g.unfreeze()).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.cam_routine)).unwrap(), j(a.cam_stub));
        assert_eq!(block_on((&ram).read_u32(a.fov_instr)).unwrap(), LWC1_F12_0X88_V1);
        block_on(g.uninstall()).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.cam_routine)).unwrap(), 0x8C82_0008);
        assert_eq!(block_on((&ram).read_u32(a.cam_routine + 4)).unwrap(), LW_V1_0X30_V0);
    }

    #[test]
    fn encoders_for_the_garage_stub() {
        assert_eq!(addiu(SP, SP, 0xFFE0), 0x27BD_FFE0);
        assert_eq!(addiu(SP, SP, 0x20), 0x27BD_0020);
        assert_eq!(sd(RA, SP, 0), 0xFFBF_0000);
        assert_eq!(sd(S0, SP, 8), 0xFFB0_0008);
        assert_eq!(ld(RA, SP, 0), 0xDFBF_0000);
        assert_eq!(or(S0, A0, ZERO), 0x0080_8025);
        assert_eq!(or(A2, S1, ZERO), 0x0220_3025);
        assert_eq!(jal_target(jal(0x0032_0848)), Some(0x0032_0848));
        assert_eq!(jal_target(0x8C43_0030), None);
    }

    #[test]
    fn garage_hook_is_installed_chained_to_the_original_and_removed() {
        let ram = fresh(0x8C82_0008);
        let a = Addrs::REMIX;
        let g = block_on(Game::install(&ram, a)).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.hook_site)).unwrap(), jal(a.hide_stub));
        let w = hide_stub_words(&a, UCR);
        for (i, x) in w.iter().enumerate() {
            assert_eq!(block_on((&ram).read_u32(a.hide_stub + 4 * i as u32)).unwrap(), *x);
        }
        assert_eq!(w[4], jal(UCR)); // calls the original function first
        assert_eq!(w[16], jal(a.set_ctx));
        assert_eq!(w[21], jal(a.set_ctx));
        // beq at word 10 skips to the epilogue at word 23
        assert_eq!(w[10], beq(V0, ZERO, 12));
        assert_eq!(10 + 1 + 12, 23);
        assert_eq!(w[23], ld(RA, SP, 0));
        // reinstalling after a crash reuses the stub and keeps the real original target
        let g2 = block_on(Game::install(&ram, a)).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.hook_site)).unwrap(), jal(a.hide_stub));
        assert_eq!(hide_stub_words(&a, UCR), w);
        block_on(g2.uninstall()).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.hook_site)).unwrap(), jal(UCR));
        drop(g);
    }

    #[test]
    fn garage_mismatch_is_not_fatal_and_leaves_the_game_alone() {
        let a = Addrs::REMIX;
        for which in 0..3 {
            let ram = fresh(0x8C82_0008);
            match which {
                0 => block_on((&ram).write_u32(a.hook_site, 0)).unwrap(),
                1 => block_on((&ram).write_u32(a.rstick_str, 0)).unwrap(),
                _ => block_on((&ram).write_u32(a.set_ctx_site + 4, 0)).unwrap(),
            }
            let before = block_on((&ram).read_u32(a.hook_site)).unwrap();
            let g = block_on(Game::install(&ram, a)).unwrap();
            assert!(g.garage_note.is_some());
            assert_eq!(block_on((&ram).read_u32(a.hook_site)).unwrap(), before);
            assert_eq!(block_on((&ram).read_u32(a.cam_routine)).unwrap(), j(a.cam_stub)); // camera hook still there
            block_on(g.uninstall()).unwrap();
            assert_eq!(block_on((&ram).read_u32(a.hook_site)).unwrap(), before);
        }
    }

    #[test]
    fn reinstall_after_a_crash_reuses_the_existing_hook() {
        let ram = fresh(0x8C82_0008);
        let a = Addrs::REMIX;
        let _ = block_on(Game::install(&ram, a)).unwrap();
        block_on((&ram).write_u32(a.flag_slot, 1)).unwrap(); // tool died while frozen
        let g = block_on(Game::install(&ram, a)).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.flag_slot)).unwrap(), 0);
        block_on(g.uninstall()).unwrap();
        assert_eq!(block_on((&ram).read_u32(a.cam_routine)).unwrap(), 0x8C82_0008);
    }

    #[test]
    fn refuses_wrong_build_and_branchy_first_instruction() {
        let ram = Ram::default();
        assert!(block_on(Game::install(&ram, Addrs::REMIX)).is_err());
        let ram = fresh(0x1000_0003); // b +3
        assert!(block_on(Game::install(&ram, Addrs::REMIX)).is_err());
    }

    #[test]
    fn stubs_sit_in_crt0_and_data_lives_on_its_own_page() {
        let a = Addrs::REMIX;
        let mut code = vec![
            (a.cam_stub, cam_stub_words(&a, 0).len() as u32 * 4),
            (a.fov_stub, fov_stub_words(&a).len() as u32 * 4),
            (a.hide_stub, hide_stub_words(&a, 0).len() as u32 * 4),
        ];
        code.sort();
        for (s, n) in &code {
            assert!(*s >= 0x1A_0008 && s + n <= 0x1A_04C8, "{s:#x}");
        }
        let mut data = vec![
            (a.obj_slot, 4),
            (a.flag_slot, 4),
            (a.ptr_slot, 4),
            (a.fov_slot, 4),
            (a.hide_state, 4),
            (a.matrix, 48),
            (a.matrix_b, 48),
        ];
        data.sort();
        for w in data.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "overlap {:?}", w);
        }
        let page = DATA_BASE >> 12;
        for (s, n) in &data {
            assert_eq!(s >> 12, page, "{s:#x} outside the data page");
            assert_eq!((s + n - 1) >> 12, page);
        }
        assert_eq!(a.matrix % 8, 0);
        assert_eq!(a.matrix_b % 8, 0);
        // the data page must not be a page that holds code (stubs or the game's own)
        for (s, n) in &code {
            assert_ne!(s >> 12, page);
            assert_ne!((s + n - 1) >> 12, page);
        }
        assert_ne!(page, 0x1A0);
        // all the stubs' lui/lw pairs assume obj/flag/ptr/hide_state share one 64 KB half
        assert_eq!(a.obj_slot >> 16, a.flag_slot >> 16);
        assert_eq!(a.obj_slot >> 16, a.ptr_slot >> 16);
        assert_eq!(a.flag_slot >> 16, a.hide_state >> 16);
    }

    #[test]
    fn install_refuses_a_data_page_that_is_in_use_but_reuses_its_own() {
        let a = Addrs::REMIX;
        let ram = fresh(0x8C82_0008);
        block_on((&ram).write_u32(DATA_BASE + 0x200, 0xDEAD_BEEF)).unwrap(); // something else lives here
        let err = block_on(Game::install(&ram, a)).err().expect("must refuse");
        assert!(err.to_string().contains("isn't empty"), "{err}");
        // nothing was patched
        assert_eq!(block_on((&ram).read_u32(a.cam_routine)).unwrap(), 0x8C82_0008);

        // after our own install the page is no longer empty, which must not block a re-install
        let ram = fresh(0x8C82_0008);
        let _ = block_on(Game::install(&ram, a)).unwrap();
        assert!(block_on(Game::install(&ram, a)).is_ok());
    }

    #[test]
    fn uninstall_leaves_the_data_page_empty_and_force_skips_the_check() {
        let a = Addrs::REMIX;
        let ram = fresh(0x8C82_0008);
        let g = block_on(Game::install(&ram, a)).unwrap();
        block_on((&ram).write_u32(a.obj_slot, 0x0100_0000)).unwrap(); // the stub stores the camera pointer
        block_on(g.set_pose(&[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 2., 3.], 40.0)).unwrap();
        block_on(g.uninstall()).unwrap();
        // a fresh run after a clean exit is not refused
        assert!(block_on(Game::install(&ram, a)).is_ok());

        // leftovers of a crashed run (no uninstall, code already restored) are refused...
        let ram = fresh(0x8C82_0008);
        block_on((&ram).write_u32(a.obj_slot, 0x0100_0000)).unwrap();
        let err = block_on(Game::install(&ram, a)).err().expect("must refuse");
        assert!(err.to_string().contains("isn't empty"), "{err}");
        // ...unless forced
        assert!(block_on(Game::install_with(&ram, a, true)).is_ok());
        assert_eq!(block_on((&ram).read_u32(a.obj_slot)).unwrap(), 0);
    }

    #[test]
    fn pose_is_double_buffered_and_the_pointer_flips_last() {
        let ram = fresh(0x8C82_0008);
        let a = Addrs::REMIX;
        let g = block_on(Game::install(&ram, a)).unwrap();
        let rd = |x: u32| block_on((&ram).read_u32(x)).unwrap();
        assert_eq!(rd(a.ptr_slot), a.matrix);
        let m1: Matrix12 = [1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 2., 3.];
        let m2: Matrix12 = [1., 0., 0., 0., 1., 0., 0., 0., 1., 4., 5., 6.];
        block_on(g.set_pose(&m1, 40.0)).unwrap();
        assert_eq!(rd(a.ptr_slot), a.matrix_b); // first pose goes to the idle buffer B
        assert_eq!(f32::from_bits(rd(a.matrix_b + 36)), 1.0);
        block_on(g.set_pose(&m2, 41.0)).unwrap();
        assert_eq!(rd(a.ptr_slot), a.matrix); // then A, while B (still holding m1) stays intact
        assert_eq!(f32::from_bits(rd(a.matrix_b + 36)), 1.0);
        assert_eq!(f32::from_bits(rd(a.matrix + 36)), 4.0);
        assert_eq!(f32::from_bits(rd(a.fov_slot)), 41.0);
    }

    #[test]
    fn frame_counter_reads_the_vblank_word() {
        let ram = fresh(0x8C82_0008);
        let a = Addrs::REMIX;
        let g = block_on(Game::install(&ram, a)).unwrap();
        block_on((&ram).write_u32(a.frame_counter, 1234)).unwrap();
        assert_eq!(block_on(g.frame_counter()).unwrap(), 1234);
    }

    #[test]
    fn live_matrix_follows_the_original_getters_flag_byte() {
        let ram = fresh(0x8C82_0008);
        let a = Addrs::REMIX;
        let g = block_on(Game::install(&ram, a)).unwrap();
        assert!(block_on(g.try_read_live_matrix()).unwrap().is_none());
        let cam = 0x0100_0000u32;
        block_on((&ram).write_u32(a.obj_slot, cam)).unwrap();
        let put = |base: u32, ident: &[f32; 12]| {
            for (i, v) in ident.iter().enumerate() {
                block_on((&ram).write_u32(base + 4 * i as u32, v.to_bits())).unwrap();
            }
        };
        let m40: [f32; 12] = [1., 0., 0., 0., 1., 0., 0., 0., 1., 5., 6., 7.];
        let m10: [f32; 12] = [1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 2., 3.];
        put(cam + 0x40, &m40);
        put(cam + 0x10, &m10);
        block_on((&ram).write_u32(cam + 0x7C, 1)).unwrap();
        assert_eq!(block_on(g.try_read_live_matrix()).unwrap().unwrap(), m40);
        block_on((&ram).write_u32(cam + 0x7C, 0)).unwrap();
        assert_eq!(block_on(g.try_read_live_matrix()).unwrap().unwrap(), m10);
    }
}
