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
//!
//! Where the data lives: the host does not pick an address for it. Everything the host writes while the
//! freecam runs (pose buffers, flag, FOV, pointers: the `blk` layout) sits in one small block that the
//! *game's own allocator* hands out. PINE can't call game code, so the camera stub does the call: when the
//! host sets `ctl::REQ` the stub runs `__builtin_new(size)` (the same call `Main_void` makes, on the game's
//! own thread, from `memMemoryAllocator::sm_Current`) and parks the result in `ctl::RESULT`. The host then
//! zeroes the block (the allocator fills new memory with a debug pattern) and publishes its address in
//! `ctl::BOOT`; the stubs ignore the block until `BOOT` is non-zero. The four `ctl` words are the only fixed
//! addresses left, and they sit with the stubs (they are written a handful of times in a session, never per
//! frame), so the per-vblank PINE writes go to ordinary heap memory, never to a page that holds code.
//!
//! The block is never freed (nothing outside the game can call `__builtin_delete` safely); `ctl::RESULT` keeps
//! pointing at it, so the next run of this tool reuses it instead of allocating again. A game reset reloads the
//! stub RAM, which drops `ctl` and the block together, and the next run allocates a fresh one.
//!
//! Vblank sync: the game's VBLANK interrupt handler (`gfxPipeline::VBLANK_int`) increments the word
//! `gfxFrameCounter` (0x6F4860 in SLUS_213.55) once per vblank; `Game::frame_counter` reads it so the
//! worker can write the pose exactly once per vblank. The pose is double-buffered: the stub returns
//! whatever `ptr_slot` points at, and the host writes the *other* buffer first and then flips the pointer
//! with one aligned 32-bit store, so the game can never read a half-written matrix.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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
/// `li $a0, 0x408`: the delay slot of the `jal __builtin_new` in `Main_void` that we use to check `alloc_fn`.
pub const LI_A0_0X408: u32 = 0x2404_0408;

pub const fn lui(rt: u32, imm: u32) -> u32 {
    itype(0x0F, 0, rt, imm)
}
pub const fn ori(rt: u32, rs: u32, imm: u32) -> u32 {
    itype(0x0D, rs, rt, imm)
}
pub const fn lw(rt: u32, base: u32, off: u32) -> u32 {
    itype(0x23, base, rt, off)
}
pub const fn lbu(rt: u32, base: u32, off: u32) -> u32 {
    itype(0x24, base, rt, off)
}
pub const fn lhu(rt: u32, base: u32, off: u32) -> u32 {
    itype(0x25, base, rt, off)
}
/// `jalr rs` (return address in $ra)
pub const fn jalr(rs: u32) -> u32 {
    (rs << 21) | (RA << 11) | 0x09
}
pub const fn sw(rt: u32, base: u32, off: u32) -> u32 {
    itype(0x2B, base, rt, off)
}
pub const fn beq(rs: u32, rt: u32, off_words: u32) -> u32 {
    itype(0x04, rs, rt, off_words)
}
pub const fn bne(rs: u32, rt: u32, off_words: u32) -> u32 {
    itype(0x05, rs, rt, off_words)
}
pub const fn addiu(rt: u32, rs: u32, imm: u32) -> u32 {
    itype(0x09, rs, rt, imm)
}
pub const fn sd(rt: u32, base: u32, off: u32) -> u32 {
    itype(0x3F, base, rt, off)
}
pub const fn ld(rt: u32, base: u32, off: u32) -> u32 {
    itype(0x37, base, rt, off)
}
/// `or rd, rs, rt` (MIPS `move rd, rs` when rt = $zero)
pub const fn or(rd: u32, rs: u32, rt: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | 0x25
}
pub const fn j(target: u32) -> u32 {
    (0x02 << 26) | ((target >> 2) & 0x03FF_FFFF)
}
pub const fn jal(target: u32) -> u32 {
    (0x03 << 26) | ((target >> 2) & 0x03FF_FFFF)
}
/// Branch offset (in words, relative to the delay slot) from the branch at word `from` to word `to`.
const fn rel(from: u32, to: u32) -> u32 {
    to.wrapping_sub(from + 1)
}
/// Target of a `jal` located in the low 256 MB (all of PS2 RAM), or None if `w` isn't a `jal`.
pub fn jal_target(w: u32) -> Option<u32> {
    if w >> 26 == 0x03 {
        Some((w & 0x03FF_FFFF) << 2)
    } else {
        None
    }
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

// ---- Memory layout --------------------------------------------------------------------------
/// The block the game's allocator gives us, as offsets from its (16-byte aligned) base.
pub mod blk {
    /// Stub writes `*(this+0x30)` (the camera struct) here every call.
    pub const OBJ: u32 = 0x00;
    /// Non-zero = the camera stub returns our matrix.
    pub const FLAG: u32 = 0x04;
    /// Address of the pose buffer the stub returns while frozen.
    pub const PTR: u32 = 0x08;
    pub const FOV: u32 = 0x0C;
    /// Garage stub remembers here whether it forced RStick to 1 last frame.
    pub const HIDE: u32 = 0x10;
    /// Written by the host once the block is initialised; lets a later run recognise (and reuse) it.
    pub const MAGIC: u32 = 0x14;
    /// Teleport request: host writes 1, the stub sets 2 while it works and 0 when done.
    pub const TP: u32 = 0x18;
    /// `mcCarSim*` and `mcCar*` of the car to move.
    pub const TP_SIM: u32 = 0x1C;
    pub const TP_CAR: u32 = 0x20;
    /// Our 12-float matrix (what the getter returns while frozen).
    pub const MATRIX: u32 = 0x40;
    /// Second pose buffer (same layout). The host writes the idle one, then flips `PTR`.
    pub const MATRIX_B: u32 = 0x80;
    /// Bytes we use. The request to the allocator is `SIZE + ALIGN` so the base can be aligned up.
    /// Where to move it (12 floats).
    pub const TP_MATRIX: u32 = 0xC0;
    pub const SIZE: u32 = 0xF0;
    pub const ALIGN: u32 = 16;
    pub const MAGIC_VALUE: u32 = 0x4B4C_4246; // "FBLK"
}

/// The four words of the control block that live with the stubs (offsets from `Addrs::ctl_base`).
pub mod ctl {
    /// Address of the live data block, 0 = none. Written by the host only, after it initialised the block.
    pub const BOOT: u32 = 0x00;
    /// Host: 1 = "please allocate". Stub: sets 2 while it allocates and 0 when done.
    pub const REQ: u32 = 0x04;
    /// What the allocator returned (unaligned base). Written by the stub, kept across runs for reuse.
    pub const RESULT: u32 = 0x08;
    pub const MAGIC: u32 = 0x0C;
    pub const MAGIC_VALUE: u32 = 0x3254_4346; // "FCT2" (bump when the block grows: old blocks are too small)
}

// ---- Addresses ------------------------------------------------------------------------------
#[derive(Clone, Copy, Debug)]
pub struct Addrs {
    /// Camera matrix getter. Words [0],[1] get replaced by `j cam_stub; nop`.
    pub cam_routine: u32,
    /// `lwc1 $f12, 0x88($v1)`, replaced by `jal fov_stub` while frozen.
    pub fov_instr: u32,
    pub cam_stub: u32,
    pub fov_stub: u32,
    /// `gfxFrameCounter`: bumped by the game's VBLANK interrupt handler, once per vblank.
    pub frame_counter: u32,
    // ---- the game's allocator ---------------------------------------------------------------
    /// `__builtin_new(size)`: C++ `operator new`. Takes the memory critical section, then allocates from
    /// `memMemoryAllocator::sm_Current` (or the game's `datMemoryOpNew` override). Collapsed in the dump;
    /// the address follows from its neighbours (`sub_3B14B0` ends at 0x3B14D0) and is confirmed by `alloc_site`.
    pub alloc_fn: u32,
    /// A call site of `alloc_fn` (verification only): `jal __builtin_new` + `li $a0, 0x408` in `Main_void`.
    pub alloc_site: u32,
    /// `memMemoryAllocator::sm_Current` (verification only: must hold a heap pointer, i.e. the game booted).
    pub alloc_current: u32,
    /// Start of the four `ctl` words, in the stub RAM.
    pub ctl_base: u32,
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
    // ---- teleport ----------------------------------------------------------------------------
    /// `mcCarSim::Reposition(this, const Matrix34 *)`: snaps to the ground, zeroes the velocity.
    pub reposition: u32,
    /// `sub_2DD738`, a tiny caller of `reposition` (verification only).
    pub reposition_site: u32,
    /// `phLevel::ActiveInstance`; its vtable slot +0x94 moves an object inside the level.
    pub level_ptr: u32,
    pub tp_stub: u32,
}

impl Addrs {
    pub const REMIX: Addrs = Addrs {
        cam_routine: 0x0051_5790,
        fov_instr: 0x0031_F2A4,
        cam_stub: 0x001A_0040,
        fov_stub: 0x001A_001C,
        frame_counter: 0x006F_4860,
        alloc_fn: 0x003B_14D0,
        alloc_site: 0x001A_0E60,
        alloc_current: 0x0070_E500,
        ctl_base: 0x001A_0100,
        hook_site: 0x0033_71EC,
        set_ctx: 0x0032_0848,
        rstick_str: 0x0065_1580,
        set_ctx_site: 0x0033_84F8,
        flash_a: 0x14,
        flash_b: 0x18,
        hide_stub: 0x001A_0200,
        reposition: 0x002D_D308,
        reposition_site: 0x002D_D738,
        level_ptr: 0x0061_9EEC,
        tp_stub: 0x001A_0300,
    };
}

/// Word indices inside `cam_stub_words` that the branches target.
const CAM_L_ORIG: u32 = 21;
const CAM_L_NOBLK: u32 = 23;
const CAM_L_TP: u32 = 43;
/// First word of `mcCarSim::Reposition` (`addiu $sp, -0x120`).
pub const REPOSITION_HEAD: u32 = 0x27BD_FEE0;

/// Runs instead of the first two words of the camera getter (`v0 = a0->8; v1 = v0->0x30`, then it works out the
/// matrix from `v1`).
///  * block published, flag clear  -> original path (and the camera object pointer is saved in the block);
///  * block published, flag set    -> returns `*ptr_slot` (our pose) instead;
///  * no block yet, `REQ == 1`     -> allocates the block from the game's heap, then starts over;
///  * no block yet, no request     -> original path.
pub fn cam_stub_words(a: &Addrs, orig0: u32) -> Vec<u32> {
    let hi = a.ctl_base >> 16;
    let c = |off: u32| (a.ctl_base + off) & 0xFFFF;
    debug_assert!(
        c(0) < 0x8000 && c(0xC) < 0x8000,
        "ctl words must not need lui carry adjustment"
    );
    let words = vec![
        orig0,                                   // 0  relocated first instruction
        LW_V1_0X30_V0,                           // 1  original [1]
        lui(AT, hi),                             // 2
        lw(AT, AT, c(ctl::BOOT)),                // 3  at = data block (0 = none yet)
        beq(AT, ZERO, rel(4, CAM_L_NOBLK)),      // 4
        NOP,                                     // 5
        sw(V1, AT, blk::OBJ),                    // 6  save camera object pointer
        lw(AT, AT, blk::TP),                     // 7  teleport requested?
        addiu(AT, AT, 0xFFFF),                   // 8
        beq(AT, ZERO, rel(9, CAM_L_TP)),         // 9
        NOP,                                     // 10
        lui(AT, hi),                             // 11
        lw(AT, AT, c(ctl::BOOT)),                // 12
        lw(AT, AT, blk::FLAG),                   // 13 at = flag
        beq(AT, ZERO, rel(14, CAM_L_ORIG)),      // 14 flag==0 -> original path
        NOP,                                     // 15
        lui(V0, hi),                             // 16 frozen: return the published pose buffer
        lw(V0, V0, c(ctl::BOOT)),                // 17 v0 = block
        lw(V0, V0, blk::PTR),                    // 18 v0 = *ptr_slot
        JR_RA,                                   // 19
        NOP,                                     // 20
        j(a.cam_routine + 8),                    // 21 CAM_L_ORIG: continue original at word [2]
        NOP,                                     // 22
        lui(AT, hi),                             // 23 CAM_L_NOBLK: has the host asked for a block?
        lw(AT, AT, c(ctl::REQ)),                 // 24
        addiu(AT, AT, 0xFFFF),                   // 25 at = req - 1
        bne(AT, ZERO, rel(26, CAM_L_ORIG)), // 26 req != 1 -> original path (v1 untouched until here)
        NOP,                                // 27
        addiu(SP, SP, 0xFFF0),              // 28 -- allocate: frame of 16 bytes --
        sd(RA, SP, 0),                      // 29
        sd(A0, SP, 8),                      // 30 the getter's argument, needed again after the call
        lui(AT, hi),                        // 31
        addiu(V0, ZERO, 2),                 // 32
        sw(V0, AT, c(ctl::REQ)),            // 33 req = 2: in progress, nobody asks twice
        jal(a.alloc_fn),                    // 34 __builtin_new(SIZE + ALIGN)
        addiu(A0, ZERO, blk::SIZE + blk::ALIGN), // 35 delay slot
        lui(AT, hi),                        // 36
        sw(V0, AT, c(ctl::RESULT)),         // 37 result first, then...
        sw(ZERO, AT, c(ctl::REQ)), // 38 ...req = 0 (so "req == 0 && result == 0" means "never asked")
        ld(A0, SP, 8),             // 39
        ld(RA, SP, 0),             // 40
        j(a.cam_stub),             // 41 start over, now through the plain original path
        addiu(SP, SP, 0x10),       // 42 delay slot
        j(a.tp_stub),                            // 43 CAM_L_TP: move the car, then start over
        NOP,                                     // 44
    ];
    debug_assert_eq!(words[CAM_L_ORIG as usize], j(a.cam_routine + 8));
    debug_assert_eq!(words[CAM_L_NOBLK as usize], lui(AT, hi));
    debug_assert_eq!(words[CAM_L_TP as usize], j(a.tp_stub));
    words
}

/// Index of the epilogue in `tp_stub_words`.
const TP_L_DONE: u32 = 55;

/// Reached from the camera stub when `blk::TP == 1`, so it runs on the game's own thread. Calls
/// `mcCarSim::Reposition(sim, &matrix)`, then tells the level the car moved (what
/// `aiBrain::TeleportCar` does), and jumps back to the start of the camera stub.
///
/// In game, `Reposition` left the car at the origin, so its result is overwritten with our matrix
/// (before the level is told). The call is kept for zeroing the velocity.
pub fn tp_stub_words(a: &Addrs) -> Vec<u32> {
    let hi = a.ctl_base >> 16;
    let boot = (a.ctl_base + ctl::BOOT) & 0xFFFF;
    let lvl_hi = (a.level_ptr + 0x8000) >> 16; // `lw` sign-extends its offset
    let mut words = vec![
        addiu(SP, SP, 0xFFE0),
        sd(RA, SP, 0),
        sd(A0, SP, 8),                        //  the getter's argument
        lui(AT, hi),
        lw(AT, AT, boot),
        addiu(V0, ZERO, 2),
        sw(V0, AT, blk::TP),                  //  in progress (no recursion)
        lw(A0, AT, blk::TP_SIM),
        jal(a.reposition),
        addiu(A1, AT, blk::TP_MATRIX),        //  delay slot
        lui(AT, hi),
        lw(AT, AT, boot),
        lw(V1, AT, blk::TP_CAR),
        lw(V1, V1, 0x18),                     // mcCarInstance
        lui(A0, lvl_hi),
        lw(A0, A0, a.level_ptr & 0xFFFF),
        NOP,                                  // placeholder: the `beq a0, zero, TP_L_DONE`, patched below
        NOP,
        lhu(A1, V1, 8),                       // its index in the level
        lw(V0, AT, blk::TP_SIM),
        lw(V0, V0, 0x68),
        lw(A2, V0, 0x0C),
        lw(V0, A0, 0x18),                     // vtable
        lw(V0, V0, 0x94),
        jalr(V0),
        addiu(A2, A2, 0x60),                  // delay slot: the new matrix
        lui(AT, hi),                          // TP_L_DONE
        lw(AT, AT, boot),
        sw(ZERO, AT, blk::TP),
        ld(A0, SP, 8),
        ld(RA, SP, 0),
        j(a.cam_stub),
        addiu(SP, SP, 0x20),                  // delay slot
    ];
    // v0 = the physics matrix holder; copy TP_MATRIX over its matrix at +0x60
    let mut copy = vec![
        lui(AT, hi),
        lw(AT, AT, boot),
        lw(V0, AT, blk::TP_SIM),
        lw(V0, V0, 0x68),
        lw(V0, V0, 0x0C),
    ];
    for i in 0..12 {
        copy.push(lw(V1, AT, blk::TP_MATRIX + 4 * i));
        copy.push(sw(V1, V0, 0x60 + 4 * i));
    }
    // The copy goes right after the call's delay slot, which shifts everything after it, so the
    // null-level branch's own position is computed instead of hard-coded.
    const COPY_AT: usize = 10;
    const BEQ_AT_BEFORE_COPY: usize = 16;
    let beq_at = BEQ_AT_BEFORE_COPY + copy.len();
    words.splice(COPY_AT..COPY_AT, copy);
    words[beq_at] = beq(A0, ZERO, rel(beq_at as u32, TP_L_DONE));
    debug_assert_eq!(words[TP_L_DONE as usize], lui(AT, hi));
    words
}

/// Index of the epilogue in `hide_stub_words`.
const HIDE_L_EPI: u32 = 26;

/// Runs in place of `jal UpdateCameraRotate`: calls it, then, while the freecam is on, sets "RStick" = 1 on
/// both garage flash movies (and sets it back to 0 once, right after the freecam turns off).
/// `ucr` = the original jal target. Frame is 0x20 bytes; `$a0` (the garage `this`) reaches the callee untouched.
pub fn hide_stub_words(a: &Addrs, ucr: u32) -> Vec<u32> {
    let hi = a.ctl_base >> 16;
    let boot = (a.ctl_base + ctl::BOOT) & 0xFFFF;
    let words = vec![
        addiu(SP, SP, 0xFFE0),              // 0
        sd(RA, SP, 0),                      // 1
        sd(S0, SP, 8),                      // 2
        sd(S1, SP, 0x10),                   // 3
        jal(ucr),                           // 4  original call
        or(S0, A0, ZERO),                   // 5  delay slot: s0 = this
        lui(AT, hi),                        // 6
        lw(AT, AT, boot),                   // 7  at = data block
        beq(AT, ZERO, rel(8, HIDE_L_EPI)),  // 8  no block yet -> epilogue
        NOP,                                // 9
        lw(S1, AT, blk::FLAG),              // 10 s1 = freecam on (0/1)
        lw(V1, AT, blk::HIDE),              // 11 v1 = we forced it last frame
        or(V0, S1, V1),                     // 12
        beq(V0, ZERO, rel(13, HIDE_L_EPI)), // 13 nothing to do -> epilogue
        NOP,                                // 14
        sw(S1, AT, blk::HIDE),              // 15
        lw(A0, S0, a.flash_a),              // 16
        lui(A1, a.rstick_str >> 16),        // 17
        ori(A1, A1, a.rstick_str & 0xFFFF), // 18
        jal(a.set_ctx),                     // 19
        or(A2, S1, ZERO),                   // 20 delay slot: value
        lw(A0, S0, a.flash_b),              // 21
        lui(A1, a.rstick_str >> 16),        // 22
        ori(A1, A1, a.rstick_str & 0xFFFF), // 23
        jal(a.set_ctx),                     // 24
        or(A2, S1, ZERO),                   // 25
        ld(RA, SP, 0),                      // 26 HIDE_L_EPI
        ld(S0, SP, 8),                      // 27
        ld(S1, SP, 0x10),                   // 28
        JR_RA,                              // 29
        addiu(SP, SP, 0x20),                // 30 delay slot
    ];
    debug_assert_eq!(words[HIDE_L_EPI as usize], ld(RA, SP, 0));
    words
}

/// Same words the old mod used for FOV (the block is found through `ctl::BOOT` instead of a fixed slot).
/// Only reachable while frozen, i.e. when the block exists.
pub fn fov_stub_words(a: &Addrs) -> Vec<u32> {
    vec![
        lui(T0, a.ctl_base >> 16),
        lw(T0, T0, (a.ctl_base + ctl::BOOT) & 0xFFFF),
        lw(T1, T0, blk::FOV),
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
    /// False if this build doesn't match the teleport addresses.
    can_teleport: bool,
    /// Which pose buffer `ptr_slot` currently points at (false = `matrix`, true = `matrix_b`).
    front_is_b: AtomicBool,
    /// Base of our block in the game's heap. 0 until it has been allocated, initialised and published.
    block: AtomicU32,
}

struct GarageCheck {
    orig_site: u32,
    ucr: u32,
    already: bool,
}

/// `Err(String)` inside = this build doesn't match (not fatal); the outer `Result` is a memory error.
async fn check_garage<M: Memory>(
    mem: &M,
    a: &Addrs,
) -> Result<std::result::Result<GarageCheck, String>> {
    let site = mem.read_u32(a.hook_site).await?;
    let already = site == jal(a.hide_stub);
    let orig_site = if already {
        mem.read_u32(a.hide_stub + 4 * 4).await?
    } else {
        site
    }; // our stub's own `jal ucr`
    let Some(ucr) = jal_target(orig_site) else {
        return Ok(Err(format!(
            "garage hook site {:#x} holds {site:#010x}, not a jal",
            a.hook_site
        )));
    };
    if mem.read_u32(a.rstick_str).await? != u32::from_le_bytes(*b"RSti")
        || mem.read_u32(a.rstick_str + 4).await? & 0x00FF_FFFF
            != u32::from_le_bytes([b'c', b'k', 0, 0])
    {
        return Ok(Err(format!("no \"RStick\" string at {:#x}", a.rstick_str)));
    }
    let mut found = false;
    for i in 0..4 {
        found |= mem.read_u32(a.set_ctx_site + 4 * i).await? == jal(a.set_ctx);
    }
    if !found {
        return Ok(Err(format!(
            "no call to SetContextVariable ({:#x}) near {:#x}",
            a.set_ctx, a.set_ctx_site
        )));
    }
    Ok(Ok(GarageCheck {
        orig_site,
        ucr,
        already,
    }))
}

/// Is `raw` (what the allocator returned) a block we can use? Returns its 16-byte aligned base.
fn block_base(raw: u32) -> Result<u32> {
    // Above the kernel area, and the whole request (SIZE + ALIGN bytes from `raw`) inside the 32 MB of EE RAM.
    if raw < 0x0010_0000
        || raw
            .checked_add(blk::SIZE + blk::ALIGN)
            .map_or(true, |end| end > 0x0200_0000)
    {
        return Err(format!(
            "the game's allocator returned {raw:#x}, which isn't a usable RAM address"
        )
        .into());
    }
    Ok((raw + (blk::ALIGN - 1)) & !(blk::ALIGN - 1))
}

/// Zero the block (the allocator fills new memory with a debug pattern), set its constants and publish it in
/// `ctl::BOOT`, in that order: the stubs ignore the block until `BOOT` is non-zero.
async fn init_block<M: Memory>(mem: &M, a: &Addrs, raw: u32) -> Result<u32> {
    let base = block_base(raw)?;
    // If a hook from an earlier run is live, take the block out of use first: a zeroed `PTR` would make the
    // getter return null.
    mem.write_u32(a.ctl_base + ctl::BOOT, 0).await?;
    for off in (0..blk::SIZE).step_by(8) {
        mem.write_u64(base + off, 0).await?;
    }
    mem.write_u32(base + blk::MAGIC, blk::MAGIC_VALUE).await?;
    mem.write_u32(base + blk::PTR, base + blk::MATRIX).await?;
    mem.write_u32(a.ctl_base + ctl::BOOT, base).await?;
    Ok(base)
}

impl<M: Memory> Game<M> {
    /// Verify the game, install the (inactive) hook. Safe to call again after a crash:
    /// an already-installed hook is detected and reused.
    pub async fn install(mem: M, a: Addrs) -> Result<Self> {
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
                return Err(format!(
                    "first instruction {w0:#010x} is a branch/jump; can't relocate it"
                )
                .into());
            }
            w0
        };
        if fov_word != LWC1_F12_0X88_V1 && fov_word != jal(a.fov_stub) {
            return Err(format!(
                "FOV instruction at {:#x} is {fov_word:#010x}, unexpected",
                a.fov_instr
            )
            .into());
        }

        // The allocator: `jal __builtin_new ; li $a0, 0x408` must be where the dump says (that ties `alloc_fn`
        // to a real call), and the game must have booted its heap.
        let (site, delay) = (
            mem.read_u32(a.alloc_site).await?,
            mem.read_u32(a.alloc_site + 4).await?,
        );
        if site != jal(a.alloc_fn) || delay != LI_A0_0X408 {
            return Err(format!(
                "expected `jal {:#x}` (__builtin_new) at {:#x}, found {site:#010x} {delay:#010x}. Wrong game/build?",
                a.alloc_fn, a.alloc_site
            )
            .into());
        }
        let heap = mem.read_u32(a.alloc_current).await?;
        if !(0x1000..0x0200_0000).contains(&heap) {
            return Err(format!(
                "the game's allocator isn't set up (memMemoryAllocator::sm_Current at {:#x} holds {heap:#x}). Is the game booted?",
                a.alloc_current
            )
            .into());
        }

        let cam_stub = cam_stub_words(&a, orig0);
        let fov_stub = fov_stub_words(&a);

        // Garage-menu hook (best effort: if anything doesn't match, the freecam still works, just
        // without hiding the menu, and `garage_note` says why). The call site must be a `jal` (or
        // already ours), "RStick" must be where we think, and so must `mcFlash::SetContextVariable`.
        let garage = check_garage(&mem, &a).await?;
        // Teleport (best effort, like the garage hook).
        let can_teleport = mem.read_u32(a.reposition).await? == REPOSITION_HEAD
            && mem.read_u32(a.reposition_site + 0x10).await? == jal(a.reposition);

        // A hook left by a crashed run (maybe an older version with another layout): take it out
        // while the stubs are rewritten.
        if already {
            mem.write_u64(a.cam_routine, (LW_V1_0X30_V0 as u64) << 32 | orig0 as u64)
                .await?;
        }

        // Control words: fresh ones, or the ones an earlier run left (it crashed, or it exited and kept its block).
        let c = a.ctl_base;
        let mut kept_block = 0;
        if mem.read_u32(c + ctl::MAGIC).await? == ctl::MAGIC_VALUE {
            // Make whatever is left over inactive: freecam off, no pending request.
            let boot = mem.read_u32(c + ctl::BOOT).await?;
            if boot != 0 && mem.read_u32(boot + blk::MAGIC).await? == blk::MAGIC_VALUE {
                mem.write_u32(boot + blk::FLAG, 0).await?;
            }
            if mem.read_u32(c + ctl::REQ).await? == 1 {
                mem.write_u32(c + ctl::REQ, 0).await?;
            }
            kept_block = mem.read_u32(c + ctl::RESULT).await?;
            if kept_block != 0 && block_base(kept_block).is_err() {
                mem.write_u32(c + ctl::RESULT, 0).await?; // not something our stub could have got from the allocator
                kept_block = 0;
            }
        } else {
            mem.write_u32(c + ctl::BOOT, 0).await?;
            mem.write_u32(c + ctl::REQ, 0).await?;
            mem.write_u32(c + ctl::RESULT, 0).await?;
            mem.write_u32(c + ctl::MAGIC, ctl::MAGIC_VALUE).await?;
        }
        if fov_word != LWC1_F12_0X88_V1 {
            mem.write_u32(a.fov_instr, LWC1_F12_0X88_V1).await?; // a crashed run left the FOV override on
        }

        // Write stubs while nothing can jump to them yet (a fresh install) / while the old ones do the same job.
        for (i, w) in cam_stub.iter().enumerate() {
            mem.write_u32(a.cam_stub + 4 * i as u32, *w).await?;
        }
        for (i, w) in tp_stub_words(&a).iter().enumerate() {
            mem.write_u32(a.tp_stub + 4 * i as u32, *w).await?;
        }
        for (i, w) in fov_stub.iter().enumerate() {
            mem.write_u32(a.fov_stub + 4 * i as u32, *w).await?;
        }
        if let Ok(g) = &garage {
            for (i, w) in hide_stub_words(&a, g.ucr).iter().enumerate() {
                mem.write_u32(a.hide_stub + 4 * i as u32, *w).await?;
            }
        }
        // A block from an earlier run is reused (re-initialised) instead of asking the game for another one.
        let block = if kept_block != 0 {
            init_block(&mem, &a, kept_block).await?
        } else {
            0
        };
        // Single aligned 64-bit store: `j stub ; nop`.
        mem.write_u64(a.cam_routine, (NOP as u64) << 32 | patched_head as u64)
            .await?;
        let (orig_site, garage_note) = match garage {
            Ok(g) => {
                if !g.already {
                    mem.write_u32(a.hook_site, jal(a.hide_stub)).await?;
                }
                (Some(g.orig_site), None)
            }
            Err(e) => (None, Some(e)),
        };
        Ok(Self {
            mem,
            a,
            orig0,
            orig_site,
            garage_note,
            can_teleport,
            front_is_b: AtomicBool::new(false),
            block: AtomicU32::new(block),
        })
    }

    pub fn mem(&self) -> &M {
        &self.mem
    }

    /// Where the freecam's data block lives in the game's heap, once it has been allocated.
    pub fn block_addr(&self) -> Option<u32> {
        Some(self.block.load(Ordering::Relaxed)).filter(|b| *b != 0)
    }

    /// Non-blocking. Returns the block's base once the game's allocator has handed it out and we published it;
    /// until then it asks (once) and returns 0. The request is served by the camera stub the next time the
    /// game asks for the camera, so this needs a scene that is rendering.
    async fn ensure_block(&self) -> Result<u32> {
        let b = self.block.load(Ordering::Relaxed);
        if b != 0 {
            return Ok(b);
        }
        let c = self.a.ctl_base;
        let raw = self.mem.read_u32(c + ctl::RESULT).await?;
        if raw != 0 {
            let base = init_block(&self.mem, &self.a, raw).await?;
            self.block.store(base, Ordering::Relaxed);
            return Ok(base);
        }
        // REQ is 2 while the stub is inside the allocator and the stub stores RESULT before it clears REQ, so
        // "REQ == 0 and still no RESULT" really means nobody asked yet. (One read, a write only when needed:
        // this runs every few ms and `c` is on a page with code.)
        if self.mem.read_u32(c + ctl::REQ).await? == 0
            && self.mem.read_u32(c + ctl::RESULT).await? == 0
        {
            self.mem.write_u32(c + ctl::REQ, 1).await?;
        }
        Ok(0)
    }

    /// Our block's base, checked against the published pointer: if a savestate was loaded or the game reset
    /// since, the stub RAM no longer points at it, and what is at that address now belongs to the game.
    async fn live_block(&self) -> Result<u32> {
        let b = self.block.load(Ordering::Relaxed);
        if b == 0 {
            return Err("the freecam's data block hasn't been allocated yet".into());
        }
        if self.mem.read_u32(self.a.ctl_base + ctl::BOOT).await? != b {
            return Err(
                "the freecam's block in the game's heap is gone (savestate loaded or game reset?). Reconnect.".into(),
            );
        }
        Ok(b)
    }

    /// Non-blocking: has the stub run yet? Returns the matrix the game is using right now.
    /// Mirrors the original getter: `v0 = byte[cam+0x7C] != 0 ? cam+0x40 : cam+0x10`.
    pub async fn try_read_live_matrix(&self) -> Result<Option<Matrix12>> {
        let base = self.ensure_block().await?;
        if base == 0 {
            return Ok(None);
        }
        let cam = self.mem.read_u32(base + blk::OBJ).await?;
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
    /// 1 + 6 + 1 + 1 round trips (the first checks the block is still the one the stubs use).
    pub async fn set_pose(&self, m: &Matrix12, fov: f32) -> Result<()> {
        let block = self.live_block().await?;
        let to_b = !self.front_is_b.load(Ordering::Relaxed);
        let base = block + if to_b { blk::MATRIX_B } else { blk::MATRIX };
        for i in 0..6usize {
            let v = (m[2 * i].to_bits() as u64) | ((m[2 * i + 1].to_bits() as u64) << 32);
            self.mem.write_u64(base + 8 * i as u32, v).await?;
        }
        self.mem.write_u32(block + blk::FOV, fov.to_bits()).await?;
        self.mem.write_u32(block + blk::PTR, base).await?;
        self.front_is_b.store(to_b, Ordering::Relaxed);
        Ok(())
    }

    /// Ask the game to move a car. The camera stub does it on the next camera request; follow with
    /// `teleport_pending` and, if it never runs, `cancel_teleport`.
    pub async fn teleport(&self, car: u32, m: &Matrix12) -> Result<()> {
        if !self.can_teleport {
            return Err("this game build doesn't match the teleport routine".into());
        }
        let block = self.live_block().await?;
        let plausible = |p: u32| (0x0010_0000..0x0200_0000).contains(&p) && p % 4 == 0;
        let sim = self.mem.read_u32(car + 4).await?;
        if !plausible(sim) {
            return Err("the car has no simulation object".into());
        }
        let collider = self.mem.read_u32(sim + 0x68).await?;
        if !plausible(collider) || !plausible(self.mem.read_u32(collider + 0x0C).await?) {
            return Err("the car has no physics body".into());
        }
        // The physics body sits at the car's origin plus this offset (`Reposition` adds it too).
        let mut m = *m;
        for i in 0..3 {
            let off = f32::from_bits(self.mem.read_u32(sim + 0x50 + 4 * i as u32).await?);
            if off.is_finite() && off.abs() < 10.0 {
                m[9 + i] += off;
            }
        }
        for (i, v) in m.iter().enumerate() {
            self.mem.write_u32(block + blk::TP_MATRIX + 4 * i as u32, v.to_bits()).await?;
        }
        self.mem.write_u32(block + blk::TP_SIM, sim).await?;
        self.mem.write_u32(block + blk::TP_CAR, car).await?;
        self.mem.write_u32(block + blk::TP, 1).await // last: arms the stub
    }

    pub async fn teleport_pending(&self) -> Result<bool> {
        let block = self.live_block().await?;
        Ok(self.mem.read_u32(block + blk::TP).await? != 0)
    }

    /// Drop a request the game hasn't picked up, so it can't fire later with stale pointers.
    pub async fn cancel_teleport(&self) -> Result<()> {
        let block = self.live_block().await?;
        if self.mem.read_u32(block + blk::TP).await? == 1 {
            self.mem.write_u32(block + blk::TP, 0).await?;
        }
        Ok(())
    }

    /// Call after `set_pose` so the first frame already holds valid data.
    pub async fn freeze(&self) -> Result<()> {
        let block = self.live_block().await?;
        self.mem.write_u32(block + blk::FLAG, 1).await?;
        self.mem
            .write_u32(self.a.fov_instr, jal(self.a.fov_stub))
            .await
    }

    pub async fn unfreeze(&self) -> Result<()> {
        // Only touch the block while the stubs still point at it; the FOV code goes back either way.
        let b = self.block.load(Ordering::Relaxed);
        if b != 0 && self.mem.read_u32(self.a.ctl_base + ctl::BOOT).await? == b {
            self.mem.write_u32(b + blk::FLAG, 0).await?;
        }
        self.mem.write_u32(self.a.fov_instr, LWC1_F12_0X88_V1).await
    }

    /// Put the original code back (also unfreezes) and retire the block pointer, so the stubs, which nothing
    /// jumps to any more, would ignore the block too. The block itself stays allocated (see the module docs)
    /// and `ctl::RESULT` keeps pointing at it, so the next run reuses it.
    pub async fn uninstall(&self) -> Result<()> {
        self.unfreeze().await?;
        if let Some(site) = self.orig_site {
            self.mem.write_u32(self.a.hook_site, site).await?;
        }
        self.mem
            .write_u64(
                self.a.cam_routine,
                (LW_V1_0X30_V0 as u64) << 32 | self.orig0 as u64,
            )
            .await?;
        self.mem.write_u32(self.a.ctl_base + ctl::BOOT, 0).await
    }
}

#[cfg(test)]
mod tests;
