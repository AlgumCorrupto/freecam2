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
//! Scratch RAM (0x1A0008..0x1A04C8) is the dead crt0 ENTRYPOINT code, so it is NOT zero.

use crate::camera::{plausible_matrix, Matrix12};
use crate::mem::{Memory, Result};

// ---- MIPS encoders --------------------------------------------------------------------------
pub const ZERO: u32 = 0;
pub const AT: u32 = 1;
pub const V0: u32 = 2;
pub const V1: u32 = 3;
pub const T0: u32 = 8;
pub const T1: u32 = 9;
pub const S0: u32 = 16;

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
pub const fn j(target: u32) -> u32 { (0x02 << 26) | ((target >> 2) & 0x03FF_FFFF) }
pub const fn jal(target: u32) -> u32 { (0x03 << 26) | ((target >> 2) & 0x03FF_FFFF) }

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
    pub fov_slot: u32,
    /// Stub writes `*(this+0x30)` (the camera struct) here every call.
    pub obj_slot: u32,
    /// Non-zero = return our matrix.
    pub flag_slot: u32,
}

impl Addrs {
    pub const REMIX: Addrs = Addrs {
        cam_routine: 0x0051_5790,
        fov_instr: 0x0031_F2A4,
        cam_stub: 0x001A_0040,
        fov_stub: 0x001A_001C,
        matrix: 0x001A_0150,
        fov_slot: 0x001A_0190,
        obj_slot: 0x001A_00F0,
        flag_slot: 0x001A_00F4,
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
        lui(V0, a.matrix >> 16),               // 7  frozen: return our matrix
        ori(V0, V0, a.matrix & 0xFFFF),        // 8
        JR_RA,                                 // 9
        NOP,                                   // 10
        j(a.cam_routine + 8),                  // 11 not frozen: continue original at word [2]
        NOP,                                   // 12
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
                return Err(format!("first instruction {w0:#010x} is a branch/jump; can't relocate it").into());
            }
            w0
        };
        if fov_word != LWC1_F12_0X88_V1 && fov_word != jal(a.fov_stub) {
            return Err(format!("FOV instruction at {:#x} is {fov_word:#010x}, unexpected", a.fov_instr).into());
        }

        let cam_stub = cam_stub_words(&a, orig0);
        let fov_stub = fov_stub_words(&a);

        // Make sure we start inactive, then write stubs while nothing can jump to them yet.
        mem.write_u32(a.flag_slot, 0).await?;
        mem.write_u32(a.obj_slot, 0).await?;
        for (i, w) in cam_stub.iter().enumerate() {
            mem.write_u32(a.cam_stub + 4 * i as u32, *w).await?;
        }
        for (i, w) in fov_stub.iter().enumerate() {
            mem.write_u32(a.fov_stub + 4 * i as u32, *w).await?;
        }
        if !already {
            // Single aligned 64-bit store: `j stub ; nop`.
            mem.write_u64(a.cam_routine, (NOP as u64) << 32 | patched_head as u64).await?;
        }
        Ok(Self { mem, a, orig0 })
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

    /// Our matrix + FOV. 6 + 1 round trips.
    pub async fn set_pose(&self, m: &Matrix12, fov: f32) -> Result<()> {
        for i in 0..6usize {
            let v = (m[2 * i].to_bits() as u64) | ((m[2 * i + 1].to_bits() as u64) << 32);
            self.mem.write_u64(self.a.matrix + 8 * i as u32, v).await?;
        }
        self.mem.write_u32(self.a.fov_slot, fov.to_bits()).await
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

    /// Put the original code back (also unfreezes). Stubs stay in RAM, harmless.
    pub async fn uninstall(&self) -> Result<()> {
        self.unfreeze().await?;
        self.mem
            .write_u64(self.a.cam_routine, (LW_V1_0X30_V0 as u64) << 32 | self.orig0 as u64)
            .await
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
        r
    }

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
    fn scratch_regions_sit_inside_crt0_and_do_not_overlap() {
        let a = Addrs::REMIX;
        let mut r = vec![
            (a.cam_stub, cam_stub_words(&a, 0).len() as u32 * 4),
            (a.fov_stub, fov_stub_words(&a).len() as u32 * 4),
            (a.obj_slot, 8),
            (a.matrix, 48),
            (a.fov_slot, 4),
        ];
        r.sort();
        for (s, n) in &r {
            assert!(*s >= 0x1A_0008 && s + n <= 0x1A_04C8, "{s:#x}");
        }
        for w in r.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "overlap {:?}", w);
        }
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
