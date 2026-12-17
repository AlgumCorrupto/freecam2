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

// ---- simulated RAM ----------------------------------------------------------------------------
#[derive(Default)]
struct Ram(RefCell<HashMap<u32, u32>>, RefCell<Vec<(u32, u32)>>);
impl Ram {
    fn rd(&self, a: u32) -> u32 { *self.0.borrow().get(&a).unwrap_or(&0) }
    fn wr(&self, a: u32, v: u32) {
        self.0.borrow_mut().insert(a, v);
        self.1.borrow_mut().push((a, v));
    }
    /// Every word write since the last call, in order.
    fn take_log(&self) -> Vec<(u32, u32)> { std::mem::take(&mut *self.1.borrow_mut()) }
}
impl Memory for &Ram {
    async fn read_u32(&self, a: u32) -> Result<u32> {
        assert_eq!(a % 4, 0, "u32 access must be aligned");
        Ok(self.rd(a))
    }
    async fn write_u32(&self, a: u32, v: u32) -> Result<()> {
        assert_eq!(a % 4, 0, "u32 access must be aligned");
        self.wr(a, v);
        Ok(())
    }
    async fn read_u64(&self, a: u32) -> Result<u64> {
        assert_eq!(a % 8, 0, "u64 access must be aligned for atomicity");
        Ok(self.rd(a) as u64 | (self.rd(a + 4) as u64) << 32)
    }
    async fn write_u64(&self, a: u32, v: u64) -> Result<()> {
        assert_eq!(a % 8, 0, "u64 access must be aligned for atomicity");
        self.wr(a, v as u32);
        self.wr(a + 4, (v >> 32) as u32);
        Ok(())
    }
}

// ---- a tiny MIPS interpreter: just the instructions the stubs and the relocated getter word use ----
struct Cpu {
    r: [u64; 32],
    pc: u32,
    f12: u32,
}
impl Cpu {
    fn new(pc: u32) -> Self { Cpu { r: [0; 32], pc, f12: 0 } }
    fn reg(&self, i: u32) -> u32 { self.r[i as usize] as u32 }
    fn set(&mut self, i: u32, v: u32) { self.r[i as usize] = v as i32 as i64 as u64; }
}

/// Runs until `pc` reaches one of `stops` (checked on instruction boundaries). `host(pc, cpu)` can claim a call
/// target: it is then treated as a function that did its job and returned straight to `$ra`.
fn run(ram: &Ram, cpu: &mut Cpu, stops: &[u32], host: &mut dyn FnMut(u32, &mut Cpu) -> bool) {
    let mut pending: Option<u32> = None; // branch taken, waiting for its delay slot to execute
    for _ in 0..1000 {
        if pending.is_none() {
            if stops.contains(&cpu.pc) {
                return;
            }
            if host(cpu.pc, cpu) {
                cpu.pc = cpu.r[31] as u32;
                continue;
            }
        }
        let pc = cpu.pc;
        let w = ram.rd(pc);
        let (op, rs, rt, rd) = (w >> 26, ((w >> 21) & 31) as usize, ((w >> 16) & 31) as usize, ((w >> 11) & 31) as usize);
        let imm = w & 0xFFFF;
        let simm = imm as u16 as i16 as i32;
        let ea = (cpu.r[rs] as u32).wrapping_add(simm as u32);
        let sext = |v: i32| v as i64 as u64;
        let target = pc.wrapping_add(4).wrapping_add((simm << 2) as u32);
        let mut br = None;
        match op {
            0 => match w & 0x3F {
                0x00 => assert_eq!(w, 0, "only nop is supported"),
                0x08 => br = Some(cpu.r[rs] as u32),
                0x09 => {
                    br = Some(cpu.r[rs] as u32);
                    cpu.r[rd] = (pc + 8) as u64;
                }
                0x25 => cpu.r[rd] = cpu.r[rs] | cpu.r[rt],
                f => panic!("unsupported SPECIAL {f:#x} at {pc:#x}"),
            },
            2 => br = Some((pc & 0xF000_0000) | (w & 0x03FF_FFFF) << 2),
            3 => {
                cpu.r[31] = (pc + 8) as u64;
                br = Some((pc & 0xF000_0000) | (w & 0x03FF_FFFF) << 2);
            }
            4 => {
                if cpu.r[rs] as u32 == cpu.r[rt] as u32 {
                    br = Some(target)
                }
            }
            5 => {
                if cpu.r[rs] as u32 != cpu.r[rt] as u32 {
                    br = Some(target)
                }
            }
            9 => cpu.r[rt] = sext((cpu.r[rs] as u32 as i32).wrapping_add(simm)),
            0x0D => cpu.r[rt] = cpu.r[rs] | imm as u64,
            0x0F => cpu.r[rt] = sext((imm << 16) as i32),
            0x23 => {
                assert_eq!(ea % 4, 0, "unaligned lw at {pc:#x}");
                cpu.r[rt] = sext(ram.rd(ea) as i32)
            }
            0x24 => cpu.r[rt] = ((ram.rd(ea & !3) >> (8 * (ea & 3))) & 0xFF) as u64,
            0x25 => cpu.r[rt] = ((ram.rd(ea & !3) >> (8 * (ea & 3))) & 0xFFFF) as u64,
            0x2B => {
                assert_eq!(ea % 4, 0, "unaligned sw at {pc:#x}");
                ram.wr(ea, cpu.r[rt] as u32)
            }
            0x37 => {
                assert_eq!(ea % 8, 0, "unaligned ld at {pc:#x}");
                cpu.r[rt] = ram.rd(ea) as u64 | (ram.rd(ea + 4) as u64) << 32
            }
            0x3F => {
                assert_eq!(ea % 8, 0, "unaligned sd at {pc:#x}");
                ram.wr(ea, cpu.r[rt] as u32);
                ram.wr(ea + 4, (cpu.r[rt] >> 32) as u32)
            }
            0x11 => {
                assert_eq!(rs, 4, "only mtc1");
                assert_eq!(rd, 12, "only $f12");
                cpu.f12 = cpu.r[rt] as u32
            }
            _ => panic!("unsupported opcode {op:#x} ({w:#010x}) at {pc:#x}"),
        }
        cpu.r[0] = 0;
        match pending.take() {
            Some(t) => {
                assert!(br.is_none(), "branch in a delay slot at {pc:#x}");
                cpu.pc = t;
            }
            None => {
                pending = br;
                cpu.pc = pc + 4;
            }
        }
    }
    panic!("stub didn't finish (loop?) at {:#x}", cpu.pc);
}

// ---- the world the stubs run in ---------------------------------------------------------------
const ORIG0: u32 = 0x8C82_0008; // lw $v0, 8($a0): what the real getter starts with
const RET: u32 = 0xDEAD_0000; // the getter's caller (a stop address, never executed)
const SP0: u32 = 0x01F0_0000;
const ARG: u32 = 0x0100_0000; // the getter's `a0`; *(ARG+8) = HOLDER, *(HOLDER+0x30) = CAM
const HOLDER: u32 = 0x0100_1000;
const CAM: u32 = 0x0100_2000;
const UCR: u32 = 0x0033_66E0;
const GARAGE: u32 = 0x0100_4000;
const FLASH_A: u32 = 0x0100_5000;
const FLASH_B: u32 = 0x0100_5100;
const HEAP: u32 = 0x0150_0000; // what memMemoryAllocator::sm_Current holds

const IDENT: Matrix12 = [1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 2., 3.];

fn fresh(orig0: u32) -> Ram {
    let r = Ram::default();
    let a = Addrs::REMIX;
    r.wr(a.cam_routine, orig0);
    r.wr(a.cam_routine + 4, LW_V1_0X30_V0);
    r.wr(a.fov_instr, LWC1_F12_0X88_V1);
    // garage menu: call site, "RStick", a call to SetContextVariable
    r.wr(a.hook_site, jal(UCR));
    r.wr(a.rstick_str, u32::from_le_bytes(*b"RSti"));
    r.wr(a.rstick_str + 4, u32::from_le_bytes([b'c', b'k', 0, 0]));
    r.wr(a.set_ctx_site + 4, jal(a.set_ctx));
    // the allocator: `jal __builtin_new ; li $a0, 0x408` in Main_void, and a booted heap
    r.wr(a.alloc_site, jal(a.alloc_fn));
    r.wr(a.alloc_site + 4, LI_A0_0X408);
    r.wr(a.alloc_current, HEAP);
    // teleport: the routine's first word and a caller of it
    r.wr(a.reposition, REPOSITION_HEAD);
    r.wr(a.reposition_site + 0x10, jal(a.reposition));
    // the camera object the getter works on
    r.wr(ARG + 8, HOLDER);
    r.wr(HOLDER + 0x30, CAM);
    for (i, v) in IDENT.iter().enumerate() {
        r.wr(CAM + 0x10 + 4 * i as u32, v.to_bits());
    }
    // the garage object
    r.wr(GARAGE + a.flash_a, FLASH_A);
    r.wr(GARAGE + a.flash_b, FLASH_B);
    r
}

/// What `new` leaves in memory: the game's debug fill.
fn poison(ram: &Ram, raw: u32) {
    for off in (0..blk::SIZE + blk::ALIGN).step_by(4) {
        ram.wr(raw + off, 0xCDCD_CDCD);
    }
}

/// The game calls `get_current_camera_pointer(ARG)`. `alloc_ret` is what a call to `__builtin_new` would return.
/// Returns the CPU where it stopped (RET = the getter returned, `cam_routine + 8` = it went on with the original
/// code) and the sizes `__builtin_new` was asked for.
fn call_getter(ram: &Ram, alloc_ret: u32) -> (Cpu, Vec<u32>) {
    let a = Addrs::REMIX;
    let mut cpu = Cpu::new(a.cam_routine);
    cpu.set(A0, ARG);
    cpu.set(RA, RET);
    cpu.set(SP, SP0);
    let mut sizes = vec![];
    run(ram, &mut cpu, &[RET, a.cam_routine + 8], &mut |pc, cpu| {
        if pc == a.alloc_fn {
            sizes.push(cpu.reg(A0));
            cpu.set(V0, alloc_ret);
            return true;
        }
        false
    });
    (cpu, sizes)
}

struct HideRun {
    cpu: Cpu,
    ucr_calls: usize,
    /// (flash, name, value) of every `SetContextVariable`
    ctx_calls: Vec<(u32, u32, u32)>,
}

/// The garage code reaches the patched `jal UpdateCameraRotate`.
fn call_hide(ram: &Ram) -> HideRun {
    let a = Addrs::REMIX;
    let mut cpu = Cpu::new(a.hide_stub);
    cpu.set(A0, GARAGE);
    cpu.set(RA, RET);
    cpu.set(SP, SP0);
    cpu.set(S0, 0xAAAA);
    cpu.set(S1, 0xBBBB);
    let (mut ucr_calls, mut ctx_calls) = (0, vec![]);
    run(ram, &mut cpu, &[RET], &mut |pc, cpu| {
        if pc == UCR {
            ucr_calls += 1;
            assert_eq!(cpu.reg(A0), GARAGE, "the original function must get the garage object");
            true
        } else if pc == a.set_ctx {
            ctx_calls.push((cpu.reg(A0), cpu.reg(A1), cpu.reg(A2)));
            true
        } else {
            false
        }
    });
    assert_eq!(cpu.reg(SP), SP0);
    assert_eq!((cpu.reg(S0), cpu.reg(S1)), (0xAAAA, 0xBBBB), "callee-saved registers must survive");
    HideRun { cpu, ucr_calls, ctx_calls }
}

/// Install, ask for the block and let the camera stub allocate it. Returns the game and the block base.
fn installed_with_block(ram: &Ram, raw: u32) -> (Game<&Ram>, u32) {
    let g = block_on(Game::install(ram, Addrs::REMIX)).unwrap();
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none()); // sends the request
    poison(ram, raw);
    let (_, sizes) = call_getter(ram, raw);
    assert_eq!(sizes.len(), 1);
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none()); // adopts the result
    let base = g.block_addr().expect("block published");
    (g, base)
}

// ---- tests --------------------------------------------------------------------------------------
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
fn encoders_for_the_garage_and_allocator_stubs() {
    assert_eq!(addiu(SP, SP, 0xFFE0), 0x27BD_FFE0);
    assert_eq!(addiu(SP, SP, 0x20), 0x27BD_0020);
    assert_eq!(sd(RA, SP, 0), 0xFFBF_0000);
    assert_eq!(sd(S0, SP, 8), 0xFFB0_0008);
    assert_eq!(ld(RA, SP, 0), 0xDFBF_0000);
    assert_eq!(or(S0, A0, ZERO), 0x0080_8025);
    assert_eq!(or(A2, S1, ZERO), 0x0220_3025);
    assert_eq!(jal_target(jal(0x0032_0848)), Some(0x0032_0848));
    assert_eq!(jal_target(0x8C43_0030), None);
    // the allocator stub
    assert_eq!(bne(AT, ZERO, rel(20, 15)), 0x1420_FFFA); // -6 words
    assert_eq!(addiu(AT, AT, 0xFFFF), 0x2421_FFFF);
    assert_eq!(addiu(SP, SP, 0xFFF0), 0x27BD_FFF0);
    assert_eq!(sd(A0, SP, 8), 0xFFA4_0008);
    assert_eq!(addiu(A0, ZERO, blk::SIZE + blk::ALIGN), 0x2404_0100);
    assert_eq!(jalr(V0), 0x0040_F809);
    assert_eq!(lhu(A1, V1, 8), 0x9465_0008);
    assert_eq!(jal(0x003B_14D0), 0x0C0E_C534);
    // `li $a0, 0x408` as the dump shows it in the delay slot of `jal __builtin_new`
    assert_eq!(addiu(A0, ZERO, 0x408), LI_A0_0X408);
}

#[test]
fn stub_branches_land_where_the_comments_say() {
    let a = Addrs::REMIX;
    let w = cam_stub_words(&a, 0x1234_5678);
    assert_eq!(w.len(), 45);
    assert_eq!(w[21], j(0x0051_5798)); // continues the original getter at word [2]
    assert_eq!(4 + 1 + (w[4] & 0xFFFF), CAM_L_NOBLK);
    assert_eq!(9 + 1 + (w[9] & 0xFFFF), CAM_L_TP);
    assert_eq!(14 + 1 + (w[14] & 0xFFFF), CAM_L_ORIG);
    assert_eq!((26 + 1 + (w[26] & 0xFFFF) as u16 as i16 as i32) as u32, CAM_L_ORIG);
    // frozen path returns *(block + PTR)
    assert_eq!(w[17], lw(V0, V0, 0x100));
    assert_eq!(w[18], lw(V0, V0, blk::PTR));
    assert_eq!(w[18], 0x8C42_0008);
    let t = tp_stub_words(&a);
    assert_eq!(45 + 1 + (t[45] & 0xFFFF), TP_L_DONE);
    let h = hide_stub_words(&a, UCR);
    assert_eq!(h.len(), 31);
    assert_eq!(8 + 1 + (h[8] & 0xFFFF), HIDE_L_EPI);
    assert_eq!(13 + 1 + (h[13] & 0xFFFF), HIDE_L_EPI);
    assert_eq!(h[4], jal(UCR)); // calls the original function first
    assert_eq!(h[19], jal(a.set_ctx));
    assert_eq!(h[24], jal(a.set_ctx));
}

#[test]
fn camera_stub_gets_its_block_from_the_games_allocator() {
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert_eq!(g.block_addr(), None);

    // nobody asked yet: the stub is transparent
    let (cpu, sizes) = call_getter(&ram, 0);
    assert!(sizes.is_empty());
    assert_eq!((cpu.pc, cpu.reg(V1)), (a.cam_routine + 8, CAM));

    // the host asks (once; a second look doesn't ask again)
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none());
    assert_eq!(ram.rd(a.ctl_base + ctl::REQ), 1);
    ram.wr(a.ctl_base + ctl::REQ, 1);
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none());
    assert_eq!(g.block_addr(), None, "nothing is published before the game has allocated it");

    // the game runs the stub; its allocator hands out a block that's only 8-byte aligned
    let raw = 0x0123_4568;
    poison(&ram, raw);
    let (cpu, sizes) = call_getter(&ram, raw);
    assert_eq!(sizes, vec![blk::SIZE + blk::ALIGN], "one request, with room to align");
    assert_eq!(cpu.pc, a.cam_routine + 8, "the getter carries on with the original code...");
    assert_eq!(cpu.reg(V1), CAM, "...with the right object (so `a0` came back intact)");
    assert_eq!((cpu.reg(SP), cpu.reg(RA)), (SP0, RET), "stack and return address are back");
    assert_eq!(ram.rd(a.ctl_base + ctl::RESULT), raw);
    assert_eq!(ram.rd(a.ctl_base + ctl::REQ), 0);
    assert_eq!(ram.rd(a.ctl_base + ctl::BOOT), 0, "still unpublished: the stub must not use the debug-filled block");
    let (cpu, sizes) = call_getter(&ram, 0);
    assert!(sizes.is_empty(), "never allocates twice");
    assert_eq!(cpu.pc, a.cam_routine + 8);

    // the host takes it over: zeroed, aligned, published
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none());
    let base = 0x0123_4570;
    assert_eq!(g.block_addr(), Some(base));
    assert_eq!(ram.rd(a.ctl_base + ctl::BOOT), base);
    assert_eq!(ram.rd(base + blk::MAGIC), blk::MAGIC_VALUE);
    assert_eq!(ram.rd(base + blk::PTR), base + blk::MATRIX);
    for off in (0..blk::SIZE).step_by(4) {
        if ![blk::MAGIC, blk::PTR].contains(&off) {
            assert_eq!(ram.rd(base + off), 0, "offset {off:#x} still holds the allocator's fill");
        }
    }
    assert_eq!(ram.rd(base + blk::SIZE), 0xCDCD_CDCD, "nothing is written past the block");

    // now the stub saves the camera object in the block, and reads the flag from it
    let (cpu, _) = call_getter(&ram, 0);
    assert_eq!(cpu.pc, a.cam_routine + 8);
    assert_eq!(ram.rd(base + blk::OBJ), CAM);
    assert_eq!(block_on(g.try_read_live_matrix()).unwrap().unwrap(), IDENT);

    // frozen: the getter returns our pose buffer without running the rest of the original
    let m2: Matrix12 = [1., 0., 0., 0., 1., 0., 0., 0., 1., 4., 5., 6.];
    block_on(g.set_pose(&m2, 40.0)).unwrap();
    block_on(g.freeze()).unwrap();
    let (cpu, sizes) = call_getter(&ram, 0);
    assert!(sizes.is_empty());
    assert_eq!(cpu.pc, RET);
    assert_eq!(cpu.reg(V0), base + blk::MATRIX_B);
    assert_eq!(f32::from_bits(ram.rd(cpu.reg(V0) + 36)), 4.0);
    block_on(g.unfreeze()).unwrap();
    let (cpu, _) = call_getter(&ram, 0);
    assert_eq!(cpu.pc, a.cam_routine + 8);
}

#[test]
fn hide_stub_follows_the_flag_in_the_block() {
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let g = block_on(Game::install(&ram, a)).unwrap();
    // before the block exists it just calls the original function
    let r = call_hide(&ram);
    assert_eq!((r.ucr_calls, r.ctx_calls.len()), (1, 0));
    assert_eq!(r.cpu.pc, RET);

    let (g2, base) = installed_with_block(&ram, 0x0123_4560);
    drop(g);
    let r = call_hide(&ram);
    assert_eq!((r.ucr_calls, r.ctx_calls.len()), (1, 0), "freecam off: nothing forced");

    block_on(g2.set_pose(&IDENT, 40.0)).unwrap();
    block_on(g2.freeze()).unwrap();
    for _ in 0..2 {
        let r = call_hide(&ram);
        assert_eq!(r.ucr_calls, 1);
        assert_eq!(r.ctx_calls, vec![(FLASH_A, a.rstick_str, 1), (FLASH_B, a.rstick_str, 1)]);
    }
    assert_eq!(ram.rd(base + blk::HIDE), 1);

    block_on(g2.unfreeze()).unwrap();
    let r = call_hide(&ram);
    assert_eq!(r.ctx_calls, vec![(FLASH_A, a.rstick_str, 0), (FLASH_B, a.rstick_str, 0)], "released once");
    assert_eq!(call_hide(&ram).ctx_calls.len(), 0);
}

#[test]
fn fov_stub_reads_the_fov_from_the_block() {
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let (g, _) = installed_with_block(&ram, 0x0123_4560);
    block_on(g.set_pose(&IDENT, 63.5)).unwrap();
    ram.wr(ARG + 0x48, 0x0000_0077);
    let mut cpu = Cpu::new(a.fov_stub);
    cpu.set(S0, ARG);
    cpu.set(RA, RET);
    run(&ram, &mut cpu, &[RET], &mut |_, _| false);
    assert_eq!(f32::from_bits(cpu.f12), 63.5);
    assert_eq!(cpu.reg(V0), 0x77, "the instruction after the patched one still runs");
}

#[test]
fn install_patches_once_and_unfreeze_never_touches_code_head() {
    let ram = fresh(ORIG0);
    let a = Addrs::REMIX;
    let (g, base) = installed_with_block(&ram, 0x0123_4560);
    assert_eq!(ram.rd(a.cam_routine), j(a.cam_stub));
    assert_eq!(ram.rd(a.cam_routine + 4), NOP);
    assert_eq!(ram.rd(a.cam_stub), ORIG0);
    block_on(g.set_pose(&IDENT, 40.0)).unwrap();
    block_on(g.freeze()).unwrap();
    assert_eq!(ram.rd(base + blk::FLAG), 1);
    assert_eq!(ram.rd(a.fov_instr), jal(a.fov_stub));
    block_on(g.unfreeze()).unwrap();
    assert_eq!(ram.rd(a.cam_routine), j(a.cam_stub));
    assert_eq!(ram.rd(a.fov_instr), LWC1_F12_0X88_V1);
    block_on(g.uninstall()).unwrap();
    assert_eq!(ram.rd(a.cam_routine), ORIG0);
    assert_eq!(ram.rd(a.cam_routine + 4), LW_V1_0X30_V0);
    assert_eq!(ram.rd(a.ctl_base + ctl::BOOT), 0, "the stubs are told to forget the block");
}

#[test]
fn garage_hook_is_installed_chained_to_the_original_and_removed() {
    let ram = fresh(ORIG0);
    let a = Addrs::REMIX;
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert_eq!(ram.rd(a.hook_site), jal(a.hide_stub));
    let w = hide_stub_words(&a, UCR);
    for (i, x) in w.iter().enumerate() {
        assert_eq!(ram.rd(a.hide_stub + 4 * i as u32), *x);
    }
    // reinstalling after a crash reuses the stub and keeps the real original target
    let g2 = block_on(Game::install(&ram, a)).unwrap();
    assert_eq!(ram.rd(a.hook_site), jal(a.hide_stub));
    assert_eq!(hide_stub_words(&a, UCR), w);
    block_on(g2.uninstall()).unwrap();
    assert_eq!(ram.rd(a.hook_site), jal(UCR));
    drop(g);
}

#[test]
fn garage_mismatch_is_not_fatal_and_leaves_the_game_alone() {
    let a = Addrs::REMIX;
    for which in 0..3 {
        let ram = fresh(ORIG0);
        match which {
            0 => ram.wr(a.hook_site, 0),
            1 => ram.wr(a.rstick_str, 0),
            _ => ram.wr(a.set_ctx_site + 4, 0),
        }
        let before = ram.rd(a.hook_site);
        let g = block_on(Game::install(&ram, a)).unwrap();
        assert!(g.garage_note.is_some());
        assert_eq!(ram.rd(a.hook_site), before);
        assert_eq!(ram.rd(a.cam_routine), j(a.cam_stub)); // camera hook still there
        block_on(g.uninstall()).unwrap();
        assert_eq!(ram.rd(a.hook_site), before);
    }
}

#[test]
fn refuses_wrong_build_and_branchy_first_instruction() {
    let ram = Ram::default();
    assert!(block_on(Game::install(&ram, Addrs::REMIX)).is_err());
    let ram = fresh(0x1000_0003); // b +3
    assert!(block_on(Game::install(&ram, Addrs::REMIX)).is_err());
}

#[test]
fn refuses_without_a_verified_allocator_and_patches_nothing() {
    let a = Addrs::REMIX;
    let cases: [(&str, Box<dyn Fn(&Ram)>); 4] = [
        ("call site gone", Box::new(|r| r.wr(a.alloc_site, 0))),
        ("call goes elsewhere", Box::new(|r| r.wr(a.alloc_site, jal(0x003B_1630)))),
        ("argument differs", Box::new(|r| r.wr(a.alloc_site + 4, 0x2404_0010))),
        ("heap not booted", Box::new(|r| r.wr(a.alloc_current, 0))),
    ];
    for (name, spoil) in cases {
        let ram = fresh(ORIG0);
        spoil(&ram);
        let err = block_on(Game::install(&ram, a)).err().unwrap_or_else(|| panic!("{name}: must refuse"));
        assert!(err.to_string().contains("allocator") || err.to_string().contains("__builtin_new"), "{name}: {err}");
        assert_eq!(ram.rd(a.cam_routine), ORIG0, "{name}: nothing patched");
        assert_eq!(ram.rd(a.hook_site), jal(UCR), "{name}: nothing patched");
        assert_eq!(ram.rd(a.ctl_base + ctl::MAGIC), 0, "{name}: nothing written");
    }
}

#[test]
fn next_run_reuses_the_block_instead_of_allocating_again() {
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let (g, base) = installed_with_block(&ram, 0x0123_4568);
    block_on(g.set_pose(&IDENT, 40.0)).unwrap();
    block_on(g.freeze()).unwrap();
    block_on(g.uninstall()).unwrap();
    assert_eq!(ram.rd(a.cam_routine), ORIG0);
    assert_eq!(ram.rd(a.ctl_base + ctl::RESULT), 0x0123_4568, "the allocation is remembered");

    let g2 = block_on(Game::install(&ram, a)).unwrap();
    assert_eq!(g2.block_addr(), Some(base), "adopted at install, no new request");
    assert_eq!(ram.rd(a.ctl_base + ctl::REQ), 0);
    assert_eq!(ram.rd(a.ctl_base + ctl::BOOT), base);
    assert_eq!(ram.rd(base + blk::FLAG), 0);
    let (cpu, sizes) = call_getter(&ram, 0);
    assert!(sizes.is_empty());
    assert_eq!(cpu.pc, a.cam_routine + 8);
    assert_eq!(ram.rd(base + blk::OBJ), CAM);
}

#[test]
fn reinstall_after_a_crash_resets_a_frozen_hook() {
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let (g, base) = installed_with_block(&ram, 0x0123_4560);
    block_on(g.set_pose(&IDENT, 40.0)).unwrap();
    block_on(g.freeze()).unwrap(); // the tool dies here: flag set, FOV override on, hooks in place
    drop(g);
    assert_eq!(ram.rd(base + blk::FLAG), 1);
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert_eq!(ram.rd(base + blk::FLAG), 0);
    assert_eq!(ram.rd(a.fov_instr), LWC1_F12_0X88_V1);
    assert_eq!(g.block_addr(), Some(base));
    // the camera getter works while the stub is live and unfrozen
    let (cpu, _) = call_getter(&ram, 0);
    assert_eq!(cpu.pc, a.cam_routine + 8);
    block_on(g.uninstall()).unwrap();
    assert_eq!(ram.rd(a.cam_routine), ORIG0);
}

#[test]
fn reinstall_drops_a_stale_request() {
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none()); // REQ = 1, the stub never ran
    block_on(g.uninstall()).unwrap();
    drop(g);
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert_eq!(ram.rd(a.ctl_base + ctl::REQ), 0);
    let (_, sizes) = call_getter(&ram, 0x0123_4560);
    assert!(sizes.is_empty(), "the game must not allocate before this run has asked");
    drop(g);
}

#[test]
fn a_block_that_the_stubs_no_longer_point_at_is_never_written() {
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let (g, base) = installed_with_block(&ram, 0x0123_4560);
    block_on(g.set_pose(&IDENT, 40.0)).unwrap();
    block_on(g.freeze()).unwrap();
    // a savestate from before the hook was loaded: stub RAM is back to its old content, the heap too
    ram.wr(a.ctl_base + ctl::BOOT, 0);
    ram.wr(base + blk::FLAG, 0x5555); // now someone else's data
    ram.wr(base + blk::FOV, 0x6666);
    let err = block_on(g.set_pose(&IDENT, 41.0)).unwrap_err().to_string();
    assert!(err.contains("gone"), "{err}");
    assert!(block_on(g.freeze()).is_err());
    block_on(g.unfreeze()).unwrap(); // still restores the FOV code...
    assert_eq!(ram.rd(a.fov_instr), LWC1_F12_0X88_V1);
    assert_eq!(ram.rd(base + blk::FLAG), 0x5555); // ...but leaves the block alone
    assert_eq!(ram.rd(base + blk::FOV), 0x6666);
}

#[test]
fn implausible_allocator_results_are_rejected_not_used() {
    let a = Addrs::REMIX;
    for raw in [0x0000_1000u32, 0x01FF_FFF8, 0xFFFF_FFF0] {
        let ram = fresh(ORIG0);
        let g = block_on(Game::install(&ram, a)).unwrap();
        assert!(block_on(g.try_read_live_matrix()).unwrap().is_none());
        ram.wr(a.ctl_base + ctl::RESULT, raw);
        let err = block_on(g.try_read_live_matrix()).unwrap_err().to_string();
        assert!(err.contains("isn't a usable RAM address"), "{raw:#x}: {err}");
        assert_eq!(ram.rd(a.ctl_base + ctl::BOOT), 0, "{raw:#x}: nothing published");
        assert!(g.block_addr().is_none());
    }
    // a remembered result that doesn't look like one is dropped at install
    let ram = fresh(ORIG0);
    ram.wr(a.ctl_base + ctl::MAGIC, ctl::MAGIC_VALUE);
    ram.wr(a.ctl_base + ctl::RESULT, 0x1000);
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert!(g.block_addr().is_none());
    assert_eq!(ram.rd(a.ctl_base + ctl::RESULT), 0);
}

#[test]
fn block_alignment_and_extent() {
    for raw in [0x0123_4560u32, 0x0123_4564, 0x0123_4568, 0x0123_456C, 0x0123_4570] {
        let ram = fresh(ORIG0);
        let (_, base) = installed_with_block(&ram, raw);
        assert_eq!(base % 16, 0, "{raw:#x}");
        assert!(base >= raw && base < raw + 16, "{raw:#x} -> {base:#x}");
        assert!(base + blk::SIZE <= raw + blk::SIZE + blk::ALIGN, "{raw:#x}: block ends inside the request");
        // everything the host wrote in the heap is inside [raw, raw + SIZE + ALIGN)
        let mut inside = 0;
        for (&addr, &v) in ram.0.borrow().iter() {
            // the simulated heap page; what is still the allocator's fill was not touched
            if (0x0123_0000..0x0124_0000).contains(&addr) && v != 0xCDCD_CDCD {
                assert!(addr >= raw && addr < raw + blk::SIZE + blk::ALIGN, "{raw:#x}: stray write at {addr:#x}");
                inside += 1;
            }
        }
        assert!(inside >= 3, "{raw:#x}: expected the magic, the pointer and the stub's saved object");
    }
}

#[test]
fn pose_is_double_buffered_and_the_pointer_flips_last() {
    let ram = fresh(ORIG0);
    let (g, base) = installed_with_block(&ram, 0x0123_4560);
    let rd = |x: u32| ram.rd(x);
    assert_eq!(rd(base + blk::PTR), base + blk::MATRIX);
    let m1: Matrix12 = [1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 2., 3.];
    let m2: Matrix12 = [1., 0., 0., 0., 1., 0., 0., 0., 1., 4., 5., 6.];
    block_on(g.set_pose(&m1, 40.0)).unwrap();
    assert_eq!(rd(base + blk::PTR), base + blk::MATRIX_B); // first pose goes to the idle buffer B
    assert_eq!(f32::from_bits(rd(base + blk::MATRIX_B + 36)), 1.0);
    block_on(g.set_pose(&m2, 41.0)).unwrap();
    assert_eq!(rd(base + blk::PTR), base + blk::MATRIX); // then A, while B (still holding m1) stays intact
    assert_eq!(f32::from_bits(rd(base + blk::MATRIX_B + 36)), 1.0);
    assert_eq!(f32::from_bits(rd(base + blk::MATRIX + 36)), 4.0);
    assert_eq!(f32::from_bits(rd(base + blk::FOV)), 41.0);
}

#[test]
fn teleport_runs_once_on_the_game_thread_and_then_the_getter_carries_on() {
    const CAR: u32 = 0x0140_0000;
    const SIM: u32 = 0x0140_1000;
    const INST: u32 = 0x0140_2000;
    const BODY: u32 = 0x0140_3000;
    const ICS: u32 = 0x0140_4000;
    const LEVEL: u32 = 0x0140_5000;
    const VTABLE: u32 = 0x0140_6000;
    const MOVE: u32 = 0x0044_0000;
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let (g, base) = installed_with_block(&ram, 0x0123_4560);
    ram.wr(CAR + 4, SIM);
    ram.wr(CAR + 0x18, INST);
    ram.wr(INST + 8, 0x1234_0042);
    ram.wr(SIM + 0x68, BODY);
    ram.wr(SIM + 0x54, 0.5f32.to_bits()); // centre offset
    ram.wr(BODY + 0x0C, ICS);
    ram.wr(a.level_ptr, LEVEL);
    ram.wr(LEVEL + 0x18, VTABLE);
    ram.wr(VTABLE + 0x94, MOVE);
    block_on(g.teleport(CAR, &IDENT)).unwrap();
    assert!(block_on(g.teleport_pending()).unwrap());

    let (mut moved, mut leveled) = (0, 0);
    let mut cpu = Cpu::new(a.cam_routine);
    cpu.set(A0, ARG);
    cpu.set(RA, RET);
    cpu.set(SP, SP0);
    run(&ram, &mut cpu, &[a.cam_routine + 8], &mut |pc, cpu| {
        if pc == a.reposition {
            assert_eq!((cpu.reg(A0), cpu.reg(A1)), (SIM, base + blk::TP_MATRIX));
            moved += 1;
            true
        } else if pc == MOVE {
            assert_eq!((cpu.reg(A0), cpu.reg(A1), cpu.reg(A2)), (LEVEL, 0x42, ICS + 0x60));
            leveled += 1;
            true
        } else {
            false
        }
    });
    assert_eq!((moved, leveled), (1, 1));
    let body: Vec<f32> = (0..12).map(|i| f32::from_bits(ram.rd(ICS + 0x60 + 4 * i))).collect();
    let mut want = IDENT;
    want[10] += 0.5;
    assert_eq!(body, want, "our matrix wins over whatever the game routine left");
    assert_eq!((cpu.reg(V1), cpu.reg(SP), cpu.reg(RA)), (CAM, SP0, RET));
    assert!(!block_on(g.teleport_pending()).unwrap());

    // a request the game never picks up can be withdrawn
    block_on(g.teleport(CAR, &IDENT)).unwrap();
    block_on(g.cancel_teleport()).unwrap();
    assert!(!block_on(g.teleport_pending()).unwrap());
}

#[test]
fn frame_counter_reads_the_vblank_word() {
    let ram = fresh(ORIG0);
    let a = Addrs::REMIX;
    let g = block_on(Game::install(&ram, a)).unwrap();
    ram.wr(a.frame_counter, 1234);
    assert_eq!(block_on(g.frame_counter()).unwrap(), 1234);
}

#[test]
fn live_matrix_follows_the_original_getters_flag_byte() {
    let ram = fresh(ORIG0);
    let a = Addrs::REMIX;
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none());
    let (g, base) = installed_with_block(&ram, 0x0123_4560);
    drop(g);
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert_eq!(g.block_addr(), Some(base));
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none()); // the stub hasn't saved the object yet
    ram.wr(base + blk::OBJ, CAM);
    let put = |at: u32, m: &[f32; 12]| {
        for (i, v) in m.iter().enumerate() {
            ram.wr(at + 4 * i as u32, v.to_bits());
        }
    };
    let m40: [f32; 12] = [1., 0., 0., 0., 1., 0., 0., 0., 1., 5., 6., 7.];
    let m10: [f32; 12] = [1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 2., 3.];
    put(CAM + 0x40, &m40);
    put(CAM + 0x10, &m10);
    ram.wr(CAM + 0x7C, 1);
    assert_eq!(block_on(g.try_read_live_matrix()).unwrap().unwrap(), m40);
    ram.wr(CAM + 0x7C, 0);
    assert_eq!(block_on(g.try_read_live_matrix()).unwrap().unwrap(), m10);
}

#[test]
fn stubs_sit_in_crt0_and_the_only_fixed_data_is_the_control_block() {
    let a = Addrs::REMIX;
    let mut mem = vec![
        (a.cam_stub, cam_stub_words(&a, 0).len() as u32 * 4),
        (a.fov_stub, fov_stub_words(&a).len() as u32 * 4),
        (a.hide_stub, hide_stub_words(&a, 0).len() as u32 * 4),
        (a.ctl_base, 16),
        (a.tp_stub, tp_stub_words(&a).len() as u32 * 4),
    ];
    mem.sort();
    for (s, n) in &mem {
        assert!(*s >= 0x1A_0008 && s + n <= 0x1A_04C8, "{s:#x}");
    }
    for w in mem.windows(2) {
        assert!(w[0].0 + w[0].1 <= w[1].0, "overlap {:?}", w);
    }
    assert_eq!(a.ctl_base % 8, 0);
    // every stub addresses the ctl words with `lui` + a signed 16-bit offset
    let (lo, hi) = (a.ctl_base & 0xFFFF, a.ctl_base + 16 - 1);
    assert!(lo + 16 < 0x8000 && hi >> 16 == a.ctl_base >> 16);

    // block layout: no overlaps, everything inside SIZE, pose buffers 8-aligned (the u64 writes are atomic)
    let mut fields = vec![
        (blk::OBJ, 4),
        (blk::FLAG, 4),
        (blk::PTR, 4),
        (blk::FOV, 4),
        (blk::HIDE, 4),
        (blk::MAGIC, 4),
        (blk::MATRIX, 48),
        (blk::MATRIX_B, 48),
        (blk::TP, 4),
        (blk::TP_SIM, 4),
        (blk::TP_CAR, 4),
        (blk::TP_MATRIX, 48),
    ];
    fields.sort();
    for w in fields.windows(2) {
        assert!(w[0].0 + w[0].1 <= w[1].0, "overlap {:?}", w);
    }
    let (last, n) = fields.last().unwrap();
    assert!(last + n <= blk::SIZE);
    assert_eq!(blk::MATRIX % 8, 0);
    assert_eq!(blk::MATRIX_B % 8, 0);
    assert!(blk::ALIGN >= 8 && blk::ALIGN.is_power_of_two());
    assert!(blk::SIZE + blk::ALIGN < 0x8000);
    // the allocator request fits `addiu a0, $zero, imm`
    assert!(blk::SIZE + blk::ALIGN <= 0x7FFF);
}

#[test]
fn the_block_is_published_last_and_the_pose_pointer_flips_last() {
    let a = Addrs::REMIX;
    let ram = fresh(ORIG0);
    let g = block_on(Game::install(&ram, a)).unwrap();
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none());
    let raw = 0x0123_4560;
    poison(&ram, raw);
    call_getter(&ram, raw);

    // adopting the block: the stubs must keep ignoring it until it is fully initialised
    ram.take_log();
    assert!(block_on(g.try_read_live_matrix()).unwrap().is_none());
    let log = ram.take_log();
    let base = g.block_addr().unwrap();
    let boot = a.ctl_base + ctl::BOOT;
    let boot_writes: Vec<usize> = log.iter().enumerate().filter(|(_, w)| w.0 == boot).map(|(i, _)| i).collect();
    assert_eq!(boot_writes.len(), 2, "unpublish (a no-op for a fresh block), then publish");
    assert_eq!(log[boot_writes[0]].1, 0);
    assert_eq!(log[boot_writes[1]], (boot, base));
    assert_eq!(boot_writes[1], log.len() - 1, "publishing is the last write");
    for (i, (addr, _)) in log.iter().enumerate() {
        if (base..base + blk::SIZE).contains(addr) {
            assert!(boot_writes[0] < i && i < boot_writes[1], "write to {addr:#x} outside the unpublished window");
        }
    }

    // a pose: both buffers' words and the FOV first, the pointer the stub reads last
    ram.take_log();
    block_on(g.set_pose(&IDENT, 40.0)).unwrap();
    let log = ram.take_log();
    assert_eq!(log.last().unwrap(), &(base + blk::PTR, base + blk::MATRIX_B));
    assert_eq!(log.iter().filter(|w| w.0 == base + blk::PTR).count(), 1);
}
