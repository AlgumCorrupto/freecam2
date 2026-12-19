//! Global (focus-independent) keyboard and mouse input, so the freecam can be flown while the emulator
//! has the focus, e.g. fullscreen. Windows only; elsewhere every function is a no-op and `Snapshot` stays
//! empty (the app falls back to this window's own egui input).
//!
//! * Keys: a low-level keyboard hook (on its own thread) tracks which keys are down and which were just
//!   pressed. While swallowing is on, the keys the freecam uses are not passed on to the game. A key-up is
//!   only swallowed if its key-down was, so nothing can get stuck in the other program.
//! * Mouse wheel: a low-level mouse hook; swallowed while the pointer is captured.
//! * Mouse look: while captured, the pointer is put in the middle of the screen and its distance from
//!   there is read (and the pointer re-centred) once per UI frame; the original position comes back on
//!   release.
//!
//! No extra crates: the handful of Win32 calls are declared by hand.

#![cfg_attr(not(windows), allow(dead_code))]

use eframe::egui::Key;

/// Everything read since the previous call to [`snapshot`].
#[derive(Clone)]
pub struct Snapshot {
    /// Virtual-key code -> currently held. 0x10 / 0x11 / 0x12 are Shift / Ctrl / Alt (left or right).
    pub down: [bool; 256],
    /// Virtual-key code -> went down since the previous snapshot.
    pub pressed: [bool; 256],
    /// Pointer movement in pixels since the previous snapshot (only while the pointer is captured).
    pub mouse: (f32, f32),
    /// Wheel notches since the previous snapshot (positive = away from the user), while captured.
    pub wheel: f32,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self { down: [false; 256], pressed: [false; 256], mouse: (0.0, 0.0), wheel: 0.0 }
    }
}

pub const VK_SHIFT: usize = 0x10;
pub const VK_CONTROL: usize = 0x11;
pub const VK_MENU: usize = 0x12;
pub const VK_ESCAPE: usize = 0x1B;

/// egui key -> Windows virtual-key code, for the keys egui can name and the keyboard hook can see.
pub fn vk(key: Key) -> Option<u8> {
    use Key as K;
    Some(match key {
        K::A => 0x41,
        K::B => 0x42,
        K::C => 0x43,
        K::D => 0x44,
        K::E => 0x45,
        K::F => 0x46,
        K::G => 0x47,
        K::H => 0x48,
        K::I => 0x49,
        K::J => 0x4A,
        K::K => 0x4B,
        K::L => 0x4C,
        K::M => 0x4D,
        K::N => 0x4E,
        K::O => 0x4F,
        K::P => 0x50,
        K::Q => 0x51,
        K::R => 0x52,
        K::S => 0x53,
        K::T => 0x54,
        K::U => 0x55,
        K::V => 0x56,
        K::W => 0x57,
        K::X => 0x58,
        K::Y => 0x59,
        K::Z => 0x5A,
        K::Num0 => 0x30,
        K::Num1 => 0x31,
        K::Num2 => 0x32,
        K::Num3 => 0x33,
        K::Num4 => 0x34,
        K::Num5 => 0x35,
        K::Num6 => 0x36,
        K::Num7 => 0x37,
        K::Num8 => 0x38,
        K::Num9 => 0x39,
        K::F1 => 0x70,
        K::F2 => 0x71,
        K::F3 => 0x72,
        K::F4 => 0x73,
        K::F5 => 0x74,
        K::F6 => 0x75,
        K::F7 => 0x76,
        K::F8 => 0x77,
        K::F9 => 0x78,
        K::F10 => 0x79,
        K::F11 => 0x7A,
        K::F12 => 0x7B,
        K::ArrowLeft => 0x25,
        K::ArrowUp => 0x26,
        K::ArrowRight => 0x27,
        K::ArrowDown => 0x28,
        K::Escape => 0x1B,
        K::Tab => 0x09,
        K::Backspace => 0x08,
        K::Enter => 0x0D,
        K::Space => 0x20,
        K::Insert => 0x2D,
        K::Delete => 0x2E,
        K::Home => 0x24,
        K::End => 0x23,
        K::PageUp => 0x21,
        K::PageDown => 0x22,
        K::Semicolon => 0xBA,
        K::Equals | K::Plus => 0xBB,
        K::Comma => 0xBC,
        K::Minus => 0xBD,
        K::Period => 0xBE,
        K::Slash => 0xBF,
        K::Backtick => 0xC0,
        K::OpenBracket => 0xDB,
        K::Backslash => 0xDC,
        K::CloseBracket => 0xDD,
        K::Quote => 0xDE,
        _ => return None,
    })
}

#[cfg(windows)]
mod imp {
    use super::Snapshot;
    use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::Relaxed};
    use std::sync::Once;

    const WH_KEYBOARD_LL: i32 = 13;
    const WH_MOUSE_LL: i32 = 14;
    const WM_KEYDOWN: usize = 0x0100;
    const WM_KEYUP: usize = 0x0101;
    const WM_SYSKEYDOWN: usize = 0x0104;
    const WM_SYSKEYUP: usize = 0x0105;
    const WM_MOUSEWHEEL: usize = 0x020A;
    const LLKHF_INJECTED: u32 = 0x10;
    const LLMHF_INJECTED: u32 = 0x01;
    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;

    #[repr(C)]
    #[derive(Default)]
    struct Point {
        x: i32,
        y: i32,
    }
    #[repr(C)]
    struct KbdLlHookStruct {
        vk_code: u32,
        scan_code: u32,
        flags: u32,
        time: u32,
        extra: usize,
    }
    #[repr(C)]
    struct MsLlHookStruct {
        pt: Point,
        mouse_data: u32,
        flags: u32,
        time: u32,
        extra: usize,
    }

    type HookProc = unsafe extern "system" fn(i32, usize, isize) -> isize;

    #[link(name = "user32")]
    extern "system" {
        fn SetWindowsHookExW(id: i32, hook_fn: HookProc, module: isize, thread: u32) -> isize;
        fn CallNextHookEx(hook: isize, code: i32, wparam: usize, lparam: isize) -> isize;
        fn GetMessageW(msg: *mut u8, hwnd: isize, min: u32, max: u32) -> i32;
        fn GetCursorPos(p: *mut Point) -> i32;
        fn SetCursorPos(x: i32, y: i32) -> i32;
        fn GetSystemMetrics(index: i32) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
    }

    #[allow(clippy::declare_interior_mutable_const)]
    const OFF: AtomicBool = AtomicBool::new(false);
    /// Per virtual key: held right now.
    static DOWN: [AtomicBool; 256] = [OFF; 256];
    /// Per virtual key: went down since the last snapshot.
    static PRESSED: [AtomicBool; 256] = [OFF; 256];
    /// Per virtual key: should be kept from other programs while `SWALLOW_ON`.
    static SWALLOW: [AtomicBool; 256] = [OFF; 256];
    /// Per virtual key: its current press was swallowed, so its key-up (and repeats) must be too.
    static SWALLOWED: [AtomicBool; 256] = [OFF; 256];
    static SWALLOW_ON: AtomicBool = AtomicBool::new(false);

    static CAPTURE: AtomicBool = AtomicBool::new(false);
    static WHEEL: AtomicI32 = AtomicI32::new(0);
    static CENTER_X: AtomicI32 = AtomicI32::new(0);
    static CENTER_Y: AtomicI32 = AtomicI32::new(0);
    static ORIG_X: AtomicI32 = AtomicI32::new(0);
    static ORIG_Y: AtomicI32 = AtomicI32::new(0);

    unsafe extern "system" fn kb_proc(code: i32, wparam: usize, lparam: isize) -> isize {
        if code >= 0 {
            let k = &*(lparam as *const KbdLlHookStruct);
            let down = wparam == WM_KEYDOWN || wparam == WM_SYSKEYDOWN;
            let up = wparam == WM_KEYUP || wparam == WM_SYSKEYUP;
            if (down || up) && k.flags & LLKHF_INJECTED == 0 {
                let vk = (k.vk_code & 0xFF) as usize;
                if down {
                    if !DOWN[vk].swap(true, Relaxed) {
                        PRESSED[vk].store(true, Relaxed);
                    }
                    let swallow = SWALLOWED[vk].load(Relaxed)
                        || (SWALLOW_ON.load(Relaxed) && SWALLOW[vk].load(Relaxed));
                    if swallow {
                        SWALLOWED[vk].store(true, Relaxed);
                        return 1;
                    }
                } else {
                    DOWN[vk].store(false, Relaxed);
                    if SWALLOWED[vk].swap(false, Relaxed) {
                        return 1;
                    }
                }
            }
        }
        CallNextHookEx(0, code, wparam, lparam)
    }

    unsafe extern "system" fn ms_proc(code: i32, wparam: usize, lparam: isize) -> isize {
        if code >= 0 && wparam == WM_MOUSEWHEEL && CAPTURE.load(Relaxed) {
            let m = &*(lparam as *const MsLlHookStruct);
            if m.flags & LLMHF_INJECTED == 0 {
                WHEEL.fetch_add(((m.mouse_data >> 16) as u16 as i16) as i32, Relaxed);
                return 1;
            }
        }
        CallNextHookEx(0, code, wparam, lparam)
    }

    /// Install the hooks (once). They live on a thread of their own that only pumps messages.
    pub fn start() {
        static START: Once = Once::new();
        START.call_once(|| {
            let _ = std::thread::Builder::new().name("winput".into()).spawn(|| unsafe {
                let module = GetModuleHandleW(std::ptr::null());
                SetWindowsHookExW(WH_KEYBOARD_LL, kb_proc, module, 0);
                SetWindowsHookExW(WH_MOUSE_LL, ms_proc, module, 0);
                let mut msg = [0u64; 8]; // MSG is 48 bytes on x64, 28 on x86
                while GetMessageW(msg.as_mut_ptr() as *mut u8, 0, 0, 0) > 0 {}
            });
        });
    }

    pub fn snapshot() -> Snapshot {
        let mut s = Snapshot::default();
        for i in 0..256 {
            s.down[i] = DOWN[i].load(Relaxed);
            s.pressed[i] = PRESSED[i].swap(false, Relaxed);
        }
        s.down[super::VK_SHIFT] = s.down[0xA0] || s.down[0xA1];
        s.down[super::VK_CONTROL] = s.down[0xA2] || s.down[0xA3];
        s.down[super::VK_MENU] = s.down[0xA4] || s.down[0xA5];
        s.wheel = WHEEL.swap(0, Relaxed) as f32 / 120.0;
        if CAPTURE.load(Relaxed) {
            let (cx, cy) = (CENTER_X.load(Relaxed), CENTER_Y.load(Relaxed));
            let mut p = Point::default();
            unsafe {
                if GetCursorPos(&mut p) != 0 {
                    s.mouse = ((p.x - cx) as f32, (p.y - cy) as f32);
                    SetCursorPos(cx, cy);
                }
            }
        }
        s
    }

    /// Keep `vks` (virtual-key codes) from reaching other programs while `on`.
    pub fn set_swallow(on: bool, vks: &[u8]) {
        SWALLOW_ON.store(on, Relaxed);
        for (i, slot) in SWALLOW.iter().enumerate() {
            slot.store(vks.contains(&(i as u8)), Relaxed);
        }
    }

    pub fn set_mouse_capture(on: bool) {
        unsafe {
            if on {
                if CAPTURE.load(Relaxed) {
                    return;
                }
                let mut p = Point::default();
                if GetCursorPos(&mut p) != 0 {
                    ORIG_X.store(p.x, Relaxed);
                    ORIG_Y.store(p.y, Relaxed);
                }
                let (cx, cy) = (GetSystemMetrics(SM_CXSCREEN) / 2, GetSystemMetrics(SM_CYSCREEN) / 2);
                CENTER_X.store(cx, Relaxed);
                CENTER_Y.store(cy, Relaxed);
                SetCursorPos(cx, cy);
                WHEEL.store(0, Relaxed);
                CAPTURE.store(true, Relaxed);
            } else if CAPTURE.swap(false, Relaxed) {
                SetCursorPos(ORIG_X.load(Relaxed), ORIG_Y.load(Relaxed));
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::Snapshot;

    pub fn start() {}
    pub fn snapshot() -> Snapshot {
        Snapshot::default()
    }
    pub fn set_swallow(_on: bool, _vks: &[u8]) {}
    pub fn set_mouse_capture(_on: bool) {}
}

pub use imp::{set_mouse_capture, set_swallow, snapshot, start};

/// Stop swallowing keys and give the pointer back.
pub fn release_all() {
    set_swallow(false, &[]);
    set_mouse_capture(false);
}
