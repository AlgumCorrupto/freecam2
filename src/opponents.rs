//! Reads racer (player + opponent) positions by following the game's own pointers.
//! No memory scanning. Layout taken from the Remix 213.55 dump:
//!
//!   *(0x70E584)            = mcRacerManager   (mcRacerManager::sm_Instance)
//!     +0x00 + 4*i          = mcRacer*         (i < *(mgr+0x28); 0 = empty slot)
//!   *(0x61B1E0)            = mcPlayerManager; +0x28 = number of player slots
//!   racer +0x14            = mcCar*
//!   car   +0x18            = mcCarInstance*   (vtable word 0x00627630 at +0x00)
//!   inst  +0x10            = 3x4 matrix [right, up, fwd, pos]  -> pos at inst+0x34
//!
//! Racer slots 0..player_count are player seats, the rest are AI opponents (see
//! mcRacerManager::Init). The array start (+0x00) is inferred from the callers of
//! `sm_Instance` (the AddRacer body is collapsed in the dump), so every pointer is validated and
//! a mismatch simply yields an empty list instead of garbage.

use crate::camera::{plausible_matrix, Matrix12, Vec3};
use crate::mem::{Memory, Result};

pub const RACER_MGR_PTR: u32 = 0x0070_E584;
pub const PLAYER_MGR_PTR: u32 = 0x0061_B1E0;
pub const CAR_INSTANCE_VTABLE: u32 = 0x0062_7630;

const MGR_COUNT: u32 = 0x28;
const RACER_CAR: u32 = 0x14;
const CAR_INSTANCE: u32 = 0x18;
const INST_MATRIX: u32 = 0x10;
const INST_POS: u32 = INST_MATRIX + 9 * 4;
const MAX_SLOTS: u32 = 16;

fn plausible_ptr(p: u32) -> bool {
    (0x0010_0000..0x0200_0000).contains(&p) && p % 4 == 0
}

/// Pointer chain for one racer. Stable for the whole race, so it is resolved once and cached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    pub slot: u32,
    pub is_player: bool,
    pub car: u32,
    pub instance: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Racer {
    pub slot: u32,
    pub is_player: bool,
    pub pos: Vec3,
}

#[derive(Default, Debug)]
pub struct Snapshot {
    pub racers: Vec<Racer>,
    /// A cached link no longer points at a car instance: re-run `resolve`.
    pub stale: bool,
}

/// Walk the pointers (about 4 reads per racer). Empty when no race is loaded.
pub async fn resolve<M: Memory>(mem: &M) -> Result<Vec<Link>> {
    let mgr = mem.read_u32(RACER_MGR_PTR).await?;
    if !plausible_ptr(mgr) {
        return Ok(Vec::new());
    }
    let count = mem.read_u32(mgr + MGR_COUNT).await?;
    if count > MAX_SLOTS {
        return Ok(Vec::new()); // not the layout we think it is
    }
    let pm = mem.read_u32(PLAYER_MGR_PTR).await?;
    let player_slots = if plausible_ptr(pm) { mem.read_u32(pm + MGR_COUNT).await?.min(MAX_SLOTS) } else { 0 };

    let mut links: Vec<Link> = Vec::new();
    for slot in 0..count {
        let racer = mem.read_u32(mgr + 4 * slot).await?;
        if !plausible_ptr(racer) {
            continue;
        }
        let car = mem.read_u32(racer + RACER_CAR).await?;
        if !plausible_ptr(car) {
            continue;
        }
        let inst = mem.read_u32(car + CAR_INSTANCE).await?;
        if !plausible_ptr(inst) || mem.read_u32(inst).await? != CAR_INSTANCE_VTABLE {
            continue;
        }
        if links.iter().any(|l| l.instance == inst) {
            continue;
        }
        links.push(Link { slot, is_player: slot < player_slots, car, instance: inst });
    }
    Ok(links)
}

/// Current positions for resolved links: 4 reads per racer.
pub async fn positions<M: Memory>(mem: &M, links: &[Link]) -> Result<Snapshot> {
    let mut snap = Snapshot::default();
    for l in links {
        if mem.read_u32(l.instance).await? != CAR_INSTANCE_VTABLE {
            snap.stale = true;
            continue;
        }
        let x = mem.read_f32(l.instance + INST_POS).await?;
        let y = mem.read_f32(l.instance + INST_POS + 4).await?;
        let z = mem.read_f32(l.instance + INST_POS + 8).await?;
        if ![x, y, z].iter().all(|v| v.is_finite() && v.abs() < 1.0e6) {
            continue;
        }
        snap.racers.push(Racer { slot: l.slot, is_player: l.is_player, pos: Vec3::new(x, y, z) });
    }
    Ok(snap)
}

/// The car's full 3x4 matrix [right, up, forward, pos], read fresh (13 reads). The follow
/// cameras call this every frame, because the ~10 Hz `positions` poll is far too coarse to
/// ride along with a moving car and carries no orientation.
/// `None` if the instance is gone (race restarted) or the data isn't a sane matrix.
pub async fn read_matrix<M: Memory>(mem: &M, instance: u32) -> Result<Option<Matrix12>> {
    if mem.read_u32(instance).await? != CAR_INSTANCE_VTABLE {
        return Ok(None);
    }
    let mut m = [0.0f32; 12];
    for (i, v) in m.iter_mut().enumerate() {
        *v = mem.read_f32(instance + INST_MATRIX + 4 * i as u32).await?;
    }
    Ok(plausible_matrix(&m).then_some(m))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::test_support::{block_on, Ram};

    const MGR: u32 = 0x0100_0000;
    const PM: u32 = 0x0120_0000;

    fn put_car(ram: &Ram, racer: u32, car: u32, inst: u32, pos: (f32, f32, f32)) {
        ram.set(racer + RACER_CAR, car);
        ram.set(car + CAR_INSTANCE, inst);
        ram.set(inst, CAR_INSTANCE_VTABLE);
        ram.set(inst + INST_POS, pos.0.to_bits());
        ram.set(inst + INST_POS + 4, pos.1.to_bits());
        ram.set(inst + INST_POS + 8, pos.2.to_bits());
    }

    fn world() -> Ram {
        let ram = Ram::default();
        ram.set(RACER_MGR_PTR, MGR);
        ram.set(MGR + MGR_COUNT, 3);
        ram.set(PLAYER_MGR_PTR, PM);
        ram.set(PM + MGR_COUNT, 1);
        ram.set(MGR, 0x0110_0000); // slot 0: player
        ram.set(MGR + 4, 0); // slot 1: empty
        ram.set(MGR + 8, 0x0111_0000); // slot 2: AI
        put_car(&ram, 0x0110_0000, 0x0130_0000, 0x0140_0000, (1.0, 2.0, 3.0));
        put_car(&ram, 0x0111_0000, 0x0131_0000, 0x0141_0000, (-10.0, 0.5, 99.0));
        ram
    }

    #[test]
    fn finds_player_and_ai_through_pointers() {
        let ram = world();
        let links = block_on(resolve(&&ram)).unwrap();
        assert_eq!(links.len(), 2);
        assert!(links[0].is_player && links[0].slot == 0);
        assert!(!links[1].is_player && links[1].slot == 2);
        let snap = block_on(positions(&&ram, &links)).unwrap();
        assert!(!snap.stale);
        assert_eq!(snap.racers[0].pos, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(snap.racers[1].pos, Vec3::new(-10.0, 0.5, 99.0));
    }

    #[test]
    fn positions_follow_the_cars_without_resolving_again() {
        let ram = world();
        let links = block_on(resolve(&&ram)).unwrap();
        ram.set(0x0141_0000 + INST_POS, 55.0f32.to_bits());
        let snap = block_on(positions(&&ram, &links)).unwrap();
        assert_eq!(snap.racers[1].pos.x, 55.0);
    }

    #[test]
    fn no_race_loaded_gives_an_empty_list() {
        let ram = Ram::default();
        assert!(block_on(resolve(&&ram)).unwrap().is_empty());
    }

    #[test]
    fn absurd_slot_count_is_rejected() {
        let ram = world();
        ram.set(MGR + MGR_COUNT, 5000);
        assert!(block_on(resolve(&&ram)).unwrap().is_empty());
    }

    #[test]
    fn freed_car_marks_the_snapshot_stale() {
        let ram = world();
        let links = block_on(resolve(&&ram)).unwrap();
        ram.set(0x0141_0000, 0); // race restarted, object gone
        let snap = block_on(positions(&&ram, &links)).unwrap();
        assert!(snap.stale);
        assert_eq!(snap.racers.len(), 1);
    }

    #[test]
    fn read_matrix_returns_all_twelve_floats() {
        let ram = world();
        let want: Matrix12 = [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, -10.0, 0.5, 99.0];
        for (i, v) in want.iter().enumerate() {
            ram.set(0x0141_0000 + INST_MATRIX + 4 * i as u32, v.to_bits());
        }
        let got = block_on(read_matrix(&&ram, 0x0141_0000)).unwrap();
        assert_eq!(got, Some(want));
    }

    #[test]
    fn read_matrix_rejects_freed_or_garbage_cars() {
        let ram = world();
        // world() only fills in positions, so the rotation rows are zero: not a sane matrix
        assert_eq!(block_on(read_matrix(&&ram, 0x0141_0000)).unwrap(), None);
        ram.set(0x0141_0000, 0); // vtable gone: race restarted
        assert_eq!(block_on(read_matrix(&&ram, 0x0141_0000)).unwrap(), None);
    }
}
