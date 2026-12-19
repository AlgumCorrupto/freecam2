//! Rebindable keys. Pure data + logic (no egui), so it is unit-testable and serde-friendly.
//!
//! A binding is stored as a name string: an egui key name such as `"W"`, `"Num1"`, `"OpenBracket"`,
//! `"ArrowUp"`, or one of the modifiers `"Shift"` / `"Ctrl"` / `"Alt"` (modifiers are only allowed for
//! `Boost`, which is a "held" action). An empty string means "unbound". `Escape` is reserved
//! (it releases the mouse and cancels rebinding).
//!
//! Turning a name into an actual egui key happens in `main.rs`.

use serde::{Deserialize, Serialize};

pub const MODIFIERS: [&str; 3] = ["Shift", "Ctrl", "Alt"];
pub const RESERVED: &str = "Escape";

pub fn is_modifier(name: &str) -> bool {
    MODIFIERS.contains(&name)
}

/// Generates the `Action` enum, the serde `Keybinds` struct (one field per action) and the lookups,
/// from a single table so the three can't drift apart.
macro_rules! actions {
    ($($variant:ident, $field:ident, $label:literal, $group:literal, $default:literal;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(usize)]
        pub enum Action { $($variant),* }

        impl Action {
            pub const ALL: &'static [Action] = &[$(Action::$variant),*];
            pub fn index(self) -> usize { self as usize }
            pub fn label(self) -> &'static str { match self { $(Action::$variant => $label),* } }
            pub fn group(self) -> &'static str { match self { $(Action::$variant => $group),* } }
        }

        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        #[serde(default)]
        pub struct Keybinds { $(pub $field: String),* }

        impl Default for Keybinds {
            fn default() -> Self { Self { $($field: $default.to_string()),* } }
        }

        impl Keybinds {
            pub fn get(&self, a: Action) -> &str { match a { $(Action::$variant => &self.$field),* } }
            pub fn get_mut(&mut self, a: Action) -> &mut String { match a { $(Action::$variant => &mut self.$field),* } }
        }
    };
}

actions! {
    Forward,           forward,             "Move forward",          "Movement", "W";
    Back,              back,                "Move backward",         "Movement", "S";
    Left,              left,                "Strafe left",           "Movement", "A";
    Right,             right,               "Strafe right",          "Movement", "D";
    Up,                up,                  "Move up",               "Movement", "R";
    Down,              down,                "Move down",             "Movement", "F";
    Boost,             boost,               "Boost (hold)",          "Movement", "Shift";
    RollLeft,          roll_left,           "Roll left",             "View",     "Q";
    RollRight,         roll_right,          "Roll right",            "View",     "E";
    ResetRoll,         reset_roll,          "Reset roll",            "View",     "O";
    FovWider,          fov_wider,           "FOV wider",             "View",     "Z";
    FovNarrower,       fov_narrower,        "FOV narrower",          "View",     "X";
    Toggle,            toggle,              "Toggle freecam",        "Modes",    "P";
    ModeFree,          mode_free,           "Free mode",             "Modes",    "Num1";
    ModeOrbit,         mode_orbit,          "Orbit mode",            "Modes",    "Num2";
    ModeRelative,      mode_relative,       "Relative mode",         "Modes",    "Num3";
    ModeTripod,        mode_tripod,         "Tripod mode",           "Modes",    "Num4";
    ToggleCompact,     toggle_compact,      "Small / full window",   "Modes",    "H";
    PrevRacer,         prev_racer,          "Previous racer",        "Racer",    "OpenBracket";
    NextRacer,         next_racer,          "Next racer",            "Racer",    "CloseBracket";
    RotateWithVehicle, rotate_with_vehicle, "Rotate with vehicle",   "Racer",    "G";
    PlaceRacer,        place_racer,         "Place racer at camera", "Racer",    "V";
}

/// Is `name` a legal binding for `action`? `key_ok` says whether a non-modifier name is a real key.
pub fn allowed(action: Action, name: &str, key_ok: &dyn Fn(&str) -> bool) -> bool {
    if name.is_empty() {
        return true;
    }
    if is_modifier(name) {
        return action == Action::Boost;
    }
    name != RESERVED && key_ok(name)
}

impl Keybinds {
    /// Bind `name` to `a`. If another action already uses `name`, the two swap, so nothing ends up
    /// double-bound. If the swap would hand a modifier to an action that can't use one, that action
    /// becomes unbound instead. Returns the action that was affected, if any.
    pub fn rebind(&mut self, a: Action, name: &str) -> Option<Action> {
        let old = self.get(a).to_string();
        let other = if name.is_empty() {
            None
        } else {
            Action::ALL.iter().copied().find(|&b| b != a && self.get(b) == name)
        };
        *self.get_mut(a) = name.to_string();
        let b = other?;
        *self.get_mut(b) = if is_modifier(&old) && b != Action::Boost { String::new() } else { old };
        Some(b)
    }

    /// Repair a loaded config: illegal or unknown names go back to the action's default, and when
    /// two actions share a binding the later one falls back to its default (or is left unbound if
    /// that is taken too).
    pub fn sanitize(&mut self, key_ok: &dyn Fn(&str) -> bool) {
        let defaults = Keybinds::default();
        for &a in Action::ALL {
            if !allowed(a, self.get(a), key_ok) {
                *self.get_mut(a) = defaults.get(a).to_string();
            }
        }
        let mut used: Vec<String> = Vec::new();
        for &a in Action::ALL {
            let cur = self.get(a).to_string();
            if cur.is_empty() {
                continue;
            }
            if used.contains(&cur) {
                let d = defaults.get(a).to_string();
                *self.get_mut(a) = if !d.is_empty() && !used.contains(&d) && !self.is_bound_elsewhere(a, &d) {
                    d
                } else {
                    String::new()
                };
            }
            let now = self.get(a).to_string();
            if !now.is_empty() {
                used.push(now);
            }
        }
    }

    fn is_bound_elsewhere(&self, a: Action, name: &str) -> bool {
        Action::ALL.iter().any(|&b| b != a && self.get(b) == name)
    }
}

/// Human-friendly label for a stored name.
pub fn pretty(name: &str) -> String {
    match name {
        "" => "—".into(),
        "OpenBracket" => "[".into(),
        "CloseBracket" => "]".into(),
        "ArrowUp" => "↑".into(),
        "ArrowDown" => "↓".into(),
        "ArrowLeft" => "←".into(),
        "ArrowRight" => "→".into(),
        n => match n.strip_prefix("Num") {
            Some(d) if d.len() == 1 && d.chars().all(|c| c.is_ascii_digit()) => d.to_string(),
            _ => n.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn any_key(_: &str) -> bool {
        true
    }

    #[test]
    fn defaults_are_unique_and_allowed() {
        let k = Keybinds::default();
        for &a in Action::ALL {
            assert!(allowed(a, k.get(a), &any_key), "{a:?}");
            let n = Action::ALL.iter().filter(|&&b| k.get(b) == k.get(a)).count();
            assert_eq!(n, 1, "{a:?} is double-bound by default");
        }
    }

    #[test]
    fn action_indices_follow_all() {
        for (i, a) in Action::ALL.iter().enumerate() {
            assert_eq!(a.index(), i);
        }
    }

    #[test]
    fn rebind_to_a_free_key() {
        let mut k = Keybinds::default();
        assert_eq!(k.rebind(Action::Forward, "T"), None);
        assert_eq!(k.get(Action::Forward), "T");
        assert_eq!(k.get(Action::Back), "S");
    }

    #[test]
    fn rebind_to_a_used_key_swaps() {
        let mut k = Keybinds::default();
        assert_eq!(k.rebind(Action::Forward, "S"), Some(Action::Back));
        assert_eq!(k.get(Action::Forward), "S");
        assert_eq!(k.get(Action::Back), "W");
    }

    #[test]
    fn swapping_a_modifier_onto_a_normal_action_unbinds_it() {
        let mut k = Keybinds::default();
        // give Boost the W key: Forward would get "Shift", which it can't use
        assert_eq!(k.rebind(Action::Boost, "W"), Some(Action::Forward));
        assert_eq!(k.get(Action::Boost), "W");
        assert_eq!(k.get(Action::Forward), "");
    }

    #[test]
    fn modifier_swap_back_to_boost_is_kept() {
        let mut k = Keybinds::default();
        k.rebind(Action::Left, "Shift"); // Left takes Shift (illegal for Left, but rebind is dumb)...
        k.sanitize(&any_key); // ...and sanitize puts it right
        assert_eq!(k.get(Action::Left), "A");
    }

    #[test]
    fn sanitize_fixes_unknown_reserved_and_duplicate_names() {
        let mut k = Keybinds::default();
        k.forward = "NotAKey".into();
        k.back = "Escape".into();
        k.left = "D".into(); // duplicates Right's default
        let ok = |n: &str| n != "NotAKey";
        k.sanitize(&ok);
        assert_eq!(k.forward, "W");
        assert_eq!(k.back, "S");
        // Left (earlier) keeps "D", Right (later) is the duplicate: falls back to its default "D",
        // which is taken, so it ends up unbound rather than double-bound
        assert_eq!(k.left, "D");
        assert_eq!(k.right, "");
        for &a in Action::ALL {
            let n = k.get(a);
            if !n.is_empty() {
                assert_eq!(Action::ALL.iter().filter(|&&b| k.get(b) == n).count(), 1);
            }
        }
    }

    #[test]
    fn unbinding_is_allowed_and_does_not_swap() {
        let mut k = Keybinds::default();
        assert_eq!(k.rebind(Action::Toggle, ""), None);
        assert_eq!(k.get(Action::Toggle), "");
    }

    #[test]
    fn pretty_names() {
        assert_eq!(pretty("Num1"), "1");
        assert_eq!(pretty("OpenBracket"), "[");
        assert_eq!(pretty("W"), "W");
        assert_eq!(pretty("Shift"), "Shift");
        assert_eq!(pretty(""), "—");
    }
}
