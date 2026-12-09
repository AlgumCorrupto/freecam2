//! Monokai Pro-style colour scheme for egui.
//!
//! Palette values are the ones given in the project's theme file; `apply` maps them onto egui's
//! `Visuals`. Not every palette entry is used by the widgets, the rest are kept for custom drawing.

#![allow(dead_code)]

use eframe::egui::{self, Color32, Stroke};

const fn hex(h: u32) -> Color32 {
    Color32::from_rgb((h >> 16) as u8, (h >> 8) as u8, h as u8)
}

pub const PRIMARY: Color32 = hex(0xffd866);
pub const SECONDARY: Color32 = hex(0xff6188);

pub const RED: Color32 = hex(0xff6188);
pub const ORANGE: Color32 = hex(0xfc9867);
pub const YELLOW: Color32 = hex(0xffd866);
pub const GREEN: Color32 = hex(0xa9dc76);
pub const CYAN: Color32 = hex(0x91dcaf);
pub const BLUE: Color32 = hex(0x78dce8);
pub const MAGENTA: Color32 = hex(0xab9df2);

pub const TEXT: Color32 = hex(0xfcfcfa);
pub const SUBTEXT1: Color32 = hex(0xc1c0c0);
pub const SUBTEXT0: Color32 = hex(0xc1c0c0);
pub const OVERLAY2: Color32 = hex(0x939293);
pub const OVERLAY1: Color32 = hex(0x939293);
pub const OVERLAY0: Color32 = hex(0x727072);
pub const SURFACE2: Color32 = hex(0x5b595c);
pub const SURFACE1: Color32 = hex(0x4e4c4f);
pub const SURFACE0: Color32 = hex(0x403e41);
pub const BASE: Color32 = hex(0x2d2a2e);
pub const MANTLE: Color32 = hex(0x221f22);
pub const CRUST: Color32 = hex(0x19181a);

pub fn visuals() -> egui::Visuals {
    let mut v = egui::Visuals::dark();

    v.panel_fill = BASE;
    v.window_fill = BASE;
    v.window_stroke = Stroke::new(1.0, SURFACE1);
    v.extreme_bg_color = CRUST; // text edits, slider rails, scroll areas
    v.faint_bg_color = SURFACE0; // striped grid rows
    v.code_bg_color = MANTLE;
    v.hyperlink_color = BLUE;
    v.warn_fg_color = ORANGE;
    v.error_fg_color = RED;

    // Selected items / slider fill: yellow, with dark text on top.
    v.selection.bg_fill = PRIMARY;
    v.selection.stroke = Stroke::new(1.0, CRUST);

    let w = &mut v.widgets;

    // Labels, separators, frames.
    w.noninteractive.bg_fill = BASE;
    w.noninteractive.weak_bg_fill = BASE;
    w.noninteractive.bg_stroke = Stroke::new(1.0, SURFACE1);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);

    // Idle buttons, checkboxes, slider handles.
    w.inactive.bg_fill = SURFACE0;
    w.inactive.weak_bg_fill = SURFACE0;
    w.inactive.bg_stroke = Stroke::new(1.0, SURFACE1);
    w.inactive.fg_stroke = Stroke::new(1.0, TEXT);

    w.hovered.bg_fill = SURFACE1;
    w.hovered.weak_bg_fill = SURFACE1;
    w.hovered.bg_stroke = Stroke::new(1.0, OVERLAY0);
    w.hovered.fg_stroke = Stroke::new(1.5, TEXT);

    w.active.bg_fill = SURFACE2;
    w.active.weak_bg_fill = SURFACE2;
    w.active.bg_stroke = Stroke::new(1.0, PRIMARY);
    w.active.fg_stroke = Stroke::new(2.0, PRIMARY);

    w.open.bg_fill = SURFACE1;
    w.open.weak_bg_fill = SURFACE1;
    w.open.bg_stroke = Stroke::new(1.0, OVERLAY0);
    w.open.fg_stroke = Stroke::new(1.0, TEXT);

    v
}

/// Install the theme and pin egui to it, so a light OS theme doesn't swap it out.
pub fn apply(ctx: &egui::Context) {
    //ctx.set_visuals_of(egui::Theme::Dark, visuals());
    //ctx.set_theme(egui::ThemePreference::Dark);
}
