//! Factory preset bank: 128 programs (0..127) spanning all 16 GPU engines.
//!
//! Selectable via MIDI Program Change (0xC0) and IPC `SelectPreset`. Each
//! preset pins an engine + a full `InstrumentParams` set built from
//! `InstrumentParams::default()` with per-preset deviations only — the
//! param blocks are documented in `gpu_types.rs` (the four post-brief
//! engines reuse existing blocks: PipeOrgan->organ, TechnoVa->rhodes,
//! TechnoFm->mallet, RockGuitar->guitar).
//!
//! Section map (program ranges are load-bearing — unit tests pin them):
//!   0..11   Acoustic Pianos          (Piano)
//!   12..23  Electric Keys & Harp     (Rhodes 12-17, Harp 18-23)
//!   24..35  Hammond & Combo Organs   (Organ)
//!   36..47  Church & Pipe Organs     (PipeOrgan; reverb_mix 0.45..0.68,
//!                                     reverb_decay 0.85..0.93)
//!   48..59  Clean & Blues Guitars    (ElectricGuitar)
//!   60..71  Rock & Crunch Guitars    (RockGuitar; ir_mix 0.78..0.90,
//!                                     reverb_mix 0.14..0.28)
//!   72..83  Bowed Strings            (BowedStrings)
//!   84..95  Brass & Woodwinds        (Brass 84-88, Clarinet 89-91,
//!                                     Flute 92-95)
//!   96..107 Mallets & Percussion     (Mallet 96-98/103-104/106-107,
//!                                     Timpani 100-101/105, Glock 99/102)
//!   108..119 Techno VA Synths        (TechnoVa; ir_mix 0.0 — dry/punchy)
//!   120..127 Techno FM & Bass        (TechnoFm; ir_mix 0.0)

use serde::{Deserialize, Serialize};

use crate::gpu_types::{InstrumentKind, InstrumentParams};

/// Bank entry metadata for IPC snapshots / web UI program lists.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetInfo {
    pub program: u8,
    pub name: String,
    pub category: String,
    pub engine: InstrumentKind,
}

/// Full factory preset: metadata + the exact params to load on selection.
#[derive(Clone, Debug)]
pub struct Preset {
    pub program: u8,
    pub name: &'static str,
    pub category: &'static str,
    pub engine: InstrumentKind,
    pub params: InstrumentParams,
}

/// Metadata view of the whole bank (populated into `FullSynthState.presets`
/// at server startup).
pub fn preset_infos() -> Vec<PresetInfo> {
    factory_bank()
        .iter()
        .map(|p| PresetInfo {
            program: p.program,
            name: p.name.to_string(),
            category: p.category.to_string(),
            engine: p.engine,
        })
        .collect()
}

/// Build one preset from defaults + deviations.
fn mk(
    program: u8,
    name: &'static str,
    category: &'static str,
    engine: InstrumentKind,
    tweak: impl FnOnce(&mut InstrumentParams),
) -> Preset {
    let mut params = InstrumentParams::default();
    tweak(&mut params);
    Preset { program, name, category, engine, params }
}

/// The 128-program factory bank. Programs are sequential 0..127.
pub fn factory_bank() -> Vec<Preset> {
    let mut bank = Vec::with_capacity(128);
    bank.extend(acoustic_pianos());
    bank.extend(keys_harp());
    bank.extend(hammond_organs());
    bank.extend(pipe_organs());
    bank.extend(clean_guitars());
    bank.extend(rock_guitars());
    bank.extend(bowed_strings());
    bank.extend(brass_woodwinds());
    bank.extend(mallets_percussion());
    bank.extend(techno_va());
    bank.extend(techno_fm());
    bank
}

const CAT_PIANOS: &str = "Acoustic Pianos";
const CAT_KEYS_HARP: &str = "Electric Keys & Harp";
const CAT_HAMMOND: &str = "Hammond & Combo Organs";
const CAT_PIPE_ORGANS: &str = "Church & Pipe Organs";
const CAT_CLEAN_GUITARS: &str = "Clean & Blues Guitars";
const CAT_ROCK_GUITARS: &str = "Rock & Crunch Guitars";
const CAT_BOWED: &str = "Bowed Strings";
const CAT_BRASS_WINDS: &str = "Brass & Woodwinds";
const CAT_MALLETS: &str = "Mallets & Percussion";
const CAT_TECHNO_VA: &str = "Techno VA Synths";
const CAT_TECHNO_FM: &str = "Techno FM & Bass";

fn acoustic_pianos() -> Vec<Preset> {
    vec![
        mk(0, "Grand Piano", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.ir_mix = 0.75;
            p.reverb_mix = 0.25;
            p.reverb_decay = 0.80;
            p.reverb_damping = 0.30;
        }),
        mk(1, "Bright Concert Grand", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.80;
            p.piano_string_damping = 0.20;
            p.piano_detune_cents = 1.6;
            p.piano_stiffness = 0.32;
            p.ir_mix = 0.78;
            p.reverb_mix = 0.28;
            p.reverb_decay = 0.82;
            p.reverb_damping = 0.28;
        }),
        mk(2, "Warm Upright", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.45;
            p.piano_string_damping = 0.40;
            p.piano_detune_cents = 1.0;
            p.piano_stiffness = 0.22;
            p.ir_mix = 0.65;
            p.reverb_mix = 0.32;
            p.reverb_decay = 0.75;
            p.reverb_damping = 0.35;
        }),
        mk(3, "Felt Piano", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.20;
            p.piano_string_damping = 0.55;
            p.piano_detune_cents = 0.8;
            p.piano_stiffness = 0.18;
            p.ir_mix = 0.55;
            p.reverb_mix = 0.38;
            p.reverb_decay = 0.85;
            p.reverb_damping = 0.40;
        }),
        mk(4, "Prepared Piano", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.30;
            p.piano_string_damping = 0.35;
            p.piano_detune_cents = 2.4;
            p.piano_stiffness = 0.36;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.42;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.35;
        }),
        mk(5, "Muted Practice Grand", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.35;
            p.piano_string_damping = 0.60;
            p.piano_detune_cents = 0.9;
            p.piano_stiffness = 0.20;
            p.ir_mix = 0.50;
            p.reverb_mix = 0.22;
            p.reverb_decay = 0.70;
            p.reverb_damping = 0.30;
        }),
        mk(6, "Roaring Fortissimo", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.90;
            p.piano_string_damping = 0.18;
            p.piano_detune_cents = 1.8;
            p.piano_stiffness = 0.34;
            p.ir_mix = 0.80;
            p.reverb_mix = 0.26;
            p.reverb_decay = 0.85;
            p.reverb_damping = 0.25;
        }),
        mk(7, "Debussy Shimmer", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.55;
            p.piano_string_damping = 0.18;
            p.piano_detune_cents = 2.6;
            p.piano_stiffness = 0.30;
            p.ir_mix = 0.72;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.30;
        }),
        mk(8, "Cinema Grand", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.60;
            p.piano_string_damping = 0.28;
            p.piano_detune_cents = 1.5;
            p.piano_stiffness = 0.26;
            p.ir_mix = 0.85;
            p.reverb_mix = 0.35;
            p.reverb_decay = 0.90;
            p.reverb_damping = 0.32;
        }),
        mk(9, "Honky-Tonk Upright", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.75;
            p.piano_string_damping = 0.45;
            p.piano_detune_cents = 2.0;
            p.piano_stiffness = 0.20;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.72;
            p.reverb_damping = 0.38;
        }),
        mk(10, "Toy Grand", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.90;
            p.piano_string_damping = 0.12;
            p.piano_detune_cents = 1.0;
            p.piano_stiffness = 0.42;
            p.ir_mix = 0.55;
            p.reverb_mix = 0.20;
            p.reverb_decay = 0.70;
            p.reverb_damping = 0.25;
        }),
        mk(11, "Ambient Piano Tail", CAT_PIANOS, InstrumentKind::Piano, |p| {
            p.piano_hammer_hardness = 0.40;
            p.piano_string_damping = 0.30;
            p.piano_detune_cents = 1.2;
            p.piano_stiffness = 0.24;
            p.ir_mix = 0.68;
            p.reverb_mix = 0.55;
            p.reverb_decay = 0.92;
            p.reverb_damping = 0.35;
        }),
    ]
}

fn keys_harp() -> Vec<Preset> {
    vec![
        mk(12, "Classic Rhodes", CAT_KEYS_HARP, InstrumentKind::Rhodes, |p| {
            p.ir_mix = 0.60;
            p.reverb_mix = 0.28;
            p.reverb_decay = 0.78;
            p.reverb_damping = 0.35;
        }),
        mk(13, "Pulse Rhodes", CAT_KEYS_HARP, InstrumentKind::Rhodes, |p| {
            p.rhodes_tremolo = 0.65;
            p.rhodes_tone = 0.50;
            p.rhodes_decay = 0.60;
            p.rhodes_buzz = 0.30;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.80;
            p.reverb_damping = 0.35;
        }),
        mk(14, "Wurly Bark", CAT_KEYS_HARP, InstrumentKind::Rhodes, |p| {
            p.rhodes_buzz = 0.55;
            p.rhodes_tone = 0.60;
            p.rhodes_decay = 0.50;
            p.rhodes_tremolo = 0.20;
            p.ir_mix = 0.62;
            p.reverb_mix = 0.26;
            p.reverb_decay = 0.75;
            p.reverb_damping = 0.38;
        }),
        mk(15, "Chime Rhodes", CAT_KEYS_HARP, InstrumentKind::Rhodes, |p| {
            p.rhodes_tone = 0.72;
            p.rhodes_decay = 0.80;
            p.rhodes_buzz = 0.18;
            p.rhodes_tremolo = 0.35;
            p.ir_mix = 0.65;
            p.reverb_mix = 0.34;
            p.reverb_decay = 0.85;
            p.reverb_damping = 0.30;
        }),
        mk(16, "Ballad Rhodes", CAT_KEYS_HARP, InstrumentKind::Rhodes, |p| {
            p.rhodes_decay = 0.88;
            p.rhodes_tone = 0.35;
            p.rhodes_buzz = 0.15;
            p.rhodes_tremolo = 0.25;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.32;
        }),
        mk(17, "Tine Pluck", CAT_KEYS_HARP, InstrumentKind::Rhodes, |p| {
            p.rhodes_buzz = 0.62;
            p.rhodes_tone = 0.55;
            p.rhodes_decay = 0.35;
            p.rhodes_tremolo = 0.15;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.24;
            p.reverb_decay = 0.72;
            p.reverb_damping = 0.40;
        }),
        mk(18, "Celtic Harp", CAT_KEYS_HARP, InstrumentKind::Harp, |p| {
            p.harp_pluck_pos = 0.20;
            p.harp_string_damp = 0.18;
            p.harp_body_mix = 0.60;
            p.harp_brightness = 0.45;
            p.ir_mix = 0.65;
            p.reverb_mix = 0.38;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.30;
        }),
        mk(19, "Concert Harp", CAT_KEYS_HARP, InstrumentKind::Harp, |p| {
            p.harp_pluck_pos = 0.22;
            p.harp_string_damp = 0.15;
            p.harp_body_mix = 0.55;
            p.harp_brightness = 0.40;
            p.ir_mix = 0.68;
            p.reverb_mix = 0.35;
            p.reverb_decay = 0.85;
            p.reverb_damping = 0.30;
        }),
        mk(20, "Bright Harp", CAT_KEYS_HARP, InstrumentKind::Harp, |p| {
            p.harp_brightness = 0.70;
            p.harp_pluck_pos = 0.16;
            p.harp_string_damp = 0.18;
            p.harp_body_mix = 0.50;
            p.ir_mix = 0.70;
            p.reverb_mix = 0.32;
            p.reverb_decay = 0.84;
            p.reverb_damping = 0.28;
        }),
        mk(21, "Bass Harp", CAT_KEYS_HARP, InstrumentKind::Harp, |p| {
            p.harp_pluck_pos = 0.38;
            p.harp_string_damp = 0.28;
            p.harp_body_mix = 0.65;
            p.harp_brightness = 0.30;
            p.ir_mix = 0.62;
            p.reverb_mix = 0.36;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.32;
        }),
        mk(22, "Ethereal Harp", CAT_KEYS_HARP, InstrumentKind::Harp, |p| {
            p.harp_body_mix = 0.72;
            p.harp_brightness = 0.55;
            p.harp_string_damp = 0.12;
            p.harp_pluck_pos = 0.24;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.52;
            p.reverb_decay = 0.92;
            p.reverb_damping = 0.30;
        }),
        mk(23, "Glass Harp", CAT_KEYS_HARP, InstrumentKind::Harp, |p| {
            p.harp_brightness = 0.82;
            p.harp_pluck_pos = 0.12;
            p.harp_string_damp = 0.10;
            p.harp_body_mix = 0.45;
            p.ir_mix = 0.66;
            p.reverb_mix = 0.42;
            p.reverb_decay = 0.90;
            p.reverb_damping = 0.26;
        }),
    ]
}

fn hammond_organs() -> Vec<Preset> {
    vec![
        mk(24, "Jazz Combo Organ", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.80, 0.50, 0.90, 0.60];
            p.organ_drawbars_b = [0.30, 0.40, 0.20, 0.10];
            p.organ_drawbar_9 = 0.20;
            p.organ_percussion = 0.30;
            p.organ_leslie_speed = 0.15;
            p.organ_leslie_mix = 0.70;
            p.ir_mix = 0.45;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.75;
            p.reverb_damping = 0.35;
        }),
        mk(25, "Gospel Organ", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [1.00, 0.70, 1.00, 0.80];
            p.organ_drawbars_b = [0.50, 0.60, 0.30, 0.20];
            p.organ_drawbar_9 = 0.35;
            p.organ_percussion = 0.80;
            p.organ_leslie_speed = 0.70;
            p.organ_leslie_mix = 0.85;
            p.ir_mix = 0.50;
            p.reverb_mix = 0.35;
            p.reverb_decay = 0.80;
            p.reverb_damping = 0.32;
        }),
        mk(26, "Leslie Fast Trem", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.90, 0.60, 1.00, 0.70];
            p.organ_drawbars_b = [0.40, 0.50, 0.25, 0.15];
            p.organ_drawbar_9 = 0.30;
            p.organ_percussion = 0.40;
            p.organ_leslie_speed = 0.95;
            p.organ_leslie_mix = 0.90;
            p.ir_mix = 0.45;
            p.reverb_mix = 0.32;
            p.reverb_decay = 0.78;
            p.reverb_damping = 0.34;
        }),
        mk(27, "Blues Shuffle Organ", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.85, 0.55, 0.95, 0.65];
            p.organ_drawbars_b = [0.35, 0.45, 0.20, 0.15];
            p.organ_drawbar_9 = 0.25;
            p.organ_percussion = 0.60;
            p.organ_leslie_speed = 0.35;
            p.organ_leslie_mix = 0.60;
            p.ir_mix = 0.48;
            p.reverb_mix = 0.28;
            p.reverb_decay = 0.74;
            p.reverb_damping = 0.36;
        }),
        mk(28, "Full Drawbar Stack", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [1.00, 0.80, 1.00, 0.90];
            p.organ_drawbars_b = [0.60, 0.70, 0.40, 0.30];
            p.organ_drawbar_9 = 0.50;
            p.organ_percussion = 0.50;
            p.organ_leslie_speed = 0.25;
            p.organ_leslie_mix = 0.75;
            p.ir_mix = 0.52;
            p.reverb_mix = 0.33;
            p.reverb_decay = 0.79;
            p.reverb_damping = 0.33;
        }),
        mk(29, "Transistor Combo", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.70, 0.40, 0.85, 0.60];
            p.organ_drawbars_b = [0.30, 0.40, 0.15, 0.10];
            p.organ_drawbar_9 = 0.20;
            p.organ_percussion = 0.35;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.40;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.76;
            p.reverb_damping = 0.38;
        }),
        mk(30, "Continental Top", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.60, 0.35, 0.80, 0.70];
            p.organ_drawbars_b = [0.40, 0.50, 0.25, 0.20];
            p.organ_drawbar_9 = 0.30;
            p.organ_percussion = 0.45;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.42;
            p.reverb_mix = 0.32;
            p.reverb_decay = 0.78;
            p.reverb_damping = 0.36;
        }),
        mk(31, "Percussive Pop Organ", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.90, 0.60, 1.00, 0.75];
            p.organ_drawbars_b = [0.45, 0.55, 0.30, 0.20];
            p.organ_drawbar_9 = 0.40;
            p.organ_percussion = 0.90;
            p.organ_leslie_speed = 0.30;
            p.organ_leslie_mix = 0.65;
            p.ir_mix = 0.46;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.77;
            p.reverb_damping = 0.34;
        }),
        mk(32, "Ballad Organ", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.80, 0.50, 0.90, 0.55];
            p.organ_drawbars_b = [0.30, 0.40, 0.20, 0.12];
            p.organ_drawbar_9 = 0.18;
            p.organ_percussion = 0.20;
            p.organ_leslie_speed = 0.05;
            p.organ_leslie_mix = 0.55;
            p.ir_mix = 0.44;
            p.reverb_mix = 0.38;
            p.reverb_decay = 0.84;
            p.reverb_damping = 0.32;
        }),
        mk(33, "Swamp Organ", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.90, 0.65, 0.95, 0.60];
            p.organ_drawbars_b = [0.40, 0.50, 0.25, 0.18];
            p.organ_drawbar_9 = 0.28;
            p.organ_percussion = 0.65;
            p.organ_leslie_speed = 0.25;
            p.organ_leslie_mix = 0.60;
            p.ir_mix = 0.50;
            p.reverb_mix = 0.34;
            p.reverb_decay = 0.80;
            p.reverb_damping = 0.38;
        }),
        mk(34, "Organ Trio Growl", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [0.95, 0.70, 1.00, 0.80];
            p.organ_drawbars_b = [0.50, 0.60, 0.35, 0.25];
            p.organ_drawbar_9 = 0.45;
            p.organ_percussion = 0.70;
            p.organ_leslie_speed = 0.50;
            p.organ_leslie_mix = 0.80;
            p.ir_mix = 0.52;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.76;
            p.reverb_damping = 0.36;
        }),
        mk(35, "Drawbar Bass Combo", CAT_HAMMOND, InstrumentKind::Organ, |p| {
            p.organ_drawbars_a = [1.00, 0.30, 0.60, 0.20];
            p.organ_drawbars_b = [0.10, 0.10, 0.05, 0.05];
            p.organ_drawbar_9 = 0.05;
            p.organ_percussion = 0.20;
            p.organ_leslie_speed = 0.10;
            p.organ_leslie_mix = 0.50;
            p.ir_mix = 0.42;
            p.reverb_mix = 0.28;
            p.reverb_decay = 0.74;
            p.reverb_damping = 0.36;
        }),
    ]
}

fn pipe_organs() -> Vec<Preset> {
    vec![
        mk(36, "Cathedral Principal", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [1.00, 0.80, 1.00, 0.90];
            p.organ_drawbars_b = [0.70, 0.80, 0.50, 0.40];
            p.organ_drawbar_9 = 0.35;
            p.organ_percussion = 0.40;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.35;
            p.reverb_mix = 0.60;
            p.reverb_decay = 0.92;
            p.reverb_damping = 0.30;
        }),
        mk(37, "Chapel Flute Choir", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [0.90, 0.60, 1.00, 0.50];
            p.organ_drawbars_b = [0.40, 0.50, 0.20, 0.10];
            p.organ_drawbar_9 = 0.15;
            p.organ_percussion = 0.25;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.32;
            p.reverb_mix = 0.55;
            p.reverb_decay = 0.90;
            p.reverb_damping = 0.28;
        }),
        mk(38, "Baroque Plenum", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [1.00, 0.90, 1.00, 0.90];
            p.organ_drawbars_b = [0.80, 0.85, 0.60, 0.50];
            p.organ_drawbar_9 = 0.50;
            p.organ_percussion = 0.30;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.36;
            p.reverb_mix = 0.58;
            p.reverb_decay = 0.91;
            p.reverb_damping = 0.30;
        }),
        mk(39, "Vocal Reed 8", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [0.70, 0.50, 1.00, 0.70];
            p.organ_drawbars_b = [0.50, 0.55, 0.35, 0.25];
            p.organ_drawbar_9 = 0.30;
            p.organ_percussion = 0.50;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.34;
            p.reverb_mix = 0.52;
            p.reverb_decay = 0.89;
            p.reverb_damping = 0.30;
        }),
        mk(40, "Tuba Mirum", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [1.00, 0.40, 0.80, 0.30];
            p.organ_drawbars_b = [0.20, 0.20, 0.10, 0.10];
            p.organ_drawbar_9 = 0.10;
            p.organ_percussion = 0.35;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.38;
            p.reverb_mix = 0.62;
            p.reverb_decay = 0.93;
            p.reverb_damping = 0.32;
        }),
        mk(41, "Soft Revelation", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [0.80, 0.60, 0.90, 0.60];
            p.organ_drawbars_b = [0.50, 0.55, 0.30, 0.20];
            p.organ_drawbar_9 = 0.20;
            p.organ_percussion = 0.20;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.30;
            p.reverb_mix = 0.50;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.26;
        }),
        mk(42, "Grand Echo Plenum", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [1.00, 0.85, 1.00, 0.85];
            p.organ_drawbars_b = [0.75, 0.80, 0.55, 0.45];
            p.organ_drawbar_9 = 0.45;
            p.organ_percussion = 0.30;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.40;
            p.reverb_mix = 0.68;
            p.reverb_decay = 0.93;
            p.reverb_damping = 0.30;
        }),
        mk(43, "Mistral Swell", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [0.85, 0.70, 0.95, 0.75];
            p.organ_drawbars_b = [0.60, 0.65, 0.40, 0.30];
            p.organ_drawbar_9 = 0.25;
            p.organ_percussion = 0.35;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.33;
            p.reverb_mix = 0.56;
            p.reverb_decay = 0.90;
            p.reverb_damping = 0.28;
        }),
        mk(44, "Abbey Daybreak", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [0.75, 0.55, 0.90, 0.60];
            p.organ_drawbars_b = [0.45, 0.50, 0.25, 0.18];
            p.organ_drawbar_9 = 0.20;
            p.organ_percussion = 0.30;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.31;
            p.reverb_mix = 0.54;
            p.reverb_decay = 0.89;
            p.reverb_damping = 0.27;
        }),
        mk(45, "Bright Trumpet Stop", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [0.80, 0.50, 0.90, 0.80];
            p.organ_drawbars_b = [0.60, 0.65, 0.45, 0.35];
            p.organ_drawbar_9 = 0.40;
            p.organ_percussion = 0.45;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.35;
            p.reverb_mix = 0.57;
            p.reverb_decay = 0.90;
            p.reverb_damping = 0.29;
        }),
        mk(46, "Deep Cathedral Bass", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [1.00, 0.50, 0.70, 0.40];
            p.organ_drawbars_b = [0.30, 0.35, 0.15, 0.10];
            p.organ_drawbar_9 = 0.08;
            p.organ_percussion = 0.30;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.37;
            p.reverb_mix = 0.64;
            p.reverb_decay = 0.93;
            p.reverb_damping = 0.33;
        }),
        mk(47, "Plenum Finale", CAT_PIPE_ORGANS, InstrumentKind::PipeOrgan, |p| {
            p.organ_drawbars_a = [1.00, 0.90, 1.00, 0.95];
            p.organ_drawbars_b = [0.85, 0.90, 0.70, 0.60];
            p.organ_drawbar_9 = 0.55;
            p.organ_percussion = 0.40;
            p.organ_leslie_speed = 0.00;
            p.organ_leslie_mix = 0.00;
            p.ir_mix = 0.42;
            p.reverb_mix = 0.66;
            p.reverb_decay = 0.93;
            p.reverb_damping = 0.30;
        }),
    ]
}

fn clean_guitars() -> Vec<Preset> {
    vec![
        mk(48, "Velvet Clean", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_pluck_pos = 0.24;
            p.guitar_pickup_pos = 0.15;
            p.guitar_damping = 0.18;
            p.guitar_drive = 0.12;
            p.ir_mix = 0.55;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.80;
            p.reverb_damping = 0.32;
        }),
        mk(49, "Tube Blues Clean", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_drive = 0.28;
            p.guitar_damping = 0.22;
            p.guitar_pluck_pos = 0.22;
            p.guitar_pickup_pos = 0.16;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.28;
            p.reverb_decay = 0.78;
            p.reverb_damping = 0.34;
        }),
        mk(50, "Neo-Soul Clean", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_drive = 0.18;
            p.guitar_pluck_pos = 0.26;
            p.guitar_pickup_pos = 0.18;
            p.guitar_damping = 0.20;
            p.ir_mix = 0.54;
            p.reverb_mix = 0.34;
            p.reverb_decay = 0.82;
            p.reverb_damping = 0.30;
        }),
        mk(51, "Texas Warmth", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_drive = 0.35;
            p.guitar_damping = 0.25;
            p.guitar_pluck_pos = 0.20;
            p.guitar_pickup_pos = 0.14;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.79;
            p.reverb_damping = 0.33;
        }),
        mk(52, "Delta Slide", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_drive = 0.30;
            p.guitar_pluck_pos = 0.30;
            p.guitar_pickup_pos = 0.12;
            p.guitar_damping = 0.15;
            p.ir_mix = 0.56;
            p.reverb_mix = 0.36;
            p.reverb_decay = 0.84;
            p.reverb_damping = 0.31;
        }),
        mk(53, "Jazz Warmth", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_drive = 0.15;
            p.guitar_pluck_pos = 0.25;
            p.guitar_pickup_pos = 0.20;
            p.guitar_damping = 0.28;
            p.ir_mix = 0.52;
            p.reverb_mix = 0.32;
            p.reverb_decay = 0.81;
            p.reverb_damping = 0.30;
        }),
        mk(54, "Chicken Pickin", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_pluck_pos = 0.12;
            p.guitar_pickup_pos = 0.28;
            p.guitar_drive = 0.22;
            p.guitar_damping = 0.12;
            p.ir_mix = 0.54;
            p.reverb_mix = 0.26;
            p.reverb_decay = 0.76;
            p.reverb_damping = 0.35;
        }),
        mk(55, "Chime Clean", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_pluck_pos = 0.15;
            p.guitar_pickup_pos = 0.22;
            p.guitar_drive = 0.10;
            p.guitar_damping = 0.10;
            p.ir_mix = 0.56;
            p.reverb_mix = 0.38;
            p.reverb_decay = 0.85;
            p.reverb_damping = 0.28;
        }),
        mk(56, "Beano Clean", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_drive = 0.32;
            p.guitar_pluck_pos = 0.21;
            p.guitar_pickup_pos = 0.15;
            p.guitar_damping = 0.24;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.29;
            p.reverb_decay = 0.78;
            p.reverb_damping = 0.34;
        }),
        mk(57, "Sparkle Surf", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_pluck_pos = 0.10;
            p.guitar_pickup_pos = 0.30;
            p.guitar_drive = 0.20;
            p.guitar_damping = 0.08;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.44;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.26;
        }),
        mk(58, "Room Clean", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_drive = 0.08;
            p.guitar_pluck_pos = 0.23;
            p.guitar_pickup_pos = 0.16;
            p.guitar_damping = 0.22;
            p.ir_mix = 0.48;
            p.reverb_mix = 0.24;
            p.reverb_decay = 0.74;
            p.reverb_damping = 0.36;
        }),
        mk(59, "Glassy Clean", CAT_CLEAN_GUITARS, InstrumentKind::ElectricGuitar, |p| {
            p.guitar_pluck_pos = 0.14;
            p.guitar_pickup_pos = 0.24;
            p.guitar_drive = 0.14;
            p.guitar_damping = 0.12;
            p.ir_mix = 0.62;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.27;
        }),
    ]
}

fn rock_guitars() -> Vec<Preset> {
    vec![
        mk(60, "AC/DC Plexi Rhythm", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.78;
            p.guitar_pluck_pos = 0.22;
            p.guitar_pickup_pos = 0.15;
            p.guitar_damping = 0.22;
            p.ir_mix = 0.84;
            p.reverb_mix = 0.16;
            p.reverb_decay = 0.72;
            p.reverb_damping = 0.30;
        }),
        mk(61, "Angus SG Lead", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.88;
            p.guitar_pluck_pos = 0.16;
            p.guitar_pickup_pos = 0.20;
            p.guitar_damping = 0.18;
            p.ir_mix = 0.86;
            p.reverb_mix = 0.20;
            p.reverb_decay = 0.76;
            p.reverb_damping = 0.32;
        }),
        mk(62, "Marshall Crunch", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.68;
            p.guitar_pluck_pos = 0.23;
            p.guitar_pickup_pos = 0.16;
            p.guitar_damping = 0.24;
            p.ir_mix = 0.82;
            p.reverb_mix = 0.15;
            p.reverb_decay = 0.70;
            p.reverb_damping = 0.30;
        }),
        mk(63, "Hard Rock Rhythm", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.74;
            p.guitar_pluck_pos = 0.24;
            p.guitar_pickup_pos = 0.14;
            p.guitar_damping = 0.26;
            p.ir_mix = 0.83;
            p.reverb_mix = 0.14;
            p.reverb_decay = 0.68;
            p.reverb_damping = 0.28;
        }),
        mk(64, "High Gain Lead", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.95;
            p.guitar_pluck_pos = 0.14;
            p.guitar_pickup_pos = 0.22;
            p.guitar_damping = 0.16;
            p.ir_mix = 0.88;
            p.reverb_mix = 0.22;
            p.reverb_decay = 0.78;
            p.reverb_damping = 0.34;
        }),
        mk(65, "Blues Crunch", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.52;
            p.guitar_pluck_pos = 0.25;
            p.guitar_pickup_pos = 0.18;
            p.guitar_damping = 0.28;
            p.ir_mix = 0.80;
            p.reverb_mix = 0.18;
            p.reverb_decay = 0.74;
            p.reverb_damping = 0.32;
        }),
        mk(66, "Fat Sustain", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.82;
            p.guitar_pluck_pos = 0.20;
            p.guitar_pickup_pos = 0.17;
            p.guitar_damping = 0.14;
            p.ir_mix = 0.85;
            p.reverb_mix = 0.24;
            p.reverb_decay = 0.80;
            p.reverb_damping = 0.30;
        }),
        mk(67, "Edge Crunch", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.60;
            p.guitar_pluck_pos = 0.22;
            p.guitar_pickup_pos = 0.19;
            p.guitar_damping = 0.25;
            p.ir_mix = 0.79;
            p.reverb_mix = 0.16;
            p.reverb_decay = 0.72;
            p.reverb_damping = 0.30;
        }),
        mk(68, "Rhythm Wall", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.80;
            p.guitar_pluck_pos = 0.26;
            p.guitar_pickup_pos = 0.13;
            p.guitar_damping = 0.30;
            p.ir_mix = 0.84;
            p.reverb_mix = 0.15;
            p.reverb_decay = 0.70;
            p.reverb_damping = 0.28;
        }),
        mk(69, "Palm Mute Grind", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.72;
            p.guitar_pluck_pos = 0.28;
            p.guitar_pickup_pos = 0.15;
            p.guitar_damping = 0.35;
            p.ir_mix = 0.82;
            p.reverb_mix = 0.14;
            p.reverb_decay = 0.66;
            p.reverb_damping = 0.26;
        }),
        mk(70, "Lead Solo", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 0.90;
            p.guitar_pluck_pos = 0.12;
            p.guitar_pickup_pos = 0.24;
            p.guitar_damping = 0.15;
            p.ir_mix = 0.87;
            p.reverb_mix = 0.26;
            p.reverb_decay = 0.82;
            p.reverb_damping = 0.32;
        }),
        mk(71, "Distortion Wall", CAT_ROCK_GUITARS, InstrumentKind::RockGuitar, |p| {
            p.guitar_drive = 1.00;
            p.guitar_pluck_pos = 0.24;
            p.guitar_pickup_pos = 0.16;
            p.guitar_damping = 0.28;
            p.ir_mix = 0.90;
            p.reverb_mix = 0.18;
            p.reverb_decay = 0.74;
            p.reverb_damping = 0.30;
        }),
    ]
}

fn bowed_strings() -> Vec<Preset> {
    vec![
        mk(72, "Solo Violin", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_pressure = 0.55;
            p.bow_velocity = 0.60;
            p.bow_position = 0.12;
            p.bow_vibrato_depth = 0.35;
            p.ir_mix = 0.65;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.30;
        }),
        mk(73, "Cello Legato", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_pressure = 0.60;
            p.bow_velocity = 0.50;
            p.bow_position = 0.10;
            p.bow_vibrato_depth = 0.30;
            p.ir_mix = 0.62;
            p.reverb_mix = 0.42;
            p.reverb_decay = 0.87;
            p.reverb_damping = 0.30;
        }),
        mk(74, "Section Swell", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_velocity = 0.70;
            p.bow_pressure = 0.65;
            p.bow_vibrato_depth = 0.45;
            p.ir_mix = 0.68;
            p.reverb_mix = 0.48;
            p.reverb_decay = 0.90;
            p.reverb_damping = 0.28;
        }),
        mk(75, "Cinematic Swell", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_velocity = 0.75;
            p.bow_pressure = 0.60;
            p.bow_vibrato_depth = 0.50;
            p.ir_mix = 0.70;
            p.reverb_mix = 0.52;
            p.reverb_decay = 0.92;
            p.reverb_damping = 0.28;
        }),
        mk(76, "Spiccato Bite", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_pressure = 0.70;
            p.bow_velocity = 0.65;
            p.bow_position = 0.18;
            p.bow_vibrato_depth = 0.15;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.34;
            p.reverb_decay = 0.82;
            p.reverb_damping = 0.32;
        }),
        mk(77, "Sul Ponticello", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_position = 0.26;
            p.bow_pressure = 0.50;
            p.bow_velocity = 0.55;
            p.bow_vibrato_depth = 0.25;
            p.ir_mix = 0.62;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.85;
            p.reverb_damping = 0.28;
        }),
        mk(78, "Sul Tasto", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_position = 0.06;
            p.bow_pressure = 0.45;
            p.bow_velocity = 0.45;
            p.bow_vibrato_depth = 0.30;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.44;
            p.reverb_decay = 0.87;
            p.reverb_damping = 0.30;
        }),
        mk(79, "Warm Vibrato", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_vibrato_depth = 0.60;
            p.bow_velocity = 0.55;
            p.bow_pressure = 0.52;
            p.ir_mix = 0.66;
            p.reverb_mix = 0.46;
            p.reverb_decay = 0.89;
            p.reverb_damping = 0.30;
        }),
        mk(80, "Tremolo Fury", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_velocity = 0.85;
            p.bow_pressure = 0.72;
            p.bow_vibrato_depth = 0.40;
            p.ir_mix = 0.64;
            p.reverb_mix = 0.38;
            p.reverb_decay = 0.84;
            p.reverb_damping = 0.30;
        }),
        mk(81, "Dramatic Cello", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_position = 0.08;
            p.bow_pressure = 0.68;
            p.bow_velocity = 0.58;
            p.bow_vibrato_depth = 0.35;
            p.ir_mix = 0.63;
            p.reverb_mix = 0.45;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.30;
        }),
        mk(82, "Chamber Strings", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_velocity = 0.50;
            p.bow_pressure = 0.50;
            p.bow_vibrato_depth = 0.28;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.42;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.29;
        }),
        mk(83, "Ethereal Bows", CAT_BOWED, InstrumentKind::BowedStrings, |p| {
            p.bow_velocity = 0.42;
            p.bow_pressure = 0.42;
            p.bow_vibrato_depth = 0.55;
            p.ir_mix = 0.62;
            p.reverb_mix = 0.55;
            p.reverb_decay = 0.92;
            p.reverb_damping = 0.28;
        }),
    ]
}

fn brass_woodwinds() -> Vec<Preset> {
    vec![
        mk(84, "Solo Trumpet", CAT_BRASS_WINDS, InstrumentKind::Brass, |p| {
            p.brass_breath = 0.72;
            p.brass_lip_tension = 1.05;
            p.brass_bell_bright = 0.62;
            p.brass_growl = 0.05;
            p.ir_mix = 0.55;
            p.reverb_mix = 0.32;
            p.reverb_decay = 0.82;
            p.reverb_damping = 0.30;
        }),
        mk(85, "Big Band Brass", CAT_BRASS_WINDS, InstrumentKind::Brass, |p| {
            p.brass_breath = 0.85;
            p.brass_lip_tension = 1.10;
            p.brass_bell_bright = 0.70;
            p.brass_growl = 0.10;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.36;
            p.reverb_decay = 0.84;
            p.reverb_damping = 0.30;
        }),
        mk(86, "French Horn Warm", CAT_BRASS_WINDS, InstrumentKind::Brass, |p| {
            p.brass_breath = 0.60;
            p.brass_lip_tension = 0.95;
            p.brass_bell_bright = 0.40;
            p.brass_growl = 0.03;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.30;
        }),
        mk(87, "Symphony Horns", CAT_BRASS_WINDS, InstrumentKind::Brass, |p| {
            p.brass_breath = 0.78;
            p.brass_lip_tension = 1.08;
            p.brass_bell_bright = 0.55;
            p.brass_growl = 0.06;
            p.ir_mix = 0.62;
            p.reverb_mix = 0.45;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.28;
        }),
        mk(88, "Lead Trumpet", CAT_BRASS_WINDS, InstrumentKind::Brass, |p| {
            p.brass_breath = 0.88;
            p.brass_lip_tension = 1.15;
            p.brass_bell_bright = 0.75;
            p.brass_growl = 0.15;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.80;
            p.reverb_damping = 0.32;
        }),
        mk(89, "Clarinet Lead", CAT_BRASS_WINDS, InstrumentKind::Clarinet, |p| {
            p.clarinet_reed_stiffness = 0.55;
            p.clarinet_breath = 0.70;
            p.clarinet_bore_loss = 0.25;
            p.clarinet_vibrato = 0.30;
            p.ir_mix = 0.52;
            p.reverb_mix = 0.34;
            p.reverb_decay = 0.83;
            p.reverb_damping = 0.30;
        }),
        mk(90, "Choir Clarinets", CAT_BRASS_WINDS, InstrumentKind::Clarinet, |p| {
            p.clarinet_reed_stiffness = 0.45;
            p.clarinet_breath = 0.62;
            p.clarinet_bore_loss = 0.30;
            p.clarinet_vibrato = 0.35;
            p.ir_mix = 0.56;
            p.reverb_mix = 0.44;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.28;
        }),
        mk(91, "Jazz Clarinet", CAT_BRASS_WINDS, InstrumentKind::Clarinet, |p| {
            p.clarinet_reed_stiffness = 0.62;
            p.clarinet_breath = 0.66;
            p.clarinet_bore_loss = 0.35;
            p.clarinet_vibrato = 0.40;
            p.ir_mix = 0.54;
            p.reverb_mix = 0.32;
            p.reverb_decay = 0.81;
            p.reverb_damping = 0.32;
        }),
        mk(92, "Airy Flute", CAT_BRASS_WINDS, InstrumentKind::Flute, |p| {
            p.flute_breath = 0.62;
            p.flute_jet_aim = 0.42;
            p.flute_air_noise = 0.32;
            p.flute_vibrato = 0.26;
            p.ir_mix = 0.54;
            p.reverb_mix = 0.42;
            p.reverb_decay = 0.87;
            p.reverb_damping = 0.28;
        }),
        mk(93, "Piccolo Bright", CAT_BRASS_WINDS, InstrumentKind::Flute, |p| {
            p.flute_breath = 0.70;
            p.flute_jet_aim = 0.62;
            p.flute_air_noise = 0.22;
            p.flute_vibrato = 0.20;
            p.ir_mix = 0.56;
            p.reverb_mix = 0.36;
            p.reverb_decay = 0.84;
            p.reverb_damping = 0.26;
        }),
        mk(94, "Deep Flute", CAT_BRASS_WINDS, InstrumentKind::Flute, |p| {
            p.flute_breath = 0.58;
            p.flute_jet_aim = 0.35;
            p.flute_air_noise = 0.28;
            p.flute_vibrato = 0.24;
            p.ir_mix = 0.52;
            p.reverb_mix = 0.44;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.28;
        }),
        mk(95, "Woodwind Choir", CAT_BRASS_WINDS, InstrumentKind::Flute, |p| {
            p.flute_breath = 0.65;
            p.flute_jet_aim = 0.48;
            p.flute_air_noise = 0.30;
            p.flute_vibrato = 0.32;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.48;
            p.reverb_decay = 0.90;
            p.reverb_damping = 0.28;
        }),
    ]
}

fn mallets_percussion() -> Vec<Preset> {
    vec![
        mk(96, "Marimba Warm", CAT_MALLETS, InstrumentKind::Mallet, |p| {
            p.mallet_hardness = 0.45;
            p.mallet_decay = 0.70;
            p.mallet_inharmonic = 0.05;
            p.mallet_tremolo = 0.00;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.36;
            p.reverb_decay = 0.84;
            p.reverb_damping = 0.30;
        }),
        mk(97, "Vibraphone Classic", CAT_MALLETS, InstrumentKind::Mallet, |p| {
            p.mallet_hardness = 0.75;
            p.mallet_decay = 0.85;
            p.mallet_inharmonic = 0.85;
            p.mallet_tremolo = 0.55;
            p.ir_mix = 0.62;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.28;
        }),
        mk(98, "Vibraphone Motor", CAT_MALLETS, InstrumentKind::Mallet, |p| {
            p.mallet_hardness = 0.78;
            p.mallet_decay = 0.88;
            p.mallet_inharmonic = 0.90;
            p.mallet_tremolo = 0.90;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.42;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.26;
        }),
        mk(99, "Glockenspiel Crystal", CAT_MALLETS, InstrumentKind::Glockenspiel, |p| {
            p.glock_decay = 0.60;
            p.glock_brightness = 0.80;
            p.glock_hardness = 0.65;
            p.glock_damp = 0.10;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.87;
            p.reverb_damping = 0.26;
        }),
        mk(100, "Timpani Boom", CAT_MALLETS, InstrumentKind::Timpani, |p| {
            p.timpani_hardness = 0.60;
            p.timpani_decay = 0.78;
            p.timpani_inharmonic = 0.25;
            p.timpani_boom = 0.75;
            p.ir_mix = 0.55;
            p.reverb_mix = 0.45;
            p.reverb_decay = 0.89;
            p.reverb_damping = 0.30;
        }),
        mk(101, "Timpani Soft Roll", CAT_MALLETS, InstrumentKind::Timpani, |p| {
            p.timpani_hardness = 0.35;
            p.timpani_decay = 0.72;
            p.timpani_inharmonic = 0.30;
            p.timpani_boom = 0.55;
            p.ir_mix = 0.52;
            p.reverb_mix = 0.42;
            p.reverb_decay = 0.87;
            p.reverb_damping = 0.30;
        }),
        mk(102, "Crystal Glock", CAT_MALLETS, InstrumentKind::Glockenspiel, |p| {
            p.glock_decay = 0.65;
            p.glock_brightness = 0.85;
            p.glock_hardness = 0.70;
            p.glock_damp = 0.05;
            p.ir_mix = 0.56;
            p.reverb_mix = 0.44;
            p.reverb_decay = 0.89;
            p.reverb_damping = 0.25;
        }),
        mk(103, "Marimba Dance", CAT_MALLETS, InstrumentKind::Mallet, |p| {
            p.mallet_hardness = 0.55;
            p.mallet_decay = 0.62;
            p.mallet_inharmonic = 0.10;
            p.mallet_tremolo = 0.15;
            p.ir_mix = 0.58;
            p.reverb_mix = 0.38;
            p.reverb_decay = 0.85;
            p.reverb_damping = 0.30;
        }),
        mk(104, "Tubular Bells", CAT_MALLETS, InstrumentKind::Mallet, |p| {
            p.mallet_hardness = 0.85;
            p.mallet_decay = 0.90;
            p.mallet_inharmonic = 0.95;
            p.mallet_tremolo = 0.40;
            p.ir_mix = 0.64;
            p.reverb_mix = 0.50;
            p.reverb_decay = 0.91;
            p.reverb_damping = 0.26;
        }),
        mk(105, "Perc Ensemble", CAT_MALLETS, InstrumentKind::Timpani, |p| {
            p.timpani_hardness = 0.50;
            p.timpani_decay = 0.65;
            p.timpani_boom = 0.60;
            p.glock_brightness = 0.60;
            p.ir_mix = 0.56;
            p.reverb_mix = 0.40;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.29;
        }),
        mk(106, "Soft Mallets", CAT_MALLETS, InstrumentKind::Mallet, |p| {
            p.mallet_hardness = 0.30;
            p.mallet_decay = 0.68;
            p.mallet_inharmonic = 0.15;
            p.ir_mix = 0.54;
            p.reverb_mix = 0.42;
            p.reverb_decay = 0.87;
            p.reverb_damping = 0.29;
        }),
        mk(107, "Hammer Bells", CAT_MALLETS, InstrumentKind::Mallet, |p| {
            p.mallet_hardness = 0.90;
            p.mallet_decay = 0.80;
            p.mallet_inharmonic = 0.80;
            p.mallet_tremolo = 0.30;
            p.ir_mix = 0.60;
            p.reverb_mix = 0.36;
            p.reverb_decay = 0.83;
            p.reverb_damping = 0.28;
        }),
    ]
}

fn techno_va() -> Vec<Preset> {
    // TechnoVa maps the RHODES block: tone -> filter cutoff, decay -> filter
    // env length, buzz -> resonance + grit, tremolo -> supersaw detune spread.
    // All presets stay dry (ir_mix 0.0) — the synth IS the timbre.
    vec![
        mk(108, "Berlin Supersaw", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.62;
            p.rhodes_decay = 0.55;
            p.rhodes_buzz = 0.45;
            p.rhodes_tremolo = 0.70;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.18;
            p.reverb_decay = 0.60;
            p.reverb_damping = 0.35;
        }),
        mk(109, "303 Acid Squelch", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.48;
            p.rhodes_decay = 0.30;
            p.rhodes_buzz = 0.72;
            p.rhodes_tremolo = 0.12;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.12;
            p.reverb_decay = 0.50;
            p.reverb_damping = 0.40;
        }),
        mk(110, "Hoover Sweep", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.75;
            p.rhodes_decay = 0.70;
            p.rhodes_buzz = 0.55;
            p.rhodes_tremolo = 0.85;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.25;
            p.reverb_decay = 0.70;
            p.reverb_damping = 0.35;
        }),
        mk(111, "Acid Stab", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.55;
            p.rhodes_decay = 0.22;
            p.rhodes_buzz = 0.65;
            p.rhodes_tremolo = 0.10;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.10;
            p.reverb_decay = 0.45;
            p.reverb_damping = 0.42;
        }),
        mk(112, "Saw Lead", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.68;
            p.rhodes_decay = 0.48;
            p.rhodes_buzz = 0.38;
            p.rhodes_tremolo = 0.55;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.16;
            p.reverb_decay = 0.58;
            p.reverb_damping = 0.36;
        }),
        mk(113, "Warm Pad", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.40;
            p.rhodes_decay = 0.88;
            p.rhodes_buzz = 0.22;
            p.rhodes_tremolo = 0.45;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.30;
            p.reverb_decay = 0.85;
            p.reverb_damping = 0.30;
        }),
        mk(114, "VA Pluck", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.60;
            p.rhodes_decay = 0.18;
            p.rhodes_buzz = 0.30;
            p.rhodes_tremolo = 0.20;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.14;
            p.reverb_decay = 0.55;
            p.reverb_damping = 0.38;
        }),
        mk(115, "Synth Strings", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.45;
            p.rhodes_decay = 0.82;
            p.rhodes_buzz = 0.18;
            p.rhodes_tremolo = 0.38;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.32;
            p.reverb_decay = 0.88;
            p.reverb_damping = 0.28;
        }),
        mk(116, "Reese Bass", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.35;
            p.rhodes_decay = 0.52;
            p.rhodes_buzz = 0.50;
            p.rhodes_tremolo = 0.92;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.08;
            p.reverb_decay = 0.42;
            p.reverb_damping = 0.45;
        }),
        mk(117, "Techno Stab", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.58;
            p.rhodes_decay = 0.25;
            p.rhodes_buzz = 0.60;
            p.rhodes_tremolo = 0.25;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.12;
            p.reverb_decay = 0.50;
            p.reverb_damping = 0.40;
        }),
        mk(118, "Trance Lead", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.72;
            p.rhodes_decay = 0.45;
            p.rhodes_buzz = 0.42;
            p.rhodes_tremolo = 0.65;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.20;
            p.reverb_decay = 0.65;
            p.reverb_damping = 0.34;
        }),
        mk(119, "Dark Pad", CAT_TECHNO_VA, InstrumentKind::TechnoVa, |p| {
            p.rhodes_tone = 0.30;
            p.rhodes_decay = 0.85;
            p.rhodes_buzz = 0.35;
            p.rhodes_tremolo = 0.30;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.28;
            p.reverb_decay = 0.86;
            p.reverb_damping = 0.32;
        }),
    ]
}

fn techno_fm() -> Vec<Preset> {
    // TechnoFm maps the MALLET block: hardness -> FM index, decay -> modulator
    // env, inharmonic -> modulator ratio (0.5 sub-bass .. 3.0 metallic bell),
    // tremolo -> phase feedback depth. All presets stay dry (ir_mix 0.0).
    vec![
        mk(120, "Techno Donk", CAT_TECHNO_FM, InstrumentKind::TechnoFm, |p| {
            p.mallet_hardness = 0.62;
            p.mallet_decay = 0.42;
            p.mallet_inharmonic = 0.35;
            p.mallet_tremolo = 0.28;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.14;
            p.reverb_decay = 0.55;
            p.reverb_damping = 0.38;
        }),
        mk(121, "Sub Bass FM", CAT_TECHNO_FM, InstrumentKind::TechnoFm, |p| {
            p.mallet_hardness = 0.55;
            p.mallet_decay = 0.55;
            p.mallet_inharmonic = 0.05;
            p.mallet_tremolo = 0.18;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.06;
            p.reverb_decay = 0.40;
            p.reverb_damping = 0.45;
        }),
        mk(122, "FM Bell", CAT_TECHNO_FM, InstrumentKind::TechnoFm, |p| {
            p.mallet_hardness = 0.72;
            p.mallet_decay = 0.75;
            p.mallet_inharmonic = 0.80;
            p.mallet_tremolo = 0.35;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.24;
            p.reverb_decay = 0.72;
            p.reverb_damping = 0.30;
        }),
        mk(123, "FM E-Piano", CAT_TECHNO_FM, InstrumentKind::TechnoFm, |p| {
            p.mallet_hardness = 0.58;
            p.mallet_decay = 0.68;
            p.mallet_inharmonic = 0.55;
            p.mallet_tremolo = 0.22;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.20;
            p.reverb_decay = 0.66;
            p.reverb_damping = 0.32;
        }),
        mk(124, "Metallic FM", CAT_TECHNO_FM, InstrumentKind::TechnoFm, |p| {
            p.mallet_hardness = 0.85;
            p.mallet_decay = 0.60;
            p.mallet_inharmonic = 0.92;
            p.mallet_tremolo = 0.40;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.16;
            p.reverb_decay = 0.60;
            p.reverb_damping = 0.34;
        }),
        mk(125, "Gallop Bass", CAT_TECHNO_FM, InstrumentKind::TechnoFm, |p| {
            p.mallet_hardness = 0.66;
            p.mallet_decay = 0.32;
            p.mallet_inharmonic = 0.22;
            p.mallet_tremolo = 0.30;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.08;
            p.reverb_decay = 0.45;
            p.reverb_damping = 0.42;
        }),
        mk(126, "Glass FM", CAT_TECHNO_FM, InstrumentKind::TechnoFm, |p| {
            p.mallet_hardness = 0.68;
            p.mallet_decay = 0.80;
            p.mallet_inharmonic = 0.68;
            p.mallet_tremolo = 0.25;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.26;
            p.reverb_decay = 0.76;
            p.reverb_damping = 0.29;
        }),
        mk(127, "Donk Bass", CAT_TECHNO_FM, InstrumentKind::TechnoFm, |p| {
            p.mallet_hardness = 0.70;
            p.mallet_decay = 0.38;
            p.mallet_inharmonic = 0.42;
            p.mallet_tremolo = 0.45;
            p.ir_mix = 0.0;
            p.reverb_mix = 0.10;
            p.reverb_decay = 0.48;
            p.reverb_damping = 0.40;
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_has_128_sequential_programs() {
        let bank = factory_bank();
        assert_eq!(bank.len(), 128);
        for (idx, preset) in bank.iter().enumerate() {
            assert_eq!(preset.program as usize, idx, "program != idx at {}", idx);
        }
    }

    #[test]
    fn names_are_nonempty_and_unique() {
        let bank = factory_bank();
        let mut seen = std::collections::HashSet::new();
        for preset in &bank {
            assert!(!preset.name.is_empty(), "empty name at program {}", preset.program);
            assert!(seen.insert(preset.name), "duplicate name {:?}", preset.name);
            assert!(!preset.category.is_empty());
        }
    }

    #[test]
    fn all_params_finite_and_within_safe_bounds() {
        // InstrumentParams is 240 B of f32 fields (Pod) — sweep every float.
        for preset in &factory_bank() {
            for &x in bytemuck::cast_slice::<InstrumentParams, f32>(&[preset.params]) {
                assert!(x.is_finite(), "{:?} has non-finite param {}", preset.name, x);
                assert!(x.abs() <= 10.0, "{:?} param out of safe bounds: {}", preset.name, x);
            }
        }
    }

    #[test]
    fn section_engine_and_fx_constraints() {
        let bank = factory_bank();
        for p in &bank[36..48] {
            assert_eq!(p.engine, InstrumentKind::PipeOrgan, "{}", p.name);
            assert!(
                (0.45..=0.68).contains(&p.params.reverb_mix),
                "pipe organ {} reverb_mix {} outside 0.45..0.68",
                p.name,
                p.params.reverb_mix
            );
            assert!(
                (0.85..=0.93).contains(&p.params.reverb_decay),
                "pipe organ {} reverb_decay {} outside 0.85..0.93",
                p.name,
                p.params.reverb_decay
            );
        }
        for p in &bank[60..72] {
            assert_eq!(p.engine, InstrumentKind::RockGuitar, "{}", p.name);
            assert!(
                (0.78..=0.90).contains(&p.params.ir_mix),
                "rock guitar {} ir_mix {} outside 0.78..0.90",
                p.name,
                p.params.ir_mix
            );
            assert!(
                (0.14..=0.28).contains(&p.params.reverb_mix),
                "rock guitar {} reverb_mix {} outside 0.14..0.28",
                p.name,
                p.params.reverb_mix
            );
        }
        for p in &bank[0..12] {
            assert_eq!(p.engine, InstrumentKind::Piano, "{}", p.name);
        }
        for p in &bank[108..120] {
            assert_eq!(p.engine, InstrumentKind::TechnoVa, "{}", p.name);
            assert_eq!(p.params.ir_mix, 0.0, "techno VA {} must be dry (ir_mix 0)", p.name);
        }
        for p in &bank[120..128] {
            assert_eq!(p.engine, InstrumentKind::TechnoFm, "{}", p.name);
            assert_eq!(p.params.ir_mix, 0.0, "techno FM {} must be dry (ir_mix 0)", p.name);
        }
    }

    #[test]
    fn showcase_presets_exist() {
        let bank = factory_bank();
        let names: Vec<&str> = bank.iter().map(|p| p.name).collect();
        for want in [
            "AC/DC Plexi Rhythm",
            "Angus SG Lead",
            "303 Acid Squelch",
            "Berlin Supersaw",
            "Techno Donk",
        ] {
            assert!(names.contains(&want), "missing showcase preset {:?}", want);
        }
    }
}
