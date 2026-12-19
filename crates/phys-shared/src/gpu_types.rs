use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

pub const MAX_VOICES: usize = 256;
pub const MAX_DELAY_LEN: usize = 2048; // Power of 2; down to ~23.4 Hz @ 48 kHz
pub const IR_LEN: usize = 256;         // 256-tap GPU FIR Convolution (Cabinet / Body IR)
pub const IR_LEN_MAX: usize = 2048;    // longest IR (Grand Piano soundboard): full modal decay tail
pub const FX_RING_LEN: usize = 16384;  // Power of 2 (~341ms @ 48kHz) for Doppler Leslie & Reverb
pub const FDN_LEN: usize = 8192;       // Power of 2; per-channel FDN reverb delay line (> max tap 5101)
pub const SAMPLE_RATE: f32 = 48_000.0;
pub const BLOCK_SIZE: usize = 256;     // 5.33ms block absorbs Vulkan dispatch jitter

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentKind {
    Piano = 0,
    ElectricGuitar = 1,
    Organ = 2,
    BowedStrings = 3,
    Brass = 4,
    Mallet = 5,
    Clarinet = 6,
    Flute = 7,
    Timpani = 8,
    Rhodes = 9,
    Glockenspiel = 10,
    Harp = 11,
    // --- Post-brief engines (preset bank, 2026-12-19) ---
    PipeOrgan = 12,
    TechnoVa = 13,
    TechnoFm = 14,
    RockGuitar = 15,
}

impl InstrumentKind {
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Piano => "Grand Piano (Dispersion Waveguide + Soundboard IR)",
            Self::ElectricGuitar => "Electric Guitar (Karplus-Strong + Tube Amp + 4x12 IR)",
            Self::Organ => "Hammond B3 Organ (9-Drawbar + Percussion + Doppler Leslie)",
            Self::BowedStrings => "Bowed Strings (Stick-Slip Friction + Body IR)",
            Self::Brass => "Brass (Lip-Reed Valve + Bore Waveguide)",
            Self::Mallet => "Mallet Percussion (8-Mode Modal Bank + Vibraphone Motor)",
            Self::Clarinet => "Clarinet (Single-Reed Jet + Closed-Open Bore)",
            Self::Flute => "Flute (Air Jet + Open Bore)",
            Self::Timpani => "Timpani (Membrane Modes + Air Boom)",
            Self::Rhodes => "Rhodes Electric Piano (Tine + Tone-Bar Ring Mod)",
            Self::Glockenspiel => "Glockenspiel (Free-Free Steel Bar Modes)",
            Self::Harp => "Harp (Plucked String + Soundboard Coupling)",
            Self::PipeOrgan => "Pipe Organ (Additive Flue/Reed Stops + Chiff)",
            Self::TechnoVa => "Techno VA Synth (PolyBLEP Supersaw + Resonant LP)",
            Self::TechnoFm => "Techno FM Synth (2-Op FM + Phase Feedback)",
            Self::RockGuitar => "Rock Guitar (Humbucker KS + Shared Plexi Bus)",
        }
    }
}

/// Global render & FX uniforms (32 bytes, 16-byte aligned)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct GlobalUniforms {
    pub instrument: u32,       // 0..15 (InstrumentKind)
    pub sample_rate: f32,
    pub block_size: u32,
    pub master_gain: f32,
    pub pitch_bend_ratio: f32, // 1.0 = center
    pub mod_wheel: f32,        // 0.0..1.0 (Leslie speed / Vibrato / Growl)
    pub time_sec: f32,         // Monotonic clock
    pub sustain_pedal: u32,    // 1 = down, 0 = up
}

impl Default for GlobalUniforms {
    fn default() -> Self {
        Self {
            instrument: InstrumentKind::Piano as u32,
            sample_rate: SAMPLE_RATE,
            block_size: BLOCK_SIZE as u32,
            master_gain: 0.45,
            pitch_bend_ratio: 1.0,
            mod_wheel: 0.0,
            time_sec: 0.0,
            sustain_pedal: 0,
        }
    }
}

/// Unified physical modeling parameters for all 16 engines + Master FX (240 bytes, 16-byte aligned)
///
/// The four post-brief engines (PipeOrgan/TechnoVa/TechnoFm/RockGuitar) reuse
/// EXISTING param blocks — InstrumentParams is full at 240 B, so each new
/// engine maps its controls onto the block whose semantics fit best (documented
/// per block below and in phys-shared/src/bank.rs):
///   PipeOrgan  -> organ block (drawbars = pipe stops, percussion = chiff)
///   TechnoVa   -> rhodes block (tone = cutoff, decay = filter env,
///                 buzz = resonance + grit, tremolo = detune spread)
///   TechnoFm   -> mallet block (hardness = FM index, decay = modulator env,
///                 inharmonic = ratio, tremolo = phase feedback)
///   RockGuitar -> guitar block (identical semantics; drive = shared Plexi
///                 bus-amp depth in fx_mix)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct InstrumentParams {
    // --- 0: Piano (16 bytes) ---
    pub piano_hammer_hardness: f32, // 0.1..1.0
    pub piano_string_damping: f32,  // 0.0..1.0
    pub piano_detune_cents: f32,    // 0.0..5.0 (unison 3-string beating)
    pub piano_stiffness: f32,       // 0.0..0.6 (all-pass dispersion inharmonicity)

    // --- 1: Electric Guitar (16 bytes) ---
    pub guitar_pluck_pos: f32,      // 0.05..0.5
    pub guitar_pickup_pos: f32,     // 0.05..0.4
    pub guitar_damping: f32,        // 0.0..1.0
    pub guitar_drive: f32,          // 0.0..1.0 (tube amp saturation)

    // --- 2: Organ (48 bytes) ---
    pub organ_drawbars_a: [f32; 4], // 16', 5-1/3', 8', 4'
    pub organ_drawbars_b: [f32; 4], // 2-2/3', 2', 1-3/5', 1-1/3'
    pub organ_drawbar_9: f32,       // 1'
    pub organ_percussion: f32,      // 0.0..1.0 (2nd/3rd harmonic percussive ping)
    pub organ_leslie_speed: f32,    // 0.0 = Chorale (0.8Hz), 1.0 = Tremolo (6.8Hz)
    pub organ_leslie_mix: f32,      // 0.0..1.0

    // --- 3: Bowed Strings (16 bytes) ---
    pub bow_pressure: f32,          // 0.1..1.0 (stick-slip friction slope)
    pub bow_velocity: f32,          // 0.1..1.0 (bow speed / tone intensity)
    pub bow_position: f32,          // 0.05..0.3 (sul ponticello vs sul tasto)
    pub bow_vibrato_depth: f32,     // 0.0..1.0

    // --- 4: Brass (16 bytes) ---
    pub brass_breath: f32,          // 0.1..1.0 (blowing pressure)
    pub brass_lip_tension: f32,     // 0.5..1.5 (embouchure tracking)
    pub brass_bell_bright: f32,     // 0.0..1.0 (bell flare high-pass)
    pub brass_growl: f32,           // 0.0..1.0 (flutter-tongue / throat buzz)

    // --- 5: Mallet Percussion (16 bytes) ---
    pub mallet_hardness: f32,       // 0.1..1.0 (soft yarn vs hard acrylic)
    pub mallet_decay: f32,          // 0.1..1.0 (wood marimba vs metal vibraphone)
    pub mallet_inharmonic: f32,     // 0.0 = Marimba (1,4,10), 1.0 = Vibraphone/Bell
    pub mallet_tremolo: f32,        // 0.0..1.0 (vibraphone fan motor)

    // --- 6: Clarinet (16 bytes) ---
    pub clarinet_reed_stiffness: f32, // 0.1..1.0 (reed strength: response / brightness)
    pub clarinet_breath: f32,         // 0.1..1.0 (blowing pressure)
    pub clarinet_bore_loss: f32,      // 0.0..1.0 (bore damping / warmth)
    pub clarinet_vibrato: f32,        // 0.0..1.0 (mouth vibrato depth)

    // --- 7: Flute (16 bytes) ---
    pub flute_breath: f32,            // 0.1..1.0 (blowing pressure)
    pub flute_jet_aim: f32,           // 0.0..1.0 (embouchure aim: pure -> bright / splitter)
    pub flute_air_noise: f32,         // 0.0..1.0 (breathy air component)
    pub flute_vibrato: f32,           // 0.0..1.0 (head vibrato depth)

    // --- 8: Timpani (16 bytes) ---
    pub timpani_hardness: f32,        // 0.1..1.0 (mallet hardness: slap / transient)
    pub timpani_decay: f32,           // 0.1..1.0 (head tension / ring length)
    pub timpani_inharmonic: f32,      // 0.0..1.0 (mode stretch: even -> "boing")
    pub timpani_boom: f32,            // 0.0..1.0 (low air-resonance weight)

    // --- 9: Rhodes Electric Piano (16 bytes) ---
    pub rhodes_tone: f32,             // 0.0..1.0 (tone-bar ring-mod depth / sparkle)
    pub rhodes_tremolo: f32,          // 0.0..1.0 (tremolo circuit depth)
    pub rhodes_decay: f32,            // 0.1..1.0 (tine ring length)
    pub rhodes_buzz: f32,             // 0.0..1.0 (hammer / pickup buzz)

    // --- 10: Glockenspiel (16 bytes) ---
    pub glock_decay: f32,             // 0.1..1.0 (bar ring length)
    pub glock_brightness: f32,        // 0.0..1.0 (upper partial gain)
    pub glock_hardness: f32,          // 0.1..1.0 (mallet hardness: strike noise)
    pub glock_damp: f32,              // 0.0..1.0 (felt / mute damping)

    // --- 11: Harp (16 bytes) ---
    pub harp_pluck_pos: f32,          // 0.05..0.5 (pluck point comb)
    pub harp_string_damp: f32,        // 0.0..1.0 (string damping)
    pub harp_body_mix: f32,           // 0.0..1.0 (soundboard coupling)
    pub harp_brightness: f32,         // 0.0..1.0 (bridge / soundboard output mix)

    // --- Shared Master IR & Reverb FX (16 bytes) ---
    pub ir_mix: f32,                // 0.0..1.0 (Soundboard / 4x12 Cab / Body IR wet mix)
    pub reverb_mix: f32,            // 0.0..1.0
    pub reverb_decay: f32,          // 0.2..0.95
    pub reverb_damping: f32,        // 0.0..0.85
}

impl Default for InstrumentParams {
    fn default() -> Self {
        Self {
            piano_hammer_hardness: 0.65,
            piano_string_damping: 0.25,
            piano_detune_cents: 1.4,
            piano_stiffness: 0.28,

            guitar_pluck_pos: 0.22,
            guitar_pickup_pos: 0.16,
            guitar_damping: 0.20,
            guitar_drive: 0.40,

            organ_drawbars_a: [0.85, 0.60, 1.00, 0.70],
            organ_drawbars_b: [0.35, 0.45, 0.20, 0.15],
            organ_drawbar_9: 0.25,
            organ_percussion: 0.55,
            organ_leslie_speed: 0.20,
            organ_leslie_mix: 0.75,

            bow_pressure: 0.55,
            bow_velocity: 0.60,
            bow_position: 0.12,
            bow_vibrato_depth: 0.35,

            brass_breath: 0.70,
            brass_lip_tension: 1.00,
            brass_bell_bright: 0.60,
            brass_growl: 0.05,

            mallet_hardness: 0.55,
            mallet_decay: 0.75,
            mallet_inharmonic: 0.20,
            mallet_tremolo: 0.30,

            clarinet_reed_stiffness: 0.55,
            clarinet_breath: 0.70,
            clarinet_bore_loss: 0.25,
            clarinet_vibrato: 0.30,

            flute_breath: 0.65,
            flute_jet_aim: 0.45,
            flute_air_noise: 0.30,
            flute_vibrato: 0.25,

            timpani_hardness: 0.55,
            timpani_decay: 0.75,
            timpani_inharmonic: 0.30,
            timpani_boom: 0.50,

            rhodes_tone: 0.45,
            rhodes_tremolo: 0.30,
            rhodes_decay: 0.65,
            rhodes_buzz: 0.25,

            glock_decay: 0.55,
            glock_brightness: 0.70,
            glock_hardness: 0.60,
            glock_damp: 0.15,

            harp_pluck_pos: 0.22,
            harp_string_damp: 0.20,
            harp_body_mix: 0.55,
            harp_brightness: 0.40,

            ir_mix: 0.70,
            reverb_mix: 0.28,
            reverb_decay: 0.78,
            reverb_damping: 0.35,
        }
    }
}

/// Per-voice real-time physical state on GPU (160 bytes, 16-byte aligned)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VoiceState {
    pub freq_hz: f32,
    pub velocity: f32,
    pub gate: u32,
    pub active: u32,

    pub write_pos: u32,
    pub exciter_samples: u32,
    pub rng_state: u32,
    pub age_samples: u32,

    pub lp_state: f32,
    pub ap_state1: f32,      // Dispersion all-pass filter 1
    pub ap_state2: f32,      // Dispersion all-pass filter 2
    pub env_level: f32,

    pub phase_main: f32,
    pub phase_sub: f32,      // Unison string 2 / lip displacement
    pub phase_sup: f32,      // Unison string 3 / lip velocity
    pub energy: f32,

    pub modal_y1: [f32; 4],  // P5: 8-mode bank — modes 0-3 y[n-1]
    pub modal_y2: [f32; 4],  // P5: 8-mode bank — modes 0-3 y[n-2]
    pub modal_y3: [f32; 4],  // P5: 8-mode bank — modes 4-7 y[n-1]
    pub modal_y4: [f32; 4],  // P5: 8-mode bank — modes 4-7 y[n-2]

    // Thiran fractional-delay filter states (flat-magnitude delay reads).
    // fd_y_prev = the centered-Thiran feedback state (the only field still used);
    // fd_x_prev / fd2_* are legacy padding kept for 16-byte alignment.
    pub fd_x_prev: f32,
    pub fd_y_prev: f32,
    pub fd2_x_prev: f32,
    pub fd2_y_prev: f32,

    /// P8 multi-timbral: the instrument this voice was allocated under. The
    /// shader branches on THIS (not globals.instrument), so ringing voices keep
    /// their own physics when the global instrument changes — only new notes
    /// pick up the new instrument.
    pub instrument: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32, // tail pad -> 160 B
}

impl Default for VoiceState {
    fn default() -> Self {
        Self {
            freq_hz: 440.0,
            velocity: 0.0,
            gate: 0,
            active: 0,
            write_pos: 0,
            exciter_samples: 0,
            rng_state: 123456789,
            age_samples: 0,
            lp_state: 0.0,
            ap_state1: 0.0,
            ap_state2: 0.0,
            env_level: 0.0,
            phase_main: 0.0,
            phase_sub: 0.0,
            phase_sup: 0.0,
            energy: 0.0,
            modal_y1: [0.0; 4],
            modal_y2: [0.0; 4],
            modal_y3: [0.0; 4],
            modal_y4: [0.0; 4],
            fd_x_prev: 0.0,
            fd_y_prev: 0.0,
            fd2_x_prev: 0.0,
            fd2_y_prev: 0.0,
            instrument: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
        }
    }
}

/// FX ring write state shared with `fx_mix.wgsl` (80 bytes, 16-byte aligned).
/// Mirrors the WGSL `FxState` struct: write cursor into `fx_history`, the Leslie
/// rotor phases (revolutions, integrated per block), the stereo 800 Hz Leslie
/// crossover LP states (leslie_lp_l/r — the DRUM lowpass carried across blocks),
/// the 8 FDN reverb channel damping 1-pole states (P6: 4 -> 8 channels), and the
/// P7 ballistic dual-rotor Leslie motor speeds (horn + drum).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FxState {
    pub write_pos: u32,
    /// HORN rotor phase in REVOLUTIONS, [0,1). Integrated per block by the FX
    /// shader (thread 0) — phase integration, not speed*absolute_time, so speed
    /// changes slew smoothly and f32 precision never degrades with uptime.
    pub rotor_phase: f32,
    /// Leslie 800 Hz crossover: stereo 1-pole LP state of the DRUM rotor output,
    /// carried across blocks (fx_mix replays it deterministically every block;
    /// zeroed whenever the crossover is inactive). Occupies the former _p1/_p2
    /// pad slots — the 16-byte gap before `damp` is structural (vec4 alignment),
    /// so the f32 pair mirrors it exactly.
    pub leslie_lp_l: f32,
    pub leslie_lp_r: f32,
    /// FDN damping states for channels 0-7 (damp[0..4] and damp[4..8] are the
    /// two vec4s mirrored in WGSL as damp_a / damp_b, at offset 16 — the WGSL
    /// vec4 alignment forces the pad, which the leslie_lp pair at offsets
    /// 8/12 fills explicitly).
    pub damp: [f32; 8],
    /// P7 ballistic Leslie motor speeds (revolutions/sec), slewed toward the
    /// target once per block — motor inertia, not an instant speed jump.
    pub horn_speed: f32,
    pub drum_speed: f32,
    /// Drum rotor phase in revolutions, [0,1) (horn phase is rotor_phase).
    pub drum_phase: f32,
    pub _p3: f32, // tail pad -> 64 B
    /// Master-stage DC blocker state (added 2026-12-14 post-release review):
    /// the stereo 1-pole highpass AFTER tanh(x * master_gain) that guarantees
    /// |DC| < 0.0005 for ALL instruments at any polyphony — the per-voice
    /// servos cannot cancel the master stage's rectification of mixed,
    /// asymmetric waveforms. dc_x_prev = stereo x[n-1], dc_y_prev = stereo
    /// y[n-1], updated once per block by fx_mix thread 0. -> 80 B total.
    pub dc_x_prev: [f32; 2],
    pub dc_y_prev: [f32; 2],
}

impl Default for FxState {
    fn default() -> Self {
        Self {
            write_pos: 0,
            rotor_phase: 0.0,
            leslie_lp_l: 0.0,
            leslie_lp_r: 0.0,
            damp: [0.0; 8],
            horn_speed: 0.0,
            drum_speed: 0.0,
            drum_phase: 0.0,
            _p3: 0.0,
            dc_x_prev: [0.0; 2],
            dc_y_prev: [0.0; 2],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn verify_wgsl_16_byte_alignment() {
        assert_eq!(size_of::<GlobalUniforms>(), 32);
        assert_eq!(size_of::<InstrumentParams>(), 240);
        assert_eq!(size_of::<VoiceState>(), 160);
        assert_eq!(size_of::<FxState>(), 80);
        assert_eq!(size_of::<GlobalUniforms>() % 16, 0);
        assert_eq!(size_of::<InstrumentParams>() % 16, 0);
        assert_eq!(size_of::<VoiceState>() % 16, 0);
        assert_eq!(size_of::<FxState>() % 16, 0);
    }
}
