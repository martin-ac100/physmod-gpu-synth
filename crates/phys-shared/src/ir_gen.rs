use std::f32::consts::PI;
use crate::gpu_types::{InstrumentKind, IR_LEN, IR_LEN_MAX, SAMPLE_RATE};

/// Procedurally generates an acoustic/cabinet Impulse Response (IR) tailored to each
/// instrument so the GPU FIR convolver works immediately without external WAV files.
///
/// Returns a fixed `IR_LEN_MAX` (2048) buffer. The Grand Piano soundboard fills the
/// full length (a long, naturally-decaying wooden body tail); every other instrument
/// uses only the first `IR_LEN` (256) taps — a short cab / body / plate IR — with the
/// remainder left zero (the shader's FIR loop bound matches, so the zeros are never
/// read). P6: the short IRs additionally carry a deterministic sparse-reflection
/// scatter (dense early reflections) under their modal body response.
pub fn generate_ir(instrument: InstrumentKind) -> [f32; IR_LEN_MAX] {
    let mut ir = [0.0_f32; IR_LEN_MAX];
    ir[0] = 0.35; // Direct path

    match instrument {
        InstrumentKind::Piano => {
            // Grand Piano Spruce Soundboard: warm low-mid body resonances + dense wooden
            // reflections. Decay rates are tuned so the slowest (low) modes ring across
            // the FULL 2048-tap window (~43 ms) while upper partials die faster — no
            // mid-decay truncation at the buffer edge.
            let modes = [
                (110.0, 0.25, 0.9960),
                (235.0, 0.32, 0.9940),
                (440.0, 0.22, 0.9910),
                (890.0, 0.16, 0.9870),
                (1750.0, 0.10, 0.9820),
            ];
            synth_modal_ir(&mut ir, &modes);
        }
        InstrumentKind::ElectricGuitar => {
            // 4x12 Celestion-style Guitar Cabinet: strong 110Hz thump, 2.2kHz presence,
            // steep rolloff >5.5kHz
            let modes = [
                (115.0, 0.42, 0.93),
                (380.0, 0.22, 0.90),
                (1150.0, 0.28, 0.88),
                (2300.0, 0.30, 0.84),
                (3800.0, 0.14, 0.78),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
            // Smooth high-frequency speaker cone rolloff (2-pass moving average)
            for _ in 0..2 {
                let mut prev = ir[0];
                for x in &mut ir[1..IR_LEN] {
                    let cur = *x;
                    *x = 0.5 * (cur + prev);
                    prev = cur;
                }
            }
        }
        InstrumentKind::BowedStrings => {
            // Violin/Cello Helmholtz Air (A0 ~275Hz) & Top Plate (B1- ~460Hz, B1+ ~530Hz) + Bridge Hill (~2.6kHz)
            let modes = [
                (275.0, 0.35, 0.96),
                (465.0, 0.38, 0.95),
                (535.0, 0.30, 0.95),
                (1200.0, 0.18, 0.92),
                (2600.0, 0.26, 0.90),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Brass => {
            // Brass Bell Flare & Room Early Reflections: bright formant push around 1.2kHz-3.2kHz
            let modes = [
                (320.0, 0.18, 0.92),
                (1150.0, 0.34, 0.90),
                (2400.0, 0.30, 0.88),
                (3600.0, 0.18, 0.84),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Mallet => {
            // Wooden Resonator Tubes + Stage Wood Reflections
            let modes = [
                (260.0, 0.28, 0.96),
                (620.0, 0.25, 0.94),
                (1480.0, 0.18, 0.91),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Organ => {
            // Wooden Leslie Cabinet Box Resonance (mostly neutral so Doppler Leslie shines)
            let modes = [
                (140.0, 0.18, 0.92),
                (780.0, 0.20, 0.90),
                (2100.0, 0.16, 0.86),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Clarinet => {
            // Cylindrical bore radiation + reed buzz: dark low-mid body with a
            // bright upper harmonic push (the odd-harmonic spectrum radiates up).
            let modes = [
                (165.0, 0.24, 0.94),
                (520.0, 0.26, 0.92),
                (1350.0, 0.28, 0.90),
                (2900.0, 0.18, 0.86),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Flute => {
            // Very neutral / airy: the flute radiates almost uncolored — just a
            // gentle breath-plate resonance and a soft high shimmer.
            let modes = [
                (330.0, 0.16, 0.95),
                (1250.0, 0.20, 0.92),
                (3100.0, 0.16, 0.89),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Timpani => {
            // Kettle bowl + floor boom: heavy sub low-mid with a wooden
            // mid attack shelf.
            let modes = [
                (78.0, 0.42, 0.96),
                (195.0, 0.34, 0.94),
                (430.0, 0.20, 0.92),
                (1100.0, 0.12, 0.89),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Rhodes => {
            // Tine pickup + combo amp: punchy low-mid thump, glassy upper-mid
            // bark, gentle treble rolloff.
            let modes = [
                (196.0, 0.32, 0.94),
                (740.0, 0.30, 0.92),
                (2200.0, 0.24, 0.89),
                (4400.0, 0.12, 0.84),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Glockenspiel => {
            // Bright glassy bars in a reflective room: strong high partials,
            // quick sparkle decay, a touch of low room thump.
            let modes = [
                (240.0, 0.16, 0.93),
                (1900.0, 0.28, 0.90),
                (3800.0, 0.30, 0.87),
                (5600.0, 0.18, 0.83),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::Harp => {
            // Wooden soundboard + column: warm low-mid body resonances with a
            // silky upper sheen (long-ish decay within the short window).
            let modes = [
                (145.0, 0.30, 0.96),
                (410.0, 0.28, 0.95),
                (940.0, 0.20, 0.93),
                (2100.0, 0.14, 0.91),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
    }

    // P6 dense IR: layer a deterministic sparse-reflection scatter under the
    // modal body response of every short (cab/body/plate) IR, so the FIR
    // convolution carries room density instead of a pure EQ curve. The piano
    // soundboard stays a pure modal model (its full-length tail IS the body).
    if instrument != InstrumentKind::Piano {
        add_dense_reflections(&mut ir[..IR_LEN], instrument as u32 + 1);
    }

    // Normalize L1/RMS energy to prevent gain spikes. Trailing zeros (non-piano) contribute
    // nothing, so each instrument's meaningful taps end up unit-normalized.
    let energy: f32 = ir.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-5);
    for x in &mut ir {
        *x /= energy;
    }
    ir
}

/// P6: layer a deterministic dense-reflection scatter onto a short IR.
/// Sparse random-signed impulses (~35% tap density) under an exponential
/// envelope — reflections arrive densely right after the direct path and die
/// toward the window end. xorshift32 seeded from the instrument kind:
/// identical output across runs (IRs are baked into the shader at build).
fn add_dense_reflections(ir: &mut [f32], seed: u32) {
    let mut state = seed.wrapping_mul(2654435761) ^ 0x9E3779B9;
    let n = ir.len();
    for i in 1..n {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let r = ((state >> 8) as f32) / 8_388_608.0 - 1.0; // [-1, 1)
        let env = (1.0 - i as f32 / n as f32).powf(1.7);
        if (state & 0xFF) < 89 {
            // ~35% tap density (89/256)
            ir[i] += r * env * 0.30;
        }
    }
}

/// Fills `ir` (a slice — length selects the IR duration) with decaying modal resonances.
fn synth_modal_ir(ir: &mut [f32], modes: &[(f32, f32, f32)]) {
    for i in 1..ir.len() {
        let t = i as f32 / SAMPLE_RATE;
        let mut sum = 0.0;
        for &(freq, amp, decay) in modes {
            let env = decay.powf(i as f32 * 0.25);
            sum += (2.0 * PI * freq * t).sin() * amp * env;
        }
        ir[i] += sum * 0.18;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_instrument_irs_normalized_and_finite() {
        let kinds = [
            InstrumentKind::Piano,
            InstrumentKind::ElectricGuitar,
            InstrumentKind::Organ,
            InstrumentKind::BowedStrings,
            InstrumentKind::Brass,
            InstrumentKind::Mallet,
            InstrumentKind::Clarinet,
            InstrumentKind::Flute,
            InstrumentKind::Timpani,
            InstrumentKind::Rhodes,
            InstrumentKind::Glockenspiel,
            InstrumentKind::Harp,
        ];
        for k in kinds {
            let ir = generate_ir(k);
            let norm: f32 = ir.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "IR for {:?} not unit-normalized", k);
            assert!(ir.iter().all(|x| x.is_finite()));
        }
    }

    /// The piano soundboard IR must actually use its extra length: meaningful energy
    /// should extend well past the old 256-tap window (not a zero-padded short IR).
    #[test]
    fn test_piano_ir_uses_full_length() {
        let ir = generate_ir(InstrumentKind::Piano);
        let tail_energy: f32 = ir[IR_LEN..].iter().map(|x| x * x).sum();
        let total_energy: f32 = ir.iter().map(|x| x * x).sum::<f32>();
        // A real 2048-tap soundboard tail carries >1% of its energy beyond tap 256.
        assert!(
            tail_energy / total_energy > 0.01,
            "piano IR tail beyond 256 taps is negligible ({:.4} of energy) — decay too fast",
            tail_energy / total_energy
        );
        // And it must still decay toward zero at the very end (no truncation click).
        let end_energy: f32 = ir[IR_LEN_MAX - 64..].iter().map(|x| x * x).sum();
        assert!(
            end_energy < total_energy * 0.01,
            "piano IR does not decay at the end (truncation risk)"
        );
    }

    /// Non-piano IRs must be zero beyond the short 256-tap window.
    #[test]
    fn test_short_irs_are_zero_padded() {
        let ir = generate_ir(InstrumentKind::ElectricGuitar);
        assert!(
            ir[IR_LEN..].iter().all(|x| *x == 0.0),
            "guitar IR should be zero beyond {} taps",
            IR_LEN
        );
    }
}