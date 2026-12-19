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
/// scatter (dense early reflections) under their modal body response — EXCEPT the
/// piano soundboard and the two guitar cabs (the scatter would bypass their
/// speaker-cone rolloff).
pub fn generate_ir(instrument: InstrumentKind) -> [f32; IR_LEN_MAX] {
    let mut ir = [0.0_f32; IR_LEN_MAX];
    ir[0] = 0.35; // Direct path

    match instrument {
        InstrumentKind::Piano => {
            // Grand Piano Spruce Soundboard: warm low-mid body resonances + dense wooden
            // reflections. Decay rates are tuned so the slowest (low) modes ring across
            // the FULL 2048-tap window (~43 ms) while upper partials die faster — no
            // mid-decay truncation at the buffer edge. The two upper SPRUCE brilliance
            // modes (2650 / 4100 Hz) preserve the upper-register concert-grand sparkle
            // the soundboard radiates (Bright Concert Grand relies on them).
            let modes = [
                (110.0, 0.25, 0.9960),
                (235.0, 0.32, 0.9940),
                (440.0, 0.22, 0.9910),
                (890.0, 0.16, 0.9870),
                (1750.0, 0.10, 0.9820),
                (2650.0, 0.09, 0.976),
                (4100.0, 0.06, 0.970),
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
        InstrumentKind::PipeOrgan => {
            // Stone church / cathedral: heavy low-mid stone body with a long
            // reflective tail — the pipes radiate mostly uncolored, the ROOM
            // carries the color (presets push reverb_mix 0.45..0.68 on top).
            let modes = [
                (85.0, 0.26, 0.965),
                (260.0, 0.24, 0.955),
                (710.0, 0.20, 0.940),
                (1750.0, 0.14, 0.920),
                (3400.0, 0.08, 0.900),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::TechnoVa => {
            // Small neutral control room: near-transparent (the synth IS the
            // timbre; presets set ir_mix = 0.0 so synths stay punchy). Just a
            // hint of room body so the default-param render is not bone dry.
            let modes = [
                (180.0, 0.16, 0.93),
                (900.0, 0.14, 0.90),
                (2800.0, 0.10, 0.87),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::TechnoFm => {
            // Slightly metallic plate room: matches the FM bell/clang palette
            // without coloring the carrier (presets set ir_mix = 0.0).
            let modes = [
                (220.0, 0.15, 0.92),
                (1100.0, 0.16, 0.89),
                (3200.0, 0.12, 0.86),
                (5200.0, 0.08, 0.84),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
        }
        InstrumentKind::RockGuitar => {
            // Close-miked 4x12 Celestion Greenback cab (Plexi stack): strong
            // 105 Hz thump, 1.45k/2.45k presence bark, 3.6k grit peak. The
            // direct mic tap is lowered to 0.25 BEFORE filtering so the dry
            // spike never bypasses the speaker-cone rolloff.
            let modes = [
                (105.0, 0.50, 0.94),
                (320.0, 0.16, 0.90),
                (1450.0, 0.34, 0.88),
                (2450.0, 0.38, 0.85),
                (3600.0, 0.16, 0.78),
            ];
            synth_modal_ir(&mut ir[..IR_LEN], &modes);
            ir[0] = 0.25; // Direct path (pre speaker-cone filter)
            // 4-pass speaker-cone low-pass across the ENTIRE IR: a real 12"
            // guitar speaker rolls everything above ~5 kHz off steeply, so
            // amp fizz never leaks through the cab. The tail takes 2-tap
            // moving averages; the direct tap rides a 1-pole
            // (y = 0.38*x + 0.62*y_prev) per pass so it is filtered too.
            let mut direct_prev = 0.0_f32;
            for _ in 0..4 {
                let direct = 0.38 * ir[0] + 0.62 * direct_prev;
                direct_prev = direct;
                ir[0] = direct;
                let mut prev = direct;
                for x in &mut ir[1..IR_LEN] {
                    let cur = *x;
                    *x = 0.5 * (cur + prev);
                    prev = cur;
                }
            }
        }
    }

    // P6 dense IR: layer a deterministic sparse-reflection scatter under the
    // modal body response of every short (cab/body/plate) IR, so the FIR
    // convolution carries room density instead of a pure EQ curve. The piano
    // soundboard stays a pure modal model (its full-length tail IS the body).
    // GUITAR CAB EXCLUSION: the scatter injects unfiltered 6-24 kHz noise
    // AFTER the speaker-cone low-pass — it would bypass the cab rolloff and
    // re-introduce exactly the HF fizz the cone filter exists to kill. The
    // two guitar cabs (and the piano) keep their pure modal response.
    if !matches!(
        instrument,
        InstrumentKind::Piano | InstrumentKind::ElectricGuitar | InstrumentKind::RockGuitar
    ) {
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

/// Map InstrumentKind to its optional WAV filename under `irs/`.
pub fn ir_filename(instrument: InstrumentKind) -> &'static str {
    match instrument {
        InstrumentKind::Piano => "piano.wav",
        InstrumentKind::ElectricGuitar => "electric_guitar.wav",
        InstrumentKind::Organ => "organ.wav",
        InstrumentKind::BowedStrings => "bowed_strings.wav",
        InstrumentKind::Brass => "brass.wav",
        InstrumentKind::Mallet => "mallet.wav",
        InstrumentKind::Clarinet => "clarinet.wav",
        InstrumentKind::Flute => "flute.wav",
        InstrumentKind::Timpani => "timpani.wav",
        InstrumentKind::Rhodes => "rhodes.wav",
        InstrumentKind::Glockenspiel => "glockenspiel.wav",
        InstrumentKind::Harp => "harp.wav",
        InstrumentKind::PipeOrgan => "pipe_organ.wav",
        InstrumentKind::TechnoVa => "techno_va.wav",
        InstrumentKind::TechnoFm => "techno_fm.wav",
        InstrumentKind::RockGuitar => "rock_guitar.wav",
    }
}

/// Load a mono/stereo WAV IR (f32 or int PCM), downmix to mono, linear-resample
/// to 48 kHz if the source rate differs, fit to `target_len` (truncate with a
/// 16-sample cosine tail fade, or zero-pad), reject non-finite/silent files,
/// and L2-normalize (sqrt(sum(x^2)) == 1) to MATCH generate_ir's convention.
pub fn load_ir_wav(path: &std::path::Path, target_len: usize) -> Result<Vec<f32>, String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;

    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1_i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    if raw.is_empty() {
        return Err("Empty WAV IR".to_string());
    }

    // Downmix to mono
    let mut mono = Vec::with_capacity(raw.len() / channels);
    for frame in raw.chunks(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / channels as f32);
    }

    // Linear resample to 48 kHz if the source rate differs
    let resampled = if spec.sample_rate != SAMPLE_RATE as u32 && spec.sample_rate > 0 {
        let ratio = spec.sample_rate as f64 / SAMPLE_RATE as f64;
        let out_len = ((mono.len() as f64 / ratio).ceil() as usize).min(target_len);
        (0..out_len)
            .map(|i| {
                let pos = i as f64 * ratio;
                let idx = (pos.floor() as usize).min(mono.len() - 1);
                let next = (idx + 1).min(mono.len() - 1);
                let frac = (pos - idx as f64) as f32;
                mono[idx] * (1.0 - frac) + mono[next] * frac
            })
            .collect::<Vec<f32>>()
    } else {
        mono
    };

    // Fit to target_len (truncate with 16-sample cosine fade, or zero-pad)
    let mut out = vec![0.0_f32; target_len];
    let copy_len = resampled.len().min(target_len);
    out[..copy_len].copy_from_slice(&resampled[..copy_len]);
    if resampled.len() > target_len && target_len >= 16 {
        for k in 0..16 {
            let w = 0.5 * (1.0 + (std::f32::consts::PI * (k as f32 + 1.0) / 16.0).cos());
            out[target_len - 16 + k] *= w;
        }
    }

    // Reject silent / non-finite files, then L2-normalize (matches generate_ir).
    if !out.iter().all(|x| x.is_finite()) {
        return Err("Non-finite samples in WAV IR".to_string());
    }
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm < 1e-6 {
        return Err("Silent WAV IR".to_string());
    }
    for x in &mut out {
        *x /= norm;
    }
    Ok(out)
}

/// Try `ir_dir/<slug>.wav`; fall back cleanly to procedural `generate_ir`.
/// Returns ([f32; IR_LEN_MAX], from_wav): the IR buffer upload_ir expects, plus
/// whether it came from a WAV file. target_len is derived per instrument
/// (Piano => IR_LEN_MAX, else => IR_LEN); the WAV is copied into the front of
/// the 2048 buffer and the remainder stays zero.
pub fn load_or_generate_ir(instrument: InstrumentKind, ir_dir: &std::path::Path) -> ([f32; IR_LEN_MAX], bool) {
    let path = ir_dir.join(ir_filename(instrument));
    let target_len = if instrument == InstrumentKind::Piano { IR_LEN_MAX } else { IR_LEN };
    if path.exists() {
        if let Ok(ir) = load_ir_wav(&path, target_len) {
            let mut out = [0.0_f32; IR_LEN_MAX];
            let n = ir.len().min(IR_LEN_MAX);
            out[..n].copy_from_slice(&ir[..n]);
            return (out, true);
        }
    }
    (generate_ir(instrument), false)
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
            InstrumentKind::PipeOrgan,
            InstrumentKind::TechnoVa,
            InstrumentKind::TechnoFm,
            InstrumentKind::RockGuitar,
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

    fn write_test_wav_i16_stereo(path: &std::path::Path) {
        let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        for i in 0..512 {
            let t = i as f32 / 48000.0;
            let v = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * (1.0 - i as f32 / 600.0).max(0.0);
            let s = (v * 16000.0) as i16;
            let s2 = ((v * 0.9) * 16000.0) as i16;
            w.write_sample(s).unwrap();
            w.write_sample(s2).unwrap();
        }
        w.finalize().unwrap();
    }

    fn write_test_wav_f32_mono_44k1(path: &std::path::Path) {
        let spec = hound::WavSpec { channels: 1, sample_rate: 44100, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        for i in 0..500 {
            let t = i as f32 / 44100.0;
            let v = (2.0 * std::f32::consts::PI * 330.0 * t).sin() * (1.0 - i as f32 / 600.0).max(0.0);
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
    }

    #[test]
    fn test_load_ir_wav_i16_stereo_48k() {
        let path = std::env::temp_dir().join(format!("p91_test_i16_{}.wav", std::process::id()));
        write_test_wav_i16_stereo(&path);
        let ir = load_ir_wav(&path, IR_LEN).expect("load ok");
        assert_eq!(ir.len(), IR_LEN);
        assert!(ir.iter().all(|x| x.is_finite()));
        let norm: f32 = ir.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "L2 norm {norm}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_load_ir_wav_f32_mono_44k1() {
        let path = std::env::temp_dir().join(format!("p91_test_f32_{}.wav", std::process::id()));
        write_test_wav_f32_mono_44k1(&path);
        let ir = load_ir_wav(&path, IR_LEN).expect("load ok");
        assert_eq!(ir.len(), IR_LEN);
        assert!(ir.iter().all(|x| x.is_finite()));
        let norm: f32 = ir.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "L2 norm {norm}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_load_or_generate_ir_missing_file_falls_back() {
        let empty = std::env::temp_dir().join(format!("p91_empty_{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        let (ir, from_wav) = load_or_generate_ir(InstrumentKind::ElectricGuitar, &empty);
        assert!(!from_wav);
        let proc = generate_ir(InstrumentKind::ElectricGuitar);
        for (a, b) in ir.iter().zip(proc.iter()) {
            assert_eq!(a, b);
        }
        std::fs::remove_dir_all(&empty).ok();
    }

    #[test]
    fn test_load_or_generate_ir_uses_wav_when_present() {
        let dir = std::env::temp_dir().join(format!("p91_ir_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_test_wav_i16_stereo(&dir.join("electric_guitar.wav"));
        let (ir, from_wav) = load_or_generate_ir(InstrumentKind::ElectricGuitar, &dir);
        assert!(from_wav);
        let norm: f32 = ir.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3);
        std::fs::remove_dir_all(&dir).ok();
    }
}
