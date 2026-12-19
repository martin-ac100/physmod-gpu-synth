// Pass 2: Master Mixdown + 256-Tap FIR Convolution (Cab/Body/Soundboard
// IR) + 8-Channel FDN Reverb (orthogonal feedback delay network) + Doppler Leslie.
// P11 (AC/DC rock guitar): the Marshall Plexi crunch lives HERE — a shared
// bus amp in phase 1 that drives the SUMMED chord, so power chords
// intermodulate like a real amp. The 4x12 Greenback cab IR (phase 3) then
// shapes the distorted output. All other instruments keep the instrument-
// neutral bus (their per-voice physics pass in phys_synth.wgsl carries any
// saturation, e.g. the electric guitar's single tube preamp).
//
// Parallelized: one workgroup of 256 threads — one thread per sample in the block.
//   Phase 1 (all threads): 256-voice dry mix -> (Rock Guitar: shared Plexi
//           bus amp) -> dry_tmp + fx_history ring;
//           FDN delayed reads d[c] = fdn_lines[c*FDN_LEN + (pos - L_c)] for the 8
//           channels. Every FDN delay (1553..7993) exceeds the 256-sample block, so
//           all reads land in stable previous-block slots — no read-back races.
//   Phase 2 (all threads): FDN feedback. Each thread replays the 8 per-channel
//           damping 1-pole states from the block start (recompute-from-scratch — the
//           ONLY intra-block recursion), applies the normalized 8x8 orthogonal
//           (Householder-class, Walsh/Hadamard fast transform) mixer,
//           writes the FDN delay lines (future-block slots), and computes the stereo
//           reverb tap -> reverb_tmp.
//   Phase 3 (all threads): FIR convolution + Doppler Leslie + 800 Hz horn/drum
//           crossover -> sig_tmp.
//   Phase 4 (all threads): output mix + tanh -> stereo_out; thread 0 advances fx_state.
//
// Correctness notes:
// - Ring/buffer indexing relies on (x & mask) being exact under u32 wraparound, since
//   mask+1 (16384 / 8192) divides 2^32.
// - FDN delay-line reads (previous slots) and writes (current slots) never overlap;
//   the damping-state replay is deterministic and identical across threads.
// - fx_state (write_pos + rotor_phase + leslie_lp crossover state + 8 damping
//   states + Leslie motor states) is read by every thread (write_pos/damp/rotor
//   states at the top, rotor angles + speeds + leslie_lp in phase 3) and
//   written by thread 0 only, after a final barrier.

const TWO_PI: f32 = 6.28318530718;
const IR_LEN: u32 = 256u;
const FX_RING_LEN: u32 = 16384u;
const FX_RING_MASK: u32 = 16383u;
const FDN_LEN: u32 = 8192u;
const FDN_MASK: u32 = 8191u;
const BLOCK_N: u32 = 256u;

// FDN delay-line lengths (samples): pairwise-prime for dense echo density, and all
// > BLOCK_N so every in-block read hits a stable previous-block slot.
// P6: 4 -> 8 channels. The upper four primes continue the dense-echo family;
// 8 pairwise-prime lines give ~2x the echo density of 4 and a smoother decay
// envelope (more independent round-trip paths through the network).
const FDN_D0: u32 = 1553u;
const FDN_D1: u32 = 2311u;
const FDN_D2: u32 = 3571u;
const FDN_D3: u32 = 5101u;
const FDN_D4: u32 = 5903u;
const FDN_D5: u32 = 6857u;
const FDN_D6: u32 = 7451u;
const FDN_D7: u32 = 7993u;

// 1st-order ADAA (analytic derivative adaptation) tanh — copied from
// phys_synth.wgsl: a memoryless tanh(u) sampled per-sample folds its
// harmonics above Nyquist; ADAA instead evaluates the DIVIDED DIFFERENCE of
// the exact antiderivative F(u) = log(cosh(u)) = |u| + log(1 + exp(-2|u|))
// - ln2 (F' = tanh, F(0) = 0, overflow-safe: exp(-2|u|) <= 1 for all real u)
// over the one-sample interval [u_prev, u] — the band-limited slope the
// ear actually hears. |diff| < 1e-4 collapses to the midpoint tanh.
fn adaa_tanh_F(u: f32) -> f32 {
    let a = abs(u);
    return a + log(1.0 + exp(-2.0 * a)) - 0.69314718;
}
fn adaa_tanh(u: f32, u_prev: f32) -> f32 {
    let diff = u - u_prev;
    if (abs(diff) < 1e-4) {
        return tanh(0.5 * (u + u_prev));
    }
    return (adaa_tanh_F(u) - adaa_tanh_F(u_prev)) / diff;
}

struct GlobalUniforms {
    instrument: u32,
    sample_rate: f32,
    block_size: u32,
    master_gain: f32,
    pitch_bend_ratio: f32,
    mod_wheel: f32,
    time_sec: f32,
    sustain_pedal: u32,
};

struct InstrumentParams {
    piano_hammer_hardness: f32,
    piano_string_damping: f32,
    piano_detune_cents: f32,
    piano_stiffness: f32,

    guitar_pluck_pos: f32,
    guitar_pickup_pos: f32,
    guitar_damping: f32,
    guitar_drive: f32,

    organ_drawbars_a: vec4<f32>,
    organ_drawbars_b: vec4<f32>,
    organ_drawbar_9: f32,
    organ_percussion: f32,
    organ_leslie_speed: f32,
    organ_leslie_mix: f32,

    bow_pressure: f32,
    bow_velocity: f32,
    bow_position: f32,
    bow_vibrato_depth: f32,

    brass_breath: f32,
    brass_lip_tension: f32,
    brass_bell_bright: f32,
    brass_growl: f32,

    mallet_hardness: f32,
    mallet_decay: f32,
    mallet_inharmonic: f32,
    mallet_tremolo: f32,

    clarinet_reed_stiffness: f32,
    clarinet_breath: f32,
    clarinet_bore_loss: f32,
    clarinet_vibrato: f32,

    flute_breath: f32,
    flute_jet_aim: f32,
    flute_air_noise: f32,
    flute_vibrato: f32,

    timpani_hardness: f32,
    timpani_decay: f32,
    timpani_inharmonic: f32,
    timpani_boom: f32,

    rhodes_tone: f32,
    rhodes_tremolo: f32,
    rhodes_decay: f32,
    rhodes_buzz: f32,

    glock_decay: f32,
    glock_brightness: f32,
    glock_hardness: f32,
    glock_damp: f32,

    harp_pluck_pos: f32,
    harp_string_damp: f32,
    harp_body_mix: f32,
    harp_brightness: f32,

    ir_mix: f32,
    reverb_mix: f32,
    reverb_decay: f32,
    reverb_damping: f32,
};

// 80 bytes, 16-aligned: write cursor into fx_history + HORN rotor phase
// (revolutions, integrated per block) + the stereo 800 Hz Leslie crossover LP
// states (leslie_lp_l/r — the DRUM lowpass carried across blocks; they occupy
// the former _p1/_p2 pad slots at offsets 8/12), the 8 FDN channel damping
// 1-pole states as two vec4s (offsets 16 and 32, matching Rust damp[0..8]),
// then the P7 ballistic Leslie motor speeds (horn/drum, rev/s) + drum phase +
// tail pad + the stereo master DC blocker state (offsets 64-79).
// NOTE: scalar padding, NOT vec3 — naga gives vec3 a 16-byte align+size, which
// would desync the struct from the Rust mirror.
struct FxState {
    write_pos: u32,
    rotor_phase: f32,
    leslie_lp_l: f32,
    leslie_lp_r: f32,
    damp_a: vec4<f32>,
    damp_b: vec4<f32>,
    horn_speed: f32,
    drum_speed: f32,
    drum_phase: f32,
    _p3: f32,
    // Master-stage DC blocker state (post-tanh 1-pole HP, pole 0.9985 ~ 11 Hz):
    // stereo x[n-1] / y[n-1], updated once per block by thread 0.
    dc_x_prev: vec2<f32>,
    dc_y_prev: vec2<f32>,
};

@group(0) @binding(0) var<uniform> globals: GlobalUniforms;
@group(0) @binding(1) var<uniform> params: InstrumentParams;
@group(0) @binding(2) var<storage, read> voice_out: array<f32>;        // [256 * block_size]
@group(0) @binding(3) var<storage, read> ir_taps: array<f32, 2048>;    // Instrument Soundboard/Cab/Body IR (piano uses all 2048)
@group(0) @binding(4) var<storage, read_write> fx_history: array<vec2<f32>>; // [16384] stereo dry history
@group(0) @binding(5) var<storage, read_write> fx_state: FxState;
@group(0) @binding(6) var<storage, read_write> stereo_out: array<f32>; // [block_size * 2]
@group(0) @binding(7) var<storage, read_write> fdn_lines: array<f32>;  // [8 * FDN_LEN] FDN feedback delay lines
@group(0) @binding(8) var<storage, read_write> symp_bus: array<f32>; // [256] sympathetic resonance bus

// Workgroup-shared per-sample temporaries (14 KB total — under the 16 KB
// Vulkan minimum guarantee).
var<workgroup> dry_tmp: array<vec2<f32>, 256>;
var<workgroup> fdn_d: array<vec4<f32>, 256>;     // FDN delayed reads, channels 0-3
var<workgroup> fdn_d_b: array<vec4<f32>, 256>;   // FDN delayed reads, channels 4-7
var<workgroup> reverb_tmp: array<vec2<f32>, 256>;
var<workgroup> sig_tmp: array<vec2<f32>, 256>;

// Read absolute (unmasked) ring slot p: current-block slots (p - wpos0 < 256,
// underflow-safe because 2^32 mod 16384 == 0) come from dry_tmp; everything
// older is a stable fx_history entry from previous blocks.
fn read_hist(p: u32, wpos0: u32) -> vec2<f32> {
    let j = p - wpos0;
    if (j < BLOCK_N) {
        return dry_tmp[j];
    }
    return fx_history[p & FX_RING_MASK];
}

// Fractionally-delayed read of ring slot (pos - delay).
fn read_hist_linear(pos: u32, wpos0: u32, delay: f32) -> vec2<f32> {
    let d0 = u32(floor(delay));
    let frac = delay - f32(d0);
    let a = read_hist(pos - d0, wpos0);
    let b = read_hist(pos - d0 - 1u, wpos0);
    return mix(a, b, frac);
}

// Leslie 800 Hz crossover: replay the block's DRUM rotor output through a
// stereo 1-pole lowpass, returning the LP state after sample j_max (inclusive).
// Deterministic recompute-from-scratch — the same pattern as the FDN
// damping-state replay: drum(j) is rebuilt from the block-start rotor state
// with the IDENTICAL formula used by the phase-3 drum read, so every thread
// lands on the same state after the same number of steps and NO cross-thread
// workgroup storage is needed (all 14 KB of it is live until phase 4).
// a_xo = exp(-2*pi*800/sr) ~= 0.9006 @ 48 kHz -> -3 dB at 800 Hz.
fn drum_lp_state(seed: vec2<f32>, ds: f32, wpos0: u32, j_max: u32, sr: f32) -> vec2<f32> {
    let a_xo = exp(-TWO_PI * 800.0 / sr);
    var lp = seed;
    for (var j = 0u; j <= j_max; j++) {
        let aj = TWO_PI * (fx_state.drum_phase + ds * (f32(j) / sr));
        let dl = 48.0 + 36.0 * sin(aj + 1.7);
        let dr = 48.0 + 36.0 * cos(aj + 1.7);
        let wpos = wpos0 + j;
        let dml = read_hist_linear(wpos, wpos0, dl).x * (0.70 + 0.30 * sin(aj));
        let dmr = read_hist_linear(wpos, wpos0, dr).y * (0.70 + 0.30 * cos(aj));
        lp += (1.0 - a_xo) * (vec2<f32>(dml, dmr) - lp);
    }
    return lp;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Uniform guard: this kernel is specialized for the 256-sample block.
    if (globals.block_size != BLOCK_N) {
        return;
    }
    let s = gid.x; // 0..255, one sample per thread
    let wpos0 = fx_state.write_pos;
    let wpos = wpos0 + s; // absolute ring slot of this sample
    let damp_seed = fx_state.damp_a; // previous block's final damping states (ch 0-3)
    let damp_seed_b = fx_state.damp_b; // (ch 4-7)
    let sr = globals.sample_rate;

    // --- Phase 1: dry mix + shared Marshall Plexi bus amp, history write, FDN reads ---
    var dry_l = 0.0;
    var dry_r = 0.0;
    for (var v = 0u; v < 256u; v++) {
        let samp = voice_out[v * BLOCK_N + s];
        let pan = f32(v & 7u) / 7.0;
        dry_l += samp * (1.0 - pan * 0.28);
        dry_r += samp * (0.72 + pan * 0.28);
    }

    // Stage the RAW dry mix into sig_tmp so each thread can read its neighbor's
    // raw sample for the ADAA divided difference (sig_tmp is dead storage until
    // phase 3 overwrites it — no conflict; one thread writes/reads its own slot
    // and s-1 after the barrier).
    let dry_raw = vec2<f32>(dry_l, dry_r);
    sig_tmp[s] = dry_raw;
    workgroupBarrier();

    var dry = dry_raw;
    if (globals.instrument == 15u) {
        // Marshall Plexi shared bus crunch: the WHOLE mix (a power chord's two
        // notes included) is driven through one amp, so simultaneous notes
        // intermodulate exactly like a real tube amp — per-voice distortion
        // could never do that. The 4x12 Greenback cab IR (phase 3 FIR) then
        // filters the amp output. Moderate, open AC/DC crunch (not a 25x
        // buzzsaw): drive 1.6 .. 9.6 across guitar_drive.
        let drive = 1.6 + params.guitar_drive * 8.0;
        // ADAA previous-sample reference: the previous thread's raw dry mix,
        // pushed through the SAME preamp transfer so the divided-difference
        // interval [u_prev, u] lives in one domain. At s == 0 there is no
        // previous sample in the block, so use this sample itself (diff = 0 ->
        // midpoint-tanh path).
        var prev_raw = sig_tmp[s];
        if (s > 0u) {
            prev_raw = sig_tmp[s - 1u];
        }
        // Preamp stage: asymmetric tube transfer (even harmonics) +
        // band-limited saturation, per channel — each channel's ADAA
        // divided-difference interval uses ITS OWN previous-sample
        // reference (prev_raw.y for the right channel).
        let pu_l = prev_raw.x * drive;
        let pu_r = prev_raw.y * drive;
        let pu_asym_l = pu_l + 0.20 * (pu_l * pu_l) / (1.0 + abs(pu_l));
        let pu_asym_r = pu_r + 0.20 * (pu_r * pu_r) / (1.0 + abs(pu_r));
        let u_l = dry.x * drive;
        let u_r = dry.y * drive;
        let uas_l = u_l + 0.20 * (u_l * u_l) / (1.0 + abs(u_l));
        let uas_r = u_r + 0.20 * (u_r * u_r) / (1.0 + abs(u_r));
        let s1_l = adaa_tanh(uas_l, pu_asym_l);
        let s1_r = adaa_tanh(uas_r, pu_asym_r);
        // Power stage: output saturation + level trim (bounded, no DC ramp —
        // the master DC blocker downstream is the backstop).
        let p_gain = 1.2 + params.guitar_drive * 1.4;
        dry = vec2<f32>(tanh(s1_l * p_gain) * 0.70, tanh(s1_r * p_gain) * 0.70);
        dry_l = dry.x;
        dry_r = dry.y;
    }

    fx_history[wpos & FX_RING_MASK] = dry; // consumed by FUTURE blocks
    dry_tmp[s] = dry;

    // Sympathetic resonance bus: this block's mono dry mix (clamped stereo
    // sum), one slot per sample thread — each thread writes ONLY its own
    // slot. Consumed by pass 1 (phys_synth) on the NEXT block: a natural
    // 5.33 ms soundboard propagation delay with zero intra-dispatch races
    // (write and read live in different dispatches). Piano + Harp strings
    // add bus * 0.0018 per sample while held or sustain-pedaled.
    symp_bus[s] = clamp(0.5 * (dry.x + dry.y), -1.0, 1.0);

    // FDN delayed reads — all land in previous-block slots (delays > block), so
    // they are stable storage entries, not this dispatch's pending writes.
    fdn_d[s] = vec4<f32>(
        fdn_lines[0 * FDN_LEN + ((wpos - FDN_D0) & FDN_MASK)],
        fdn_lines[1 * FDN_LEN + ((wpos - FDN_D1) & FDN_MASK)],
        fdn_lines[2 * FDN_LEN + ((wpos - FDN_D2) & FDN_MASK)],
        fdn_lines[3 * FDN_LEN + ((wpos - FDN_D3) & FDN_MASK)]
    );
    fdn_d_b[s] = vec4<f32>(
        fdn_lines[4 * FDN_LEN + ((wpos - FDN_D4) & FDN_MASK)],
        fdn_lines[5 * FDN_LEN + ((wpos - FDN_D5) & FDN_MASK)],
        fdn_lines[6 * FDN_LEN + ((wpos - FDN_D6) & FDN_MASK)],
        fdn_lines[7 * FDN_LEN + ((wpos - FDN_D7) & FDN_MASK)]
    );

    workgroupBarrier();

    // --- Phase 2: FDN feedback (replay damping states, 8x8 mix, write, tap) ---
    let damp_a = clamp(params.reverb_damping, 0.0, 0.9);
    let fb = clamp(params.reverb_decay, 0.0, 0.98);

    // Replay the 8 damping 1-pole states from the block start. dp[c] = (1-a)*d[c]
    // + a*dp[c]; deterministic and identical for every thread, so each lands on its
    // own sample's state after s+1 steps.
    var dp = damp_seed;
    var dpb = damp_seed_b;
    for (var j = 0u; j <= s; j++) {
        dp = mix(fdn_d[j], dp, damp_a);
        dpb = mix(fdn_d_b[j], dpb, damp_a);
    }
    // dp/dpb = damping states at sample s (channels 0-3 / 4-7).

    // Normalized 8x8 orthogonal mixer (Walsh/Hadamard fast transform, Householder-
    // class: symmetric, involutory up to scale, norm-preserving) scaled by fb.
    // Fast WHT: stage 1 = adjacent pairs (0,1)(2,3)(4,5)(6,7); stage 2 = stride-2
    // pairs (0,2)(1,3)(4,6)(5,7); stage 3 = stride-4 pairs (0,4)(1,5)(2,6)(3,7).
    let h1a = vec4<f32>(dp.x + dp.y, dp.x - dp.y, dp.z + dp.w, dp.z - dp.w);
    let h1b = vec4<f32>(dpb.x + dpb.y, dpb.x - dpb.y, dpb.z + dpb.w, dpb.z - dpb.w);
    let h2a = vec4<f32>(h1a.x + h1a.z, h1a.y + h1a.w, h1a.x - h1a.z, h1a.y - h1a.w);
    let h2b = vec4<f32>(h1b.x + h1b.z, h1b.y + h1b.w, h1b.x - h1b.z, h1b.y - h1b.w);
    // 1/sqrt(8) normalization — orthogonal, so the fb*0.98 loop stays stable.
    let m_a = fb * 0.353553390593 * vec4<f32>(
        h2a.x + h2b.x, h2a.y + h2b.y, h2a.z + h2b.z, h2a.w + h2b.w);
    let m_b = fb * 0.353553390593 * vec4<f32>(
        h2a.x - h2b.x, h2a.y - h2b.y, h2a.z - h2b.z, h2a.w - h2b.w);

    // Write mixed feedback + mono dry input into the FDN delay lines (current-block
    // slots, read only by FUTURE blocks — no intra-dispatch write/read race).
    let fdn_in = 0.5 * (dry.x + dry.y);
    let wp = wpos & FDN_MASK;
    fdn_lines[0 * FDN_LEN + wp] = m_a.x + fdn_in;
    fdn_lines[1 * FDN_LEN + wp] = m_a.y + fdn_in;
    fdn_lines[2 * FDN_LEN + wp] = m_a.z + fdn_in;
    fdn_lines[3 * FDN_LEN + wp] = m_a.w + fdn_in;
    fdn_lines[4 * FDN_LEN + wp] = m_b.x + fdn_in;
    fdn_lines[5 * FDN_LEN + wp] = m_b.y + fdn_in;
    fdn_lines[6 * FDN_LEN + wp] = m_b.z + fdn_in;
    fdn_lines[7 * FDN_LEN + wp] = m_b.w + fdn_in;

    // Stereo reverb tap: reversed channel weighting decorrelates L/R; weights
    // taper across the 8 lines (sum ~4.3, scaled to match the old 4-line level).
    let rv_l = (dp.x * 1.00 + dp.y * 0.85 + dp.z * 0.70 + dp.w * 0.55
              + dpb.x * 0.45 + dpb.y * 0.35 + dpb.z * 0.25 + dpb.w * 0.18) * 0.085;
    let rv_r = (dpb.w * 1.00 + dpb.z * 0.85 + dpb.y * 0.70 + dpb.x * 0.55
              + dp.w * 0.45 + dp.z * 0.35 + dp.y * 0.25 + dp.x * 0.18) * 0.085;
    reverb_tmp[s] = vec2<f32>(rv_l, rv_r);

    workgroupBarrier();

    // --- Phase 3: FIR convolution + Doppler Leslie -> sig_tmp ---
    // Grand Piano soundboard IR uses the full 2048-tap window (matches Rust
    // IR_LEN_MAX); every other instrument uses the short 256-tap IR, so the loop
    // bound is instrument-dependent and the zero-padded tail is never read.
    var ir_len: u32 = IR_LEN;
    if (globals.instrument == 0u) {
        ir_len = 2048u;
    }
    var ir_l = 0.0;
    var ir_r = 0.0;
    if (params.ir_mix > 0.01) {
        for (var k = 0u; k < ir_len; k++) {
            let tap = ir_taps[k];
            var h: vec2<f32>;
            if (k <= s) {
                h = dry_tmp[s - k]; // current block, written this dispatch
            } else {
                h = fx_history[(wpos - k) & FX_RING_MASK]; // previous block
            }
            ir_l += h.x * tap;
            ir_r += h.y * tap;
        }
    }
    var sig_l = mix(dry_l, ir_l, params.ir_mix);
    var sig_r = mix(dry_r, ir_r, params.ir_mix);

    // Organ: ballistic DUAL-ROTOR Leslie (P7). Two rotors — a lighter, faster
    // HORN and a heavier, slower DRUM (0.55x) — each with its own integrated
    // phase and motor-inertia speed (fx_state.horn_speed/drum_speed slew toward
    // the target once per block, thread 0). The two decorrelated Doppler
    // sources beat into the classic rotary chorus; the horn carries the wider
    // Doppler + brighter beaming AM, the drum the broader slow AM. Speed is
    // integrated per block from the ballistic state — never speed*absolute
    // wall time, which teleported the rotor on speed changes.
    // 800 Hz CROSSOVER: a real Leslie's treble horn radiates the highs while
    // the bass drum owns the lows — the horn path is highpassed with a
    // 1-sample difference (state-free, and exact across block boundaries:
    // rot(s-1) is the TRUE previous sample; at s=0 the ring underflow
    // resolves to the correct fx_history slot), the drum path is lowpassed
    // with the stereo 1-pole carried in fx_state.leslie_lp_l/r (deterministic
    // replay, see drum_lp_state). Fundamentals reach the output through the
    // drum LP + the dry/IR signal; the horn adds the Doppler sparkle.
    if (globals.instrument == 2u && params.organ_leslie_mix > 0.01) {
        let hs = fx_state.horn_speed;
        let ds = fx_state.drum_speed;
        let angle_h = TWO_PI * (fx_state.rotor_phase + hs * (f32(s) / sr));
        let d_l = 64.0 + 48.0 * sin(angle_h);
        let d_r = 64.0 + 48.0 * cos(angle_h);
        let rot_l = read_hist_linear(wpos, wpos0, d_l).x * (0.62 + 0.38 * sin(angle_h));
        let rot_r = read_hist_linear(wpos, wpos0, d_r).y * (0.62 + 0.38 * cos(angle_h));
        // Horn highs: difference highpass — rot at the PREVIOUS sample.
        let angle_hp = TWO_PI * (fx_state.rotor_phase + hs * ((f32(s) - 1.0) / sr));
        let rot_l_prev = read_hist_linear(wpos - 1u, wpos0, 64.0 + 48.0 * sin(angle_hp)).x * (0.62 + 0.38 * sin(angle_hp));
        let rot_r_prev = read_hist_linear(wpos - 1u, wpos0, 64.0 + 48.0 * cos(angle_hp)).y * (0.62 + 0.38 * cos(angle_hp));
        // Drum lows: stereo 1-pole LP at 800 Hz, replayed from the carried state.
        let drum_low = drum_lp_state(vec2<f32>(fx_state.leslie_lp_l, fx_state.leslie_lp_r), ds, wpos0, s, sr);
        let les_l = (rot_l - rot_l_prev) * 0.60 + drum_low.x * 0.40;
        let les_r = (rot_r - rot_r_prev) * 0.60 + drum_low.y * 0.40;
        sig_l = mix(sig_l, les_l, params.organ_leslie_mix);
        sig_r = mix(sig_r, les_r, params.organ_leslie_mix);
    }

    sig_tmp[s] = vec2<f32>(sig_l, sig_r);

    workgroupBarrier();

    // --- Phase 4: output mix + tanh -> master DC blocker ---
    // MEASURED (2026-12-14): the tanh stage rectifies asymmetric
    // (even-harmonic) waveforms into quasi-DC — the brass voice carried
    // +0.006 DC post-tanh even with a DC-free pre-tanh signal. Per-voice
    // servos cannot cancel rectification of the MIX under polyphony or wet
    // FX, so the master stage gets its own blocker. The tanh'd block is
    // staged into sig_tmp (sig_tmp is written once per index here and read
    // only by its own thread — no extra workgroup memory), then thread 0
    // pushes the whole block through a stereo 1-pole highpass (pole 0.9985
    // ~ 11 Hz) with cross-block state in fx_state. Fundamentals (>= 27.5 Hz,
    // piano A0) pass with < 1% attenuation; DC and sub-11 Hz drift are
    // removed for ALL instruments at any polyphony.
    let out_l = sig_tmp[s].x + reverb_tmp[s].x * params.reverb_mix;
    let out_r = sig_tmp[s].y + reverb_tmp[s].y * params.reverb_mix;
    sig_tmp[s] = vec2<f32>(
        tanh(out_l * globals.master_gain),
        tanh(out_r * globals.master_gain)
    );

    // Final barrier: every thread has finished reading fx_state before thread 0
    // advances it.
    workgroupBarrier();
    if (s == 0u) {
        // Master DC blocker: y = x - x[n-1] + a*y[n-1] per channel.
        let a_dc = 0.9985;
        var dc_x = fx_state.dc_x_prev;
        var dc_y = fx_state.dc_y_prev;
        for (var j = 0u; j < BLOCK_N; j++) {
            let x = sig_tmp[j];
            let y = x - dc_x + a_dc * dc_y;
            stereo_out[j * 2u] = y.x;
            stereo_out[j * 2u + 1u] = y.y;
            dc_x = x;
            dc_y = y;
        }
        fx_state.dc_x_prev = dc_x;
        fx_state.dc_y_prev = dc_y;
        // Replay the whole block to get the final damping states for the next block.
        var dpf = damp_seed;
        var dpfb = damp_seed_b;
        for (var j = 0u; j < BLOCK_N; j++) {
            dpf = mix(fdn_d[j], dpf, damp_a);
            dpfb = mix(fdn_d_b[j], dpfb, damp_a);
        }
        fx_state.write_pos = (wpos0 + BLOCK_N) & FX_RING_MASK;
        fx_state.damp_a = dpf;
        fx_state.damp_b = dpfb;
        // Leslie crossover LP state: replay the WHOLE block's drum through the
        // 800 Hz 1-pole (identical deterministic replay as phase 3) and carry
        // the end state. Must run BEFORE the motor-speed update below so the
        // replay uses the block-start drum_speed, matching phase 3 exactly.
        // Zeroed whenever the crossover is inactive, so a later organ note
        // starts from a clean state.
        if (globals.instrument == 2u && params.organ_leslie_mix > 0.01) {
            let lp_end = drum_lp_state(
                vec2<f32>(fx_state.leslie_lp_l, fx_state.leslie_lp_r),
                fx_state.drum_speed, wpos0, BLOCK_N - 1u, sr);
            fx_state.leslie_lp_l = lp_end.x;
            fx_state.leslie_lp_r = lp_end.y;
        } else {
            fx_state.leslie_lp_l = 0.0;
            fx_state.leslie_lp_r = 0.0;
        }
        // P7 ballistic Leslie motors: slew the horn/drum speeds toward the
        // target (motor inertia — real Leslie transitions take seconds). The
        // horn rotor is lighter (slews 1.3x faster than the drum). Phases are
        // integrated from the block-start speeds (wrapped to [0,1) so f32
        // precision never degrades with uptime).
        let tgt = mix(0.8, 6.8, clamp(params.organ_leslie_speed + globals.mod_wheel, 0.0, 1.0));
        let slew = 0.0015; // ~3.5 s time constant @ 5.33 ms blocks
        let horn2 = fx_state.horn_speed + (tgt - fx_state.horn_speed) * slew * 1.3;
        let drum2 = fx_state.drum_speed + (tgt - fx_state.drum_speed) * slew;
        fx_state.horn_speed = horn2;
        fx_state.drum_speed = drum2;
        fx_state.rotor_phase = fract(fx_state.rotor_phase + horn2 * f32(BLOCK_N) / sr);
        fx_state.drum_phase = fract(fx_state.drum_phase + drum2 * f32(BLOCK_N) / sr);
    }
}