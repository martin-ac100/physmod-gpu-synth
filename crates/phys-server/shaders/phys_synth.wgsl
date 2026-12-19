// Pass 1: 256-Voice GPU Physical Modeling Compute Shader (16 Engines:
//   12 physical instruments + 4 preset-bank engines)
//   0 = Grand Piano (Waveguide + 2nd-order stiffness dispersion all-pass + hammer + 3-string detune)
//   1 = Electric Guitar (Extended Karplus-Strong + pluck/pickup comb filters)
//   2 = Hammond B3 Organ (9 drawbars + 2nd/3rd harmonic percussion + key click + leakage)
//   3 = Bowed Strings (dual-delay-line Helmholtz: nut/bridge traveling waves + Smith friction table + DC servo)
//   4 = Brass (full-period bore + compressive lip valve + in-loop bell LP => full harmonic series)
//   5 = Mallet Percussion (P5: 8-mode COUPLED 2-pole modal bank + vibraphone motor)
//   6 = Clarinet (single-reed jet valve + closed-open bore => odd-harmonic quarter-wave)
//   7 = Flute (air-jet saturation + open bore, breathy)
//   8 = Timpani (membrane modal bank + air boom)
//   9 = Rhodes EP (tine modal bank + tone-bar ring mod + tremolo)
//   10 = Glockenspiel (free-free steel bar modes)
//   11 = Harp (plucked waveguide + fixed soundboard resonances)
//   12 = Pipe Organ (additive flue/reed stops + chiff + wind noise)
//   13 = Techno VA Synth (polyBLEP supersaw + resonant 2-pole LP + ADAA drive)
//   14 = Techno FM Synth (2-op FM + phase feedback + index envelope)
//   15 = Rock Guitar (bright humbucker KS -> shared Plexi bus in fx_mix)
//
// Dispatch: MAX_VOICES/64 workgroups of 64 threads — one thread per voice,
// each a serial per-sample physics loop. Inactive voices early-out (cheap).
//
// Waveguide fractional delays use a 1st-order Thiran all-pass (FLAT magnitude
// response — linear interpolation acted as a pitch-dependent lowpass inside
// the feedback loop) and every waveguide loop subtracts the phase delay of its
// in-loop filters (all-passes + damper lowpass) from the period, so notes play
// at the requested pitch instead of flat.

const TWO_PI: f32 = 6.28318530718;
const DELAY_LEN: u32 = 2048u;
const DELAY_MASK: u32 = 2047u;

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

struct VoiceState {
    freq_hz: f32,
    velocity: f32,
    gate: u32,
    is_active: u32,

    write_pos: u32,
    exciter_samples: u32,
    rng_state: u32,
    age_samples: u32,

    lp_state: f32,
    ap_state1: f32,
    ap_state2: f32,
    env_level: f32,

    phase_main: f32,
    phase_sub: f32,
    phase_sup: f32,
    energy: f32,

    modal_y1: vec4<f32>,  // P5: 8-mode bank — modes 0-3 y[n-1]
    modal_y2: vec4<f32>,  // P5: 8-mode bank — modes 0-3 y[n-2]
    modal_y3: vec4<f32>,  // P5: 8-mode bank — modes 4-7 y[n-1]
    modal_y4: vec4<f32>,  // P5: 8-mode bank — modes 4-7 y[n-2]

    // Thiran fractional-delay filter states (mirror of Rust VoiceState).
    // fd_y_prev = the centered-Thiran feedback state (only field still used);
    // fd_x_prev / fd2_* are legacy padding kept for 16-byte struct alignment.
    fd_x_prev: f32,
    fd_y_prev: f32,
    fd2_x_prev: f32,
    fd2_y_prev: f32,

    // P8 multi-timbral: instrument this voice was allocated under + tail pad.
    instrument: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> globals: GlobalUniforms;
@group(0) @binding(1) var<uniform> params: InstrumentParams;
@group(0) @binding(2) var<storage, read_write> voices: array<VoiceState, 256>;
@group(0) @binding(3) var<storage, read_write> delay_lines: array<f32>; // [256 * 2048]
@group(0) @binding(4) var<storage, read_write> voice_out: array<f32>;   // [256 * block_size]
@group(0) @binding(5) var<storage, read> symp_bus: array<f32>; // [block_size] previous-block mono dry mix

// xorshift RNG: state passed by value, returned via struct (naga 23.1's
// SPIR-V backend panics on ptr<function> writeback across function boundaries).
struct RandOut { value: f32, state: u32 };
fn next_rand(x0: u32) -> RandOut {
    var x = x0;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    var r: RandOut;
    r.value = (f32(x & 0xFFFFu) / 32768.0) - 1.0;
    r.state = x;
    return r;
}

// Linear-interpolated delay tap. The mix of two adjacent taps is a
// pitch-dependent lowpass (|H(pi)| = |1 - 2*frac|), so prefer this for
// output-only reads — BUT the guitar pluck tap DOES feed the loop, so the
// age guard below is mandatory there: without it, a stolen / re-triggered
// voice (note_on resets write_pos without clearing the slice) would inject
// the previous voice's stale waveform into its feedback loop.
fn read_delay_linear(base: u32, write_pos: u32, age: u32, delay_samples: f32) -> f32 {
    let d_int = u32(floor(delay_samples));
    let frac = delay_samples - f32(d_int);
    let x0 = select(0.0, delay_lines[base + ((write_pos - d_int) & DELAY_MASK)], age > d_int);
    let x1 = select(0.0, delay_lines[base + ((write_pos - d_int - 1u) & DELAY_MASK)], age > (d_int + 1u));
    return mix(x0, x1, frac);
}

// Centered 1st-order Thiran fractional delay for feedback-loop reads (Laakso /
// Välimäki, "Splitting the Unit Delay", IEEE SPM 1996). FLAT magnitude response
// at any pitch; the integer part is split at HALF a sample so the fractional
// part Delta lives in [0.5, 1.5) and the all-pass coefficient
// eta = (1-Delta)/(1+Delta) stays in (-0.2, +1/3] — the pole NEVER approaches
// the unit circle. (The old [0,1) split drove c -> -1 as frac -> 0, parking the
// pole at z = -1 (Nyquist): clicks whenever pitch bend / vibrato crossed an
// integer delay.) Total delay = d_int + Delta = delay_samples exactly at DC, so
// the pitch compensation elsewhere is unchanged.
// The age guard zeroes any read older than this note's own writes: note_on
// resets write_pos WITHOUT clearing delay_lines (a separate GPU buffer), so a
// stolen or re-triggered voice would otherwise feed stale waveform garbage into
// its loop. Reads with age <= the tap distance are silence; the loop bootstraps
// from its own fresh exciter once enough samples have been written.
struct ThiranOut { value: f32, y_prev: f32 };
// `mask` generalizes the ring wrap so a voice can run SUB-LINES inside its
// 2048-float slice (e.g. the dual-delay-line bowed string uses two 1024-sample
// lines: mask 1023u at offsets dl_base and dl_base + 1024u). 2^32 is a multiple
// of 1024 and 2048, so the u32 underflow of (write_pos - d_int) still lands on
// the correct ring slot after `& mask`.
fn read_delay_thiran_masked(base: u32, write_pos: u32, age: u32, delay_samples: f32, y_prev0: f32, mask: u32) -> ThiranOut {
    let d_clamped = max(delay_samples, 1.5);
    let d_int = u32(floor(d_clamped - 0.5));   // >= 1
    let delta = d_clamped - f32(d_int);        // [0.5, 1.5)
    let eta = (1.0 - delta) / (1.0 + delta);   // (-0.2, +0.333]
    let x0 = select(0.0, delay_lines[base + ((write_pos - d_int) & mask)], age > d_int);
    let x1 = select(0.0, delay_lines[base + ((write_pos - d_int - 1u) & mask)], age > (d_int + 1u));
    // y[n] = eta*(x[n] - y[n-1]) + x[n-1]  <->  H(z) = (eta + z^-1)/(1 + eta z^-1)
    let y = eta * (x0 - y_prev0) + x1;
    var r: ThiranOut;
    r.value = y;
    r.y_prev = y;
    return r;
}
fn read_delay_thiran(base: u32, write_pos: u32, age: u32, delay_samples: f32, y_prev0: f32) -> ThiranOut {
    return read_delay_thiran_masked(base, write_pos, age, delay_samples, y_prev0, DELAY_MASK);
}

// Phase delay (in samples) at angular frequency w for pitch compensation.
// 1st-order all-pass H(z) = (-k + z^-1)/(1 - k z^-1):
//   tau(w) = 1 + 2*atan2(k sin w, 1 - k cos w)/w   (-> (1+k)/(1-k) at DC)
fn ap_phase_delay(k: f32, w: f32) -> f32 {
    let w_safe = max(w, 1e-5);
    return 1.0 + 2.0 * atan2(k * sin(w_safe), 1.0 - k * cos(w_safe)) / w_safe;
}
// 1-pole lowpass H(z) = (1-a)/(1 - a z^-1):
//   tau(w) = atan2(a sin w, 1 - a cos w)/w          (-> a/(1-a) at DC)
fn lp_phase_delay(a: f32, w: f32) -> f32 {
    let w_safe = max(w, 1e-5);
    return atan2(a * sin(w_safe), 1.0 - a * cos(w_safe)) / w_safe;
}

// 1st-order all-pass filter for string stiffness dispersion (stretches upper
// partials sharp). State in/out by value via struct (see RandOut note above).
struct AllPassOut { value: f32, state: f32 };
fn allpass_1(x: f32, coeff: f32, state0: f32) -> AllPassOut {
    let y = -coeff * x + state0;
    var r: AllPassOut;
    r.value = y;
    r.state = x + coeff * y;
    return r;
}

// 1st-order ADAA (analytic derivative adaptation) tanh — the guitar tube
// preamp's aliasing fix. A memoryless tanh(u) sampled per-sample folds its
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

// Hammond tonewheel foldback: real tonewheels cap at ~5920 Hz (wheel 91).
// A drawbar whose harmonic ratio*K exceeds the wheel ceiling folds DOWN by
// octaves (ratio halved, max 3) instead of running past the physical wheel
// limit / aliasing. base_f is the played fundamental; K the drawbar ratio.
fn foldback_ratio(base_f: f32, ratio: f32) -> f32 {
    var r = ratio;
    var n = 0u;
    while (base_f * r > 5920.0 && n < 3u) {
        r *= 0.5;
        n += 1u;
    }
    return r;
}

// ==================== Band-limited oscillator primitives (Techno VA) ====================
// Quadratic polyBLEP step correction: t is the phase distance from a
// discontinuity within [0, dt); returns a 1 -> 0 ramp replacing the instant
// step with a smooth one-sample-interval transition. dt = freq/sr. For an
// edge with level change delta (new = old + delta): value = naive - delta*poly.
fn poly_blep(t: f32, dt: f32) -> f32 {
    if (t >= dt) {
        return 0.0;
    }
    let x = t / dt - 1.0;   // [-1, 0)
    return x * x * (x + 2.0);
}
// Band-limited saw, phase in [0,1): naive 2*ph-1 (rising ramp) with the wrap
// at ph=0 a FALLING edge (+1 -> -1, delta = -2): value = naive + 2*poly.
fn poly_saw(ph: f32, dt: f32) -> f32 {
    return 2.0 * ph - 1.0 + 2.0 * poly_blep(ph, dt);
}
// Band-limited square, phase in [0,1): +1 on [0,0.5), -1 on [0.5,1).
// Rising edge at ph=0 (-1 -> +1, delta = +2): -2*poly(ph). Falling edge at
// ph=0.5 (+1 -> -1, delta = -2): +2*poly(fract(ph-0.5)) (the fract wraps the
// sub-0.5 phases to [0.5,1) where poly is already 0).
fn poly_square(ph: f32, dt: f32) -> f32 {
    var t = select(-1.0, 1.0, ph < 0.5);
    t -= 2.0 * poly_blep(ph, dt);
    t += 2.0 * poly_blep(fract(ph - 0.5), dt);
    return t;
}

// Smith-style bow friction reflection curve (evaluator rebuild, 2026-12-14):
//   R(dv) = clamp((|dv*slope| + 0.75)^-4, 0.01, 0.98)
// Steep stick-slip kink near dv = 0 (R pinned at the 0.98 stick rail), gentle
// power-law slip decay. The drive term g(dv) = dv*R(dv) has a NEGATIVE-slope
// region at moderate slip velocity — the negative-resistance region that feeds
// the Helmholtz limit cycle. (The P2 two-segment table had pointwise slope
// 0.05 at dv->0: too contractive to self-start cleanly — measured steady state
// was rosin noise resonating in the loop comb, fundamental only +8.2 dB over
// the broadband floor; see bowed_brass_spectral_purity.)
fn bow_table_smith(dv: f32, slope: f32) -> f32 {
    let x = abs(dv * slope) + 0.75;
    return clamp(pow(x, -4.0), 0.01, 0.98);
}

// ==================== P9.2: T60-normalized decay + human micro-drift ====================
// T60 = time for amplitude to reach 0.001 (-60 dB). ln(0.001) = -6.90775528.

// Per-CYCLE loop gain of a waveguide that must reach -60 dB in t60_sec. The
// waveguide refreshes its delay line once per period, so the circulating wave
// is multiplied by `decay` once per round trip: g^(t60*sr/period) = 0.001.
fn t60_loop_gain(t60_sec: f32, period_samples: f32, sr: f32) -> f32 {
    return exp(-6.90775528 * period_samples / (t60_sec * sr));
}

// Per-SAMPLE amplitude radius of a 2-pole resonator that reaches -60 dB in
// t60_sec: R^(t60*sr) = 0.001  =>  R = 0.001^(1/(t60*sr)).
fn t60_sample_radius(t60_sec: f32, sr: f32) -> f32 {
    return pow(0.001, 1.0 / (t60_sec * sr));
}

// T60 (seconds) of a modal partial at mode_freq, for an instrument whose
// fundamental T60 at 440 Hz is t60_base: T60(f) = clamp(t60_base*(440/f)^0.55,
// 0.04, 12.0). Upper partials die faster than the fundamental (physical
// direction) but with a MILD 0.55 exponent — the old fixed radius offsets made
// treble die at ~1/f0 (extreme magnitude).
fn t60_modal(t60_base: f32, mode_freq: f32) -> f32 {
    return clamp(t60_base * pow(440.0 / mode_freq, 0.55), 0.04, 12.0);
}

// Deterministic per-voice pitch detune in +/-1.2 cents (human micro-drift).
// Hash of the voice index: stable across blocks, no RNG state, and voice 0
// (the test voice) gets a nonzero value thanks to the salt.
fn voice_micro_detune(v_idx: u32) -> f32 {
    var h = (v_idx * 2654435761u) ^ 0x9E3779B9u;
    h ^= h >> 13u;
    h ^= h << 7u;
    h ^= h >> 17u;
    let u = f32(h & 0xFFFFu) / 32768.0 - 1.0;  // [-1, 1)
    return pow(2.0, (u * 1.2) / 1200.0);       // +/-1.2 cents in frequency ratio
}

// Strike pitch-stretch: initial-strike pitch stretch relaxing with a 28 ms
// time constant (velocity-induced strike stretch, 20-40 ms per the open-items
// list). P9.2b: VELOCITY-SQUARED law — 0.006*v^2 at strike (+8.4 cents at
// v=0.9, +0.65 cents at v=0.25; a hard blow stretches more, matching hammer
// deformation physics) -> settles to 1.0; ~78% decayed within the first 2048
// samples (42.7 ms) that the pitch tests drop as exciter transient.
fn strike_pitch_stretch(velocity: f32, age_samples: u32, sr: f32) -> f32 {
    let t = f32(age_samples) / sr;
    return 1.0 + 0.006 * velocity * velocity * exp(-t / 0.028);
}

// Phase lead (in samples) of a 1-pole highpass H(z) = (1 - z^-1)/(1 - a z^-1)
// at angular frequency w — the mirror of lp_phase_delay, for compensating the
// in-loop DC blockers' phase at the fundamental. The HP leads phase by
//   phi(w) = (pi - w)/2 - atan2(a sin w, 1 - a cos w)
// which at the loop-closing frequency corresponds to phi/w samples of
// equivalent delay.
fn hp_phase_lead(a: f32, w: f32) -> f32 {
    let w_safe = max(w, 1e-5);
    // arg(1 - e^-jw) = pi/2 - w/2  (numerator zero at DC; the 2j sin(w/2)
    // factor contributes +pi/2, the e^-jw/2 factor contributes -w/2)
    let zero_phase = 0.25 * TWO_PI - 0.5 * w_safe;
    // arg(1 - a e^-jw)  (denominator pole lag)
    let pole_phase = atan2(a * sin(w_safe), 1.0 - a * cos(w_safe));
    return (zero_phase - pole_phase) / w_safe;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v_idx = gid.x;
    if (v_idx >= 256u) { return; }

    var v = voices[v_idx];
    let block = globals.block_size;
    let out_base = v_idx * block;
    let dl_base = v_idx * DELAY_LEN;

    if (v.is_active == 0u) {
        for (var i = 0u; i < block; i++) {
            voice_out[out_base + i] = 0.0;
        }
        return;
    }

    let sr = globals.sample_rate;
    let inv_sr = 1.0 / sr;
    let base_freq = max(25.0, v.freq_hz * globals.pitch_bend_ratio);

    // ==================== Loop-invariant modal coefficient hoist ====================
    // Mallet (5u), Timpani (8u), Rhodes (9u) and Glockenspiel (10u) run inside
    // the per-sample loop below: their ratios/freqs/w/t60_base/radii/a1/a2/
    // gains (plus mallet's coupl, timpani's boom, rhodes' ring rate) depend
    // ONLY on params/base_freq/v_idx/constants (voice_micro_detune(v_idx) is a
    // per-voice constant; v.gate is stable within a block), so recomputing
    // them per sample cost 256x per block per voice — mallet alone burned 8
    // pow + 8 exp + 8 cos + 2 log EVERY sample. Compute them ONCE here, gated
    // per instrument. The single-bank branches share hoist_a1/a2/gains — a
    // voice runs exactly one branch (v.instrument is stamped per voice at
    // allocation); mallet's upper bank gets the _b slots. VoiceState is
    // UNCHANGED; the loop bodies keep only strike (age/RNG), the 2-pole
    // recurrence, phase steps, peak follower and kill checks.
    var hoist_a1 = vec4<f32>(0.0);
    var hoist_a2 = vec4<f32>(0.0);
    var hoist_a1_b = vec4<f32>(0.0);
    var hoist_a2_b = vec4<f32>(0.0);
    var hoist_gains = vec4<f32>(0.0);
    var hoist_gains_b = vec4<f32>(0.0);
    var hoist_coupl = 0.0;
    var hoist_boom = 1.0;
    var hoist_ring_rate = 0.0;
    if (v.instrument == 5u) {
        // Mallet: lower bank morphs Marimba (1, 4, 10, 18) <-> Vibraphone/Bell
        // (1, 3.98, 9.2, 15.8); upper bank extends the tuning for the bright
        // upper partials real bars/bells carry.
        let ratios_a = vec4<f32>(1.0,
            mix(4.0, 3.98, params.mallet_inharmonic),
            mix(10.0, 9.20, params.mallet_inharmonic),
            mix(18.0, 15.8, params.mallet_inharmonic));
        let ratios_b = vec4<f32>(mix(27.0, 23.5, params.mallet_inharmonic),
            mix(36.0, 32.4, params.mallet_inharmonic),
            mix(46.0, 42.6, params.mallet_inharmonic),
            mix(56.0, 54.1, params.mallet_inharmonic));
        let f_eff = base_freq * voice_micro_detune(v_idx);
        let freqs_a = clamp(vec4<f32>(f_eff) * ratios_a, vec4<f32>(20.0), vec4<f32>(sr * 0.45));
        let freqs_b = clamp(vec4<f32>(f_eff) * ratios_b, vec4<f32>(20.0), vec4<f32>(sr * 0.45));
        // P9.2 decay radii: T60(f) = t60_base*(440/f)^0.55 clamped [0.04, 12]
        // s. t60_base anchors the 440 Hz fundamental to the CURRENT radius law
        // (0.9988 + mallet_decay*0.0011 per cycle = 0.384 s at default), so the
        // register/partial balance is the change, not absolute loudness. The
        // sustain pedal (gate==1) keeps the full ring; pedal-up scales T60 by
        // 0.11 — the old 0.9965 damped-radius ratio.
        let t60_base = -6.90775528 / log(0.9988 + params.mallet_decay * 0.0011) / sr
            * select(0.11, 1.0, v.gate == 1u);
        let radii_a = vec4<f32>(
            t60_sample_radius(t60_modal(t60_base, freqs_a.x), sr),
            t60_sample_radius(t60_modal(t60_base, freqs_a.y), sr),
            t60_sample_radius(t60_modal(t60_base, freqs_a.z), sr),
            t60_sample_radius(t60_modal(t60_base, freqs_a.w), sr));
        let radii_b = vec4<f32>(
            t60_sample_radius(t60_modal(t60_base, freqs_b.x), sr),
            t60_sample_radius(t60_modal(t60_base, freqs_b.y), sr),
            t60_sample_radius(t60_modal(t60_base, freqs_b.z), sr),
            t60_sample_radius(t60_modal(t60_base, freqs_b.w), sr));
        hoist_a1 = 2.0 * radii_a * cos(freqs_a * (TWO_PI * inv_sr));
        hoist_a2 = radii_a * radii_a;
        hoist_a1_b = 2.0 * radii_b * cos(freqs_b * (TWO_PI * inv_sr));
        hoist_a2_b = radii_b * radii_b;
        // Mode excitation gains shaped by mallet hardness — energy falls off
        // across the partials like a real mallet strike spectrum.
        hoist_gains = vec4<f32>(1.0, 0.45 * params.mallet_hardness, 0.25 * params.mallet_hardness, 0.12 * params.mallet_hardness);
        hoist_gains_b = vec4<f32>(0.08 * params.mallet_hardness, 0.05 * params.mallet_hardness, 0.03 * params.mallet_hardness, 0.02 * params.mallet_hardness);
        hoist_coupl = 0.02 + 0.025 * params.mallet_hardness;
    } else if (v.instrument == 8u) {
        // Timpani: stretched 1 : 1.5 : 2 : 2.5 membrane modes + air boom.
        // T60 anchors the 440 Hz fundamental to the current radius law
        // (0.99975 + timpani_decay*0.00020 = 1.44 s at default). One-shot: no
        // gate dependence (the pedal cannot sustain a drum).
        let stretch = 1.0 + params.timpani_inharmonic * 0.12;
        let freqs = clamp(vec4<f32>(base_freq * voice_micro_detune(v_idx)) * vec4<f32>(1.0, 1.502, 2.012 * stretch, 2.516 * stretch), vec4<f32>(20.0), vec4<f32>(sr * 0.45));
        let t60_base = -6.90775528 / log(0.99975 + params.timpani_decay * 0.00020) / sr;
        let radii = vec4<f32>(
            t60_sample_radius(t60_modal(t60_base, freqs.x), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.y), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.z), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.w), sr));
        hoist_a1 = 2.0 * radii * cos(freqs * (TWO_PI * inv_sr));
        hoist_a2 = radii * radii;
        let hard = 0.4 + params.timpani_hardness * 0.6;
        hoist_gains = vec4<f32>(1.0, 0.60, 0.38 * hard, 0.28 * hard);
        // Air boom weights the fundamental on low notes.
        hoist_boom = 1.0 + params.timpani_boom * 0.8 * (1.0 - smoothstep(120.0, 320.0, base_freq));
    } else if (v.instrument == 9u) {
        // Rhodes: stretched tine partials (0.99980 + rhodes_decay*0.00015 =
        // 1.40 s at default). One-shot tine.
        let freqs = clamp(vec4<f32>(base_freq * voice_micro_detune(v_idx)) * vec4<f32>(1.0, 2.004, 3.010, 4.210), vec4<f32>(20.0), vec4<f32>(sr * 0.45));
        let t60_base = -6.90775528 / log(0.99980 + params.rhodes_decay * 0.00015) / sr;
        let radii = vec4<f32>(
            t60_sample_radius(t60_modal(t60_base, freqs.x), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.y), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.z), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.w), sr));
        hoist_a1 = 2.0 * radii * cos(freqs * (TWO_PI * inv_sr));
        hoist_a2 = radii * radii;
        let tone = 0.5 + params.rhodes_tone * 0.5;
        hoist_gains = vec4<f32>(1.0, 0.55 * tone, 0.35 * tone, 0.22);
        // Tone-bar ring rate (14:1, clamped below Nyquist: above base_freq
        // ~1.7kHz the unclamped 14x product would alias into inharmonic
        // artifacts). The phase step itself stays in the loop.
        hoist_ring_rate = min(base_freq * 14.0, sr * 0.45) * inv_sr;
    } else if (v.instrument == 10u) {
        // Glockenspiel: free-free bar modes (0.99985 + glock_decay*0.00012 -
        // glock_damp*0.00030 = 1.12 s at default). One-shot bar.
        let freqs = clamp(vec4<f32>(base_freq * voice_micro_detune(v_idx)) * vec4<f32>(1.0, 2.756, 5.404, 8.933), vec4<f32>(20.0), vec4<f32>(sr * 0.45));
        let t60_base = -6.90775528 / log(0.99985 + params.glock_decay * 0.00012 - params.glock_damp * 0.00030) / sr;
        let radii = vec4<f32>(
            t60_sample_radius(t60_modal(t60_base, freqs.x), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.y), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.z), sr),
            t60_sample_radius(t60_modal(t60_base, freqs.w), sr));
        hoist_a1 = 2.0 * radii * cos(freqs * (TWO_PI * inv_sr));
        hoist_a2 = radii * radii;
        hoist_gains = vec4<f32>(0.85, params.glock_brightness, params.glock_brightness * 0.62, params.glock_brightness * 0.38);
    }

    for (var i = 0u; i < block; i++) {
        var sample = 0.0;
        v.age_samples += 1u;

        if (v.instrument == 0u) {
            // ==================== 0: GRAND PIANO (P9.3: register-split coupled strings) ====================
            // P9.3 replaces the single-string + synthetic unison_glow model with
            // a register-split physically coupled waveguide bank (Weinreich
            // unison piano acoustics):
            //   - A0..G#1 (< 52 Hz): 1 monochord string, full 2048-tap line (mask 2047u)
            //   - A1..G#2 (52..105): 2 bichord strings, two 1024-tap lines (mask 1023u)
            //   - A2..C8  (>= 105):  3 trichord strings, three 512-tap lines (mask 511u)
            // Strings are passively coupled at the bridge with a PERIOD-
            // NORMALIZED WEINREICH term: one drain v_br = eps_br * (lp_a +
            // lp_b + lp_c) is subtracted from EVERY string, so the bridge-
            // SUM mode decays at the fast prompt rate while out-of-phase
            // unison modes cancel at the bridge and ring at the full hold
            // T60 (two-stage decay: prompt + long aftersound). The monochord
            // has NO coupling (eps_br = 0 — the bass 11 s T60 budget is
            // untouched). Unison detune
            // (piano_detune_cents) + asymmetric strike scaling (1.0, 0.96, 1.03
            // — the hammer does not load all strings identically) reproduce the
            // coupled-unison beating the old synthetic unison_glow sines faked.
            // P9.2: per-voice micro-detune + strike pitch-stretch still feed the period.
            // HARPSICHORD FIX (post-P9.3): three corrections — (1) the register
            // out_scale was inverted (bass 0.5 / treble 1.0 -> now 1.0 / 0.55 /
            // 0.38), (2) the damper LP moved BACK INSIDE each string's loop as
            // a gentle register-scaled pole (upper partials now decay faster
            // than the fundamental — no DC runaway by construction), (3) the
            // 79%-white-noise exciter replaced by a period-proportional,
            // velocity-AND-hardness-scaled 1-pole felt hammer (BRIGHTNESS FIX:
            // contact width 0.88..0.22 effective-string periods keeps the
            // sin^2 pulse's spectral null off the fundamental — the old fixed
            // width null-ed ON A5's f0).
            // See piano_harmonics_decay_faster_than_fundamental and
            // piano_register_loudness_balance.
            let v_detune = voice_micro_detune(v_idx);
            let stretch = strike_pitch_stretch(v.velocity, v.age_samples, sr);
            let freq_eff = base_freq * v_detune * stretch;
            let w_fund = TWO_PI * freq_eff * inv_sr;
            // P9.3 register split (line geometry + period clamp per register).
            let mono = base_freq < 52.0;
            let tri = base_freq >= 105.0;
            var mask = 2047u;
            var off_b = 0u;
            var off_c = 0u;
            var line_max = 2044.0;
            if (!mono) {
                mask = 1023u;
                off_b = 1024u;
                line_max = 1020.0;
            }
            if (tri) {
                mask = 511u;
                off_b = 512u;
                off_c = 1024u;
                line_max = 508.0;
            }
            // P9.3 pitch-scaled stiffness: the dispersion coefficient grows with
            // register — thinner treble strings carry proportionally more
            // bending-stiffness inharmonicity (the piano's B coefficient rises
            // up the keyboard).
            let reg = clamp((log2(base_freq) - 5.78) / 5.2, 0.0, 1.0);
            let disp_c = clamp(params.piano_stiffness * mix(0.45, 0.85, reg), 0.0, 0.55);
            // HARPSICHORD FIX 2: frequency-dependent 1-pole damping BACK
            // INSIDE each string's feedback loop. The radiation-only LP left
            // every partial decaying at the SAME rate (zero in-loop HF
            // damping) — the harpsichord signature. lp_loop_a is the LOOP POLE
            // (feedback weight of mix(x, prev, a)): wound bass strings get a
            // stronger pole (mix(1.4, 0.20, reg)), treble a gentle one, and
            // piano_string_damping scales both paths. |H_lp(w)| <= 1.0 at ALL
            // frequencies (= 1.0 at DC), so t60_loop_gain * |H_lp(w)| < 1.0
            // everywhere — DC runaway is mathematically impossible WITHOUT any
            // magnitude compensation (the old in-loop + lp_comp design
            // over-boosted DC: MEASURED -0.032 at A5). Upper partials
            // (5*f0..20*f0) bleed faster than the fundamental -> natural
            // spectral decay (verified by piano_harmonics_decay_faster_than_fundamental).
            // TREBLE FIX: treble end lightened 0.32 -> 0.20 (floor 0.02 ->
            // 0.015) so C7's fundamental and upper partials keep more energy
            // across 700+ loop cycles (MEASURED: C7 sat at 0.327x A4 with the
            // heavier pole; piano_register_loudness_balance asserts >= 0.35x).
            let lp_loop_a = clamp((0.06 + params.piano_string_damping * 0.22) * mix(1.4, 0.20, reg), 0.015, 0.38);
            // Pitch compensation: subtract the phase delay (samples) of the
            // in-loop filters — the 2x dispersion all-pass AND the in-loop
            // damping LP — at the fundamental, so pitch stays within a few
            // cents. lp_phase_delay uses the same pole convention as
            // lp_loop_a: H(z) = (1 - a)/(1 - a z^-1).
            let tau_comp = 2.0 * ap_phase_delay(disp_c, w_fund) + lp_phase_delay(lp_loop_a, w_fund);
            // Per-string periods: unison detune around the nominal (trichord
            // keeps the middle string at nominal; bichord splits symmetrically),
            // each clamped to its own sub-line length.
            let det_up = pow(2.0, params.piano_detune_cents / 1200.0);
            let det_dn = pow(2.0, -params.piano_detune_cents / 1200.0);
            let fa = select(freq_eff * det_dn, freq_eff, mono);
            let fb = select(freq_eff, freq_eff * det_up, !mono && !tri);
            let fc = freq_eff * det_up;
            let pa = max(4.0, clamp(sr / fa - tau_comp, 4.0, line_max));
            let pb = max(4.0, clamp(sr / fb - tau_comp, 4.0, line_max));
            let pc = max(4.0, clamp(sr / fc - tau_comp, 4.0, line_max));

            if (v.exciter_samples > 0u) {
                v.exciter_samples -= 1u;
            }
            // BRIGHTNESS FIX (AC/DC-grade concert grand): the felt hammer's
            // contact width and felt cutoff now key off BOTH velocity AND
            // piano_hammer_hardness — a hard hammer is effectively a faster
            // strike (narrower pulse -> more upper harmonics) AND opens the
            // felt filter wider, so Bright Concert Grand (hardness 0.95) is
            // genuinely bright while Felt Piano (hardness 0.12) stays warm
            // and muted. The old model coupled only velocity, so hardness
            // barely colored the strike.
            //   - eff_vel = v * (0.55 + 0.65*hard): hammer mass/stiffness
            //     scales the EFFECTIVE strike speed.
            //   - pulse_w = pa * mix(0.88, 0.22, eff_vel): period-
            //     proportional contact width (hard = short, soft = long,
            //     Weinreich), capped 4..220 samples. A sin^2 (Hann) pulse of
            //     width W has its first spectral NULL at 2/W cycles/sample —
            //     period-proportional W keeps the null off the fundamental at
            //     every register (the old fixed width null-ed ON A5's f0).
            //   - felt crispness scales with hard*hard: the noise component
            //     of the strike (the "felt grain") grows only for hard hammers.
            //   - ONE 1-pole felt filter (state phase_sub, a legacy unison
            //     field) instead of the old dark 2-pole cascade: cutoff
            //     base_freq * mix(1.8, 18.0, eff_vel*hard), clamped 320 Hz ..
            //     14.5 kHz — a -6 dB/oct felt rolloff that lets hard hammers
            //     through to the 14 kHz sparkle while soft felt stays sub-1 kHz
            //     warm. The filter runs EVERY sample so its tail rings smoothly
            //     into the string instead of cutting off.
            let hard = clamp(params.piano_hammer_hardness, 0.05, 1.0);
            let eff_vel = clamp(v.velocity * (0.55 + 0.65 * hard), 0.05, 1.0);
            var felt_raw = 0.0;
            let pulse_w = clamp(pa * mix(0.88, 0.22, eff_vel), 4.0, 220.0);
            let t_p = f32(v.age_samples) / pulse_w;
            if (t_p < 1.0) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                let s = sin(TWO_PI * 0.5 * t_p);
                let env = s * s;
                felt_raw = (0.82 * env + (0.08 + 0.34 * hard * hard) * rnd.value * env) * v.velocity * 0.90;
            }
            let fc_ham = clamp(base_freq * mix(1.8, 18.0, eff_vel * hard), 320.0, 14500.0);
            let a_ham = exp(-TWO_PI * fc_ham * inv_sr);
            v.phase_sub = mix(felt_raw, v.phase_sub, a_ham);
            let exciter = v.phase_sub;

            // P4: Weinreich hammer-string coupling. While the hammer is still
            // in contact with the string after the strike, its inertia loads
            // the string and damps the slow (low-partial) motion. Contact
            // lasts longest for soft strikes (the hammer follows the string)
            // -> mellower decay; hard strikes rebound quickly -> brighter.
            // The extra loop loss is subtle so sustain is preserved.
            let contact_w = mix(2400.0, 400.0, v.velocity);
            let contact_env = clamp(1.0 - f32(v.age_samples) / contact_w, 0.0, 1.0);
            let weinreich = 1.0 - 0.0006 * (1.0 - v.velocity * 0.8) * contact_env;
            // P9.2 register-scaled T60: reg maps 55 Hz -> 0 .. ~2 kHz -> 1
            // (log2(55) = 5.78, span 5.2 octaves). Bass strings ring up to 11 s,
            // treble settles to 2.2 s; the damper release is 0.22 s -> 0.08 s.
            // HARPSICHORD FIX wiring: piano_string_damping scales the HOLD
            // (1.15x at damping = 0 -> 0.70x at damping = 1) AND strengthens
            // the in-loop LP pole (lp_loop_a above) — one control, two
            // physical paths (damper felt load + string internal loss). The
            // release branch is untouched.
            let t60_hold = mix(11.0, 2.2, reg) * (1.15 - params.piano_string_damping * 0.45);
            let t60 = select(mix(0.22, 0.08, reg), t60_hold, v.gate == 1u);
            // PERIOD-NORMALIZED PASSIVE WEINREICH BRIDGE COUPLING. The unison
            // strings share one bridge, which radiates the SUM of their waves:
            // one term v_br = eps_br * (lp_a + lp_b + lp_c), subtracted from
            // EVERY string, makes the bridge-sum mode decay at g_prompt =
            // t60_loop_gain(0.45 * t60) per rotation — the fast PROMPT sound —
            // while out-of-phase unison modes cancel at the bridge (sum ~ 0 ->
            // v_br ~ 0) and ring at the FULL hold T60: the long singing
            // aftersound. STRICTLY PASSIVE at all frequencies: the coupling
            // matrix (I - eps_br * 1*1t) has eigenvalue 1 (an (n_str - 1)-fold
            // orthogonal-to-the-sum mode — the untouched aftersound) and
            // 1 - n_str * eps_br = g_prompt in (0, 1): both loop modes stay
            // gain < 1 with NO magnitude compensation, and 0.0 <= n_str *
            // eps_br < 1.0 by construction. PERIOD-NORMALIZED: eps_br =
            // (1 - g_prompt) / n_str keeps the prompt/aftersound split
            // register-invariant. Monochord: no bridge neighbours -> eps_br =
            // 0. (Replaces the P9.3 conservative diffusion form eps * (d_k -
            // mean(neighbours)): SUM = 0 conserved energy but radiated
            // NOTHING — every partial kept ONE decay rate. The earlier
            // per-SAMPLE drain variant subtracted 2*eps EVERY sample —
            // MEASURED T60 collapse 4.23 s -> 0.16 s at A5; g_prompt is a
            // per-ROTATION gain, orders of magnitude gentler.)
            let n_str = select(select(2.0, 3.0, tri), 1.0, mono);
            let g_prompt = t60_loop_gain(t60 * 0.45, pa, sr);
            let eps_br = select((1.0 - g_prompt) / n_str, 0.0, mono);
            // Asymmetric strike scaling: the hammer loads the strings unevenly.
            let strike_b = select(0.96, 1.03, !mono && !tri);
            let strike_c = 1.03;

            // --- Reads + dispersion for all strings (coupling needs all d_k) ---
            // String A loop state: fd_y_prev (Thiran), ap_state1/2 (dispersion).
            let rd_a = read_delay_thiran_masked(dl_base, v.write_pos, v.age_samples, pa, v.fd_y_prev, mask);
            let ap1a = allpass_1(rd_a.value, disp_c, v.ap_state1);
            let ap2a = allpass_1(ap1a.value, disp_c, v.ap_state2);
            let d_a = ap2a.value;
            // String B loop state: modal_y1 = [thiran_y_prev, ap1_state, ap2_state,
            // in-loop LP state (lp_b)].
            var d_b = 0.0;
            var rd_b_y = 0.0;
            var ap1b_s = 0.0;
            var ap2b_s = 0.0;
            if (!mono) {
                let rd_b = read_delay_thiran_masked(dl_base + off_b, v.write_pos, v.age_samples, pb, v.modal_y1.x, mask);
                let ap1b = allpass_1(rd_b.value, disp_c, v.modal_y1.y);
                let ap2b = allpass_1(ap1b.value, disp_c, v.modal_y1.z);
                d_b = ap2b.value;
                rd_b_y = rd_b.y_prev;
                ap1b_s = ap1b.state;
                ap2b_s = ap2b.state;
            }
            // String C loop state: modal_y2 = [thiran_y_prev, ap1_state, ap2_state,
            // in-loop LP state (lp_c)].
            var d_c = 0.0;
            var rd_c_y = 0.0;
            var ap1c_s = 0.0;
            var ap2c_s = 0.0;
            if (tri) {
                let rd_c = read_delay_thiran_masked(dl_base + off_c, v.write_pos, v.age_samples, pc, v.modal_y2.x, mask);
                let ap1c = allpass_1(rd_c.value, disp_c, v.modal_y2.y);
                let ap2c = allpass_1(ap1c.value, disp_c, v.modal_y2.z);
                d_c = ap2c.value;
                rd_c_y = rd_c.y_prev;
                ap1c_s = ap1c.state;
                ap2c_s = ap2c.state;
            }

            // --- In-loop damped waves FIRST (raw reads, no coupling) ---
            // HARPSICHORD FIX 2 pole: the register-scaled in-loop lowpass acts
            // on each string's OWN wave before bridge coupling (HF partials
            // bleed faster each pass than the fundamental). States: A ->
            // v.lp_state, B -> modal_y1.w, C -> modal_y2.w.
            let lp_a = mix(d_a, v.lp_state, lp_loop_a);
            let lp_b = select(mix(d_b, v.modal_y1.w, lp_loop_a), 0.0, mono);
            let lp_c = select(0.0, mix(d_c, v.modal_y2.w, lp_loop_a), tri);

            // --- Passive bridge coupling drain (shared by all strings) ---
            let v_br = eps_br * (lp_a + lp_b + lp_c);

            // --- Sympathetic resonance bus (zero-race, previous block) ---
            // fx_mix phase 1 wrote the PREVIOUS block's mono dry mix into
            // symp_bus; pass 1 reads it here — a natural 5.33 ms soundboard
            // propagation delay. Zero intra-dispatch races: the write (fx,
            // one thread per sample, own slot only) and the read (voice
            // threads) live in different dispatches. Held or sustain-pedaled
            // strings pick up bus * 0.0018 per sample — strictly passive
            // forcing (per-block loop gain << 1, no runaway; tested by
            // piano_sympathetic_resonance_stable).
            let symp = select(0.0, symp_bus[i] * 0.0018, (v.gate == 1u || globals.sustain_pedal == 1u) && v.age_samples > 256u);

            // --- String A write (all registers) ---
            let next_a = (lp_a - v_br) * (t60_loop_gain(t60, pa, sr) * weinreich) + exciter + symp;
            delay_lines[dl_base + (v.write_pos & mask)] = next_a;
            v.lp_state = lp_a;
            v.fd_y_prev = rd_a.y_prev;
            v.ap_state1 = ap1a.state;
            v.ap_state2 = ap2a.state;

            // --- String B write (bichord/trichord) ---
            var next_b = 0.0;
            if (!mono) {
                next_b = (lp_b - v_br) * (t60_loop_gain(t60, pb, sr) * weinreich) + exciter * strike_b + symp;
                delay_lines[dl_base + off_b + (v.write_pos & mask)] = next_b;
                v.modal_y1 = vec4(rd_b_y, ap1b_s, ap2b_s, lp_b);
            }

            // --- String C write (trichord only) ---
            var next_c = 0.0;
            if (tri) {
                next_c = (lp_c - v_br) * (t60_loop_gain(t60, pc, sr) * weinreich) + exciter * strike_c + symp;
                delay_lines[dl_base + off_c + (v.write_pos & mask)] = next_c;
                v.modal_y2 = vec4(rd_c_y, ap1c_s, ap2c_s, lp_c);
            }

            v.write_pos = (v.write_pos + 1u) & DELAY_MASK;

            // Bridge sum output. HARPSICHORD FIX 1: the register level
            // compensation was INVERTED — the old select(1.0, select(0.34,
            // 0.5, tri), mono) handed the MONOCHORD bass 0.5 (WGSL select
            // takes the true-branch when the condition holds) and left the
            // 2-/3-string bridge sums at 1.0: the bass sat ~25 dB down while
            // the treble summed three strings unscaled. Now: 1.0 for 1 string,
            // 0.55 for 2, 0.38 for 3 (sum-amplitude compensation). The output
            // radiation LP is GONE — damping lives in the loop now
            // (lp_loop_a), so the output is the plain bridge sum.
            var out_sum = next_a;
            if (!mono) { out_sum += next_b; }
            if (tri) { out_sum += next_c; }
            let out_scale = select(select(0.55, 0.38, tri), 1.0, mono);
            // TREBLE FIX: register loudness trim — 0.90x bass .. 1.55x top
            // register — balances perceived loudness across all 88 keys
            // (MEASURED: C7 sat at 0.285x the A4 RMS after the period-
            // proportional pulse; a linear 1.30x top reached only 0.327x —
            // it lifts A4 nearly as much as C7 — so the top end is 1.55x to
            // clear the 0.35x floor asserted by piano_register_loudness_
            // balance, together with the lightened treble lp_loop_a pole).
            sample = out_sum * out_scale * mix(0.90, 1.55, reg);
            v.energy = mix(v.energy, abs(sample), 0.004);
            if (v.gate == 0u && v.energy < 0.0003 && v.exciter_samples == 0u) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 1u) {
            // ==================== 1: ELECTRIC GUITAR (Extended Karplus-Strong) ====================
            // P9.2: micro-detune + strike stretch feed the period; register-scaled
            // T60 (hold 7.5 s bass -> 1.8 s treble, damper release 0.09 s).
            let v_detune = voice_micro_detune(v_idx);
            let stretch = strike_pitch_stretch(v.velocity, v.age_samples, sr);
            let freq_eff = base_freq * v_detune * stretch;
            let period_target = clamp(sr / freq_eff, 4.0, f32(DELAY_LEN - 4u));
            let w_fund = TWO_PI * freq_eff * inv_sr;
            let lp_alpha = clamp(0.08 + params.guitar_damping * 0.55, 0.05, 0.85);
            // Pitch compensation: damper lowpass phase delay only (no dispersion
            // all-passes in this loop).
            let tau_comp = lp_phase_delay(lp_alpha, w_fund);
            let period = max(4.0, period_target - tau_comp);

            var exciter = 0.0;
            if (v.exciter_samples > 0u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                exciter = rnd.value * v.velocity * 0.70;
                v.exciter_samples -= 1u;
            }

            let rd = read_delay_thiran(dl_base, v.write_pos, v.age_samples, period, v.fd_y_prev);
            v.fd_y_prev = rd.y_prev;
            let delayed = rd.value;
            let pluck_tap = read_delay_linear(dl_base, v.write_pos, v.age_samples, max(1.0, period * params.guitar_pluck_pos));
            let pickup_tap = read_delay_linear(dl_base, v.write_pos, v.age_samples, max(1.0, period * params.guitar_pickup_pos));

            let reg = clamp((log2(base_freq) - 5.78) / 5.2, 0.0, 1.0);
            let t60 = select(0.09, mix(7.5, 1.8, reg), v.gate == 1u);
            let decay = t60_loop_gain(t60, period, sr);
            v.lp_state = mix(delayed, v.lp_state, lp_alpha);
            let next_val = (v.lp_state * decay) + (exciter - pluck_tap * 0.30 * f32(v.exciter_samples > 0u));

            delay_lines[dl_base + v.write_pos] = next_val;
            v.write_pos = (v.write_pos + 1u) & DELAY_MASK;

            sample = next_val - pickup_tap * 0.60;

            // P8 per-voice guitar preamp: the asymmetric tube-amp stage moved
            // from the post-mix FX bus INTO the voice, so every guitar voice is
            // preamped individually (multi-timbral correct; the FX bus stays
            // instrument-neutral). Same transfer as the old bus stage: zero at
            // zero input (no DC bias into the FDN), even-harmonic warmth from
            // the u^2 term, /sqrt(drive) level preservation.
            let drive = 1.0 + params.guitar_drive * 16.0;
            let u = sample * drive;
            // 1st-order ADAA tube preamp (aliasing fix): the shaped drive goes
            // through the band-limited divided-difference tanh instead of the
            // instantaneous tanh — same transfer curve, no fold-back harmonics
            // from sampling the memoryless nonlinearity. State: modal_y1.x
            // (unused by Guitar — per-voice instrument stamping, zeroed at
            // allocation; VoiceState unchanged). age <= 1 falls back to the
            // midpoint tanh (diff = 0 path in adaa_tanh).
            let u_shaped = u + 0.15 * (u * u) / (1.0 + abs(u));
            let u_prev = select(u_shaped, v.modal_y1.x, v.age_samples > 1u);
            v.modal_y1.x = u_shaped;
            sample = adaa_tanh(u_shaped, u_prev) / sqrt(drive);

            v.energy = mix(v.energy, abs(sample), 0.008);
            if (v.gate == 0u && v.energy < 0.0004 && v.exciter_samples == 0u) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 2u) {
            // ==================== 2: HAMMOND B3 ORGAN (9 Drawbars + Percussion + Leakage) ====================
            let gate_level = f32(v.gate);
            let rate = select(0.018, 0.12, v.gate == 1u);
            v.env_level = mix(v.env_level, gate_level, rate);

            v.phase_main = fract(v.phase_main + base_freq * inv_sr);
            let p = v.phase_main * TWO_PI;

            // True tonewheel foldback: each drawbar ratio is octave-folded
            // while its harmonic exceeds the ~5920 Hz wheel-91 ceiling
            // (foldback_ratio, max 3 octaves) — the real Hammond folds high
            // drawbars DOWN instead of aliasing. The 40 Hz 16' preamp HPF
            // below is untouched.
            var sum = 0.0;
            sum += sin(p * foldback_ratio(base_freq, 0.5)) * params.organ_drawbars_a.x;
            sum += sin(p * foldback_ratio(base_freq, 1.5)) * params.organ_drawbars_a.y;
            sum += sin(p * foldback_ratio(base_freq, 1.0)) * params.organ_drawbars_a.z;
            sum += sin(p * foldback_ratio(base_freq, 2.0)) * params.organ_drawbars_a.w;
            sum += sin(p * foldback_ratio(base_freq, 3.0)) * params.organ_drawbars_b.x;
            sum += sin(p * foldback_ratio(base_freq, 4.0)) * params.organ_drawbars_b.y;
            sum += sin(p * foldback_ratio(base_freq, 5.0)) * params.organ_drawbars_b.z;
            sum += sin(p * foldback_ratio(base_freq, 6.0)) * params.organ_drawbars_b.w;
            sum += sin(p * foldback_ratio(base_freq, 8.0)) * params.organ_drawbar_9;

            // P7 Hammond foldback: the 16' tab engages the preamp foldback
            // network, which rolls off the sub region (~40 Hz 1-pole HP) so
            // stacked lows can't boom or overload the preamp. Depth tracks the
            // 16' drawbar level; with the tab out the busbar is transparent.
            // States: ap_state2 = x[n-1], lp_state = y[n-1] (unused elsewhere
            // in this branch).
            let fb_a = 0.9948; // ~40 Hz corner @ 48 kHz
            let fb_hp = sum - v.ap_state2 + fb_a * v.lp_state;
            v.ap_state2 = sum;
            v.lp_state = fb_hp;
            let fb_depth = clamp(params.organ_drawbars_a.x, 0.0, 1.0);
            let busbar = mix(sum, fb_hp, fb_depth);

            // Hammond 2nd & 3rd harmonic fast-decay percussion
            let perc_env = exp(-f32(v.age_samples) * 0.00025);
            let perc = (sin(p * 2.0) * 0.6 + sin(p * 3.0) * 0.4) * perc_env * params.organ_percussion;

            // Subtle tonewheel crosstalk/leakage + key contact click
            let leakage = sin(p * 7.0 + 0.4) * 0.015;
            var click = 0.0;
            if (v.age_samples < 96u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                click = rnd.value * 0.18 * (1.0 - f32(v.age_samples) / 96.0);
            }

            sample = ((busbar * 0.20) + perc * 0.25 + leakage + click) * v.env_level;
            if (v.gate == 0u && v.env_level < 0.001) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 3u) {
            // ==================== 3: BOWED STRINGS (Dual-Delay-Line Helmholtz Waveguide) ====================
            // Evaluator rebuild (2026-12-14 review). The P2 serial model failed
            // the spectral-purity acceptance test (bowed_brass_spectral_purity:
            // fundamental +8.2 dB over floor, want > 15): the bow map's small-
            // signal slope at dv->0 was 0.05 (no negative-resistance region
            // around the operating point), so the voice ran as continuous rosin
            // noise resonating in the loop comb instead of a self-sustained
            // Helmholtz limit cycle — and the differentiator output boosted the
            // hiss over the weak fundamental.
            //
            // New model: TWO 1024-sample traveling-wave lines (bridge-side at
            // dl_base, nut-side at dl_base + 1024, sub-mask 1023), each
            // reflecting with -1 inversion at the end it travels toward; the bow
            // is the scattering junction between them (v_str = sum of both
            // returning waves). Loop delay = d_bridge + d_nut = full period; the
            // two inversions cancel, so the loop phase closes at f0 (the bow
            // point of a real string sees the sum of both returning waves once
            // per period). Smith friction table (negative-slope slip region =
            // negative resistance) + tanh scatter bounds shape the limit cycle.
            // Pitch floor: 1024-sample lines -> ~47 Hz minimum (cello C2 = 65.4 Hz
            // fits at period ~734 samples; anything lower clamps sharp).
            let vib_depth = clamp(params.bow_vibrato_depth + globals.mod_wheel * 0.5, 0.0, 1.0);
            // Per-voice INTEGRATED vibrato phase (P1 pattern — continuous across
            // blocks, immune to wall-clock jitter and f32 large-time precision).
            v.phase_main = fract(v.phase_main + 5.6 * inv_sr);
            let vib = 1.0 + sin(TWO_PI * v.phase_main) * 0.010 * vib_depth * smoothstep(0.0, 12000.0, f32(v.age_samples));
            // P9.2: per-voice micro-detune (±1.2¢) on the requested pitch.
            let freq_b = max(50.0, base_freq * voice_micro_detune(v_idx) * vib);
            let w_b = TWO_PI * freq_b * inv_sr;
            // The bridge-line 1-pole (pole 0.28) is IN the loop: subtract its
            // phase delay so the loop closes at the requested pitch.
            // P9.2: the DC servo (1-pole HP 0.998) on the bridge write path is
            // ALSO in the loop and LEADS phase — 12.1 samples at 98 Hz (G2
            // measured +57 cents sharp) but only 0.6 at 440 Hz (A4 nets to
            // +1.0 cents because the Thiran/tanh pull-down cancels it there).
            // Compensate with hp_phase_lead, same pattern as the brass DC
            // blocker: the loop period carries the servo's lead equivalent.
            let lp_a = 0.28;
            let tau_comp = lp_phase_delay(lp_a, w_b);
            let period_total = clamp(sr / freq_b - tau_comp + hp_phase_lead(0.998, w_b), 12.0, 1018.0);

            // Smooth bow attack & release
            let env_target = f32(v.gate) * v.velocity;
            let env_rate = select(0.0012, 0.0006, v.gate == 1u);
            v.env_level = mix(v.env_level, env_target, env_rate);

            // Segment split at the bow position, kept EXACT (d_bridge + d_nut =
            // period_total — the clamp below can move the boundary, the sum may
            // not drift or the pitch shifts with bow_position).
            let beta = clamp(params.bow_position, 0.06, 0.25);
            let d_bridge = clamp(period_total * beta, 2.0, period_total - 2.0);
            let d_nut = period_total - d_bridge;

            // Read both traveling waves (centered Thiran on the 1024-sample
            // sub-lines; age-guarded — a retriggered voice reads only its own
            // fresh writes until the lines fill).
            let rd_br = read_delay_thiran_masked(dl_base,         v.write_pos, v.age_samples, d_bridge, v.fd_y_prev,  1023u);
            let rd_nt = read_delay_thiran_masked(dl_base + 1024u, v.write_pos, v.age_samples, d_nut,    v.fd2_y_prev, 1023u);
            v.fd_y_prev  = rd_br.y_prev;
            v.fd2_y_prev = rd_nt.y_prev;

            // Nut and bridge BOTH invert the returning velocity (-1 reflection);
            // the bridge line also low-passes (surface filtering -> warmth).
            v.lp_state = mix(rd_br.value * 0.994, v.lp_state, lp_a);
            let v_br_in = -v.lp_state;
            let v_nt_in = -rd_nt.value * 0.997;

            // Startup kick ONLY during the first 512 samples: the Smith table's
            // slip-region negative resistance must bootstrap the limit cycle —
            // a CONTINUOUS rosin floor is exactly what made the P2 model
            // noise-dominated.
            let rnd = next_rand(v.rng_state);
            v.rng_state = rnd.state;
            let rosin = select(0.0, rnd.value * 0.002 * v.env_level, v.age_samples < 512u);

            // Velocity scattering at the bow junction
            let v_str = v_br_in + v_nt_in;
            let bow_vel = (0.12 + 0.32 * params.bow_velocity) * v.env_level;
            let dv = bow_vel - v_str;
            let slope = 2.0 + params.bow_pressure * 5.0;
            let new_vel = dv * bow_table_smith(dv, slope);

            // Scatter into the OPPOSITE lines (soft tanh bounds — no hard-clip
            // aliasing). DC servo (1-pole HP, pole 0.998 ~ 38 Hz) on the
            // bridge-bound wave: the bow drive carries a DC component
            // (bow_vel) and the nut line's 0.997 loss bleeds DC only slowly, so
            // the servo forces the written-wave mean to zero — no DC into the
            // FDN (bowed_dc_level). States: ap_state1 = x[n-1], ap_state2 = y[n-1].
            let to_nut    = tanh(v_br_in + new_vel + rosin);
            let to_bridge = tanh(v_nt_in + new_vel);
            let hp_br = to_bridge - v.ap_state1 + 0.998 * v.ap_state2;
            v.ap_state1 = to_bridge;
            v.ap_state2 = hp_br;

            delay_lines[dl_base          + (v.write_pos & 1023u)] = hp_br;
            delay_lines[dl_base + 1024u + (v.write_pos & 1023u)] = to_nut;
            v.write_pos = (v.write_pos + 1u) & 1023u;

            // Warm bridge-velocity output: the in-loop LP state. NO
            // differentiator (the P2 output HP boosted rosin hiss ~15 dB over
            // the weak fundamental).
            // P9.2b radiation-point velocity dynamics (same pattern as brass):
            // the Smith-table loop self-regulates to a near velocity-
            // independent amplitude (measured: pp sat only ~2.8 dB below ff),
            // so dynamics are carried at the radiation point ONLY — the loop
            // and Smith table are untouched. Exactly 1.0 at the validated
            // v=0.9; widens the pp/ff dynamic range (~ -13 dB at v=0.25).
            sample = v.lp_state * 0.85 * pow(v.velocity / 0.9, 1.2);

            v.energy = mix(v.energy, abs(sample), 0.005);
            if (v.gate == 0u && v.env_level < 0.001 && v.energy < 0.0004) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 4u) {
            // ==================== 4: BRASS (Full-Period Bore + Biased Lip Valve) ====================
            // Evaluator rebuild (2026-12-14 review). Goals: FULL harmonic
            // series (P3's quarter-wave loop locked odd multiples — measured
            // 2nd harmonic only +3.9 dB over the floor), in-loop HF damping
            // (P3's bell LP was OUTPUT-only, so hard-clipped HF circulated
            // the loop and aliased), and no hard-clamp aliasing.
            //
            // PHASE ARCHITECTURE — full-period NON-INVERTING bore: the delay
            // phase is a multiple of 360° at every n*f0, so the loop closes
            // at the fundamental AND at all harmonics (1, 2, 3, 4, ...). The
            // evaluator's 2-pole lip-resonator variant was implemented and
            // MEASURED first: a frequency-selective element in the phase path
            // can only close the loop at ONE frequency — its phase sweep
            // detunes every harmonic (pitch swept out of the +/-150¢ window).
            //
            // STABILITY — three MEASURED failure modes shaped the final design:
            //  1) P3 quarter-wave: odd-harmonic lock, no even series.
            //  2) Evaluator 2-pole lip resonator: pitch swept out of window.
            //  3) ZERO-BIAS odd-symmetric valve (the "obvious" fix for DC):
            //     fell to a SELF-EXCITED subharmonic capture above ~300 Hz —
            //     the note bloomed at f0, then a ~0.35*f0 parasitic mode
            //     took over and the voice died. Proven robust against valve
            //     curve (compressive/linear), tanh bound vs none, seed type
            //     (noise/pure-sine), loop gain (1.1-1.4), and delay type
            //     (Thiran/linear) — so it is TOPOLOGY, not coefficients.
            // FIX: the FLUTE-PROVEN topology — the only full-period
            // self-oscillating voice measured stable across the register:
            // embouchure BIAS offsets the valve operating point, a weak
            // in-loop LP + soft saturation limit, an in-loop DC blocker
            // strips the bias, and breath noise bootstraps and sustains the
            // resonance. The bias makes the valve transfer ASYMMETRIC,
            // which injects the EVEN harmonics real brass radiates — no
            // output-side shaper needed.
            //
            // RELEASE REDESIGN (2026-12-14, post-review): the original
            // breath noise was NOT gated by v.gate — it kept injecting
            // after key-up (energy stayed above the deactivation floor) and
            // the voice never deactivated, feeding low-level hiss into the
            // IR convolver and FDN indefinitely. Breath is now gated by
            // env^2 * gate, the active lip drive crossfades to a passive
            // damped bore ring-out on release (loop gain strictly < 1 once
            // env collapses), and the master tanh's rectification DC is
            // handled by the fx_mix master DC blocker (the old per-voice
            // cubic pre-emphasis only cancelled DC for a single dry voice).
            let env_target = f32(v.gate) * v.velocity * (0.45 + 0.55 * params.brass_breath);
            // Fast lip/breath release (~4.6 ms tau), natural attack (~9.3 ms tau).
            let env_rate = select(0.0045, 0.0018, v.gate == 1u);
            v.env_level = mix(v.env_level, env_target, env_rate);

            // P9.2: per-voice micro-detune (±1.2¢) — delay period only; the
            // validated in-loop LP/bias/fb core is untouched.
            let freq_eff = base_freq * voice_micro_detune(v_idx);
            let w_f0 = TWO_PI * freq_eff * inv_sr;
            // In-loop LP: constant flute-proven weak pole (0.14–0.26). The
            // release-redesign candidate — a dynamic brightness-tracking pole
            // clamp(0.42 - 0.22*env - 0.10*bright, 0.14, 0.45) — was MEASURED
            // and REJECTED: at attack (env ~ 0) the pole rises to 0.36, which
            // damps the bootstrap below unity and the note never blooms (the
            // chiff decays to a weak 4*f0 residual). The constant pole keeps
            // startup gain identical across the register.
            let bore_lp_a = clamp(0.20 - params.brass_bell_bright * 0.06, 0.10, 0.26);
            // Pitch compensation: the in-loop LP adds phase lag at f0 —
            // subtract its phase delay from the period (same pattern as
            // every other waveguide voice).
            let tau_comp = lp_phase_delay(bore_lp_a, w_f0);
            // P9.2 low-register pitch compensation: the in-loop DC blocker's
            // phase LEAD pulls the loop-closing frequency sharp (MEASURED: C3
            // +30.0 cents). hp_phase_lead gives its phase-lead equivalent in
            // samples; the compressive valve absorbs most of it, so the measured
            // coupling factor is ~0.4 (full phi/w over-predicts by ~2.5x and
            // would sweep A4 to -18 cents). Factor 0.4 centers C3 (-1.2 cents)
            // and keeps A4 (-4.4) / C6 (-0.05) inside +/-5 cents.
            let period = clamp(sr / freq_eff - tau_comp + 0.4 * hp_phase_lead(0.995, w_f0), 6.0, f32(DELAY_LEN - 4u));

            let rnd = next_rand(v.rng_state);
            v.rng_state = rnd.state;
            // Lip "chiff": short noise burst at attack (the tongue attack of
            // a real brass entry).
            var chiff = 0.0;
            if (v.age_samples <= 256u) {
                let fade = 1.0 - f32(v.age_samples) / 256.0;
                chiff = rnd.value * fade * fade * v.velocity * (0.25 + params.brass_lip_tension * 0.25);
            }
            // Turbulent breath — GATED: env^2 * gate. The hiss stops the
            // moment the key lifts; while held it bootstraps and sustains
            // the resonance (flute-proven continuous excitation). Amplitude
            // keeps the measured-stable bootstrap level (the env^2 gate
            // alone starved the startup seed — MEASURED: the note bloomed
            // on the chiff, then collapsed to a weak 4*f0 residual).
            let breath_gate = v.env_level * v.env_level * f32(v.gate);
            let breath_noise = rnd.value * 0.030 * (0.35 + v.env_level)
                * (0.5 + params.brass_lip_tension * 0.5) * breath_gate;

            // Flutter/growl: 30 Hz AM on the loop gain. Per-voice
            // INTEGRATED phase (P1 pattern — immune to wall-clock jitter).
            v.phase_main = fract(v.phase_main + 30.0 * inv_sr);
            let growl = 1.0 + sin(TWO_PI * v.phase_main) * 0.15 * (params.brass_growl + globals.mod_wheel * 0.4);

            // Fixed-tap linear-interpolated read: flat group delay (the
            // Thiran allpass dispersed the loop delay up to +/-30% between
            // DC and Nyquist — MEASURED: every note with |eta| > 0.13 fell
            // to the subharmonic capture of the zero-bias design; the linear
            // read is dispersion-free) + HF droop |1-2*frac| = genuine
            // in-loop bore damping of the circulating harmonics. State-free.
            // The age guard inside the helper keeps stolen voices from
            // reading stale waveform.
            let delayed = read_delay_linear(dl_base, v.write_pos, v.age_samples, period);

            // ACTIVE lip drive: mouth-pressure BIAS offsets the embouchure
            // operating point; the returning bore wave modulates it
            // NON-INVERTING (net positive loop sign — open-bell reflection).
            // Compressive limit: the small-signal slope bootstraps from breath
            // noise (P9.2: velocity-dependent below v=0.5 — see the curve
            // below), large-signal slope -> 0.55 settles a stable limit cycle.
            // fb/bias are the register-wide-stable coefficients
            // (validated 220–1318 Hz): a stronger-bias variant (bias 0.385)
            // was MEASURED and REJECTED — it pushed the valve operating point
            // into the compressive region (slope 1.12 vs 1.35) and the loop
            // went sub-unity (sustained RMS 0.006 vs 0.23). fb is still
            // env-proportional enough that the released loop (fb -> 0.23,
            // x valve 1.5 = 0.35) is deeply sub-unity.
            let fb = (0.55 + params.brass_lip_tension * 0.45) * (0.3 + v.env_level * 0.9) * growl;
            let bias = v.env_level * (0.22 + params.brass_lip_tension * 0.10);
            let u = delayed * fb + bias + chiff * 0.5 + breath_noise;
            // Compressive saturation limiter: the embouchure valve curve.
            // Small-signal slope bootstraps from breath noise, large-signal
            // slope -> 0.55 settles a stable limit cycle.
            // P9.2 pianissimo embouchure stiffening: below half blow the
            // small-signal slope rises with the velocity deficit so a v=0.25
            // note still SPEAKS. MEASURED calibration: the plain 1.5 curve
            // gives pp loop gain ~0.73*(s0/1.5) ~ 1.03 at s0=2.125 — it DOES
            // self-start, but the e-fold time is ~70 ms, so the equilibrium
            // (RMS ~0.0018 in the 290 ms test window) is never reached. At
            // s0=9.5 the note speaks fast (RMS 0.235) but the equilibrium sits
            // deep in compression — a peaky, harmonics-splattered cycle whose
            // fundamental is only +10 dB over the floor. The clean window is
            // s0 ~ 3-5: 1.7x excess gain (equilibrium inside ~40 ms) with the
            // cycle gain varying <2x (tonal fundamental). 4.0 * 0.5 = 2.0 of
            // stiffening at v=0.25 -> s0 = 3.5. A real player grips harder at
            // soft dynamics; the large-signal slope stays 0.55. At v >= 0.5
            // the curve is exactly the validated 1.5 -> 0.55 shape, so
            // register behavior at normal velocities is untouched.
            let slope_soft = 1.5 + 4.0 * clamp(1.0 - 2.0 * v.velocity, 0.0, 1.0);
            let lip_active = u * (slope_soft - (slope_soft - 0.55) * (u * u) / (1.0 + u * u));

            // RELEASE crossfade: on key-up env collapses, drive_mix -> 0 and
            // the loop becomes the PASSIVE damped bore (delayed * 0.91,
            // strictly sub-unity) — the air column rings out and decays,
            // exactly like a real horn with the lips off the mouthpiece.
            let drive_mix = smoothstep(0.02, 0.12, v.env_level);
            let bore_raw = mix(delayed * 0.91, lip_active, drive_mix);

            // Explicit loop decay: 0.9985 held (~0.85 per round trip at
            // 440 Hz), 0.9930 released — extra damping that guarantees the
            // released loop is strictly sub-unity even before the crossfade.
            let decay = select(0.9930, 0.9985, v.gate == 1u);
            v.lp_state = mix(bore_raw, v.lp_state, bore_lp_a) * decay;
            // Soft saturation limiter (replaces the hard +/-1.5 clamp —
            // smooth bound, no hard-clip aliasing on peaks).
            let bore_sat = 1.5 * tanh(v.lp_state / 1.5);

            // In-loop DC blocker (pole 0.995 ~ 38 Hz): the bias DC must not
            // circulate or rail the loop. POLE MATTERS: 0.9995 let a ~100 Hz
            // parasitic mode persist at 10^3x note power; 0.995 keeps the
            // register clean across the whole range.
            // States: ap_state1 = x[n-1], ap_state2 = y[n-1].
            let hp_in = bore_sat - v.ap_state1 + 0.995 * v.ap_state2;
            v.ap_state1 = bore_sat;
            v.ap_state2 = hp_in;

            delay_lines[dl_base + v.write_pos] = hp_in;
            v.write_pos = (v.write_pos + 1u) & DELAY_MASK;

            // Output DC servo (pole 0.996 ~ 30 Hz, OUTPUT-only so it can
            // never destabilize the loop): strips the sub-30 Hz noise-driven
            // wander of the sustaining loop. Fundamentals (>= 80 Hz real
            // brass) pass with <1% attenuation.
            // States: phase_sub = x[n-1], phase_sup = y[n-1].
            let out_hp = hp_in - v.phase_sub + 0.996 * v.phase_sup;
            v.phase_sub = hp_in;
            v.phase_sup = out_hp;

            // Radiation with a clean fade: as the voice dies (energy + env
            // collapsing) the output fades smoothly to zero — no click on
            // deactivation. The master tanh's rectification DC of the skewed
            // waveform is removed downstream by the fx_mix master DC blocker
            // (pole 0.9985 ~ 11 Hz), which replaces the old per-voice cubic
            // pre-emphasis (that only cancelled DC for a single dry voice).
            // P9.2 velocity dynamics: the compressive loop self-regulates to
            // a near velocity-independent amplitude (MEASURED: pp v=0.25
            // settled 0.36 RMS vs ff v=0.9's 0.23 — a soft blow came out
            // LOUDER than a hard one). Restoring the dynamics at the radiation
            // point only — loop, fb, bias, DC blocker untouched: amplitude
            // ^1.5 (acoustic power ^3, the physical driven-oscillator law),
            // normalized to exactly 1.0 at the validated v=0.9 operating
            // point, so every register-wide validation reading is unchanged.
            let vel_gain = pow(v.velocity / 0.9, 1.5);
            sample = out_hp * 0.75 * smoothstep(0.0002, 0.004, v.energy + v.env_level) * vel_gain;

            v.energy = mix(v.energy, abs(hp_in), 0.01);
            // Guaranteed deactivation: breath is gated and the ring-out is
            // sub-unity, so once env and energy collapse the voice shuts
            // down cleanly instead of feeding hiss into the FX bus forever.
            if (v.gate == 0u && v.env_level < 0.0008 && v.energy < 0.0005) {
                v.is_active = 0u;
                sample = 0.0;
            }

        } else if (v.instrument == 5u) {
            // ==================== 5: MALLET PERCUSSION (P5: 8-Mode COUPLED Modal Bank) ====================
            // Two vec4 banks of 2-pole resonators (modes 0-7). Lower bank morphs
            // Marimba (1, 4, 10, 18) <-> Vibraphone/Bell (1, 3.98, 9.2, 15.8);
            // upper bank extends the tuning (27, 36, 46, 56 <-> 23.5, 32.4, 42.6,
            // 54.1) for the bright upper partials real bars/bells carry.
            // 8 parallel 2-pole resonators: y[n] = b0*x + 2*R*cos(w)*y[n-1] -
            // R^2*y[n-2]. ALL modal coefficients (ratios/freqs/T60 radii/a1/a2/
            // gains/coupl) are HOISTED pre-loop (see "Loop-invariant modal
            // coefficient hoist" above the sample loop) — the per-sample body
            // is strike + cascade recurrence + motor phase + peak follower.

            // Mallet strike impulse on sample 1..16
            var strike = 0.0;
            if (v.age_samples <= 16u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                strike = (sin(f32(v.age_samples) * 0.1963) + rnd.value * params.mallet_hardness * 0.5) * v.velocity * 0.35;
            }

            // P5 COUPLING: cascade feedforward — the upper bank follows the
            // lower bank's motion (energy flows from the strong fundamental
            // partials into the weak upper ones, like a real coupled bar where
            // the upper partials are driven by the fundamental's bar motion).
            // Pure feedforward (upper bank never feeds back down), so the
            // cascade of stable 2-pole sections stays stable at any coupling.
            let y0_a = hoist_gains * strike + hoist_a1 * v.modal_y1 - hoist_a2 * v.modal_y2
                + hoist_coupl * vec4<f32>(0.0, v.modal_y1.x, v.modal_y1.y, v.modal_y1.z);
            let y0_b = hoist_gains_b * strike + hoist_a1_b * v.modal_y3 - hoist_a2_b * v.modal_y4
                + hoist_coupl * 2.0 * y0_a;
            v.modal_y2 = v.modal_y1;
            v.modal_y1 = y0_a;
            v.modal_y4 = v.modal_y3;
            v.modal_y3 = y0_b;

            let raw_sum = (y0_a.x + y0_a.y + y0_a.z + y0_a.w
                         + y0_b.x + y0_b.y + y0_b.z + y0_b.w) * 0.22;
            // Vibraphone fan motor tremolo — P1 fix: per-voice integrated phase.
            v.phase_main = fract(v.phase_main + 5.2 * inv_sr);
            let motor = 1.0 - params.mallet_tremolo * 0.45 * (0.5 + 0.5 * sin(TWO_PI * v.phase_main));
            sample = raw_sum * motor;

            // P1 fix: peak-follower release. The INSTANTaneous mode sum dips to
            // ~0 twice per fundamental cycle at every zero crossing; the old check
            // killed still-audible notes mid-ring (click + truncated tail) whenever
            // a sample happened to land near one. Re-seed on the strike so soft
            // notes don't inherit note_on's energy=1.0 warm-up, then track the
            // decaying peak (v.energy is unused in this branch otherwise).
            let m_inst = abs(y0_a.x) + abs(y0_a.y) + abs(y0_a.z) + abs(y0_a.w)
                       + abs(y0_b.x) + abs(y0_b.y) + abs(y0_b.z) + abs(y0_b.w);
            v.energy = select(max(m_inst, v.energy * 0.99995), m_inst, v.age_samples <= 1u);
            // Deliberately NOT gated on v.gate (unlike the sustained branches):
            // mallets are physical one-shots — a struck bar always decays, and
            // the sustain pedal only raises the ring radius (gate==1 branch).
            // Gating the kill here would pin spent, silent voices in their
            // slots forever (voice starvation).
            if (v.age_samples > 64u && v.energy < 0.0004) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 6u) {
            // ==================== 6: CLARINET (Single Reed + Closed-Open Cylindrical Bore) ====================
            // A clarinet bore is a cylinder stopped at the reed, open at the
            // bell: a QUARTER-WAVE resonator. The loop delay is a HALF period
            // and the open-end reflection INVERTS pressure, so the loop locks
            // to odd multiples of f0 (1, 3, 5, ...) — the hollow clarinet
            // spectrum. The reed is a first-order pressure valve (no lip mass
            // like brass): flow rises as mouth pressure exceeds bore pressure.
            let vib_depth = clamp(params.clarinet_vibrato + globals.mod_wheel * 0.5, 0.0, 1.0);
            // P1 pattern: per-voice integrated mouth-vibrato phase.
            v.phase_main = fract(v.phase_main + 5.2 * inv_sr);
            let vib = 1.0 + sin(TWO_PI * v.phase_main) * 0.014 * vib_depth * smoothstep(0.0, 15000.0, f32(v.age_samples));
            let period_target = clamp(sr / (2.0 * base_freq * voice_micro_detune(v_idx) * vib), 4.0, f32(DELAY_LEN - 4u));
            let w_fund = TWO_PI * base_freq * voice_micro_detune(v_idx) * vib * inv_sr;
            // Pitch compensation: damper lowpass phase delay at the fundamental
            // (the half-period delay + inversion put the resonance at f0).
            let lp_alpha = clamp(0.10 + params.clarinet_bore_loss * 0.40, 0.05, 0.70);
            let tau_comp = lp_phase_delay(lp_alpha, w_fund);
            let period = max(4.0, period_target - tau_comp);

            let env_target = f32(v.gate) * v.velocity * params.clarinet_breath;
            let env_rate = select(0.0030, 0.0018, v.gate == 1u);
            v.env_level = mix(v.env_level, env_target, env_rate);

            // Reed "chiff": a short noise burst at attack kicks the loop into
            // oscillation and gives the characteristic tongue attack.
            var chiff = 0.0;
            if (v.age_samples <= 256u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                let fade = 1.0 - f32(v.age_samples) / 256.0;
                chiff = rnd.value * fade * fade * v.velocity * (0.25 + params.clarinet_reed_stiffness * 0.35);
            }
            let mouth_p = v.env_level * 1.15 + chiff;

            let rd = read_delay_thiran(dl_base, v.write_pos, v.age_samples, period, v.fd_y_prev);
            v.fd_y_prev = rd.y_prev;
            let delayed = rd.value;

            // Reed valve: pressure difference drives flow; conductance (reed
            // lift) rises with the difference. Clamped for stability. The
            // mouth subtraction (mouth - delayed) IS the loop's inversion —
            // the open-end pressure-release reflection — so no extra sign
            // flip here: net round trip is INVERTING => odd harmonics.
            let dp = mouth_p - delayed;
            // Base conductance 0.40 (not 0.25): gives the positive half-cycle
            // healthy startup gain so the note self-starts WITHOUT leaning on
            // the chiff kick; the valve stays asymmetric (reed nearly closed on
            // dp < 0), which is the physically correct clarinet behavior.
            // P9.2b pp fix (brass slope_soft pattern): the audit measured the
            // v=0.25 reed drive as MARGINAL — noise-dominated, strongest peak
            // at -143 cents, RMS 0.0010, no stable 440 Hz oscillation. Below
            // half blow the base conductance rises with the velocity deficit
            // (a soft player still grips the reed), lifting the pp loop gain
            // into the tonal self-start regime. The boost vanishes EXACTLY at
            // v >= 0.5 — normal-velocity behavior untouched.
            let stiff_pp = clamp(1.0 - 2.0 * v.velocity, 0.0, 1.0);
            let reed_base = 0.40 + 0.70 * stiff_pp;
            let reed_open = clamp(reed_base + params.clarinet_reed_stiffness * 1.8 * max(dp, 0.0), 0.0, 1.15);
            let flow = dp * reed_open;

            // Bore loss per round trip. NOTE: no extra sign flip here — the
            // mouth subtraction above already inverts the round trip
            // (next_val ends up proportional to -delayed), which is exactly the
            // open-end pressure-release behavior that locks the loop to ODD
            // harmonics of f0.
            let decay = select(0.9955 - params.clarinet_bore_loss * 0.0035, 0.9988 - params.clarinet_bore_loss * 0.0015, v.gate == 1u);
            v.lp_state = mix(flow, v.lp_state, lp_alpha);
            var next_val = clamp(v.lp_state * decay + chiff * 0.30, -1.5, 1.5);

            // DC blocker (1-pole highpass, pole 0.9995 ~ 3.8 Hz): the sustaining
            // loop has gain > 1, which would also amplify the mouth-pressure DC
            // bias into a clamp rail. The blocker zeroes any circulating DC while
            // passing the audio band. States: ap_state2 = x[n-1], fd2_y_prev = y[n-1].
            let hp = next_val - v.ap_state2 + 0.9995 * v.fd2_y_prev;
            v.ap_state2 = next_val;
            v.fd2_y_prev = hp;

            delay_lines[dl_base + v.write_pos] = hp;
            v.write_pos = (v.write_pos + 1u) & DELAY_MASK;

            // Radiated sound: DC-blocked bell wave + a touch of jet noise.
            sample = hp * 0.85 + (flow - v.ap_state1) * 0.10;
            v.ap_state1 = flow;
            v.energy = mix(v.energy, abs(sample), 0.006);
            if (v.gate == 0u && v.env_level < 0.001 && v.energy < 0.0004) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 7u) {
            // ==================== 7: FLUTE (Air Jet + Open Bore) ====================
            // No reed and no lip mass: a thin air jet from the lips is blown
            // across the embouchure and deflected by bore feedback. A
            // compressive jet curve (small-signal gain > 1 bootstraps the
            // oscillation; large-signal gain < 1 settles a limit cycle) + a
            // low-loss OPEN-OPEN bore gives the flute's full-harmonic, breathy
            // tone. jet_aim shifts the jet operating point (pure -> bright).
            let vib_depth = clamp(params.flute_vibrato + globals.mod_wheel * 0.5, 0.0, 1.0);
            v.phase_main = fract(v.phase_main + 4.8 * inv_sr);
            let vib = 1.0 + sin(TWO_PI * v.phase_main) * 0.010 * vib_depth * smoothstep(0.0, 15000.0, f32(v.age_samples));
            let period_target = clamp(sr / (base_freq * voice_micro_detune(v_idx) * vib), 4.0, f32(DELAY_LEN - 4u));
            let w_fund = TWO_PI * base_freq * voice_micro_detune(v_idx) * vib * inv_sr;
            let lp_alpha = 0.16; // flute bores are low-loss
            let tau_comp = lp_phase_delay(lp_alpha, w_fund);
            let period = max(4.0, period_target - tau_comp);

            let env_target = f32(v.gate) * v.velocity * params.flute_breath;
            let env_rate = select(0.0024, 0.0014, v.gate == 1u);
            v.env_level = mix(v.env_level, env_target, env_rate);

            let rd = read_delay_thiran(dl_base, v.write_pos, v.age_samples, period, v.fd_y_prev);
            v.fd_y_prev = rd.y_prev;
            let delayed = rd.value;

            // Jet: the bore wave arriving at the embouchure modulates the jet
            // with a NET POSITIVE loop sign — an open-open pipe reflects without
            // inversion, so it resonates at ALL harmonics n*f0. Breath scales
            // both the feedback and the operating-point bias: more air = bigger
            // compressed AC gain = louder (and the note dies when you stop
            // blowing, since fb -> 0 with env).
            let fb = (1.0 + params.flute_jet_aim * 0.4) * (0.3 + v.env_level * 0.9);
            let bias = v.env_level * (0.45 + params.flute_jet_aim * 0.5 - 0.30);
            let u = delayed * fb + bias;
            // Compressive saturation: small-signal slope 1.5 (> 1 bootstraps
            // the oscillation from breath noise), large-signal slope 0.55
            // (loop gain falls below 1 => settles a stable limit cycle instead
            // of running to the clamp rail).
            // P9.2b pp fix (brass slope_soft pattern): the audit measured flute
            // pp as tonal but WEAK (+11.9 dB — marginal bootstrap at low
            // breath pressure; the jet pull shifts the operating point). Below
            // half blow the small-signal slope rises with the velocity deficit;
            // large-signal slope stays 0.55; the boost vanishes EXACTLY at
            // v >= 0.5 — normal-velocity behavior untouched. K = 1.5 (NOT
            // brass's 4.0): MEASURED — s0 = 3.5 over-drives the open-open
            // bore into a −136 cents off-nominal limit cycle (jet pull scales
            // with slope); 1.5 gives s0 = 2.25 at v=0.25, enough lift to
            // establish the fundamental tonally near nominal.
            let slope_soft = 1.5 + 1.5 * clamp(1.0 - 2.0 * v.velocity, 0.0, 1.0);
            let jet = u * (slope_soft - (slope_soft - 0.55) * (u * u) / (1.0 + u * u));

            // Breathiness: air noise, stronger at attack and with jet aim.
            // P9.2 release fix: breath tracks the AIRFLOW — the (0.35 + env)
            // floor must not outlive the note, or the output hisses forever
            // (MEASURED: tail RMS 0.008 at 0.77 s post-release, v.energy held
            // above the deactivation floor so the voice never switched off).
            // The smoothstep gate follows env down (tau ~15 ms, gone by ~70 ms
            // after key-up) and is exactly 1.0 for any sustained env >= 0.03,
            // so sustain character (incl. pianissimo flute breathiness at
            // env ~0.18) is untouched.
            let rnd = next_rand(v.rng_state);
            v.rng_state = rnd.state;
            let breath = rnd.value * params.flute_air_noise * 0.10 * (0.35 + v.env_level) * (1.0 + params.flute_jet_aim * 0.5) * smoothstep(0.001, 0.03, v.env_level);

            let decay = select(0.9930 - params.flute_air_noise * 0.0030, 0.9985 - params.flute_air_noise * 0.0012, v.gate == 1u);
            v.lp_state = mix(jet, v.lp_state, lp_alpha);
            var next_val = clamp(v.lp_state * decay + breath, -1.5, 1.5);

            // DC blocker (same as clarinet): loop gain > 1 would rail the
            // embouchure-bias DC. States: ap_state2 = x[n-1], fd2_y_prev = y[n-1].
            let hp = next_val - v.ap_state2 + 0.9995 * v.fd2_y_prev;
            v.ap_state2 = next_val;
            v.fd2_y_prev = hp;

            delay_lines[dl_base + v.write_pos] = hp;
            v.write_pos = (v.write_pos + 1u) & DELAY_MASK;

            sample = hp * 0.9 + breath * 1.5;
            v.energy = mix(v.energy, abs(sample), 0.006);
            if (v.gate == 0u && v.env_level < 0.001 && v.energy < 0.0004) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 8u) {
            // ==================== 8: TIMPANI (Air-Coupled Membrane Modes) ====================
            // A kettledrum head couples its lower membrane modes — roughly
            // 1 : 1.5 : 2 : 2.5, stretched by head tension — plus a low air
            // "boom" resonance. Felt-mallet strike = pitch-swept thump +
            // noise slap. Percussion semantics: a struck drum always decays
            // (peak-follower kill, like mallets — the pedal cannot sustain it).
            // Modal coefficients (freqs/T60 radii/a1/a2/gains/boom) HOISTED
            // pre-loop — per-sample body is strike + 2-pole + peak follower.
            var strike = 0.0;
            if (v.age_samples <= 28u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                let thump = sin(f32(v.age_samples) * 0.26) * (1.0 - params.timpani_hardness * 0.55);
                strike = (thump + rnd.value * params.timpani_hardness * 0.8) * v.velocity * 0.5;
            }
            let y0 = hoist_gains * strike + hoist_a1 * v.modal_y1 - hoist_a2 * v.modal_y2;
            v.modal_y2 = v.modal_y1;
            v.modal_y1 = y0;
            let t_inst = abs(y0.x) + abs(y0.y) + abs(y0.z) + abs(y0.w);
            v.energy = select(max(t_inst, v.energy * 0.99995), t_inst, v.age_samples <= 1u);
            // Air boom weights the fundamental on low notes (hoisted).
            sample = (y0.x + y0.y * 0.8 + y0.z * 0.5 + y0.w * 0.3) * 0.32 * hoist_boom;
            if (v.age_samples > 64u && v.energy < 0.0004) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 9u) {
            // ==================== 9: RHODES ELECTRIC PIANO (Tine + Tone Bar) ====================
            // A steel tine (high-Q, slightly stretched partials) struck by a
            // hammer, ring-modulated by the tone bar for the classic E-piano
            // sparkle, through a tremolo circuit. One-shot semantics (the tine
            // always rings out; peak-follower kill, like mallets).
            // Modal coefficients (freqs/T60 radii/a1/a2/gains) + the tone-bar
            // ring rate HOISTED pre-loop — per-sample body is strike + 2-pole +
            // ring/tremolo phase steps + peak follower.
            var strike = 0.0;
            if (v.age_samples <= 22u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                strike = (sin(f32(v.age_samples) * 0.37) * (1.0 - params.rhodes_tone * 0.45) + rnd.value * params.rhodes_buzz * 0.8) * v.velocity * 0.45;
            }
            let y0 = hoist_gains * strike + hoist_a1 * v.modal_y1 - hoist_a2 * v.modal_y2;
            v.modal_y2 = v.modal_y1;
            v.modal_y1 = y0;
            let tine = (y0.x + y0.y * 0.6 + y0.z * 0.35 + y0.w * 0.2) * 0.42;
            // Tone-bar ring modulator (per-voice integrated phase, 14:1 ratio).
            // Rate hoisted; the Nyquist clamp (above base_freq ~1.7kHz the
            // unclamped 14x product would alias into inharmonic artifacts) is
            // baked into hoist_ring_rate.
            v.phase_main = fract(v.phase_main + hoist_ring_rate);
            let ring = 1.0 + sin(TWO_PI * v.phase_main) * 0.35 * params.rhodes_tone;
            // Tremolo circuit (per-voice integrated phase).
            v.phase_sub = fract(v.phase_sub + 5.5 * inv_sr);
            let trem = 1.0 - 0.30 * params.rhodes_tremolo * (0.5 + 0.5 * sin(TWO_PI * v.phase_sub));
            sample = tine * ring * trem;
            let t_inst = abs(y0.x) + abs(y0.y) + abs(y0.z) + abs(y0.w);
            v.energy = select(max(t_inst, v.energy * 0.99995), t_inst, v.age_samples <= 1u);
            if (v.age_samples > 64u && v.energy < 0.0004) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 10u) {
            // ==================== 10: GLOCKENSPIEL (Free-Free Steel Bar Modes) ====================
            // Free-free bar modal ratios 1 : 2.756 : 5.404 : 8.933 — glassy
            // and bright, with fast-decaying upper partials. A struck bar
            // always rings out (peak-follower kill, like mallets).
            // Modal coefficients (freqs/T60 radii/a1/a2/gains) HOISTED pre-loop
            // — per-sample body is strike + 2-pole + peak follower.
            var strike = 0.0;
            if (v.age_samples <= 14u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                strike = (sin(f32(v.age_samples) * 0.60) * 0.55 + rnd.value * params.glock_hardness * 0.75) * v.velocity * 0.32;
            }
            let y0 = hoist_gains * strike + hoist_a1 * v.modal_y1 - hoist_a2 * v.modal_y2;
            v.modal_y2 = v.modal_y1;
            v.modal_y1 = y0;
            sample = (y0.x + y0.y * 0.9 + y0.z * 0.7 + y0.w * 0.5) * 0.30;
            let t_inst = abs(y0.x) + abs(y0.y) + abs(y0.z) + abs(y0.w);
            v.energy = select(max(t_inst, v.energy * 0.99995), t_inst, v.age_samples <= 1u);
            if (v.age_samples > 64u && v.energy < 0.0004) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 11u) {
            // ==================== 11: HARP (Plucked String + Soundboard Coupling) ====================
            // Long-sustain plucked waveguide (guitar family, no amp) coupled
            // to a wooden soundboard: three FIXED body resonances fed by the
            // bridge force sum the string's harmonics into a warm body — the
            // board rings at its own pitches regardless of the note (correct
            // body coloration). The pluck-position comb shapes attack
            // brightness.
            // P9.2: micro-detune + strike stretch feed the period; register-scaled
            // T60 (hold 9.0 s bass -> 2.4 s treble, damper release 0.18 s).
            let v_detune = voice_micro_detune(v_idx);
            let stretch = strike_pitch_stretch(v.velocity, v.age_samples, sr);
            let freq_eff = base_freq * v_detune * stretch;
            let period_target = clamp(sr / freq_eff, 4.0, f32(DELAY_LEN - 4u));
            let w_fund = TWO_PI * freq_eff * inv_sr;
            let lp_alpha = clamp(0.07 + params.harp_string_damp * 0.40, 0.05, 0.55);
            let tau_comp = lp_phase_delay(lp_alpha, w_fund);
            let period = max(4.0, period_target - tau_comp);

            var exciter = 0.0;
            if (v.exciter_samples > 0u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                exciter = rnd.value * v.velocity * 0.65;
                v.exciter_samples -= 1u;
            }

            let rd = read_delay_thiran(dl_base, v.write_pos, v.age_samples, period, v.fd_y_prev);
            v.fd_y_prev = rd.y_prev;
            let delayed = rd.value;
            let pluck_tap = read_delay_linear(dl_base, v.write_pos, v.age_samples, max(1.0, period * params.harp_pluck_pos));

            let reg = clamp((log2(base_freq) - 5.78) / 5.2, 0.0, 1.0);
            let t60 = select(0.18, mix(9.0, 2.4, reg), v.gate == 1u);
            let decay = t60_loop_gain(t60, period, sr);
            v.lp_state = mix(delayed, v.lp_state, lp_alpha);
            // Sympathetic resonance bus — same zero-race previous-block dry
            // mix as the Piano branch (5.33 ms soundboard delay): held or
            // sustain-pedaled harp strings pick up bus * 0.0018 per sample.
            let symp = select(0.0, symp_bus[i] * 0.0018, (v.gate == 1u || globals.sustain_pedal == 1u) && v.age_samples > 256u);
            let next_val = (v.lp_state * decay) + (exciter - pluck_tap * 0.25 * f32(v.exciter_samples > 0u)) + symp;

            delay_lines[dl_base + v.write_pos] = next_val;
            v.write_pos = (v.write_pos + 1u) & DELAY_MASK;

            // Soundboard: fixed body resonances excited by bridge force
            // (= change in string velocity). Bounded (radii < 1), zero DC.
            let bridge = next_val - v.ap_state1;
            v.ap_state1 = next_val;
            let sb_f = vec4<f32>(96.0, 245.0, 470.0, 0.0);
            let sb_r = vec4<f32>(0.99975, 0.99960, 0.99930, 0.0);
            let sbw = sb_f * (TWO_PI * inv_sr);
            let sa1 = 2.0 * sb_r * cos(sbw);
            let sa2 = sb_r * sb_r;
            let bmix = params.harp_body_mix;
            let sb_in = vec4<f32>(bridge * bmix, bridge * bmix * 0.7, bridge * bmix * 0.45, 0.0);
            let sy0 = sb_in + sa1 * v.modal_y1 - sa2 * v.modal_y2;
            v.modal_y2 = v.modal_y1;
            v.modal_y1 = sy0;
            let body = (sy0.x + sy0.y * 0.7 + sy0.z * 0.45) * 0.55;

            sample = next_val * 0.5 + body * (0.35 + params.harp_brightness * 0.65);
            v.energy = mix(v.energy, abs(sample), 0.006);
            if (v.gate == 0u && v.energy < 0.0004 && v.exciter_samples == 0u) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 12u) {
            // ==================== 12: PIPE ORGAN (additive flue/reed stops + chiff) ====================
            // Additive pipe-rank bank: each drawbar is a pipe stop contributing
            // a sine at its harmonic ratio, tilted by a flue spectral law — a
            // flue pipe radiates a strong fundamental with fast-rolling
            // harmonics, unlike the Hammond's near-square tonewheel stack.
            // Speech transient: chiff noise burst + a slight sharp-then-settle
            // pitch (wind-pressure spike at pipe speech) + a continuous wind
            // noise floor. No feedback loop -> no DC blocker needed (partials
            // are AC sines, noise is zero-mean). Reuses the ORGAN param block:
            // drawbars = pipe stops, percussion = chiff amount.
            let gate_level = f32(v.gate);
            // Windchest speech: a slower, authentic swell rather than an
            // instant Hammond-style click. The chiff transient still provides
            // the initial pipe speech; the main rank follows the wind pressure.
            let env_rate = select(0.0018, 0.0012, v.gate == 1u);
            v.env_level = mix(v.env_level, gate_level, env_rate);

            // Pipe speech transient: pitch starts ~12 cents sharp (wind
            // pressure spike) and settles over ~30 ms.
            let t_pipe = f32(v.age_samples) / sr;
            let speech = 1.0 + 0.007 * exp(-t_pipe / 0.030);
            let v_detune = voice_micro_detune(v_idx);
            let freq_eff = base_freq * v_detune * speech;

            v.phase_main = fract(v.phase_main + freq_eff * inv_sr);
            let p = v.phase_main * TWO_PI;
            // A second, slightly sharp rank (+2.4 cents) for the upper stops.
            // Its independent phase prevents the cathedral chord from becoming
            // a phase-locked Hammond-like tonewheel stack.
            v.phase_sub = fract(v.phase_sub + freq_eff * 1.0014 * inv_sr);
            let p_chorus = v.phase_sub * TWO_PI;

            // 9 pipe stops (16' .. mixture) with the flue tilt: higher partials
            // carry progressively less energy (0.50 at the top stop vs 1.00 at
            // the 16'), so the stack reads as a pipe chorus, not a Hammond.
            var sum = 0.0;
            sum += sin(p * foldback_ratio(base_freq, 0.5)) * params.organ_drawbars_a.x * 1.00;
            sum += sin(p * foldback_ratio(base_freq, 1.0)) * params.organ_drawbars_a.y * 0.92;
            // 4', 2', and the mixture receive the detuned chorus rank; the
            // lower flue ranks remain coherent so the chorus stays audible
            // without turning the whole organ into a detuned synth pad.
            sum += mix(sin(p * foldback_ratio(base_freq, 2.0)),
                sin(p_chorus * foldback_ratio(base_freq, 2.0)), 0.42)
                * params.organ_drawbars_a.z * 0.85;
            sum += sin(p * foldback_ratio(base_freq, 3.0)) * params.organ_drawbars_a.w * 0.78;
            sum += mix(sin(p * foldback_ratio(base_freq, 4.0)),
                sin(p_chorus * foldback_ratio(base_freq, 4.0)), 0.42)
                * params.organ_drawbars_b.x * 0.72;
            sum += sin(p * foldback_ratio(base_freq, 5.0)) * params.organ_drawbars_b.y * 0.66;
            sum += sin(p * foldback_ratio(base_freq, 6.0)) * params.organ_drawbars_b.z * 0.61;
            sum += sin(p * foldback_ratio(base_freq, 8.0)) * params.organ_drawbars_b.w * 0.55;
            sum += mix(sin(p * foldback_ratio(base_freq, 10.0)),
                sin(p_chorus * foldback_ratio(base_freq, 10.0)), 0.42)
                * params.organ_drawbar_9 * 0.50;

            // Reed/Tuba stops get a gentle symmetric odd-harmonic bite. Keep
            // the blend below 0.5 so flue stops retain their pure pipe tone;
            // tanh is odd, so this adds harmonics without adding DC.
            let reed_amount = smoothstep(0.55, 1.25,
                params.organ_drawbars_b.x + params.organ_drawbars_b.y) * 0.45;
            let reed_buzz = tanh(sum * (1.0 + params.organ_percussion * 1.2));
            sum = mix(sum, reed_buzz, reed_amount);

            // Chiff: noise burst at pipe speech (first ~15 ms), velocity-
            // scaled, amount tracked by the percussion param.
            var chiff = 0.0;
            if (v.age_samples < 768u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                chiff = rnd.value * 0.22 * v.velocity * params.organ_percussion * exp(-t_pipe / 0.008);
            }
            // Continuous wind-noise floor (the pipe's air jet).
            let rnd_w = next_rand(v.rng_state);
            v.rng_state = rnd_w.state;
            let wind = rnd_w.value * 0.012;

            sample = ((sum * 0.16) + chiff + wind) * v.env_level;
            if (v.gate == 0u && v.env_level < 0.001) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 13u) {
            // ==================== 13: TECHNO VA SYNTH (polyBLEP supersaw + resonant LP) ====================
            // Classic subtractive VA: 5 detuned band-limited (quadratic
            // polyBLEP) saws + a sub square into a resonant 2-pole lowpass
            // with a log-cutoff envelope, then ADAA saturation for grit.
            // Reuses the RHODES param block: tone -> cutoff, decay -> filter
            // env length, buzz -> resonance + drive grit, tremolo -> detune
            // spread. Presets set ir_mix = 0.0 (synths stay punchy/dry).
            let gate_level = f32(v.gate);
            // Pad/stab envelope scaling: long, slow swells for pads and snappy
            // attacks/releases for stabs, 303s, and plucks.
            let is_pad = smoothstep(0.65, 0.82, params.rhodes_decay);
            let att_rate = mix(0.15, 0.00045, is_pad);
            let rel_rate = mix(0.010, 0.0007, is_pad);
            let env_rate = select(rel_rate, att_rate, v.gate == 1u);
            v.env_level = mix(v.env_level, gate_level, env_rate);

            // Filter envelope: log-cutoff sweep from the top down, length set
            // by the decay param (decay 1.0 -> ~1.7 s tail, 0.1 -> ~0.18 s).
            // MIDI velocity opens the sweep (mix(0.55, 1.0, vel)): a soft
            // strike starts darker and lands lower, a hard strike brighter.
            let tf = f32(v.age_samples) / sr;
            let decay_rate = 0.6 + (1.0 - params.rhodes_decay) * 5.5;
            let f_env = exp(-tf * decay_rate) * mix(0.55, 1.0, v.velocity);

            // Resonant 2-pole LP (same resonator recurrence as the modal
            // banks): H(z) = 1/(1 - 2r cos wc z^-1 + r^2 z^-2); peak gain
            // <= 1/(1 - r^2) <= 7.4x at r <= 0.93 — controlled resonance.
            // States: y[n-1] = modal_y1.x, y[n-2] = modal_y1.y.
            let r = clamp(0.50 + params.rhodes_buzz * 0.43, 0.0, 0.93);
            // Log-cutoff: 60 Hz * 240^(f_env * (0.25 + tone)) — tone=1 opens
            // to the Nyquist clamp, tone=0 sits at ~240 Hz. exp2 is cheaper
            // than pow per sample (the hoist-block lesson).
            let fc = clamp(60.0 * exp2(7.90689 * f_env * (0.25 + params.rhodes_tone)), 40.0, sr * 0.45);
            let wc = fc * (TWO_PI * inv_sr);
            let sa1 = 2.0 * r * cos(wc);
            let sa2 = r * r;

            // Four independent detuned saws live in modal_y3 (unused by this
            // engine elsewhere). Advancing each phase at its own ratio makes
            // real beating/swirl; static offsets on one phase cannot do that.
            // The center saw and the -1 octave sub square complete the voice.
            let det = 0.002 + params.rhodes_tremolo * 0.022;
            v.phase_main = fract(v.phase_main + base_freq * inv_sr);
            v.phase_sub = fract(v.phase_sub + base_freq * 0.5 * inv_sr);
            v.modal_y3.x = fract(v.modal_y3.x + base_freq * (1.0 - det) * inv_sr);
            v.modal_y3.y = fract(v.modal_y3.y + base_freq * (1.0 - det * 0.37) * inv_sr);
            v.modal_y3.z = fract(v.modal_y3.z + base_freq * (1.0 + det * 0.41) * inv_sr);
            v.modal_y3.w = fract(v.modal_y3.w + base_freq * (1.0 + det * 1.03) * inv_sr);

            var osc = poly_saw(v.modal_y3.x, base_freq * (1.0 - det) * inv_sr);
            osc += poly_saw(v.modal_y3.y, base_freq * (1.0 - det * 0.37) * inv_sr);
            osc += poly_saw(v.modal_y3.z, base_freq * (1.0 + det * 0.41) * inv_sr);
            osc += poly_saw(v.modal_y3.w, base_freq * (1.0 + det * 1.03) * inv_sr);
            osc += poly_saw(v.phase_main, base_freq * inv_sr);
            osc += poly_square(v.phase_sub, base_freq * 0.5 * inv_sr) * 0.55;
            // Unity gain staging: five saws (+-1 each) + the 0.55 sub can sum
            // to ~5.5 — scale into ~[-1, 1] BEFORE the DC blocker so the
            // resonator drive and the tanh grit stage see line level instead
            // of pinning the output to the tanh rail.
            osc *= 0.18;

            // DC blocker on the filter input: the resonator's DC gain is
            // 1/(1 - sa1 + sa2) (large at low cutoff + high resonance) and
            // polyBLEP leaves a tiny per-cycle DC — neither may accumulate.
            // States: x_prev = modal_y1.z, blocker_out_prev = modal_y1.w.
            let dc_r = 0.9995;   // ~24 Hz corner @ 48 kHz
            let dc_in = osc - v.modal_y1.z + dc_r * v.modal_y1.w;
            v.modal_y1.z = osc;
            v.modal_y1.w = dc_in;

            // Passband-normalized resonator: the raw recurrence has DC gain
            // 1/(1 - sa1 + sa2) — huge at low cutoff + high resonance — which
            // pinned the output to tanh and made the sweep inaudible. The b0
            // numerator (1 - sa1 + sa2, floored at 0.02 for stability) gives
            // the 2-pole a ~unity passband, so the log-cutoff sweep actually
            // moves. A 2.5-knee soft limiter guards the resonator state.
            let b0 = max(1.0 - sa1 + sa2, 0.02);
            let lp_raw = b0 * dc_in + sa1 * v.modal_y1.x - sa2 * v.modal_y1.y;
            let lp = 2.5 * tanh(lp_raw / 2.5);
            v.modal_y1.y = v.modal_y1.x;
            v.modal_y1.x = lp;

            // ADAA grit stage: buzz-scaled drive through the band-limited
            // tanh (state: modal_y2.x), level preserved by /sqrt(drive).
            // adaa_tanh is bounded in (-1, 1) by construction (F' = tanh), so
            // the resonator peak can never blow up the output.
            let drive = 1.0 + params.rhodes_buzz * 5.0;
            let u = lp * drive * 1.6;
            let u_prev = select(u, v.modal_y2.x, v.age_samples > 1u);
            v.modal_y2.x = u;
            // MIDI velocity scales the output level (mix(0.35, 1.0, vel)) on
            // top of the envelope — pp strikes stay gentle, ff hits full level.
            sample = adaa_tanh(u, u_prev) / sqrt(drive) * 0.55 * v.env_level * mix(0.35, 1.0, v.velocity);
            if (v.gate == 0u && v.env_level < 0.001) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 14u) {
            // ==================== 14: TECHNO FM SYNTH (2-op FM + phase feedback) ====================
            // Classic 2-operator FM: a sine modulator at ratio * f0 with a
            // decaying index envelope (plus a sustained floor for fat bass)
            // modulates the carrier phase; bounded phase feedback from the
            // previous modulator sample adds the classic FM drift. Reuses the
            // MALLET param block: hardness -> index, decay -> mod env,
            // inharmonic -> ratio (0.5 sub-bass .. 3.0 metallic bell),
            // tremolo -> phase feedback depth. Presets set ir_mix = 0.0.
            let gate_level = f32(v.gate);
            // Short decays snap off; long FM bells/EP decays ring out.
            let rel_rate = mix(0.012, 0.0012, params.mallet_decay);
            let env_rate = select(rel_rate, 0.30, v.gate == 1u);
            v.env_level = mix(v.env_level, gate_level, env_rate);

            // Ratio with Nyquist foldback (same fold as Hammond/Rhodes): the
            // modulator never runs past the ~5920 Hz ceiling.
            let ratio = foldback_ratio(base_freq, mix(0.5, 3.0, params.mallet_inharmonic));
            // Index envelope: hardness-scaled, decaying with the decay param,
            // with a 0.35*hardness floor so sustained notes keep FM color.
            // MIDI velocity scales the index (mix(0.35, 1.0, vel)): soft
            // strikes get a narrower, purer spectrum; hard strikes full bite.
            let tf_fm = f32(v.age_samples) / sr;
            let idx_rate = 2.0 + (1.0 - params.mallet_decay) * 10.0;
            let idx = params.mallet_hardness * (0.35 + 5.65 * exp(-tf_fm * idx_rate)) * mix(0.35, 1.0, v.velocity);

            // Modulator self-feedback: modal_y1.x is the previous modulator
            // sample. This is phase feedback, not carrier pitch drift.
            v.phase_sub = fract(v.phase_sub + ratio * base_freq * inv_sr);
            let m_phase = v.phase_sub * TWO_PI
                + params.mallet_tremolo * 1.6 * v.modal_y1.x;
            let m_out = sin(m_phase);
            v.modal_y1.x = m_out;

            // Nominal-pitch carrier with the actual FM phase modulation. The
            // previously computed idx now shapes the spectrum instead of being
            // dead code, so the FM presets no longer collapse to a plain sine.
            v.phase_main = fract(v.phase_main + base_freq * inv_sr);
            let carrier = sin(v.phase_main * TWO_PI + idx * m_out);
            // MIDI velocity scales the output level too (mix(0.35, 1.0, vel)).
            sample = carrier * 0.50 * v.env_level * mix(0.35, 1.0, v.velocity);
            if (v.gate == 0u && v.env_level < 0.001) {
                v.is_active = 0u;
            }

        } else if (v.instrument == 15u) {
            // ==================== 15: ROCK GUITAR (bright humbucker KS -> shared Plexi bus) ====================
            // Same extended-Karplus-Strong waveguide as the Electric Guitar
            // (Thiran reads, age guards, damper LP, register T60 law) with a
            // LONGER sustain (hold 9.5 s bass -> 2.8 s treble — the high-gain
            // amp feeds string energy back). AC/DC Marshall Plexi topology:
            // the PER-VOICE chain is deliberately LIGHT — a bright string loop
            // (low damper pole so harmonics survive into the amp), a full
            // fundamental at the bridge humbucker tap, and only gentle
            // humbucker compression. The real crunch happens on the SUMMED
            // chord in fx_mix.wgsl (shared bus amp: preamp + power stage), so
            // power chords intermodulate like a real amp, then the 4x12
            // Greenback cab IR shapes the result. Per-voice 25x clipping was
            // removed: it buzzsaw-ed each string in isolation and killed the
            // chord intermodulation.
            let v_detune = voice_micro_detune(v_idx);
            let stretch = strike_pitch_stretch(v.velocity, v.age_samples, sr);
            let freq_eff = base_freq * v_detune * stretch;
            let period_target = clamp(sr / freq_eff, 4.0, f32(DELAY_LEN - 4u));
            let w_fund = TWO_PI * freq_eff * inv_sr;
            // BRIGHT STRING LOOP: a light damper pole so the humbucker sees
            // full harmonic content — the amp (fx_mix bus) supplies the grind.
            let lp_alpha = clamp(0.03 + params.guitar_damping * 0.35, 0.025, 0.55);
            let tau_comp = lp_phase_delay(lp_alpha, w_fund);
            let period = max(4.0, period_target - tau_comp);

            var exciter = 0.0;
            if (v.exciter_samples > 0u) {
                let rnd = next_rand(v.rng_state);
                v.rng_state = rnd.state;
                exciter = rnd.value * v.velocity * 0.70;
                v.exciter_samples -= 1u;
            }

            let rd = read_delay_thiran(dl_base, v.write_pos, v.age_samples, period, v.fd_y_prev);
            v.fd_y_prev = rd.y_prev;
            let delayed = rd.value;
            let pluck_tap = read_delay_linear(dl_base, v.write_pos, v.age_samples, max(1.0, period * params.guitar_pluck_pos));
            let pickup_tap = read_delay_linear(dl_base, v.write_pos, v.age_samples, max(1.0, period * params.guitar_pickup_pos));

            let reg = clamp((log2(base_freq) - 5.78) / 5.2, 0.0, 1.0);
            let t60 = select(0.12, mix(9.5, 2.8, reg), v.gate == 1u);
            let decay = t60_loop_gain(t60, period, sr);
            v.lp_state = mix(delayed, v.lp_state, lp_alpha);
            let next_val = (v.lp_state * decay) + (exciter - pluck_tap * 0.30 * f32(v.exciter_samples > 0u));

            delay_lines[dl_base + v.write_pos] = next_val;
            v.write_pos = (v.write_pos + 1u) & DELAY_MASK;

            // Bridge humbucker tap: full, punchy fundamental (0.85 direct
            // component minus the 0.32 pickup comb notch).
            sample = next_val * 0.85 - pickup_tap * 0.32;

            // Light per-string humbucker compression ONLY — the real Marshall
            // Plexi crunch is applied to the SUMMED chord by the shared bus
            // amp in fx_mix.wgsl (preamp + power stage), then the 4x12
            // Greenback cab IR. Per-voice 25x clipping buzzsaw-ed each string
            // in isolation and destroyed power-chord intermodulation.
            sample = tanh(sample * 1.4) * 0.75;

            v.energy = mix(v.energy, abs(sample), 0.008);
            if (v.gate == 0u && v.energy < 0.0004 && v.exciter_samples == 0u) {
                v.is_active = 0u;
            }

        } else {
            // Defensive: unknown instrument id renders silence. (The IPC layer
            // validates the serde enum, so 0..15 always covers real requests.)
            sample = 0.0;
        }

        voice_out[out_base + i] = sample;
    }

    voices[v_idx] = v;
}