# Instrument Physics Models — physmod-gpu-synth-v2

Physical-modeling synthesis of 12 instruments, 256-voice polyphony, computed in
Vulkan compute shaders (`wgpu`). Every voice is a per-sample state machine running
on one GPU thread; the FX chain is a second pass. This document describes the
algorithm and physics of each instrument so it can be evaluated independently.

All code lives in `physmod-gpu-synth-v2/crates/phys-server/shaders/` (WGSL) with
shared types in `physmod-gpu-synth-v2/crates/phys-shared/src/gpu_types.rs`.

---

## 0. Pipeline architecture

Two compute passes per 256-sample block (5.33 ms @ 48 kHz):

1. **`phys_synth.wgsl`** — voice physics pass. Workgroup size 64, one thread per
   voice (256 threads). Each thread owns one `VoiceState` (160 B) and a
   `DELAY_LEN = 2048`-sample delay-line slice (`delay_lines`, masked `& 2047`).
   It renders 256 samples per dispatch into `voice_out[voice*256 + s]`.
   **Per-voice multi-timbral (P8):** the instrument branch is selected by
   `v.instrument` (stamped at note allocation), NOT the global uniform — a
   ringing voice keeps its physics when the instrument selector changes.
2. **`fx_mix.wgsl`** — FX pass. One workgroup of 256 threads, one thread per
   sample: dry mixdown (index-based pan), 256-tap FIR convolution (2048 for
   piano), 8-channel FDN reverb, Doppler Leslie, tanh output.

Shared numerical building blocks (all in `phys_synth.wgsl`):

- **`read_delay_thiran`** — centered 1st-order Thiran fractional delay for
  feedback-loop reads (Laakso/Välimäki "Splitting the Unit Delay"). Integer part
  split at HALF a sample so the fractional part Δ ∈ [0.5, 1.5) and the all-pass
  coefficient η = (1−Δ)/(1+Δ) ∈ (−0.2, +1/3] — the pole never approaches the
  unit circle (no Nyquist clicks on pitch bends/vibrato). Flat magnitude at any
  pitch; total delay = `delay_samples` exactly at DC. Age-guarded: reads older
  than the note's own writes return silence (stolen/retriggered voices cannot
  inject stale waveform into a feedback loop).
- **`read_delay_linear`** — linear-interpolated tap (pitch-dependent lowpass
  |H(π)| = |1−2·frac|); output-only reads or exciter taps.
- **`allpass_1`** — 1st-order all-pass for stiffness dispersion.
- **`lp_phase_delay(a, w)`** — phase delay (samples) of 1-pole lowpass
  H(z) = (1−a)/(1−a·z⁻¹) at angular freq w: τ(w) = atan2(a·sin w, 1−a·cos w)/w.
  Used for **pitch compensation**: in-loop filters add phase lag, so the delay
  length is shortened by τ at the fundamental (`period = period_target − tau_comp`).
- **`ap_phase_delay(k, w)`** — same for the dispersion all-pass.
- **`bow_table(dv, slope)`** — two-segment Smith-style stick-slip reflection curve
  (see instrument 3).
- **`next_rand`** — xorshift32 per-voice RNG (no allocation, deterministic).

DC discipline: every sustaining wind loop (gain > 1) carries a 1-pole highpass
DC blocker on the written wave so mouth-pressure bias cannot rail the clamps or
feed DC into the FDN reverb.

---

## 1. Grand Piano (`instrument == 0`)

**Physical system:** steel string with bending stiffness (inharmonicity), felt
hammer strike with velocity-dependent contact, 3-string unison, spruce
soundboard radiation.

**Algorithm (waveguide + dispersion + Weinreich hammer):**

- Waveguide: Thiran round-trip delay, `period_target = sr/f0`, minus compensation
  for 2× dispersion all-pass + damper lowpass phase delays at f0.
- **Stiffness dispersion:** cascaded 2-stage 1st-order all-pass
  (`disp_c = 0.65·piano_stiffness`, clamped ≤ 0.55) stretches upper partials
  sharp — the piano inharmonicity signature.
- **P4 velocity hammer (Weinreich):** contact pulse width scales inversely with
  strike velocity: `pulse_w = mix(300, 64, velocity)` samples. Hard blow = short
  broadband kick (bright spectrum, fast rebound); soft blow = long gentle push
  (mellow). Pulse is age-gated (contact time is in milliseconds, pitch-
  independent), sin² envelope (no cut click at the end). Exciter = tone/noise
  blend weighted by `piano_hammer_hardness`.
- **P4 Weinreich hammer-string coupling:** while the hammer is still in contact
  after the strike, its inertia loads the string and damps slow (low-partial)
  motion. Contact window `mix(2400, 400, velocity)` samples; extra loop loss
  `1 − 0.0006·(1−0.8·velocity)·contact_env` — soft strikes lose more low-partial
  energy (mellower decay), hard strikes rebound quickly (brighter).
- **Unison chorus:** two extra detuned sine voices (±`piano_detune_cents`) with
  integrated phases, gated by the string's peak energy — the beating glow of a
  real 3-string unison.
- Radiation: 2048-tap procedural spruce soundboard IR (5 modal decays tuned to
  ring across the full 43 ms window) in the FX pass.

**Known approximations:** single waveguide + synthetic detuned sines instead of
3 coupled physical strings; the hammer is a prescribed exciter, not a
two-mass contact simulator (Weinreich is modeled through pulse width + contact
damping, not integrated contact dynamics).

## 2. Electric Guitar (`instrument == 1`)

**Physical system:** steel string (extended Karplus-Strong), pluck-position
filtering, magnetic pickup, asymmetric tube preamp, 4×12 cabinet.

**Algorithm:**

- KS waveguide: Thiran loop + damper lowpass
  (`lp_alpha = 0.08 + 0.55·guitar_damping`) + decay (0.9985 − damping·0.0055
  sustained / 0.970 released).
- Noise-burst exciter gated by `exciter_samples` (one string period).
- **Pluck-position comb:** `−0.30·pluck_tap` fed back during the exciter window
  — cancels partials whose null sits at the pluck point (brightness control).
- **Pickup tap:** output = loop − `0.60·pickup_tap` (pickup-position comb).
- **P8 per-voice tube preamp** (moved from the FX bus into the voice so each
  guitar voice is preamped individually): asymmetric transfer
  `tanh(u + 0.15·u²/(1+|u|))/√drive`, `u = sample·drive`,
  `drive = 1 + 16·guitar_drive`. Zero at zero input (no DC bias into the FDN),
  even-harmonic warmth from the u² term.
- Radiation: 256-tap 4×12 cab IR with 2-pass moving-average speaker rolloff.

## 3. Hammond B3 Organ (`instrument == 2`)

**Physical system:** 9 tonewheel harmonics per key (drawbar busbar), percussion
harmonics, key click, tonewheel leakage; Leslie rotary speaker.

**Algorithm (voice pass):**

- Additive drawbars at B3 footages: ratios 0.5, 1.5, 1, 2, 3, 4, 5, 6, 8 × f0,
  each scaled by its drawbar (8 + 1 params), one shared integrated phase.
- Percussion: 2nd + 3rd harmonic, fast exponential decay
  (`exp(−age·0.00025)`), scaled by `organ_percussion`.
- Leakage: fixed 7th-harmonic tone-wheel crosstalk (0.015). Key click: 96-sample
  noise burst.
- **P7 Hammond foldback:** the 16′ drawbar tab engages the preamp foldback
  network — a ~40 Hz 1-pole highpass (`pole 0.9948`) on the busbar sum, depth
  tracking the 16′ level. Stacked lows cannot boom/overload; tab out =
  transparent. States: `ap_state2` = x[n−1], `lp_state` = y[n−1].

**Algorithm (FX pass — Leslie, `fx_mix.wgsl`):**

- **P7 ballistic dual-rotor Leslie:** HORN + DRUM rotors. Motor speeds slew
  toward the target once per block (thread 0): `speed += (target−speed)·0.0015`
  (~3.5 s time constant); horn slews 1.3× faster (lighter rotor). Each rotor
  integrates its own phase in revolutions (`fx_state.rotor_phase`,
  `drum_phase` — wrapped, so f32 precision never degrades with uptime).
- Per rotor: modulated stereo delays (horn 64±48, drum 48±36 samples,
  fractional reads of the dry history ring) + AM (horn 0.62±0.38 at its angle,
  drum 0.70±0.30). Horn/drum outputs summed 0.6/0.4 — two decorrelated Doppler
  sources beat into the classic rotary chorus.
- Target speed: `mix(0.8, 6.8, organ_leslie_speed + mod_wheel)` Hz.

## 4. Bowed Strings — Violin/Cello (`instrument == 3`)

**Physical system:** Helmholtz motion — stick-slip friction nonlinearity on a
string; the bow is the scattering junction between the two traveling-wave
segments (bridge side / nut side).

**Algorithm (2026-12-14 evaluator rebuild — dual traveling-wave lines):**

- **Two 1024-sample sub-lines** (bridge at `dl_base`, nut at `dl_base+1024`,
  sub-mask 1023): each end reflects with **−1 inversion**, so the round-trip
  loop delay `d_bridge + d_nut` = full period and the two inversions cancel —
  the loop phase closes at f0 (the bow point sees the SUM of both returning
  waves once per period, exactly as on a real string). Segment split at
  `bow_position` (β ∈ [0.06, 0.25]) is kept exact: the sum may never drift.
  Pitch floor ~47 Hz (cello C2 = 65.4 Hz fits at period ~734 samples).
- **Stick-slip scattering:** `new_vel = dv · bow_table_smith(dv, slope)` with
  `dv = bow_vel − v_str`, `v_str = v_br_in + v_nt_in`. The Smith table's
  slip-region NEGATIVE SLOPE is the negative resistance that bootstraps a
  self-sustained Helmholtz limit cycle (the old P2 curve had no negative-
  resistance region around the operating point — slope 0.05 at dv→0 — and the
  voice ran as rosin noise resonating in the loop comb instead).
- **Startup-only rosin:** micro-noise (0.002·env) ONLY during the first 512
  samples — the Smith table self-sustains afterwards; a continuous rosin floor
  is exactly what made the P2 model noise-dominated.
- **Soft tanh bounds** on both scattered waves (no hard-clip aliasing).
- Bridge line low-passes in-loop (pole 0.28, phase-compensated); nut line loss
  0.997. **DC servo:** 1-pole highpass (pole 0.998 ≈ 38 Hz) on the bridge-
  bound wave forces the written-wave mean to zero (bow drive carries DC).
- **Warm output:** the in-loop LP state (×0.85) — NO differentiator (the P2
  output HP boosted rosin hiss ~15 dB over the weak fundamental).
- Vibrato: 5.6 Hz integrated phase, ±1.0%·depth, age-smoothed (no attack click).

**Measured (dry, A4):** pitch **+1.0¢**; fundamental **+36.7 dB** over floor;
harmonics 2–8 **+54.2 dB**; DC **−0.00009**.

## 5. Brass — Trumpet/Horn (`instrument == 4`)

**Physical system:** lip valve driven by mouth pressure against bore pressure,
full-period bore waveguide, bell radiation.

**2026-12-14 evaluator rebuild — full-period bore + biased lip valve.**
Three MEASURED failure modes shaped the final design:

1. **P3 quarter-wave loop:** half-period delay + mouth-subtraction inversion
   locked ODD multiples only — 2nd harmonic measured just +3.9 dB over the
   floor; real brass radiates the FULL series.
2. **Evaluator 2-pole lip-resonator variant:** a frequency-selective element
   in the phase path can only close the loop at ONE frequency — its phase
   sweep detuned every harmonic (pitch swept out of the ±150¢ window).
3. **Zero-bias odd-symmetric valve** (the "obvious" DC fix): fell to a
   SELF-EXCITED subharmonic capture above ~300 Hz — the note bloomed at f0,
   then a ~0.35·f0 parasitic mode took over. Proven robust against valve
   curve (compressive/linear), tanh bound vs none, seed type (noise/pure
   sine), loop gain (1.1–1.4), and delay type (Thiran/linear-interp) —
   a TOPOLOGY problem, not coefficients.

**Final algorithm — the FLUTE-PROVEN topology** (the only full-period
self-oscillating voice measured stable across the register):

- **Full-period NON-INVERTING bore:** fixed-tap linear-interpolated read —
  flat group delay (no allpass state) + HF droop |1−2·frac| = genuine in-loop
  bore damping of circulating harmonics. Delay phase is a multiple of 360° at
  every n·f0 → the loop closes at the fundamental AND all harmonics.
- **Lip valve:** memoryless compressive transfer with an embouchure BIAS:
  `u = delayed·fb + bias + chiff·0.5`, `lip = u·(1.5 − 0.95·u²/(1+u²))`.
  Small-signal slope 1.5 bootstraps from breath noise; large-signal slope
  → 0.55 settles a stable limit cycle (round-trip gain ~1.46 at startup,
  crossing 1 at |u| ~ 0.5). `brass_lip_tension` shifts bias/feedback
  (embouchure), NOT pitch. The bias makes the transfer ASYMMETRIC → the
  EVEN harmonics real brass radiates (measured 2nd harmonic +49.3 dB).
- **Weak in-loop LP** (pole 0.20, phase-compensated) + **soft saturation**
  `1.5·tanh(lp/1.5)` (replaces the old hard clamp ±1.5 — smooth bound, no
  hard-clip aliasing on peaks) + **in-loop DC blocker** (pole 0.995 ≈ 38 Hz)
  strip bias DC and bound HF circulation. The blocker pole matters: 0.9995
  let a ~100 Hz parasitic mode persist at 10³× note power; 0.995 keeps the
  register clean. Explicit loop decay 0.9985 held / 0.9930 released.
- **Gated breath noise** — `rnd·0.030·(0.35+env)·(0.5+tension·0.5)·breath_gate`
  with `breath_gate = env²·gate`: bootstraps and sustains the resonance while
  held (flute-proven continuous excitation), STOPS the instant the key lifts.
  + 256-sample chiff burst at attack (tongue). Growl: 30 Hz AM on loop gain
  (`brass_growl`).
- **Output DC servo:** 1-pole HP (pole 0.996 ≈ 30 Hz), output-only — strips
  the sub-30 Hz noise-driven wander of the sustaining loop (fundamentals
  ≥ 80 Hz pass with <1% attenuation).
- **Release redesign (2026-12-14, post-review):** the original breath noise
  was NOT gated by `v.gate` — it kept injecting after key-up (energy stayed
  above the deactivation floor) and the voice never deactivated, feeding
  low-level hiss into the IR convolver and FDN indefinitely. Fix:
  (1) breath gated by `env²·gate` (above); (2) fast lip/breath release
  (env_rate 0.0045 ≈ 4.6 ms τ vs 0.0018 ≈ 9.3 ms τ attack); (3) active lip
  drive crossfades to a PASSIVE damped bore ring-out on release —
  `bore_raw = mix(delayed·0.91, lip_active, smoothstep(0.02, 0.12, env))`,
  loop gain strictly sub-unity once env collapses; (4) radiation fades with
  `smoothstep(0.0002, 0.004, energy+env)` — no click on deactivation;
  (5) deactivation `gate==0 && env<0.0008 && energy<0.0005` → `is_active=0`,
  `sample=0`; energy tracks `|hp_in|` at 0.01.
- **Master-stage DC blocker (fx_mix, 2026-12-14):** the old per-voice cubic
  pre-emphasis only cancelled the master tanh's rectification DC for a single
  dry voice. Replaced by a stereo 1-pole highpass (pole 0.9985 ≈ 11 Hz) AFTER
  `tanh(x·master_gain)` in fx_mix phase 4, with cross-block state in FxState
  (`dc_x_prev`/`dc_y_prev`, 80 B): guarantees |DC| < 0.0005 for ALL
  instruments at any polyphony. Fundamentals (≥ 27.5 Hz piano A0) pass with
  < 1% attenuation.

**Measured (dry):** pitch **+4.0¢ (A4) / +3.0¢ (C6)**; fundamental **+52.3 dB**
over floor; harmonics 2–8 **+50.8 dB**; 2nd harmonic **+34.8 dB** (full
series); DC **+0.00025**; register stable 220–1318 Hz (late RMS 0.227–0.239,
clean f0/2f0 spectra locked at every pitch). **Release:** sustained RMS
0.2257, tail RMS 0.0000000, voice deactivated (active=0) — tested by
`brass_release_decays_to_silence`.

## 6. Mallet Percussion — Marimba/Vibraphone (`instrument == 5`)

**Physical system:** wooden/bar resonator modes excited by a mallet, coupled
bank, vibraphone fan motor.

**P5 algorithm — 8-mode COUPLED modal bank:**

- Two vec4 banks of 2-pole resonators (modes 0–7):
  `y[n] = b0·x + 2R·cos(w)·y[n−1] − R²·y[n−2]`.
- Lower bank morphs Marimba (1, 4, 10, 18) ↔ Vibraphone/bell (1, 3.98, 9.2,
  15.8) via `mallet_inharmonic`; upper bank extends tuning
  (27, 36, 46, 56 ↔ 23.5, 32.4, 42.6, 54.1) for the bright upper partials real
  bars/bells carry.
- Decay radii: upper modes decay faster (`base_r − 0.0012…−0.0290`); damper
  shortens when gate released.
- Excitation gains fall off across partials (mallet strike spectrum), scaled by
  `mallet_hardness`.
- **Coupling:** cascade feedforward — upper bank follows the lower bank's
  motion (`+coupl·[0, y1.x, y1.y, y1.z]` into lower; `+2·coupl·y0_a` into
  upper), `coupl = 0.02 + 0.025·hardness`. Energy flows from strong fundamental
  partials into weak upper ones like a real coupled bar. Pure feedforward (upper
  never feeds back down) → the cascade of stable 2-pole sections is stable at
  ANY coupling.
- Vibraphone fan motor: 5.2 Hz integrated-phase tremolo.
- **Peak-follower release** (P1 fix): the instantaneous mode sum dips to ~0
  twice per cycle at every zero crossing; a naive envelope check kills audible
  notes mid-ring. `energy = max(m_inst, energy·0.99995)` tracks the decaying
  peak instead.

## 7. Clarinet (`instrument == 6`)

**Physical system:** single reed, cylindrical bore stopped at the reed and open
at the bell = QUARTER-WAVE resonator → odd harmonics (1, 3, 5, …), the hollow
clarinet spectrum.

**Algorithm:**

- Half-period Thiran delay + mouth-subtraction inversion (the open-end
  pressure-release reflection) → loop locks odd multiples of f0. Damper
  lowpass phase delay compensated at f0.
- **Reed valve:** first-order pressure valve (no lip mass):
  `reed_open = clamp(0.40 + 1.8·stiffness·max(dp,0), 0, 1.15)`,
  `flow = dp·reed_open`. Base conductance 0.40 gives healthy startup gain so the
  note self-starts without leaning on the chiff; asymmetric (reed nearly closed
  on dp < 0) is physically correct.
- **Chiff:** 256-sample quadratic-fade noise burst at attack (tongue attack).
- Bore loss per round trip (decay 0.9955–0.9988 by gate/loss param).
- **DC blocker** (pole 0.9995 ≈ 3.8 Hz) on the written wave.
- Radiation: DC-blocked bell wave + touch of jet noise
  (`(flow − flow[n−1])·0.10`).
- Vibrato: 5.2 Hz integrated mouth phase, ±1.4%·depth, age-smoothed.

**Measured:** +4¢ (A4, dry).

## 8. Flute (`instrument == 7`)

**Physical system:** no reed, no lip mass — a thin air jet deflected by bore
feedback; open-open bore = FULL-harmonic resonance (all n·f0), breathy tone.

**Algorithm:**

- Full-period Thiran delay, NET POSITIVE loop sign (open-open reflects without
  inversion) → all harmonics. Low-loss bore (lp_alpha 0.16), phase-delay
  compensated.
- **Jet transfer:** `jet = u·(1.5 − 0.95·u²/(1+u²))` — compressive saturation:
  small-signal slope 1.5 (> 1 bootstraps oscillation from breath noise),
  large-signal slope 0.55 (loop gain < 1 → settles a stable limit cycle instead
  of railing). `u = delayed·fb + bias`; breath scales both feedback and bias
  (more air = louder; note dies when you stop blowing since fb → 0 with env).
  `jet_aim` shifts the operating point (pure → bright).
- Breathiness: air noise, stronger at attack and with jet aim.
- DC blocker (pole 0.9995); vibrato 4.8 Hz ±1.0%.

**Measured:** −18¢ (A4, dry) — within ±25¢; the jet nonlinearity pulls the
limit cycle slightly flat vs the linear delay set.

## 9. Timpani (`instrument == 8`)

**Physical system:** kettledrum head — lower membrane modes ≈ 1 : 1.5 : 2 : 2.5
(stretched by head tension) + low air "boom" resonance. Felt-mallet strike =
pitch-swept thump + noise slap. Percussion semantics: a struck drum ALWAYS
decays (peak-follower kill; the pedal cannot sustain it).

**Algorithm:** 4-mode 2-pole resonator bank, ratios (1, 1.502, 2.012·stretch,
2.516·stretch), `stretch = 1 + 0.12·inharmonic`; radii decay faster on upper
modes; strike = 28-sample `sin(age·0.26)` thump + hardness noise; air boom
weights the fundamental on low notes (`smoothstep(120, 320, f0)` rolloff).

## 10. Rhodes Electric Piano (`instrument == 9`)

**Physical system:** steel tine (high-Q, slightly stretched partials) struck by
a hammer, ring-modulated by the tone bar for E-piano sparkle, tremolo circuit.
One-shot semantics (tine always rings out).

**Algorithm:** 4-mode bank, ratios (1, 2.004, 3.010, 4.210); strike = 22-sample
`sin(age·0.37)` + `rhodes_buzz` noise; **tone-bar ring modulator** at
`min(14·f0, 0.45·sr)` — the Nyquist clamp (L2 fix) prevents aliasing above
~1.7 kHz; depth 0.35·tone; tremolo 5.5 Hz integrated phase.

## 11. Glockenspiel (`instrument == 10`)

**Physical system:** free-free steel bar modes 1 : 2.756 : 5.404 : 8.933 —
glassy, bright, fast-decaying upper partials. Always rings out.

**Algorithm:** 4-mode bank at the free-free bar ratios; 14-sample strike;
upper-mode radii decay much faster (−0.0022…−0.0125); brightness-scaled gains.

## 12. Harp (`instrument == 11`)

**Physical system:** long-sustain plucked string coupled to a wooden
soundboard; the board rings at ITS OWN pitches regardless of the note (correct
body coloration, not a per-note filter).

**Algorithm:**

- Pluck waveguide (guitar family, no amp): Thiran loop + damper lowpass +
  pluck-position comb (−0.25 during exciter window).
- **Soundboard coupling:** bridge force = change in string velocity
  (`next_val − next_val[n−1]`) drives THREE FIXED body resonances
  (96/245/470 Hz, bounded radii 0.99975/0.99960/0.99930, zero DC) — the board
  sums the string's harmonics into a warm body at fixed pitches.

---

## FX chain (`fx_mix.wgsl`)

- **Dry mixdown:** 256 voices, index-based pan (`(v&7)/7`, L 0.72–1.0 /
  R 1.0–0.72 tilt).
- **FIR convolution:** 256 taps (2048 for piano soundboard), `ir_mix` wet/dry.
  IRs are procedural (`ir_gen.rs`): per-instrument modal resonances; **P6 dense
  IRs** add a deterministic sparse-reflection scatter (~35% tap density,
  exponential envelope, xorshift seeded per instrument) under every short IR so
  convolution carries room density instead of a pure EQ curve. Unit-normalized.
- **8-channel FDN reverb (P6):**
  - Delay lines: pairwise-prime lengths 1553, 2311, 3571, 5101, 5903, 6857,
    7451, 7993 samples — all > 256 (block size), so every in-block read hits a
    stable previous-block slot (no write/read races); pairwise primes maximize
    echo density (8 independent round-trip paths).
  - Per-channel damping 1-pole (`reverb_damping`), replayed from block start by
    every thread (deterministic, identical across threads).
  - Mixer: normalized 8×8 orthogonal Walsh/Hadamard fast transform (3 butterfly
    stages, 1/√8 scale), scaled by `fb ≤ 0.98`. Orthogonal → norm-preserving →
    the feedback loop is unconditionally stable at fb < 1.
  - Input: mono dry sum into all 8 lines; stereo tap: reversed tapering channel
    weights (sum ≈ 4.3, ×0.085) decorrelate L/R.
  - Cross-block state: 8 damping poles in `fx_state.damp` (48 B region).
- **Leslie:** see instrument 3 (organ).
- **Output:** `tanh(master_gain)` → **master DC blocker** (stereo 1-pole HP,
  pole 0.9985 ≈ 11 Hz, added 2026-12-14): removes the master stage's
  rectification DC of mixed asymmetric waveforms for ALL instruments at any
  polyphony; cross-block state in `fx_state.dc_x_prev`/`dc_y_prev`. `fx_state`
  (write_pos, rotor phases, damping states, motor speeds, DC blocker) read by
  all threads, advanced by thread 0 after a final workgroup barrier.

## Stability & safety invariants

- No heap allocation, no mutexes, no logging in the RT path (audio thread and
  GPU dispatch are allocation-free per block).
- All ring indexing masks exactly (`& 2047` delay, `& 16383` FX ring,
  `& 8191` FDN); mask+1 divides 2³² so u32 wraparound is exact.
- GPU structs `#[repr(C)]` + Pod, all sizes 16-byte multiples, verified by
  `cargo test -p phys-shared` (VoiceState 160 B, FxState 80 B,
  InstrumentParams 240 B, GlobalUniforms 32 B).
- Every sustaining wind loop carries a DC blocker; every buffer that is read
  before first write is zeroed at engine init (Vulkan does not guarantee zeroed
  allocations; NaN in the FDN feedback would survive at any decay < 1).

## Measured verification results (latest run)

- **Pitch (dry, ±25¢ threshold):** Piano 0.0¢, Guitar 0.0¢, Bowed +1.0¢,
  Brass +4.0¢, Brass C6 +3.0¢, Clarinet +4¢, Flute −18¢, Harp 0.0¢ — all pass.
- **Spectral purity (thresholds: fundamental > 15 dB, 2nd harmonic > 3 dB,
  DC < 0.005):** Bowed A4 — fundamental +36.7 dB, harmonics 2–8 +54.2 dB,
  DC −0.00007. Brass A4 — fundamental +52.3 dB, harmonics 2–8 +50.8 dB,
  2nd harmonic +34.8 dB, DC +0.00025.
- **Brass register stability:** 220–1318 Hz all sustain (late RMS 0.227–
  0.239) with clean f0/2f0 spectra locked at every pitch — no parasitic
  capture, no subharmonic collapse.
- **Brass release cleanliness:** sustained RMS 0.2257 (> 0.15), tail RMS
  0.0000000 (< 1e-4), voice deactivated (active=0) — no lingering breath
  hiss feeding the IR/FDN bus (`brass_release_decays_to_silence`).
- **FDN max-decay stress (0.98, fully wet):** finite, < 90% tanh saturation.
- **Multi-timbral:** identical output under different global instrument stamps.
- **Suite:** 30/30 tests; live probes: 12/12 instruments audible, MIDI chord
  injection, 200-voice stress; RT: 0 underruns @ 187.5 blocks/s, GPU
  0.8–1.7 ms/block vs 5.33 ms budget.

## Known simplifications / evaluation notes

1. **Piano unison** uses synthetic detuned sines gated by string energy, not 3
   physically coupled strings.
2. **FX bus follows the global instrument** (IR choice, Leslie gate) even though
   voice physics are per-voice multi-timbral — ringing voices keep their
   timbre but the FX bus switches with the selector.
3. **Flute −18¢** — jet limit-cycle pull; within tolerance, not corrected.
4. **Per-cycle decay scaling** — waveguide decay multipliers apply once per
   loop cycle, so decay rate per second scales with f0 (T60 ∝ 1/f0): treble
   dies faster than bass, which is physical but more extreme than real
   instruments at the keyboard extremes. T60-normalized decay (`decay =
   0.001^(period_samples/(t60·sr))` with a per-register T60 target) is the
   planned refinement.
5. IRs are procedural; real WAV-file IR loading is not implemented.
6. Repo is not under git — no version history attached.