# Instrument Physics Models — physmod-gpu-synth-v2

Physical-modeling synthesis of 16 engines (12 instruments + 4 preset-bank
engines), 256-voice polyphony, computed in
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
   **Register-split string bank (P9.3):** the grand piano voice runs 1–3
   physically coupled waveguides inside its own delay slice (monochord /
   bichord / trichord by register — `2047u` / `1023u` / `511u` sub-lines via
   `read_delay_thiran_masked`), bridge-coupled by a period-normalized
   passive Weinreich drain; see section 1 (Grand Piano).
   **Loop-invariant modal hoist:** the four modal branches (Mallet 5u,
   Timpani 8u, Rhodes 9u, Glockenspiel 10u) run inside the per-sample loop,
   so their per-block coefficients (ratios/freqs/T60 radii/a1/a2/gains,
   mallet coupl, timpani boom, rhodes ring rate) were being recomputed 256x
   per block per voice. They depend only on params/base_freq/v_idx (gate is
   block-stable), so they are computed ONCE before the loop in an
   instrument-gated `hoist_*` block; the sample loop keeps only strike
   (age/RNG), 2-pole recurrence, phase steps, peak follower and kill checks
   (Mallet alone: 8 pow + 8 exp + 8 cos + 2 log per sample eliminated).
   Single-bank branches share `hoist_a1/a2/gains` (a voice runs exactly one
   branch — instrument stamped at allocation); mallet's upper bank gets the
   `_b` slots. VoiceState unchanged; piano baselines bit-identical.
2. **`fx_mix.wgsl`** — FX pass. One workgroup of 256 threads, one thread per
   sample: dry mixdown (index-based pan), sympathetic resonance bus write
   (mono dry mix → `symp_bus`, consumed by pass 1 on the NEXT block),
   256-tap FIR convolution (2048 for piano), 8-channel FDN reverb, Doppler
   Leslie, tanh output.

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

**Physical system:** steel strings with bending stiffness (inharmonicity), felt
hammer strike with velocity-dependent contact, register-split multi-string
unison (monochord / bichord / trichord), frequency-dependent string damping
(upper partials die faster than the fundamental), spruce soundboard radiation.

**Algorithm (P9.3 register-split coupled waveguide bank + harpsichord fix:
in-loop HF damping, felt hammer, register level correction):**

- **Register split (P9.3):** real grands split the bass into single heavy
  strings, the lower-middle into pairs (bichords), and everything above ~A2
  into threes (trichords). The voice runs the matching number of coupled
  waveguides inside its own 2048-sample delay slice:
  - `base_freq < 52 Hz` (A0..G#1): 1 monochord string — full 2048-tap line (mask `2047u`).
  - `52..105 Hz` (A1..G#2): 2 bichord strings — two 1024-tap lines (mask `1023u`, offsets `dl_base`, `dl_base+1024u`).
  - `>= 105 Hz` (A2..C8): 3 trichord strings — three 512-tap lines (mask `511u`, offsets `dl_base`, `dl_base+512u`, `dl_base+1024u`).
  The register is selected per-sample from `base_freq` (pitch-bend included), so
  bends crossing a boundary stay inside the delay budget; the shared
  `write_pos` is masked per line (`& 2047u` / `& 1023u` / `& 511u`) so every
  line gets one write per sample. String B/C loop state lives in
  `modal_y1`/`modal_y2` as `[thiran_y_prev, ap1_state, ap2_state, in-loop LP state]`.
- **Weinreich bridge coupling (passive, period-normalized):** the unison
  strings share one bridge, which radiates the SUM of their waves: one drain
  `v_br = eps_br·(lp_a + lp_b + lp_c)` is subtracted from EVERY string before
  its loop gain, with `eps_br = (1 − g_prompt)/n_str` and
  `g_prompt = t60_loop_gain(0.45·t60, p_A, sr)`. The bridge-SUM mode decays
  at the fast PROMPT rate (per-rotation gain `g·g_prompt`), while out-of-phase
  unison modes cancel at the bridge (sum ≈ 0 → v_br ≈ 0) and ring at the FULL
  hold T60 — the eigenvalue-1 aftersound mode: two-stage piano decay.
  STRICTLY PASSIVE at all frequencies — the coupling matrix `I − eps_br·1·1ᵀ`
  has eigenvalues 1 ((n_str−1)-fold, orthogonal to the sum) and
  `1 − n_str·eps_br = g_prompt ∈ (0, 1)` — no magnitude compensation needed.
  (History: the P9.3 conservative diffusion form `eps·(d_k − mean(neighbours))`
  conserved energy but radiated NOTHING — every partial kept ONE decay rate;
  an earlier per-SAMPLE drain subtracted `2·eps` EVERY sample and was MEASURED
  to collapse T60 from 4.23 s to 0.16 s at A5. `g_prompt` is a per-ROTATION
  gain, orders of magnitude gentler.) The monochord has no coupling
  (`eps_br = 0` — the bass T60 budget is untouched). Unison detune
  (`piano_detune_cents`: middle string at nominal, outers ±) plus asymmetric
  strike scaling (1.0, 0.96, 1.03 — the hammer loads the strings unevenly)
  produce the coupled-unison beating the old synthetic `unison_glow` sines
  faked. NOTE: the output tap IS the bridge sum, so the aftersound mode
  cancels at the tap — MEASURED T60 is prompt-dominated (~0.31× hold).
- **Sympathetic resonance bus (zero-race):** held or sustain-pedaled Piano
  strings pick up the PREVIOUS block's mono dry mix: `symp =
  symp_bus[i]·0.0018` is added alongside the exciter into every string write
  (`next_a`/`next_b`/`next_c`), gated by `(gate == 1 || sustain_pedal == 1)
  && age > 256`. fx_mix phase 1 writes `clamp(0.5·(dry.x + dry.y), −1, 1)`
  per sample thread (own slot only); pass 1 reads it in a DIFFERENT dispatch
  — a natural 5.33 ms soundboard propagation delay with zero intra-dispatch
  races. The bus closes a global feedback loop (output → dry → bus → strings
  → output); at 0.0018/sample the loop gain is far below 1 (strictly passive,
  no runaway — MEASURED peak 0.2271 under a fortissimo C2 + held triad,
  `piano_sympathetic_resonance_stable`). The 256-sample bus delay interferes
  frequency-dependently with each note's own sustain (A4 ≈ 2.35 bus lengths,
  partly destructive; C7 ≈ 11.1, mostly constructive) — MEASURED: A4 −5.8%,
  C7 +19% RMS vs the pre-bus baseline. The Harp (section 12) reads the same
  bus into `next_val`.
- Waveguide per string: Thiran round-trip delay, `period_target = sr/f_k`
  (per-string detuned frequency), minus phase-delay compensation at f0 for the
  2× dispersion all-pass AND the in-loop damping LP (`tau_comp` adds
  `lp_phase_delay(lp_loop_a, w_fund)`); period clamped to the sub-line length
  (2044 / 1020 / 508).
- **Stiffness dispersion (pitch-scaled, P9.3):** cascaded 2-stage 1st-order
  all-pass `disp_c = piano_stiffness·mix(0.45, 0.85, reg)` (clamped ≤ 0.55) —
  the dispersion coefficient grows with register (thin treble strings carry
  proportionally more bending-stiffness inharmonicity) — stretching upper
  partials sharp: the piano inharmonicity signature.
- **Felt hammer exciter (harpsichord + treble + brightness fix):** replaces the old
  tone/noise-blend exciter that was 79% full-band white noise at default
  hardness (feeding every partial equally — bright, clanky, harpsichord-like).
  Contact width is PERIOD-PROPORTIONAL and keys off BOTH velocity AND
  `piano_hammer_hardness` (brightness fix — a hard hammer is effectively a
  faster strike): `eff_vel = clamp(v·(0.55+0.65·hard), 0.05, 1)`,
  `pulse_w = clamp(pa·mix(0.88, 0.22, eff_vel), 4, 220)` samples (hard =
  short, soft = long, Weinreich). A sin² (Hann) pulse of width W has its
  first spectral NULL at 2/W cycles/sample: the earlier fixed width (104
  samples at v = 0.9) put that null at 923 Hz — ON A5's 880 Hz fundamental —
  and the top octave went quiet. Scaling W to the period parks the null off
  the fundamental at every register. The bump is a smooth sin² envelope with
  noise weighted by `hard²` (felt crispness grows only for hard hammers:
  `(0.08 + 0.34·hard²)`), lowpassed by ONE 1-pole stage (state `phase_sub`)
  with cutoff `fc_ham = clamp(f0·mix(1.8, 18.0, eff_vel·hard), 320, 14500)` Hz
  — a −6 dB/oct felt rolloff that opens with velocity AND hardness, so Bright
  Concert Grand (hardness 0.95) stays genuinely bright while Felt Piano
  (hardness 0.12) stays warm and muted (verified by
  `bright_piano_is_brighter_than_felt_piano`). The filter runs EVERY
  sample (not just inside the pulse gate), so its tail rings smoothly into the
  string instead of cutting off.
- **P4 Weinreich hammer-string coupling:** while the hammer is still in contact
  after the strike, its inertia loads the string and damps slow (low-partial)
  motion. Contact window `mix(2400, 400, velocity)` samples; extra loop loss
  `1 − 0.0006·(1−0.8·velocity)·contact_env` — soft strikes lose more low-partial
  energy (mellower decay), hard strikes rebound quickly (brighter).
- **In-loop damping LP (harpsichord fix):** register-scaled 1-pole lowpass
  INSIDE each string's feedback loop — applied to the bridge-coupled wave
  before loop gain: `lp_loop_a = clamp((0.06 + piano_string_damping·0.22)·
  mix(1.4, 0.20, reg), 0.015, 0.38)` (wound bass strings get the stronger
  pole; the treble end was lightened 0.32 → 0.20 — treble fix — so C7's
  fundamental and upper partials keep energy across 700+ loop cycles). Upper
  partials bleed faster each pass than the fundamental → natural spectral
  decay (MEASURED at A4, 128-block baseline: the 8th harmonic decays 15.0 dB
  faster than the fundamental between early/late windows; the test requires
  ≥ 6 dB).
  `|H_lp(w)| ≤ 1.0` at ALL frequencies (= 1.0 at DC), so
  `t60_loop_gain·|H_lp| < 1.0` everywhere — DC runaway is mathematically
  impossible WITHOUT magnitude compensation (the old in-loop + `lp_comp`
  design over-boosted DC: MEASURED −0.032 at A5), and no DC blocker is needed
  either. `piano_string_damping` scales both paths — the LP pole and the hold
  T60 (×(1.15 − 0.45·damping); the damper release branch is untouched). The
  old radiation-only LP (`lp_alpha = mix(1.0, 0.38, reg)`) is GONE — it left
  every partial decaying at the SAME rate (the harpsichord signature).
- **Register level correction + loudness trim (harpsichord + treble fix):**
  the old `out_scale` was INVERTED — the monochord bass got 0.5 while the
  2-/3-string bridge sums sat at 1.0, putting the bass ~25 dB below treble.
  Now 1.0 / 0.55 / 0.38 (mono / bi / tri — sum-amplitude compensation).
  Output = plain bridge sum × `out_scale` × register loudness trim
  `mix(0.90, 1.55, reg)` (bass 0.90× .. top register 1.55× — balances perceived
  loudness across all 88 keys; a linear 1.30× top reached only 0.327× C7/A4,
  this clears the 0.35× floor asserted by `piano_register_loudness_balance`).
  No output filter.
- **T60 law (P9.2):** register-scaled hold T60 (11.0 s bass → 2.2 s treble,
  scaled by `piano_string_damping`); damper release 0.22 s → 0.08 s.
- Radiation: 2048-tap procedural spruce soundboard IR (5 modal decays tuned to
  ring across the full 43 ms window) in the FX pass.

**Measured baseline (Weinreich bridge coupling + sympathetic bus, dry,
v = 0.9, 14336-sample window after the 2048-sample exciter drop):**

| Register | Pitch | RMS | DC |
|---|---|---|---|
| Monochord E1 (41.20 Hz) | −1.0¢ | 0.0526 | −0.00031 |
| Bichord C2 (65.41 Hz) | +0.0¢ | 0.0611 | −0.00015 |
| Trichord A4 (440.0 Hz) | +0.0¢ | 0.0630 | −0.00177 |
| Trichord A5 (880.0 Hz) | +2.0¢ | 0.0466 | −0.00197 |
| Trichord C6 (1046.5 Hz) | +3.0¢ | 0.0387 | −0.00194 |
| Trichord C7 (2093.0 Hz) | −1.0¢ | 0.0282 | −0.00202 |

Register balance (`piano_register_loudness_balance`): C6 = 0.614× A4,
C7 = 0.448× A4 (floor 0.35× — the bus's constructive C7 interference more
than restored the thin 0.353× margin the prompt drain had left; pre-treble-
fix A5 sat at 0.0071, i.e. 0.06× A4: the fixed-width pulse's spectral null
landed ON the fundamental). Spectral decay (A4,
`piano_harmonics_decay_faster_than_fundamental`, 128-block baseline, unison
detune zeroed for a clean eigenmode measurement — the default 1.4¢ detune
beats the 8th harmonics at ~5.7 Hz against the 85 ms Goertzel windows):
fundamental +16.9 dB vs 8th harmonic (3520 Hz) +28.4 dB — differential
+11.5 dB (test requires ≥ 6 dB; was +16.2 dB pre-bus — the partly
destructive A4 bus interference shaves the differential but keeps it deep
in the pass band). Release (A4, gate = 0): sustained RMS 0.0755, deactivated
48 ms after note-off, tail RMS 0.0. T60: A1 3.07 s / A5 2.01 s — the bridge
drain MULTIPLIES the bridge-sum mode's decay, so the MEASURED T60 (the
output IS the bridge sum) collapses to ~0.31× the hold target (11.41 /
4.39 s at damping 0.25 → ×1.0375) at EVERY register; register ordering
A1 > 1.4×A5 holds (MEASURED 1.53×; the old 1.8× floor was calibrated
against the single-rate diffusion decay). Velocity dynamics
(`piano_velocity_brightness_and_dynamics`, dry A4): pp (v = 0.25) RMS
0.0210 / ff (v = 0.9) 0.0565 = 2.69× (floor 2.5×); upper-harmonic (k =
4..8) / fundamental power 0.00040 pp vs 0.02390 ff (60× brighter at ff —
the brightness fix strengthens felt velocity brightening); ±0.0¢ at both
extremes. The bass LEVEL GAP stays closed: E1 0.0061 → 0.0549 (9.0×).
Bright-vs-Felt contrast (`bright_piano_is_brighter_than_felt_piano`, dry
C4 v = 0.75): upper/fund ratio −12.7 dB (Bright Concert Grand) vs
−33.9 dB (Felt Piano) = +21.2 dB (floor +8 dB).

**Known approximations:** the hammer is a prescribed exciter, not a two-mass
contact simulator (Weinreich is modeled through pulse width + contact damping,
not integrated contact dynamics); the in-loop LP is a voicing pole, not a
measured string-loss curve; the bridge coupling is an idealized perfect-sum
drain (the real bridge couples the strings partially — the eigenvalue-1
aftersound mode cancels exactly at the sum output tap); the 0.45 prompt-split
factor is a voicing choice, not a measured two-stage decay curve.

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
  `adaa_tanh(u + 0.15·u²/(1+|u|))/√drive`, `u = sample·drive`,
  `drive = 1 + 16·guitar_drive`. Zero at zero input (no DC bias into the FDN),
  even-harmonic warmth from the u² term. **Aliasing fix (1st-order ADAA):**
  the memoryless tanh is replaced by the divided difference of its exact
  antiderivative F(u) = log(cosh u) = |u| + log(1+exp(−2|u|)) − ln2 (F′ = tanh,
  overflow-safe since exp(−2|u|) ≤ 1) over the one-sample interval
  [u_prev, u] — the band-limited slope the ear hears instead of the
  instantaneous one, so harmonics above Nyquist no longer fold back.
  `u_prev` lives in `modal_y1.x` (unused by Guitar — per-voice instrument
  stamping; VoiceState unchanged); |diff| < 1e-4 collapses to the midpoint
  tanh. MEASURED: 440 Hz +1.0¢, finite/audible.
- Radiation: 256-tap 4×12 cab IR with 2-pass moving-average speaker rolloff.

## 3. Hammond B3 Organ (`instrument == 2`)

**Physical system:** 9 tonewheel harmonics per key (drawbar busbar), percussion
harmonics, key click, tonewheel leakage; Leslie rotary speaker.

**Algorithm (voice pass):**

- Additive drawbars at B3 footages: ratios 0.5, 1.5, 1, 2, 3, 4, 5, 6, 8 × f0,
  each scaled by its drawbar (8 + 1 params), one shared integrated phase.
  **True tonewheel foldback:** each ratio is octave-folded while its harmonic
  exceeds the ~5920 Hz wheel-91 ceiling (`foldback_ratio`: halve while
  base_f·ratio > 5920, max 3 octaves) — the real Hammond folds high drawbars
  DOWN instead of running past the physical wheel limit / aliasing above
  Nyquist. The 40 Hz 16′ preamp HPF below is untouched.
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
  drum 0.70±0.30). Summed 0.6/0.4 — two decorrelated Doppler sources beat into
  the classic rotary chorus.
- **800 Hz horn/drum crossover** (real Leslies: the treble horn radiates the
  highs, the bass drum owns the lows): the horn path is highpassed with a
  1-sample difference `rot(s) − rot(s−1)` — state-free, and exact across block
  boundaries because `rot(s−1)` is the TRUE previous sample (ring underflow at
  s=0 resolves to the correct `fx_history` slot). The drum path is lowpassed
  with a stereo 1-pole at 800 Hz (`a_xo = exp(−2π·800/sr)` ≈ 0.9006 @ 48 kHz),
  carried across blocks in `fx_state.leslie_lp_l/r` (former `_p1/_p2` pad slots,
  FxState stays 80 B) and recomputed deterministically every block by
  `drum_lp_state` — the same recompute-from-scratch pattern as the FDN damping
  replay, so no cross-thread workgroup storage is needed (all 14 KB of it is
  live until phase 4). Thread 0 saves the end-of-block LP state before the
  motor-speed update (matching phase 3's block-start inputs exactly); the
  state is zeroed whenever the crossover is inactive.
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
- **Coefficients hoisted pre-loop:** ratios/freqs/T60 radii/a1/a2/gains/coupl
  are loop-invariant — computed once per block in the `hoist_*` block
  (section 0); the per-sample body is strike + cascade recurrence + motor
  phase + peak follower only.

## 7. Clarinet (`instrument == 6`)

**Physical system:** single reed, cylindrical bore stopped at the reed and open
at the bell = QUARTER-WAVE resonator → odd harmonics (1, 3, 5, …), the hollow
clarinet spectrum.

**Algorithm:**

- Half-period Thiran delay + mouth-subtraction inversion (the open-end
  pressure-release reflection) → loop locks odd multiples of f0. Damper
  lowpass phase delay compensated at f0.
- **Reed valve:** first-order pressure valve (no lip mass):
  `reed_open = clamp(reed_base + 1.8·stiffness·max(dp,0), 0, 1.15)`,
  `flow = dp·reed_open`. Base conductance 0.40 gives healthy startup gain so the
  note self-starts without leaning on the chiff; asymmetric (reed nearly closed
  on dp < 0) is physically correct. **Pianissimo fix (brass slope_soft
  pattern):** `reed_base = 0.40 + 0.70·clamp(1−2·velocity, 0, 1)` — the P9.2b
  audit measured v=0.25 as MARGINAL (noise-dominated, strongest peak at
  −143¢, RMS 0.0010, no stable 440 Hz oscillation); below half blow the base
  conductance rises with the velocity deficit (a soft player still grips the
  reed), lifting the pp loop gain into the tonal self-start regime. The boost
  vanishes EXACTLY at v ≥ 0.5 — normal-velocity behavior untouched.
- **Chiff:** 256-sample quadratic-fade noise burst at attack (tongue attack).
- Bore loss per round trip (decay 0.9955–0.9988 by gate/loss param).
- **DC blocker** (pole 0.9995 ≈ 3.8 Hz) on the written wave.
- Radiation: DC-blocked bell wave + touch of jet noise
  (`(flow − flow[n−1])·0.10`).
- Vibrato: 5.2 Hz integrated mouth phase, ±1.4%·depth, age-smoothed.

**Measured:** +5¢ (A4, dry); pp (v=0.25) RMS 0.1820, +55.8 dB fundamental,
+3.0¢ — tonal self-start at nominal (was 0.0010 RMS at −143¢).

## 8. Flute (`instrument == 7`)

**Physical system:** no reed, no lip mass — a thin air jet deflected by bore
feedback; open-open bore = FULL-harmonic resonance (all n·f0), breathy tone.

**Algorithm:**

- Full-period Thiran delay, NET POSITIVE loop sign (open-open reflects without
  inversion) → all harmonics. Low-loss bore (lp_alpha 0.16), phase-delay
  compensated.
- **Jet transfer:** `jet = u·(slope_soft − (slope_soft−0.55)·u²/(1+u²))` —
  compressive saturation: small-signal slope > 1 bootstraps oscillation from
  breath noise, large-signal slope 0.55 (loop gain < 1 → settles a stable
  limit cycle instead of railing). `u = delayed·fb + bias`; breath scales both
  feedback and bias (more air = louder; note dies when you stop blowing since
  fb → 0 with env). `jet_aim` shifts the operating point (pure → bright).
  **Pianissimo fix (brass slope_soft pattern):** `slope_soft = 1.5 +
  1.5·clamp(1−2·velocity, 0, 1)` — the audit measured v=0.25 as tonal but
  WEAK (+11.9 dB, marginal bootstrap; jet pull shifts the operating point at
  low breath pressure). K = 1.5, NOT brass's 4.0: MEASURED — s0 = 3.5
  over-drives the open-open bore into a −136¢ off-nominal limit cycle (jet
  pull scales with slope); 1.5 gives s0 = 2.25 at v=0.25. The boost vanishes
  EXACTLY at v ≥ 0.5 — normal-velocity behavior untouched.
- Breathiness: air noise, stronger at attack and with jet aim.
- DC blocker (pole 0.9995); vibrato 4.8 Hz ±1.0%.

**Measured:** −18¢ (A4, dry) — within ±25¢; the jet nonlinearity pulls the
limit cycle slightly flat vs the linear delay set. pp (v=0.25): RMS 0.2119,
+20.8 dB, +1.0¢ — tonal at nominal.

## 9. Timpani (`instrument == 8`)

**Physical system:** kettledrum head — lower membrane modes ≈ 1 : 1.5 : 2 : 2.5
(stretched by head tension) + low air "boom" resonance. Felt-mallet strike =
pitch-swept thump + noise slap. Percussion semantics: a struck drum ALWAYS
decays (peak-follower kill; the pedal cannot sustain it).

**Algorithm:** 4-mode 2-pole resonator bank, ratios (1, 1.502, 2.012·stretch,
2.516·stretch), `stretch = 1 + 0.12·inharmonic`; radii decay faster on upper
modes; strike = 28-sample `sin(age·0.26)` thump + hardness noise; air boom
weights the fundamental on low notes (`smoothstep(120, 320, f0)` rolloff).
Modal coefficients (freqs/radii/a1/a2/gains/boom) are loop-invariant and
HOISTED pre-loop (section 0) — per-sample body: strike + 2-pole + peak
follower.

## 10. Rhodes Electric Piano (`instrument == 9`)

**Physical system:** steel tine (high-Q, slightly stretched partials) struck by
a hammer, ring-modulated by the tone bar for E-piano sparkle, tremolo circuit.
One-shot semantics (tine always rings out).

**Algorithm:** 4-mode bank, ratios (1, 2.004, 3.010, 4.210); strike = 22-sample
`sin(age·0.37)` + `rhodes_buzz` noise; **tone-bar ring modulator** at
`min(14·f0, 0.45·sr)` — the Nyquist clamp (L2 fix) prevents aliasing above
~1.7 kHz; depth 0.35·tone; tremolo 5.5 Hz integrated phase. Modal
coefficients + the ring rate are loop-invariant and HOISTED pre-loop
(section 0) — per-sample body: strike + 2-pole + ring/tremolo phase steps +
peak follower.

## 11. Glockenspiel (`instrument == 10`)

**Physical system:** free-free steel bar modes 1 : 2.756 : 5.404 : 8.933 —
glassy, bright, fast-decaying upper partials. Always rings out.

**Algorithm:** 4-mode bank at the free-free bar ratios; 14-sample strike;
upper-mode radii decay much faster (−0.0022…−0.0125); brightness-scaled gains.
Modal coefficients (freqs/radii/a1/a2/gains) are loop-invariant and HOISTED
pre-loop (section 0) — per-sample body: strike + 2-pole + peak follower.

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
- **Sympathetic resonance bus:** held or sustain-pedaled harp strings add
  `symp_bus[i]·0.0018` (the previous block's mono dry mix — the same
  zero-race bus as the Piano, section 1) alongside the exciter into
  `next_val`.

---

## 13. Post-brief engines & the 128-preset bank (2026-12-19)

Four engines were added on top of the original 12 to back the factory preset
bank (`phys-shared/src/bank.rs`, programs 0..127). `InstrumentKind` gained
`PipeOrgan = 12, TechnoVa = 13, TechnoFm = 14, RockGuitar = 15`; the FX chain
needed NO changes (engines 1..15 all use the short 256-tap IR path, Leslie
stays organ-gated, the master DC blocker is the backstop).

**InstrumentParams is full at 240 B**, so each new engine REUSES an existing
param block (mapped semantics, documented in `gpu_types.rs` and `bank.rs`):

| Engine | Param block | Mapping |
|---|---|---|
| PipeOrgan (12) | organ | drawbars = pipe stops, percussion = chiff amount |
| TechnoVa (13) | rhodes | tone = cutoff, decay = filter env, buzz = resonance + grit, tremolo = detune spread |
| TechnoFm (14) | mallet | hardness = FM index, decay = mod env, inharmonic = ratio, tremolo = phase feedback |
| RockGuitar (15) | guitar | identical semantics; drive = shared Plexi bus-amp depth (fx_mix) |

**PipeOrgan** — additive pipe-rank bank: 9 drawbar stops at harmonic ratios
(0.5 .. 10) with a flue spectral tilt (0.50 at the top stop vs 1.00 at the
16' — pipe-chorus warmth, not a Hammond stack), tonewheel-style foldback,
speech transient (12-cent sharp-then-settle pitch over 30 ms + chiff noise
burst in the first 768 samples + continuous wind-noise floor), gate-driven
speech envelope (~6 ms attack / ~3.5 ms release). No feedback loop → no DC
blocker needed. Reed/tuba stops get a symmetric odd-harmonic bite gated on
`organ_drawbars_b.x + organ_drawbars_b.y` (`smoothstep(0.55, 1.25, sum) ·
0.45` — Vocal Reed 8 at 0.90 = mid bite, Tuba Mirum at 1.50 = saturated max).
IR: stone church body (85/260/710/1750/3400 Hz modes); presets
push reverb_mix 0.45..0.68, reverb_decay 0.85..0.93.

**TechnoVa** — subtractive: 5 detuned quadratic-polyBLEP saws (`poly_saw`,
spread = tremolo param) + sub square (`poly_square`, octave down), scaled to
unity range (`osc *= 0.18` — five ±1 saws + the 0.55 sub would otherwise pin
the chain to tanh) → 1-pole DC blocker (24 Hz corner; the resonator's DC gain
is large at low cutoff and polyBLEP leaves tiny per-cycle DC — neither may
accumulate) → PASSBAND-NORMALIZED resonant 2-pole LP (`b0 = max(1−sa1+sa2,
0.02)`, `y = b0·x + 2r·cos(wc)·y1 − r²·y2`, r ≤ 0.93 — the b0 numerator gives
the filter a ~unity passband so the log-cutoff sweep actually moves instead
of riding the resonance peak; 2.5-knee soft limiter `2.5·tanh(raw/2.5)` guards
the state) with log-cutoff envelope (`fc = 60·240^(f_env·(0.25+tone))`, exp2
not pow per sample; MIDI velocity opens the sweep, `f_env·mix(0.55, 1, vel)`)
→ ADAA grit stage (bounded in (−1,1) by construction — the resonator peak
cannot blow up the output) with velocity-scaled output
(`·mix(0.35, 1, vel)`). States: modal_y1.xyzw (LP y1/y2 + DC blocker),
modal_y2.x (ADAA prev). Presets stay dry (ir_mix 0.0).

**TechnoFm** — 2-op FM: sine modulator at `foldback_ratio(base, mix(0.5, 3.0,
inharmonic))` (never past the ~5920 Hz ceiling) with a decaying index envelope
(`hardness·(0.35 + 5.65·e^(−t·rate))·mix(0.35, 1, vel)` — the 0.35 floor keeps
sustained bass fat; MIDI velocity scales both the index and the output, so pp
strikes are purer and quieter) modulating the carrier phase; bounded phase
feedback `(1 + 0.5·tremolo·mod_prev)` with mod_prev ∈ [−1,1] — a contraction,
no runaway. Bell presets use TRUE inharmonic ratios (FM Bell 2.75x, Glass FM
2.40x) — real bells are not integer harmonics of the strike tone. Presets dry.

**RockGuitar** — the Electric Guitar waveguide verbatim (Thiran reads, age
guards, damper LP, pluck/pickup taps, register T60 law) with a longer sustain
(hold 9.5 s bass → 2.8 s treble, release 0.12 s) and a deliberately LIGHT
per-voice chain (AC/DC Marshall Plexi topology): bright string loop
(`lp_alpha = 0.03 + damping·0.35`), full bridge-humbucker fundamental
(`0.85·next − 0.32·pickup`), gentle humbucker compression (`tanh(1.4x)·0.75`).
The real crunch lives in fx_mix phase 1 — a SHARED bus amp (asymmetric ADAA
preamp, drive 1.6..9.6 + tanh power stage) that drives the SUMMED chord, so
power chords intermodulate like a real tube amp. IR: close-miked 4x12
Celestion Greenback cab (105/320/1450/2450/3600 Hz modes, direct tap 0.25,
4-pass speaker-cone low-pass — steep >5 kHz rolloff, no dense-reflection
scatter so no HF fizz leak). Presets: ir_mix 0.78..0.90, reverb_mix
0.14..0.28. MEASURED (`rock_guitar_power_chord_intermodulation_and_cab_
rolloff`, Preset 60, A2+E3 power chord v = 0.85, wet): shared-bus
intermodulation at the 55 Hz difference tone sits +38.5 dB over an empty
82.5 Hz control and −11.2 dB under the fundamentals; the >7 kHz band is
+45.0 dB below the 200–3000 Hz midband (floor +15 dB); |DC| < 0.005.

**The bank** — `factory_bank()` returns 128 presets: 0-11 Acoustic Pianos,
12-23 Electric Keys & Harp (Rhodes/Harp), 24-35 Hammond & Combo Organs,
36-47 Church & Pipe Organs, 48-59 Clean & Blues Guitars, 60-71 Rock & Crunch
Guitars (AC/DC Plexi Rhythm, Angus SG Lead, ...), 72-83 Bowed Strings,
84-95 Brass & Woodwinds, 96-107 Mallets & Percussion, 108-119 Techno VA
Synths (Berlin Supersaw, 303 Acid Squelch, ...), 120-127 Techno FM & Bass
(Techno Donk, ...). Selection: MIDI Program Change (0xC0 →
`MidiEvent::ProgramChange`) or IPC `select_preset` → `SynthCommand::
SelectPreset` → render thread clamps `(p as usize).min(127)`, sets
instrument/globals/params, uploads the IR, bumps `snap_gen` with the new
`preset_index`. `FullSynthState.presets` (PresetInfo list) is populated at
startup. Unit tests pin: count 128, program == idx, unique non-empty names,
every f32 param finite and |x| ≤ 10 (bytemuck sweep of the 240 B block),
section engine/FX constraints, showcase names.

---

## FX chain (`fx_mix.wgsl`)

- **Dry mixdown:** 256 voices, index-based pan (`(v&7)/7`, L 0.72–1.0 /
  R 1.0–0.72 tilt).
- **Sympathetic resonance bus:** phase 1 writes `symp_bus[s] =
  clamp(0.5·(dry.x + dry.y), −1, 1)` — one slot per sample thread (own slot
  only, no intra-dispatch race). Pass 1 (phys_synth) reads the PREVIOUS
  block's bus: Piano + Harp strings add `bus·0.0018` per sample while held
  or sustain-pedaled (5.33 ms soundboard propagation delay; strictly passive
  global loop — `piano_sympathetic_resonance_stable` guards finiteness/DC/
  peak). Buffer zeroed at engine init (pass 1 reads it on the first block).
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

- **Pitch (dry, ±25¢ threshold):** Piano −1.0..+3.0¢, Guitar 0.0¢, Bowed +1.0¢,
  Brass +4.0¢, Brass C6 +3.0¢, Clarinet +5¢, Flute −18¢, Harp 0.0¢ — all pass.
- **Spectral purity (thresholds: fundamental > 15 dB, 2nd harmonic > 3 dB,
  DC < 0.005):** Bowed A4 — fundamental +36.7 dB, harmonics 2–8 +54.2 dB,
  DC −0.00007. Brass A4 — fundamental +52.3 dB, harmonics 2–8 +50.8 dB,
  2nd harmonic +34.8 dB, DC +0.00025.
- **Wind pianissimo self-start (v = 0.25, `pianissimo_self_start`):**
  Clarinet RMS 0.1820, +55.8 dB, +3.0¢ (was 0.0010 / −143¢ — reed base
  conductance boost 0.40 + 0.70·deficit); Flute RMS 0.2119, +20.8 dB,
  +1.0¢ (was weak +11.9 dB / +27¢ — jet slope boost, K calibrated 4.0 → 1.5
  after the −136¢ off-nominal measurement). Brass +57.6 dB / −5.0¢ and
  Bowed +47.3 dB / −3.0¢ unchanged. Side effect: wind pp levels now sit
  close to sustained (pp/ff ≈ 1.2–1.6×) — the boosts lift the whole limit
  cycle, not just the bootstrap.
- **Four post-brief engines + 128-preset bank (2026-12-19):** suite 53/53
  (phys-server 30 incl. MIDI `program_change`, phys-shared 14 incl. 5 bank
  tests, phys-tui 9 incl. PgUp/PgDn preset navigation); naga SPV OK
  phys_synth 20599 words (fx_mix untouched — engines 1..15 share the
  256-tap IR path); `all_instruments_render_finite_
  and_audible` extended to all 16 engines (live Vulkan adapter: PipeOrgan
  additive bank, TechnoVa polyBLEP supersaw + resonant LP, TechnoFm 2-op FM,
  RockGuitar KS + 3-stage ADAA cascade all finite AND audible at default
  params); `verify_wgsl_16_byte_alignment` green (InstrumentParams unchanged
  at 240 B — new engines reuse existing blocks); bank tests pin 128
  sequential programs, unique names, every f32 finite and |x| ≤ 10 (bytemuck
  sweep), section FX constraints (pipe-organ reverb 0.45..0.68/0.85..0.93,
  rock ir 0.78..0.90/rev 0.14..0.28, techno ir_mix 0.0).
  LIVE IPC PROBE (dependency-free WS client, server on :9001): 13/13 checks —
  snapshot carries 128 presets, `select_preset` 60/108/36/200 -> rock_guitar
  (drive 0.78, ir 0.84) / techno_va (ir 0.0 dry) / pipe_organ (rev 0.60) /
  clamped 127 techno_fm; all four new engines upload procedural IRs.
  Frontends: web UI preset dropdown (optgroup per category, preset_index
  sync), TUI PgUp/PgDn navigation + preset name display.
- **Leslie 800 Hz crossover (this run):** suite 46/46 (incl. MIDI wire-format
  test); `verify_wgsl_16_byte_alignment` green — FxState still 80 B with the
  f32 `leslie_lp_l/r` pair mirroring the former `_p1/_p2` pad slots at
  offsets 8/12; naga SPV OK phys_synth 17189 / fx_mix 5373 words. Piano bus
  BIT-IDENTICAL (DC +0.00089, peak 0.2271 — the crossover is organ-gated,
  zero drift elsewhere); FDN saturation 0/131072 (the `fdn_d` arrays stay
  untouched — they are still live until the phase-4 thread-0 replay);
  thread-0 end-state replay uses block-start motor inputs, so the LP state
  cascades bit-exactly across blocks.
- **Modal hoist + ADAA preamp + tonewheel foldback (opt package):** suite 45/45
  with piano baselines BIT-IDENTICAL (the hoist is formula-identical; no
  dedicated modal physics tests exist — `all_instruments_render_finite_and_
  audible` + `multi_timbral_voice_stamps_dominate_globals` cover the four
  branches); naga SPV OK phys_synth 17189 words / fx_mix 4845 words.
- **Piano spectral decay + register balance (harpsichord + treble fix +
  Weinreich bridge coupling + sympathetic bus):** A4 8th harmonic decays
  +11.5 dB faster than the fundamental (128-block baseline, test requires
  ≥ 6 dB); C6/C7 hold 0.614×/0.448× of the A4 RMS (floor 0.35×); E1 RMS
  0.0061 → 0.0526; all registers |DC| < 0.005. Velocity dynamics: pp/ff
  RMS ratio 3.24× (floor 2.5×), upper/fund 0.00003 vs 0.00089 (ff
  brighter). T60 (bridge-sum prompt-dominated): A1 3.07 s / A5 2.01 s,
  ordering > 1.4× holds.
- **Sympathetic resonance bus (120 blocks, held C4/E4/G4 triad at v = 0.01
  + fortissimo C2):** finite, DC +0.00089 (< 0.005), peak 0.2271 (< 0.99 —
  the global output→dry→bus→strings loop is strictly passive at 0.0018/sample;
  no runaway).
- **Brass register stability:** 220–1318 Hz all sustain (late RMS 0.227–
  0.239) with clean f0/2f0 spectra locked at every pitch — no parasitic
  capture, no subharmonic collapse.
- **Brass release cleanliness:** sustained RMS 0.2257 (> 0.15), tail RMS
  0.0000000 (< 1e-4), voice deactivated (active=0) — no lingering breath
  hiss feeding the IR/FDN bus (`brass_release_decays_to_silence`).
- **FDN max-decay stress (0.98, fully wet):** finite, < 90% tanh saturation.
- **Multi-timbral:** identical output under different global instrument stamps.
- **Suite:** 45/45 tests; live probes: 12/12 instruments audible, MIDI chord
  injection, 200-voice stress; RT: 0 underruns @ 187.4–187.6 callbacks/s,
  GPU 1.2–2.5 ms/block vs 5.33 ms budget.

## Known simplifications / evaluation notes

1. **Piano** strings are physically coupled waveguides (P9.3) driven by a
   prescribed felt-hammer exciter — not a two-mass contact simulator (see §1
   known approximations).
2. **FX bus follows the global instrument** (IR choice, Leslie gate) even though
   voice physics are per-voice multi-timbral — ringing voices keep their
   timbre but the FX bus switches with the selector.
3. **Flute −18¢** — jet limit-cycle pull; within tolerance, not corrected.
4. **Per-cycle decay scaling** — waveguide decay applies once per loop cycle,
   so decay rate per second scales with f0; the P9.2 T60 normalization
   (`t60_loop_gain`, per-register T60 targets) sets the decay TIME, and the
   piano's in-loop LP (§1) adds frequency-dependent damping on top.
5. IRs default to procedural; real .wav IR loading is implemented (P9.1)
   with procedural fallback.