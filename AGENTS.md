# AGENTS.md — GPU Physical Modeling Synthesizer v2 (16 Engines)

## Project Goal
256-voice polyphonic GPU physical modeling synthesizer in Rust for **16
engines** — 12 real physical instruments + 4 preset-bank engines (realism
roadmap P2–P8 complete; see `PHYSICS.md` for the full model documentation):
0. **Grand Piano** — Thiran waveguide + 2-stage stiffness dispersion all-pass +
   P4 Weinreich velocity hammer (velocity-scaled contact width + contact damping)
   + 3-string unison chorus + 2048-tap soundboard IR
1. **Electric Guitar** — Extended Karplus-Strong waveguide + pluck/pickup comb
   filters + P8 per-voice asymmetric tube preamp (zero-at-zero-input transfer)
   + 4x12 Cabinet IR
2. **Hammond B3 Organ** — 9-drawbar additive + 2nd/3rd harmonic percussion +
   key click + P7 foldback (16'-engaged ~40 Hz HP) + ballistic dual-rotor
   Doppler Leslie (horn/drum motor inertia)
3. **Bowed Strings (Violin/Cello)** — dual 1024-tap traveling-wave lines
   (bridge/nut, −1 inversion each end, bow scattering junction) + Smith
   stick-slip table (slip-region negative resistance) + startup-only rosin +
   in-loop DC servo + Wooden Body IR
4. **Brass (Trumpet/Horn)** — full-period non-inverting bore + biased
   compressive lip valve (flute-proven topology; even+odd full harmonic
   series) + in-loop DC blocker + 30 Hz output servo + chiff attack +
   gated breath (`env²·gate`) with release crossfade to a passive damped
   bore ring-out + soft tanh saturation + guaranteed deactivation
   (master-tanh rectification DC now handled by the fx_mix master DC blocker)
5. **Mallet Percussion (Marimba/Vibraphone)** — P5 8-mode COUPLED 2-pole modal
   bank (cascade feedforward) + mallet hardness + vibraphone tremolo motor
6. **Clarinet** — quarter-wave reed loop (odd harmonics) + chiff + DC blocker
7. **Flute** — compressive air-jet saturation + open-open bore + DC blocker
8. **Timpani** — 4-mode membrane bank (1 : 1.5 : 2 : 2.5 stretched) + air boom
9. **Rhodes** — stretched tine modes + tone-bar ring mod (Nyquist-clamped) + tremolo
10. **Glockenspiel** — free-free bar modes (1 : 2.756 : 5.404 : 8.933)
11. **Harp** — plucked waveguide + 3 fixed soundboard resonances (bridge-force coupled)
12. **Pipe Organ** — additive flue/reed stops (flue spectral tilt) + speech
    chiff + wind noise; reuses the organ param block (PHYSICS.md §13)
13. **Techno VA Synth** — 5x polyBLEP supersaw + sub square + DC-blocked
    resonant 2-pole LP (log-cutoff env) + ADAA grit; reuses the rhodes block
14. **Techno FM Synth** — 2-op FM + decaying index envelope + bounded phase
    feedback; reuses the mallet block
15. **Rock Guitar** — bright humbucker KS waveguide + shared Marshall Plexi
    bus crunch in fx_mix (summed-chord drive) + 4x12 Greenback cab IR;
    reuses the guitar block

The 4 preset-bank engines (12-15) back the 128-program factory preset bank
(`phys-shared/src/bank.rs`; MIDI Program Change 0xC0 / IPC `select_preset`).

- **Audio/DSP**: Vulkan compute shaders (`wgpu`) — pass 1: 256 voice threads
  (per-voice multi-timbral: voices branch on `v.instrument`, not the global
  uniform); pass 2: 256 sample threads (dry mix, 256/2048-tap FIR convolution,
  P6 8-channel FDN reverb with orthogonal 8x8 Walsh/Hadamard mixer +
  pairwise-prime delays, Doppler Leslie) + PipeWire (`pipewire`) + MIDI (`midir`).
- **IPC**: Local WebSocket JSON server (`axum`) on `ws://127.0.0.1:9001/ws`.
- **Frontends**: Rust TUI (`phys-tui` via `ratatui`) and zero-build Web GUI
  (`web-ui/index.html`).

## Model Routing Hint (Human / OpenCode)
- Use **Qwen4 35B-A3B** for: `phys-server/src/gpu.rs`, `phys-server/src/audio.rs`, `phys-server/shaders/*.wgsl`.
- Use **Inkling2-mini** for: `phys-tui/`, `web-ui/`, `midi.rs`, `ipc.rs`, and unit tests.

## Strict Real-Time & GPU Rules (NEVER VIOLATE)
1. **Audio Thread (`audio.rs`)**:
   - NO heap allocations (`Vec`, `Box`, `String`, `format!`).
   - NO mutexes, `RwLock`, or blocking channels. Use `rtrb::Consumer` / `rtrb::Producer` ONLY.
   - NO logging (`println!`, `tracing::info!`) inside the PipeWire process callback.
2. **GPU Struct Alignment (`phys-shared/src/gpu_types.rs`)**:
   - Every struct shared with WGSL MUST be `#[repr(C)]` and derive `bytemuck::Pod, bytemuck::Zeroable`.
   - Every struct size MUST be a multiple of 16 bytes (verified by `cargo test -p phys-shared`):
     GlobalUniforms 32 B, InstrumentParams 240 B, VoiceState 160 B, FxState 80 B.
   - All `vec4<f32>` fields in uniform structs MUST start at 16-byte boundaries.
3. **Ring Buffer Safety**:
   - `delay_lines` is sized `256 * 2048` floats (`MAX_VOICES * MAX_DELAY_LEN`). Always mask with `& 2047u`.
     All delay reads are age-guarded (`age > d_int`) — stolen/retriggered voices
     can never read stale waveform into a feedback loop.
   - `fx_history` is sized `16384 * 2` floats (`FX_RING_LEN` stereo). Always mask with `& 16383u`.
   - `fdn_lines` is sized `8 * 8192` floats (`FDN_LEN`, P6 8-channel FDN). Always mask with `& 8191u`.
   - Every sustaining wind loop (gain > 1) carries a 1-pole DC blocker on the
     written wave; all read-before-write buffers are zeroed at engine init.

## Fast Verification Commands (Run after EVERY edit)
```bash
cargo check --workspace
cargo test --workspace --release
```
GPU tests skip gracefully without a Vulkan adapter. Shader edits require
`cargo build --release` (shaders are embedded via `include_str!`); run the
server from the workspace root (`./target/release/phys-server`) — `cd dir &&
cmd &` chaining orphans it and leaves port 9001 bound.