# OpenCode Copy-Paste Prompt Playbook (v2 — 6-Instrument GPU Engine)

Feed these prompts **one at a time** to OpenCode. Run `make test` after every step.

---

### Step 1 (Qwen4 35B-A3B) — Implement Upgraded `wgpu` Compute Pipeline
> Read `AGENTS.md`, `crates/phys-shared/src/gpu_types.rs`, `crates/phys-shared/src/ir_gen.rs`, `crates/phys-server/src/gpu.rs`, `crates/phys-server/shaders/phys_synth.wgsl`, and `crates/phys-server/shaders/fx_mix.wgsl`.
> Implement `GpuSynthEngine::new()`, `GpuSynthEngine::upload_ir()`, and `GpuSynthEngine::render_block()` in `crates/phys-server/src/gpu.rs` using `wgpu`.
> Allocate GPU buffers for:
> - `GlobalUniforms` (uniform), `InstrumentParams` (uniform)
> - `VoiceState` (storage, 64), `delay_lines` (storage, `64 * 2048` f32, zeroed)
> - `voice_out` (storage, `64 * BLOCK_SIZE` f32)
> - `ir_buffer` (storage, `256` f32 — upload default Piano IR via `ir_gen::generate_ir`)
> - `fx_history` (storage, `16384 * 2` f32, zeroed) and `fx_state` (storage, `4` u32 for write cursor)
> - `stereo_out` (storage, `BLOCK_SIZE * 2` f32) + CPU readback staging buffer.
> Dispatch Pass 1 (`phys_synth.wgsl`, 1 workgroup of 64 threads), then Pass 2 (`fx_mix.wgsl`, 1 workgroup of 1 thread or `BLOCK_SIZE / 64` as defined in the shader).
> Add a unit test verifying both WGSL shaders compile cleanly and run `cargo test -p phys-server`.

### Step 2 (Qwen4 35B-A3B) — Wire PipeWire + `rtrb` Ring Buffer
> Read `AGENTS.md` and `crates/phys-server/src/audio.rs`.
> Implement the lock-free PipeWire output stream in `crates/phys-server/src/audio.rs` reading stereo `f32` frames from `rtrb::Consumer<f32>` at 48000 Hz, 256-frame quantum.
> Output 0.0 on underrun with zero allocations and zero logging. Run `cargo check --workspace`.

### Step 3 (Inkling2-mini) — Wire `midir` Input (Notes, Sustain CC64, Mod CC1, PitchBend)
> Read `crates/phys-server/src/midi.rs` and `crates/phys-server/src/voice_alloc.rs`.
> Complete `MidiManager` to list/hot-switch MIDI ports and forward NoteOn, NoteOff, Sustain Pedal (CC64), Mod Wheel (CC1 -> Leslie speed / Bow vibrato / Brass growl), and PitchBend.

### Step 4 (Inkling2-mini) — Wire Axum WebSocket IPC + Automatic IR Switching
> Read `crates/phys-shared/src/ipc.rs`, `crates/phys-shared/src/ir_gen.rs`, and `crates/phys-server/src/ipc.rs`.
> Route `ClientMsg` variants to the synth engine. Whenever `SetInstrument` is received, call `gpu.upload_ir(&generate_ir(instrument))` so the GPU switches between Soundboard IR, 4x12 Guitar Cab IR, Violin Body IR, etc. Broadcast `StateSnapshot` to all clients.

### Step 5 (Inkling2-mini) — Connect TUI (`ratatui`) to WebSocket
> Read `crates/phys-tui/src/main.rs` and `crates/phys-shared/src/ipc.rs`.
> Connect to `ws://127.0.0.1:9001/ws`. Support keys `1`–`6` to switch instruments, arrow keys to tweak parameters, `Space` for sustain toggle, and `z x c v b n m` for a C-major test scale.
