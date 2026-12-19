mod audio;
mod gpu;
mod ipc;
mod midi;
mod voice_alloc;

use anyhow::Result;
use phys_shared::{
    bank,
    gpu_types::{
        BLOCK_SIZE, GlobalUniforms, InstrumentKind, InstrumentParams, SAMPLE_RATE,
    },
    ipc::{FullSynthState, ServerMsg},
    ir_gen::load_or_generate_ir,
};
use std::sync::{
    atomic::{AtomicU32, AtomicU64, Ordering},
    mpsc, Arc, Mutex,
};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;
use tracing::{info, warn};

/// Audio ring capacity: >= 8x the target occupancy (RP-3). Capacity absorbs
/// bursts; pacing (not capacity) sets latency.
pub const RING_CAPACITY: usize = 32768;
/// RP-2: margin of several render blocks (≈4 x 5.33 ms) to absorb command
/// drains, GPU hiccups and back-to-back callback bursts.
const RENDER_BLOCK_MARGIN: usize = BLOCK_SIZE * 8;

/// Commands flowing MIDI/IPC -> GPU render thread.
pub enum SynthCommand {
    NoteOn(u8, u8),
    NoteOff(u8),
    SetSustain(bool),
    SetModWheel(f32),
    SetPitchBend(f32),
    SetInstrument(InstrumentKind),
    /// Factory preset selection (MIDI Program Change / IPC): loads engine +
    /// params + IR. Program numbers outside 0..127 clamp to the bank ends.
    SelectPreset(u8),
    UpdateParams(InstrumentParams),
    SetMasterGain(f32),
    Panic,
}

/// Non-RT state published by the render thread for IPC/telemetry reads.
pub struct SharedSnapshot {
    pub full: FullSynthState,
    pub peak_l: f32,
    pub peak_r: f32,
}

pub struct SynthShared {
    /// Negotiated PipeWire delivery quantum (frames), published by the RT callback.
    pub period_frames: Arc<AtomicU32>,
    /// RT underrun counter (must stay constant in steady state, RP-5).
    pub underruns: Arc<AtomicU64>,
    /// RT callback count (rate must equal SAMPLE_RATE / quantum, RT-5).
    pub rt_buffers: Arc<AtomicU64>,
    /// Bumped by the render thread whenever a display-affecting command is
    /// applied (instrument/sustain/params/gain), so the telemetry task pushes
    /// a fresh StateSnapshot to IPC clients instead of waiting for a reconnect.
    pub snap_gen: Arc<AtomicU64>,
    pub state: Mutex<SharedSnapshot>,
}

impl SynthShared {
    pub fn new() -> Self {
        Self {
            period_frames: Arc::new(AtomicU32::new(0)),
            underruns: Arc::new(AtomicU64::new(0)),
            rt_buffers: Arc::new(AtomicU64::new(0)),
            snap_gen: Arc::new(AtomicU64::new(0)),
            state: Mutex::new(SharedSnapshot {
                full: FullSynthState::default(),
                peak_l: 0.0,
                peak_r: 0.0,
            }),
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    info!("Starting GPU Physical Modeling Synth v2 (16 Engines, 128 Presets) on ws://127.0.0.1:9001/ws");

    let shared = Arc::new(SynthShared::new());
    let (cmd_tx, cmd_rx) = mpsc::channel::<SynthCommand>();

    // --- Audio output: PipeWire RT thread fed by an rtrb ring ---
    let (audio_tx, audio_rx) = rtrb::RingBuffer::<f32>::new(RING_CAPACITY);
    match audio::spawn_audio_thread(
        audio_rx,
        shared.period_frames.clone(),
        shared.underruns.clone(),
        shared.rt_buffers.clone(),
    ) {
        Ok(()) => info!("PipeWire audio output thread spawned (256/48000 quantum requested)"),
        Err(e) => warn!("audio output unavailable: {e:#}"),
    }

    // --- RT health monitor (RT-5 / §6.1): logs callback rate and underrun
    // deltas every 5 s. Runs OUTSIDE the RT callback, so logging is allowed.
    // Expected callback rate = 48000 / quantum (e.g. 187.5/s for 256 frames).
    {
        let period = shared.period_frames.clone();
        let underruns = shared.underruns.clone();
        let rt_buffers = shared.rt_buffers.clone();
        std::thread::Builder::new()
            .name("rt-health".to_string())
            .spawn(move || {
                let mut last_buffers = 0u64;
                let mut last_underruns = 0u64;
                loop {
                    std::thread::sleep(Duration::from_secs(5));
                    let b = rt_buffers.load(Ordering::Relaxed);
                    let u = underruns.load(Ordering::Relaxed);
                    let q = period.load(Ordering::Relaxed).max(256) as u64;
                    info!(
                        "RT health: {:.1} callbacks/s (expected {:.1} @ {}-frame quantum), \
                         +{} underruns in last 5s",
                        (b - last_buffers) as f64 / 5.0,
                        48_000 as f64 / q as f64,
                        q,
                        u - last_underruns
                    );
                    last_buffers = b;
                    last_underruns = u;
                }
            })
            .ok();
    }

    // --- GPU engine + render thread ---
    let mut engine = match gpu::GpuSynthEngine::new().await {
        Ok(e) => {
            info!("GPU synth engine initialized");
            e
        }
        Err(e) => {
            // GPU-4 philosophy: keep the rest of the system (audio, IPC) alive.
            warn!("GPU engine unavailable, running silent: {e:#}");
            return Ok(());
        }
    };
    let (piano_ir, piano_from_wav) = load_or_generate_ir(InstrumentKind::Piano, std::path::Path::new("irs"));
    info!("IR for Piano: {}", if piano_from_wav { "wav" } else { "procedural" });
    engine.upload_ir(&piano_ir);
    spawn_render_thread(engine, cmd_rx, audio_tx, shared.clone());

    // --- MIDI input ---
    let mut midi_manager = midi::MidiManager::new();
    let ports = midi::MidiManager::list_ports().unwrap_or_default();
    let (midi_tx, midi_rx) = mpsc::channel::<midi::MidiEvent>();
    if let Some(first) = ports.first() {
        match midi_manager.connect_port(first, midi_tx.clone()) {
            Ok(()) => info!("MIDI: auto-connected to port '{first}'"),
            Err(e) => warn!("MIDI: could not connect to '{first}': {e:#}"),
        }
    } else {
        warn!("MIDI: no input ports found");
    }
    {
        let mut snap = shared.state.lock().unwrap();
        snap.full.midi_ports = ports.clone();
        snap.full.selected_midi_port = ports.first().cloned();
        snap.full.presets = bank::preset_infos();
    }
    // Bridge MIDI events into the synth command stream.
    let bridge_tx = cmd_tx.clone();
    std::thread::Builder::new()
        .name("midi-bridge".to_string())
        .spawn(move || {
            while let Ok(ev) = midi_rx.recv() {
                let cmd = match ev {
                    midi::MidiEvent::NoteOn { note, velocity } => {
                        SynthCommand::NoteOn(note, velocity)
                    }
                    midi::MidiEvent::NoteOff { note } => SynthCommand::NoteOff(note),
                    midi::MidiEvent::Sustain { down } => SynthCommand::SetSustain(down),
                    midi::MidiEvent::ModWheel { value } => SynthCommand::SetModWheel(value),
                    midi::MidiEvent::PitchBend { value } => SynthCommand::SetPitchBend(value),
                    midi::MidiEvent::ProgramChange { program } => SynthCommand::SelectPreset(program),
                };
                if bridge_tx.send(cmd).is_err() {
                    break;
                }
            }
        })?;

    // --- WebSocket IPC ---
    let events = broadcast::channel::<ServerMsg>(64).0;
    let hub = ipc::IpcHub {
        cmd_tx: cmd_tx.clone(),
        shared: shared.clone(),
        events: events.clone(),
        midi: Arc::new(Mutex::new(midi_manager)),
        midi_tx: midi_tx.clone(),
    };
    ipc::spawn_telemetry(hub.clone());

    // --- MIDI hot-plug rediscovery poller ---
    // The startup scan (above) is a one-shot: a keyboard plugged in after
    // launch would never appear. This background thread re-enumerates ALSA
    // input ports every 3 s (control plane, not RT — logging is fine) and,
    // when the list changes, refreshes the shared snapshot and broadcasts a
    // fresh StateSnapshot so every frontend's MIDI dropdown repopulates on
    // its own. Transient ALSA scan errors SKIP the cycle instead of wiping
    // the published list. The client-side `refresh_midi_ports` IPC command
    // remains the immediate (button-driven) trigger.
    {
        let shared = shared.clone();
        let events = events.clone();
        std::thread::Builder::new()
            .name("midi-rediscover".to_string())
            .spawn(move || {
                let mut last: Vec<String> = shared.state.lock().unwrap().full.midi_ports.clone();
                loop {
                    std::thread::sleep(Duration::from_secs(3));
                    let fresh = match midi::MidiManager::list_ports() {
                        Ok(f) => f,
                        Err(e) => {
                            warn!("MIDI: port rescan failed: {e:#}");
                            continue;
                        }
                    };
                    if fresh != last {
                        info!("MIDI: input ports changed: {:?} -> {:?}", last, fresh);
                        let state = {
                            let mut snap = shared.state.lock().unwrap();
                            snap.full.midi_ports = fresh.clone();
                            if let Some(sel) = snap.full.selected_midi_port.clone() {
                                if !fresh.contains(&sel) {
                                    warn!(
                                        "MIDI: selected port '{sel}' is no longer present — \
                                         re-select it in the frontend"
                                    );
                                }
                            }
                            snap.full.clone()
                        };
                        let _ = events.send(ServerMsg::StateSnapshot { state });
                    }
                    last = fresh;
                }
            })
            .ok();
    }

    ipc::run_ipc_server("127.0.0.1:9001", hub).await?;
    Ok(())
}

/// The GPU render thread: drains commands, paces against the PipeWire-negotiated
/// quantum via ring occupancy, renders one fixed block at a time, and pushes
/// interleaved stereo frames into the audio ring. Never blocks the RT callback.
fn spawn_render_thread(
    mut engine: gpu::GpuSynthEngine,
    cmd_rx: mpsc::Receiver<SynthCommand>,
    mut audio_tx: rtrb::Producer<f32>,
    shared: Arc<SynthShared>,
) {
    std::thread::Builder::new()
        .name("gpu-render".to_string())
        .spawn(move || {
            let mut alloc = voice_alloc::VoiceAllocator::default();
            let mut params = InstrumentParams::default();
            let mut instrument = InstrumentKind::Piano;
            let mut globals = GlobalUniforms::default();
            // Factory preset bank (built once; lookup is a clamp + index).
            let bank = bank::factory_bank();
            let mut preset_index = 0u8;
            let mut out = [0.0f32; BLOCK_SIZE * 2];
            let start = Instant::now();
            let mut blocks: u64 = 0;
            // Sample-accurate render clock (P1 fix): counts samples actually
            // rendered; shader modulators must advance in exact lockstep with
            // the audio stream, never on CPU wall time.
            let mut rendered_samples: u64 = 0;
            // Render throughput diagnostics (render thread is not RT; logging OK).
            let mut log_at = start;
            let mut sec_blocks: u64 = 0;
            let mut sec_gpu_us: u64 = 0;

            loop {
                // 1. Drain pending MIDI/IPC commands (non-blocking).
                let mut display_dirty = false;
                while let Ok(cmd) = cmd_rx.try_recv() {
                    match cmd {
                        SynthCommand::NoteOn(note, vel) => {
                            alloc.note_on(note, vel, instrument as u32);
                        }
                        SynthCommand::NoteOff(note) => {
                            alloc.note_off(note);
                        }
                        SynthCommand::SetSustain(down) => {
                            alloc.set_sustain(down);
                            globals.sustain_pedal = u32::from(down);
                            display_dirty = true;
                        }
                        SynthCommand::SetModWheel(v) => {
                            globals.mod_wheel = v.clamp(0.0, 1.0);
                        }
                        SynthCommand::SetPitchBend(v) => {
                            // ±2 semitone bend range around center.
                            globals.pitch_bend_ratio = (v.clamp(-1.0, 1.0) * 2.0 / 12.0).exp2();
                        }
                        SynthCommand::SetInstrument(kind) => {
                            instrument = kind;
                            globals.instrument = kind as u32;
                            // Automatic IR switching: Soundboard / 4x12 Cab / Body / ...
                            let (ir, from_wav) = load_or_generate_ir(kind, std::path::Path::new("irs"));
                            info!("IR for {:?}: {}", kind, if from_wav { "wav" } else { "procedural" });
                            engine.upload_ir(&ir);
                            display_dirty = true;
                        }
                        SynthCommand::SelectPreset(program) => {
                            // Clamp into the 128-program bank (out-of-range
                            // MIDI/IPC values wrap to the ends, never panic).
                            let preset = &bank[(program as usize).min(127)];
                            instrument = preset.engine;
                            globals.instrument = preset.engine as u32;
                            params = preset.params;
                            preset_index = preset.program;
                            let (ir, from_wav) = load_or_generate_ir(preset.engine, std::path::Path::new("irs"));
                            info!(
                                "Preset {}: '{}' ({:?}) — IR {}",
                                preset.program,
                                preset.name,
                                preset.engine,
                                if from_wav { "wav" } else { "procedural" }
                            );
                            engine.upload_ir(&ir);
                            display_dirty = true;
                        }
                        SynthCommand::UpdateParams(p) => {
                            params = p;
                            display_dirty = true;
                        }
                        SynthCommand::SetMasterGain(g) => {
                            globals.master_gain = g.clamp(0.0, 2.0);
                            display_dirty = true;
                        }
                        SynthCommand::Panic => {
                            alloc.panic();
                        }
                    }
                }
                // Push display state to IPC clients immediately (the telemetry
                // task notices the generation bump and broadcasts a fresh
                // StateSnapshot — frontends update instrument/gain/etc. without
                // waiting for a reconnect or the 16-block cycle).
                if display_dirty {
                    let mut snap = shared.state.lock().unwrap();
                    snap.full.instrument = instrument;
                    snap.full.params = params;
                    snap.full.globals = globals;
                    snap.full.preset_index = preset_index;
                    shared.snap_gen.fetch_add(1, Ordering::Relaxed);
                }

                // 2. Pace against the negotiated quantum (RP-1/RP-4): render
                // continuously below target, short sleep above it.
                let period = shared.period_frames.load(Ordering::Relaxed).max(256) as usize;
                let target = period * 2 + RENDER_BLOCK_MARGIN;
                let usage = RING_CAPACITY - audio_tx.slots();
                if usage >= target {
                    std::thread::sleep(Duration::from_micros(250));
                    continue;
                }

                // 3. Render one fixed block on the GPU.
                // P1 fix: time derived from samples ACTUALLY rendered — the 250us
                // pacing sleep would otherwise step wall-clock time at block
                // boundaries. NOTE: no shader reads time_sec anymore (all
                // modulators integrate per-voice/per-block phase), so this is
                // telemetry-only and f32 integer precision is irrelevant.
                globals.time_sec = rendered_samples as f32 / SAMPLE_RATE;
                if let Err(e) = engine.render_block(&globals, &params, &mut alloc.voices, &mut out) {
                    // GPU-4: render failure must not kill audio — emit silence.
                    out.fill(0.0);
                    if blocks % 1875 == 0 {
                        warn!("GPU render failed: {e:#}");
                    }
                }
                rendered_samples += BLOCK_SIZE as u64;
                sec_blocks += 1;
                sec_gpu_us += u64::from(engine.last_gpu_us);
                let now = Instant::now();
                if now.duration_since(log_at) >= Duration::from_secs(1) {
                    let secs = now.duration_since(log_at).as_secs_f64();
                    info!(
                        "render throughput: {:.1} blocks/s (target {:.1}), avg gpu {:.0} us/block",
                        sec_blocks as f64 / secs,
                        48_000.0 / period as f64,
                        sec_gpu_us as f64 / sec_blocks.max(1) as f64
                    );
                    log_at = now;
                    sec_blocks = 0;
                    sec_gpu_us = 0;
                }

                // 4. Push interleaved stereo frames into the audio ring.
                for frame in out.iter() {
                    if audio_tx.push(*frame).is_err() {
                        break;
                    }
                }

                // 5. Telemetry snapshot every 16 blocks (~85 ms).
                blocks += 1;
                if blocks % 16 == 0 {
                    let mut peak_l = 0.0f32;
                    let mut peak_r = 0.0f32;
                    for pair in out.chunks_exact(2) {
                        peak_l = peak_l.max(pair[0].abs());
                        peak_r = peak_r.max(pair[1].abs());
                    }
                    let mut snap = shared.state.lock().unwrap();
                    snap.full.instrument = instrument;
                    snap.full.params = params;
                    snap.full.globals = globals;
                    snap.full.preset_index = preset_index;
                    snap.full.active_voices = alloc.active_count();
                    snap.full.gpu_time_us = engine.last_gpu_us;
                    snap.peak_l = peak_l;
                    snap.peak_r = peak_r;
                }
            }
        })
        .expect("failed to spawn GPU render thread");
}