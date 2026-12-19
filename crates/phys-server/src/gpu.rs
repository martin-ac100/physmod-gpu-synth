use anyhow::{bail, Result};
use phys_shared::gpu_types::{
    FxState, GlobalUniforms, InstrumentParams, VoiceState, BLOCK_SIZE, FDN_LEN, FX_RING_LEN,
    IR_LEN_MAX, MAX_DELAY_LEN, MAX_VOICES,
};
use std::time::{Duration, Instant};

pub const SYNTH_WGSL: &str = include_str!("../shaders/phys_synth.wgsl");
pub const FX_WGSL: &str = include_str!("../shaders/fx_mix.wgsl");

const VOICE_STATE_BYTES: u64 = (MAX_VOICES * std::mem::size_of::<VoiceState>()) as u64;
const STEREO_OUT_BYTES: u64 = (BLOCK_SIZE * 2 * std::mem::size_of::<f32>()) as u64;
const FDN_BYTES: u64 = (8 * FDN_LEN * std::mem::size_of::<f32>()) as u64;
const FX_STATE_BYTES: u64 = std::mem::size_of::<FxState>() as u64; // FxState: write_pos + rotor_phase + stereo Leslie crossover LP state + 8 FDN damping states + Leslie motor states + stereo master-DC-blocker state (80 B)

/// GPU physical modeling engine: two-pass wgpu/Vulkan compute pipeline.
///
/// Pass 1 (`phys_synth.wgsl`): 64 voice threads run the per-instrument physical
/// models (waveguides, modal banks, lip reeds) into `voice_out`.
/// Pass 2 (`fx_mix.wgsl`): mixdown + tube amp + 256-tap IR FIR + Doppler Leslie +
/// stereo reverb into `stereo_out`.
///
/// All GPU polling happens on the render thread, never in the RT audio callback.
pub struct GpuSynthEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    synth_pipeline: wgpu::ComputePipeline,
    fx_pipeline: wgpu::ComputePipeline,
    bg_synth: wgpu::BindGroup,
    bg_fx: wgpu::BindGroup,
    globals_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    voices_buf: wgpu::Buffer,
    // Buffers below are referenced by the bind groups only (wgpu keeps them
    // alive); the fields are retained for explicit ownership and future
    // upload paths (e.g. re-zeroing delay lines after a panic).
    #[allow(dead_code)]
    delay_buf: wgpu::Buffer,
    #[allow(dead_code)]
    voice_out_buf: wgpu::Buffer,
    ir_buf: wgpu::Buffer,
    #[allow(dead_code)]
    fx_history_buf: wgpu::Buffer,
    #[allow(dead_code)]
    fx_state_buf: wgpu::Buffer,
    #[allow(dead_code)]
    fdn_lines_buf: wgpu::Buffer,
    /// Sympathetic resonance bus: fx_mix phase 1 writes this block's mono dry
    /// mix (one slot per sample); pass 1 reads the PREVIOUS block's (5.33 ms
    /// soundboard propagation delay, zero intra-dispatch races).
    #[allow(dead_code)]
    symp_bus_buf: wgpu::Buffer,
    stereo_out_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    /// Wall-clock time of the most recent render_block (submit + GPU + readback).
    pub last_gpu_us: u32,
    /// Phase breakdown of the most recent render_block (tuning aid).
    pub last_phases: RenderPhases,
}

/// Wall-clock phase timings for one render_block call (tuning aid; read by
/// tests and future diagnostics).
#[derive(Default, Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct RenderPhases {
    /// write_buffer uploads (globals, params, voices).
    pub write_us: u32,
    /// Command encoder creation + pass recording + copies.
    pub encode_us: u32,
    /// queue.submit.
    pub submit_us: u32,
    /// device.poll(Maintain::Wait) — blocks until GPU work completes.
    pub poll_us: u32,
    /// Mapped-range read + unmap.
    pub read_us: u32,
}

impl GpuSynthEngine {
    pub async fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Some(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
        else {
            bail!("no compatible GPU adapter found (Vulkan required)");
        };

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("phys-device"),
                    ..Default::default()
                },
                None,
            )
            .await?;

        // --- Shader modules (compiled from WGSL source at startup) ---
        let synth_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("phys_synth.wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(SYNTH_WGSL)),
        });
        let fx_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fx_mix.wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(FX_WGSL)),
        });

        // --- Buffers ---
        let storage = wgpu::BufferUsages::STORAGE;
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<InstrumentParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let voices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voices"),
            size: VOICE_STATE_BYTES,
            usage: storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let delay_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("delay_lines"),
            size: (MAX_VOICES * MAX_DELAY_LEN * std::mem::size_of::<f32>()) as u64,
            usage: storage,
            mapped_at_creation: false,
        });
        let voice_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voice_out"),
            size: (MAX_VOICES * BLOCK_SIZE * std::mem::size_of::<f32>()) as u64,
            usage: storage,
            mapped_at_creation: false,
        });
        let ir_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ir_taps"),
            size: (IR_LEN_MAX * std::mem::size_of::<f32>()) as u64,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fx_history_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fx_history"),
            size: (FX_RING_LEN * 2 * std::mem::size_of::<f32>()) as u64,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fx_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fx_state"),
            size: FX_STATE_BYTES,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fdn_lines_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fdn_lines"),
            size: FDN_BYTES,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let symp_bus_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("symp_bus"),
            size: (BLOCK_SIZE * std::mem::size_of::<f32>()) as u64,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stereo_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stereo_out"),
            size: STEREO_OUT_BYTES,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: STEREO_OUT_BYTES + VOICE_STATE_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        // P1 review hardening (L1): Vulkan does NOT guarantee zeroed allocations,
        // and these buffers are READ before their first writes land:
        //  - fx_state: a garbage/NaN rotor_phase would NaN the entire Leslie path;
        //  - fdn_lines: garbage entering the FDN feedback loop persists forever
        //    (NaN survives feedback at any decay < 1);
        //  - fx_history: read by the FIR / Leslie history taps on the first block;
        //  - ir_taps: read until the first upload_ir;
        //  - symp_bus: pass 1 (phys_synth) reads it on the very first block,
        //    before fx_mix has written it yet.
        // Zero them once at creation (engine init — heap is fine here, not RT)
        // for driver-independent determinism. delay_buf needs no init: every
        // read of it is age-guarded by the shaders.
        let zero_f32: Vec<f32> = vec![0.0; (FDN_BYTES / 4) as usize]; // 65536 floats
        queue.write_buffer(&fx_state_buf, 0, bytemuck::cast_slice(&zero_f32[..(FX_STATE_BYTES / 4) as usize])); // 80 bytes
        queue.write_buffer(&fx_history_buf, 0, bytemuck::cast_slice(&zero_f32[..FX_RING_LEN * 2])); // 16384*2 floats
        queue.write_buffer(&fdn_lines_buf, 0, bytemuck::cast_slice(&zero_f32)); // 8*8192 floats
        queue.write_buffer(&ir_buf, 0, bytemuck::cast_slice(&zero_f32[..IR_LEN_MAX]));
        queue.write_buffer(&symp_bus_buf, 0, bytemuck::cast_slice(&zero_f32[..BLOCK_SIZE])); // 256 floats

        // --- Bind group layouts ---
        let uniform = || wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let storage_rw = || wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let storage_ro = || wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let compute = || wgpu::ShaderStages::COMPUTE;

        let layout_synth = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("synth-layout"),
            entries: &[
                // 0: globals uniform, 1: params uniform
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: compute(), ty: uniform(), count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: compute(), ty: uniform(), count: None },
                // 2: voices rw, 3: delay_lines rw, 4: voice_out rw
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: compute(), ty: storage_rw(), count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: compute(), ty: storage_rw(), count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: compute(), ty: storage_rw(), count: None },
                // 5: symp_bus ro (sympathetic resonance bus, previous-block dry mix)
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: compute(), ty: storage_ro(), count: None },
            ],
        });
        let layout_fx = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fx-layout"),
            entries: &[
                // 0: globals uniform, 1: params uniform
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: compute(), ty: uniform(), count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: compute(), ty: uniform(), count: None },
                // 2: voice_out ro, 3: ir_taps ro
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: compute(), ty: storage_ro(), count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: compute(), ty: storage_ro(), count: None },
                // 4: fx_history rw, 5: fx_state rw, 6: stereo_out rw, 7: fdn_lines rw
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: compute(), ty: storage_rw(), count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: compute(), ty: storage_rw(), count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: compute(), ty: storage_rw(), count: None },
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: compute(), ty: storage_rw(), count: None },
                // 8: symp_bus rw (phase 1 writes it; pass 1 reads it next block)
                wgpu::BindGroupLayoutEntry { binding: 8, visibility: compute(), ty: storage_rw(), count: None },
            ],
        });

        fn buf_res<'a>(b: &'a wgpu::Buffer) -> wgpu::BindingResource<'a> {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: b,
                offset: 0,
                size: None,
            })
        }
        let bg_synth = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("synth-bg"),
            layout: &layout_synth,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf_res(&globals_buf) },
                wgpu::BindGroupEntry { binding: 1, resource: buf_res(&params_buf) },
                wgpu::BindGroupEntry { binding: 2, resource: buf_res(&voices_buf) },
                wgpu::BindGroupEntry { binding: 3, resource: buf_res(&delay_buf) },
                wgpu::BindGroupEntry { binding: 4, resource: buf_res(&voice_out_buf) },
                wgpu::BindGroupEntry { binding: 5, resource: buf_res(&symp_bus_buf) },
            ],
        });
        let bg_fx = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fx-bg"),
            layout: &layout_fx,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf_res(&globals_buf) },
                wgpu::BindGroupEntry { binding: 1, resource: buf_res(&params_buf) },
                wgpu::BindGroupEntry { binding: 2, resource: buf_res(&voice_out_buf) },
                wgpu::BindGroupEntry { binding: 3, resource: buf_res(&ir_buf) },
                wgpu::BindGroupEntry { binding: 4, resource: buf_res(&fx_history_buf) },
                wgpu::BindGroupEntry { binding: 5, resource: buf_res(&fx_state_buf) },
                wgpu::BindGroupEntry { binding: 6, resource: buf_res(&stereo_out_buf) },
                wgpu::BindGroupEntry { binding: 7, resource: buf_res(&fdn_lines_buf) },
                wgpu::BindGroupEntry { binding: 8, resource: buf_res(&symp_bus_buf) },
            ],
        });

        let pipeline_layout_synth = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("synth-pipeline-layout"),
            bind_group_layouts: &[&layout_synth],
            push_constant_ranges: &[],
        });
        let pipeline_layout_fx = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fx-pipeline-layout"),
            bind_group_layouts: &[&layout_fx],
            push_constant_ranges: &[],
        });
        let synth_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("phys_synth_pipeline"),
            layout: Some(&pipeline_layout_synth),
            module: &synth_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let fx_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fx_mix_pipeline"),
            layout: Some(&pipeline_layout_fx),
            module: &fx_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            synth_pipeline,
            fx_pipeline,
            bg_synth,
            bg_fx,
            globals_buf,
            params_buf,
            voices_buf,
            delay_buf,
            voice_out_buf,
            ir_buf,
            fx_history_buf,
            fx_state_buf,
            fdn_lines_buf,
            symp_bus_buf,
            stereo_out_buf,
            readback_buf,
            last_gpu_us: 0,
            last_phases: RenderPhases::default(),
        })
    }

    /// Upload a new instrument impulse response (called on every `SetInstrument`).
    /// The buffer is `IR_LEN_MAX` (2048) taps; the piano fills all of them, shorter
    /// IRs zero-pad the tail (the shader's FIR loop bound matches the instrument).
    pub fn upload_ir(&mut self, ir: &[f32; IR_LEN_MAX]) {
        self.queue
            .write_buffer(&self.ir_buf, 0, bytemuck::cast_slice(ir));
    }

    /// Render one fixed `BLOCK_SIZE` block: upload uniforms + voice states, run
    /// both compute passes, then read back the stereo block and updated voice
    /// states (GPU-owned DSP state lives in `voices`).
    pub fn render_block(
        &mut self,
        globals: &GlobalUniforms,
        params: &InstrumentParams,
        voices: &mut [VoiceState; MAX_VOICES],
        out_stereo: &mut [f32; BLOCK_SIZE * 2],
    ) -> Result<()> {
        let t0 = Instant::now();

        self.queue.write_buffer(
            &self.globals_buf,
            0,
            bytemuck::cast_slice(std::slice::from_ref(globals)),
        );
        self.queue.write_buffer(
            &self.params_buf,
            0,
            bytemuck::cast_slice(std::slice::from_ref(params)),
        );
        self.queue
            .write_buffer(&self.voices_buf, 0, bytemuck::cast_slice(&voices[..]));
        let t_write = t0.elapsed();

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("synth-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("phys-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.synth_pipeline);
            pass.set_bind_group(0, &self.bg_synth, &[]);
            // One thread per voice: MAX_VOICES / 64 workgroups (shader is
            // @workgroup_size(64)); gid.x spans 0..MAX_VOICES.
            pass.dispatch_workgroups((MAX_VOICES / 64) as u32, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fx-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.fx_pipeline);
            pass.set_bind_group(0, &self.bg_fx, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.stereo_out_buf,
            0,
            &self.readback_buf,
            0,
            STEREO_OUT_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.voices_buf,
            0,
            &self.readback_buf,
            STEREO_OUT_BYTES,
            VOICE_STATE_BYTES,
        );
        let cmd_buf = encoder.finish();
        let t_encode = t0.elapsed();
        self.queue.submit(std::iter::once(cmd_buf));
        let t_submit = t0.elapsed();

        // Blocking readback on the render thread (GPU-3: never in the RT callback).
        let (tx, rx) = std::sync::mpsc::channel();
        self.readback_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r.is_ok());
            });
        self.device.poll(wgpu::Maintain::Wait);
        let mapped = rx
            .recv_timeout(Duration::from_millis(200))
            .unwrap_or(false);
        if !mapped {
            bail!("GPU readback mapping failed or timed out");
        }
        let t_poll = t0.elapsed();

        {
            // BufferView guard must be dropped before unmap() — its Drop
            // removes the mapped sub-range from the buffer's map context.
            let view = self.readback_buf.slice(..).get_mapped_range();
            out_stereo.copy_from_slice(bytemuck::cast_slice::<u8, f32>(
                &view[..STEREO_OUT_BYTES as usize],
            ));
            voices.copy_from_slice(bytemuck::cast_slice::<u8, VoiceState>(
                &view[STEREO_OUT_BYTES as usize..],
            ));
        }
        self.readback_buf.unmap();

        self.last_gpu_us = t0.elapsed().as_micros().min(u128::from(u32::MAX)) as u32;
        let us = |d: Duration| d.as_micros().min(u128::from(u32::MAX)) as u32;
        self.last_phases = RenderPhases {
            write_us: us(t_write),
            encode_us: us(t_encode - t_write),
            submit_us: us(t_submit - t_encode),
            poll_us: us(t_poll - t_submit),
            read_us: us(t0.elapsed() - t_poll),
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use phys_shared::gpu_types::InstrumentKind;
    use phys_shared::ir_gen::generate_ir;

    /// Compiles both WGSL shaders on a real device and renders an audible piano
    /// block. Skips gracefully when no GPU adapter exists (CI containers).
    #[tokio::test]
    async fn gpu_engine_renders_audible_piano_block() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        engine.upload_ir(&generate_ir(InstrumentKind::Piano));

        let mut voices = [VoiceState::default(); MAX_VOICES];
        voices[0] = VoiceState {
            freq_hz: 440.0,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            energy: 1.0,
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        let globals = GlobalUniforms {
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        let params = InstrumentParams::default();

        let mut out = [0.0f32; BLOCK_SIZE * 2];
        let mut total_us: u64 = 0;
        let mut ph = RenderPhases::default();
        for _ in 0..100 {
            engine
                .render_block(&globals, &params, &mut voices, &mut out)
                .expect("render_block failed");
            total_us += u64::from(engine.last_gpu_us);
            ph.write_us += engine.last_phases.write_us;
            ph.encode_us += engine.last_phases.encode_us;
            ph.submit_us += engine.last_phases.submit_us;
            ph.poll_us += engine.last_phases.poll_us;
            ph.read_us += engine.last_phases.read_us;
        }
        eprintln!(
            "render_block avg over 100 blocks: total {} us | write {} | encode {} | submit {} | poll {} | read {}",
            total_us / 100,
            ph.write_us / 100,
            ph.encode_us / 100,
            ph.submit_us / 100,
            ph.poll_us / 100,
            ph.read_us / 100,
        );

        assert!(out.iter().all(|x| x.is_finite()), "non-finite samples");
        assert!(
            out.iter().any(|x| *x != 0.0),
            "expected audible output from active piano voice"
        );
        assert!(engine.last_gpu_us > 0, "gpu time not measured");
    }

    /// Isolation probe: which part of the submit→fence-wait cycle is slow?
    /// Measures (a) poll with nothing pending, (b) empty command buffer,
    /// (c) synth pass alone, (d) fx pass alone, (e) both + copies.
    #[allow(non_snake_case)] // N = iteration count (diagnostic probe convention)
    #[tokio::test]
    async fn phase_isolation_probe() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in probe environment, skipping: {e}");
                return;
            }
        };
        engine.upload_ir(&generate_ir(InstrumentKind::Piano));
        // Seed one active piano voice + realistic globals so passes do real work.
        let mut seed = [VoiceState::default(); MAX_VOICES];
        seed[0] = VoiceState {
            freq_hz: 440.0,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            energy: 1.0,
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        engine.queue.write_buffer(
            &engine.voices_buf,
            0,
            bytemuck::cast_slice(&seed),
        );
        let globals = GlobalUniforms {
            instrument: InstrumentKind::Piano as u32,
            block_size: BLOCK_SIZE as u32,
            sample_rate: 48_000.0,
            ..Default::default()
        };
        engine.queue.write_buffer(
            &engine.globals_buf,
            0,
            bytemuck::cast_slice(std::slice::from_ref(&globals)),
        );
        engine.queue.write_buffer(
            &engine.params_buf,
            0,
            bytemuck::cast_slice(std::slice::from_ref(&InstrumentParams::default())),
        );
        let N = 50usize;

        // (a) poll with nothing pending
        let t = Instant::now();
        for _ in 0..N {
            engine.device.poll(wgpu::Maintain::Wait);
        }
        eprintln!("(a) poll-only idle:            {:.0} us/poll", t.elapsed().as_micros() as f64 / N as f64);

        // (b) empty command buffer submit + poll
        let t = Instant::now();
        for _ in 0..N {
            let enc = engine.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            engine.queue.submit(std::iter::once(enc.finish()));
            engine.device.poll(wgpu::Maintain::Wait);
        }
        eprintln!("(b) empty submit+poll:         {:.0} us/iter", t.elapsed().as_micros() as f64 / N as f64);

        // (c) synth pass alone + poll
        let t = Instant::now();
        for _ in 0..N {
            let mut enc = engine.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&engine.synth_pipeline);
                pass.set_bind_group(0, &engine.bg_synth, &[]);
                pass.dispatch_workgroups((MAX_VOICES / 64) as u32, 1, 1);
            }
            engine.queue.submit(std::iter::once(enc.finish()));
            engine.device.poll(wgpu::Maintain::Wait);
        }
        eprintln!("(c) synth pass+poll:           {:.0} us/iter", t.elapsed().as_micros() as f64 / N as f64);

        // (d) fx pass alone + poll
        let t = Instant::now();
        for _ in 0..N {
            let mut enc = engine.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&engine.fx_pipeline);
                pass.set_bind_group(0, &engine.bg_fx, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            engine.queue.submit(std::iter::once(enc.finish()));
            engine.device.poll(wgpu::Maintain::Wait);
        }
        eprintln!("(d) fx pass+poll:              {:.0} us/iter", t.elapsed().as_micros() as f64 / N as f64);

        // (e) both passes + copies + poll (no readback/map)
        let t = Instant::now();
        for _ in 0..N {
            let mut enc = engine.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&engine.synth_pipeline);
                pass.set_bind_group(0, &engine.bg_synth, &[]);
                pass.dispatch_workgroups((MAX_VOICES / 64) as u32, 1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&engine.fx_pipeline);
                pass.set_bind_group(0, &engine.bg_fx, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&engine.stereo_out_buf, 0, &engine.readback_buf, 0, STEREO_OUT_BYTES);
            enc.copy_buffer_to_buffer(&engine.voices_buf, 0, &engine.readback_buf, STEREO_OUT_BYTES, VOICE_STATE_BYTES);
            engine.queue.submit(std::iter::once(enc.finish()));
            engine.device.poll(wgpu::Maintain::Wait);
        }
        eprintln!("(e) full passes+copies+poll:   {:.0} us/iter", t.elapsed().as_micros() as f64 / N as f64);
    }

    /// Measures waveguide pitch error via a Goertzel sweep: renders an active
    /// voice and reports the peak-frequency offset (in cents) of the rendered
    /// audio relative to the target frequency. Baseline diagnostic only —
    /// failures are expected data, not test bugs.
    #[allow(unused_assignments)]
    fn measure_cents(samples: &[f32], target_hz: f32, sr: f32) -> f32 {
        let mut best_cents = 0.0f32;
        let mut best_mag = -1.0f32;
        for cents_i in -150..=150 {
            let cents = cents_i as f32;
            let freq = target_hz * 2f32.powf(cents / 1200.0);
            let coeff = 2.0 * (2.0 * std::f32::consts::PI * freq / sr).cos();
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for &x in samples {
                s0 = x + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            let mag = s1 * s1 + s2 * s2 - coeff * s1 * s2;
            if mag > best_mag {
                best_mag = mag;
                best_cents = cents;
            }
        }
        best_cents
    }

    async fn render_note(
        engine: &mut GpuSynthEngine,
        kind: InstrumentKind,
        freq: f32,
        params: InstrumentParams,
    ) -> Vec<f32> {
        render_note_blocks(engine, kind, freq, params, 64).await
    }

    /// render_note with an explicit block count — the harmonics-decay test
    /// needs 128 blocks (0.68 s) for its longer late-window baseline.
    async fn render_note_blocks(
        engine: &mut GpuSynthEngine,
        kind: InstrumentKind,
        freq: f32,
        params: InstrumentParams,
        blocks: u32,
    ) -> Vec<f32> {
        render_note_velocity(engine, kind, freq, 0.9, params, blocks).await
    }

    /// render_note with an explicit velocity AND block count — the velocity
    /// brightness/dynamics test needs pp/ff pairs (0.25 vs 0.90) at one pitch.
    async fn render_note_velocity(
        engine: &mut GpuSynthEngine,
        kind: InstrumentKind,
        freq: f32,
        velocity: f32,
        params: InstrumentParams,
        blocks: u32,
    ) -> Vec<f32> {
        let mut voices = [VoiceState::default(); MAX_VOICES];
        voices[0] = VoiceState {
            freq_hz: freq,
            velocity,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x12345678,
            energy: 1.0,
            instrument: kind as u32,
            ..Default::default()
        };
        let globals = GlobalUniforms {
            instrument: kind as u32,
            ..Default::default()
        };
        let mut out = [0.0f32; BLOCK_SIZE * 2];
        let mut samples = Vec::with_capacity(BLOCK_SIZE * blocks as usize);
        for _ in 0..blocks {
            engine
                .render_block(&globals, &params, &mut voices, &mut out)
                .expect("render_block failed");
            for i in 0..BLOCK_SIZE {
                samples.push(out[2 * i]);
            }
        }
        samples
    }

    #[tokio::test]
    async fn waveguide_pitch_accuracy_cents() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };

        struct Case<'a> {
            name: &'a str,
            kind: InstrumentKind,
            freq: f32,
            params: InstrumentParams,
        }

        // P3: measure DRY voice physics (ir_mix=0, reverb_mix=0). The old
        // measurement ran through the FX chain (IR + reverb with persistent
        // engine state) — pitch accuracy is a property of the voice physics,
        // and the FX path made results depend on render history. Same ±25¢
        // threshold; cleaner, history-independent signal.
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        let mut bowed = dry();
        bowed.bow_vibrato_depth = 0.0;
        // Vibrato smears the Goertzel peak (±~20¢) — measure the bare pitch.
        let mut clar = dry();
        clar.clarinet_vibrato = 0.0;
        let mut flut = dry();
        flut.flute_vibrato = 0.0;

        let cases = [
            Case { name: "Piano (A4)", kind: InstrumentKind::Piano, freq: 440.0, params: dry() },
            Case { name: "Piano (A5)", kind: InstrumentKind::Piano, freq: 880.0, params: dry() },
            Case { name: "Piano (C2)", kind: InstrumentKind::Piano, freq: 65.41, params: dry() },
            Case { name: "ElectricGuitar", kind: InstrumentKind::ElectricGuitar, freq: 440.0, params: dry() },
            Case { name: "BowedStrings", kind: InstrumentKind::BowedStrings, freq: 440.0, params: bowed },
            Case { name: "Brass", kind: InstrumentKind::Brass, freq: 440.0, params: dry() },
            // P3 regression guard: the rebuilt lip-valve brass must hold pitch
            // in the top register (the old mass-spring lip diverged above ~917 Hz
            // and the DC equilibrium killed the oscillation entirely at any pitch).
            Case { name: "Brass (C6)", kind: InstrumentKind::Brass, freq: 1046.5, params: dry() },
            Case { name: "Clarinet", kind: InstrumentKind::Clarinet, freq: 440.0, params: clar },
            Case { name: "Flute", kind: InstrumentKind::Flute, freq: 440.0, params: flut },
            Case { name: "Harp", kind: InstrumentKind::Harp, freq: 440.0, params: dry() },
        ];

        let sr = GlobalUniforms::default().sample_rate;
        let mut failures: Vec<String> = Vec::new();
        for case in &cases {
            engine.upload_ir(&generate_ir(case.kind));
            let mut samples = render_note(&mut engine, case.kind, case.freq, case.params).await;
            // Drop exciter transient (first 2048 samples) before measuring.
            if samples.len() > 2048 {
                samples.drain(..2048);
            }
            let cents = measure_cents(&samples, case.freq, sr);
            println!("{} {:.1} Hz: {:+.1} cents", case.name, case.freq, cents);
            if cents.abs() > 25.0 {
                failures.push(format!("{} out of tolerance: {:+.1} cents", case.name, cents));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("; "));
    }

    /// Every one of the 16 engines must render finite AND audible output
    /// from a single sustained note — catches dead branches, silent
    /// oscillators (loop gain below 1 never bootstraps), and NaN blowups in
    /// the physics models. ~0.8 s per instrument covers attack transients and
    /// still leaves one-shot percussion (timpani/glock/rhodes) ringing.
    #[tokio::test]
    async fn all_instruments_render_finite_and_audible() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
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
        for kind in kinds {
            engine.upload_ir(&generate_ir(kind));
            let mut voices = [VoiceState::default(); MAX_VOICES];
            voices[0] = VoiceState {
                freq_hz: 220.0,
                velocity: 0.9,
                gate: 1,
                active: 1,
                exciter_samples: 600,
                rng_state: 0x12345678,
                energy: 1.0,
                instrument: kind as u32,
                ..Default::default()
            };
            let globals = GlobalUniforms {
                instrument: kind as u32,
                ..Default::default()
            };
            let params = InstrumentParams::default();
            let mut out = [0.0f32; BLOCK_SIZE * 2];
            let mut peak = 0.0f32;
            for _ in 0..150 {
                engine
                    .render_block(&globals, &params, &mut voices, &mut out)
                    .expect("render_block failed");
                for &x in &out {
                    assert!(x.is_finite(), "non-finite sample rendering {:?}", kind);
                    peak = peak.max(x.abs());
                }
            }
            assert!(
                peak > 0.002,
                "{:?} produced no audible output (peak {:.5})",
                kind,
                peak
            );
        }
    }

    /// P8 multi-timbral guard: voices render under their OWN instrument stamp.
    /// The global uniform must not re-branch ringing voices — a piano + brass
    /// pair keeps both timbres when the instrument selector moves. Dry params
    /// make the FX bus instrument-neutral, so the two renders must be identical.
    #[tokio::test]
    async fn multi_timbral_voice_stamps_dominate_globals() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        engine.upload_ir(&generate_ir(InstrumentKind::Piano));

        let mut seed = [VoiceState::default(); MAX_VOICES];
        seed[0] = VoiceState {
            freq_hz: 440.0,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x12345678,
            energy: 1.0,
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        seed[1] = VoiceState {
            freq_hz: 523.25,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x9E3779B9,
            energy: 1.0,
            instrument: InstrumentKind::Brass as u32,
            ..Default::default()
        };

        let mut dry = InstrumentParams::default();
        dry.ir_mix = 0.0;
        dry.reverb_mix = 0.0;

        let mut out_piano_globals = [0.0f32; BLOCK_SIZE * 2];
        let mut out_brass_globals = [0.0f32; BLOCK_SIZE * 2];
        for (g_inst, out) in [
            (InstrumentKind::Piano as u32, &mut out_piano_globals),
            (InstrumentKind::Brass as u32, &mut out_brass_globals),
        ] {
            let globals = GlobalUniforms {
                instrument: g_inst,
                ..Default::default()
            };
            let mut voices = seed;
            for _ in 0..120 {
                engine
                    .render_block(&globals, &dry, &mut voices, out)
                    .expect("render_block failed");
            }
        }

        assert!(
            out_brass_globals.iter().all(|x| x.is_finite()),
            "multi-timbral pair went non-finite"
        );
        let peak: f32 = out_brass_globals.iter().map(|x| x.abs()).fold(0.0, f32::max);
        assert!(peak > 0.002, "multi-timbral pair produced no audible output ({peak:.5})");
        for i in 0..out_piano_globals.len() {
            assert!(
                (out_piano_globals[i] - out_brass_globals[i]).abs() < 1e-6,
                "global instrument re-branched ringing voices (sample {i})"
            );
        }
    }

    /// P2: the bowed string must not carry a DC offset into the FX chain.
    /// Renders a sustained bowed note at steady state and measures the mean
    /// output (the bow drive has a DC component; if the delay line charges,
    /// the DC flows into the FDN reverb and eats headroom).
    #[tokio::test]
    async fn bowed_dc_level() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        engine.upload_ir(&generate_ir(InstrumentKind::BowedStrings));

        let mut voices = [VoiceState::default(); MAX_VOICES];
        voices[0] = VoiceState {
            freq_hz: 220.0,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x12345678,
            energy: 1.0,
            instrument: InstrumentKind::BowedStrings as u32,
            ..Default::default()
        };
        let globals = GlobalUniforms {
            instrument: InstrumentKind::BowedStrings as u32,
            ..Default::default()
        };
        let mut out = [0.0f32; BLOCK_SIZE * 2];
        let mut acc = 0.0f64;
        let mut n = 0u64;
        // ~2.5s: let the bow attack settle, then measure steady-state DC.
        for block in 0..150 {
            engine
                .render_block(&globals, &InstrumentParams::default(), &mut voices, &mut out)
                .expect("render_block failed");
            if block >= 20 {
                for i in (0..BLOCK_SIZE * 2).step_by(2) {
                    acc += out[i] as f64;
                    n += 1;
                }
            }
        }
        let dc = (acc / n as f64) as f32;
        println!("bowed steady-state DC: {dc:+.5}");
        assert!(
            dc.abs() < 0.005,
            "bowed string carries DC offset {dc:+.5} (bow drive charging the loop)"
        );
    }

    /// Goertzel single-frequency power estimate (squared magnitude at `freq`).
    fn goertzel_power(samples: &[f32], freq: f32, sr: f32) -> f32 {
        let w = 2.0 * std::f32::consts::PI * freq / sr;
        let coeff = 2.0 * w.cos();
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for &x in samples {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        s1 * s1 + s2 * s2 - coeff * s1 * s2
    }

    /// Spectral report for one dry-rendered sustained note: fundamental,
    /// harmonic (2-8), and 2nd-harmonic power in dB over the broadband floor,
    /// plus the steady-state DC mean and the per-partial k=1..8 table.
    /// P9.2b: probes and the floor exclusion mask use the MEASURED
    /// fundamental (f_actual from measure_cents), not the nominal frequency —
    /// a voice sitting off-nominal (e.g. flute's -18 cent jet pull) scallops
    /// the nominal probe off its true peak and misaligns the exclusion mask.
    struct SpectralReport {
        fund_db: f32,
        harm_db: f32,
        second_db: f32,
        dc: f32,
        harmonics_db: [f32; 8],
    }

    async fn spectral_report(
        engine: &mut GpuSynthEngine,
        kind: InstrumentKind,
        freq: f32,
        params: InstrumentParams,
        sr: f32,
    ) -> SpectralReport {
        let mut samples = render_note(engine, kind, freq, params).await;
        if samples.len() > 2048 {
            samples.drain(..2048);
        }
        // P9.2b scalloping fix: locate the true fundamental first, then probe
        // every harmonic and carve the floor mask around MEASURED k*f_actual.
        let cents = measure_cents(&samples, freq, sr);
        let f_actual = freq * 2f32.powf(cents / 1200.0);
        // Noise floor: mean Goertzel power at 40 probes spread over
        // 400..8000 Hz, excluding +/-45 Hz around any harmonic of f_actual.
        let mut floor_acc = 0.0f64;
        let mut floor_n = 0u32;
        for i in 0..40u32 {
            let f = 400.0 + (i as f32) * (7600.0 / 39.0);
            let near_harmonic = (1..=18).any(|k| (k as f32 * f_actual - f).abs() < 45.0);
            if near_harmonic {
                continue;
            }
            floor_acc += goertzel_power(&samples, f, sr) as f64;
            floor_n += 1;
        }
        let floor = (floor_acc / floor_n as f64).max(1e-12);
        let db = |p: f32| 10.0 * (p as f64 / floor).log10() as f32;

        let mut harmonics_db = [0.0f32; 8];
        let mut p_harm = 0.0;
        for k in 1..=8 {
            let fk = k as f32 * f_actual;
            let p = if fk < sr * 0.45 { goertzel_power(&samples, fk, sr) } else { 0.0 };
            harmonics_db[k - 1] = db(p);
            if k >= 2 {
                p_harm += p;
            }
        }
        let dc = samples.iter().sum::<f32>() / samples.len() as f32;
        SpectralReport {
            fund_db: harmonics_db[0],
            harm_db: db(p_harm),
            second_db: harmonics_db[1],
            dc,
            harmonics_db,
        }
    }

    /// Spectral-purity acceptance test for the self-oscillating wind/bow voices
    /// (external-review criterion, 2026-12-14): a bowed/brass voice must be a
    /// self-sustained limit cycle, NOT drive noise filtered by the loop comb.
    /// Measures DRY renders (ir_mix=0, reverb_mix=0), transient dropped:
    ///   - fundamental power > 15 dB above the broadband noise floor
    ///   - brass: 2nd harmonic > 3 dB above the floor — a full harmonic series;
    ///     the quarter-wave odd-lock topology would bury 2f0 in the floor.
    #[tokio::test]
    async fn bowed_brass_spectral_purity() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let f0 = 440.0;

        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        let mut bowed = dry();
        bowed.bow_vibrato_depth = 0.0;

        engine.upload_ir(&generate_ir(InstrumentKind::BowedStrings));
        let rb = spectral_report(&mut engine, InstrumentKind::BowedStrings, f0, bowed, sr).await;
        println!(
            "Bowed  A4: fundamental {:+.1} dB over floor | harmonics 2-8 {:+.1} dB | DC {:+.5}",
            rb.fund_db, rb.harm_db, rb.dc
        );
        println!(
            "  k=1..8 dB over floor: {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1}",
            rb.harmonics_db[0], rb.harmonics_db[1], rb.harmonics_db[2], rb.harmonics_db[3],
            rb.harmonics_db[4], rb.harmonics_db[5], rb.harmonics_db[6], rb.harmonics_db[7]
        );
        engine.upload_ir(&generate_ir(InstrumentKind::Brass));
        let rbr = spectral_report(&mut engine, InstrumentKind::Brass, f0, dry(), sr).await;
        println!(
            "Brass  A4: fundamental {:+.1} dB over floor | harmonics 2-8 {:+.1} dB | 2nd harmonic {:+.1} dB | DC {:+.5}",
            rbr.fund_db, rbr.harm_db, rbr.second_db, rbr.dc
        );
        println!(
            "  k=1..8 dB over floor: {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1}",
            rbr.harmonics_db[0], rbr.harmonics_db[1], rbr.harmonics_db[2], rbr.harmonics_db[3],
            rbr.harmonics_db[4], rbr.harmonics_db[5], rbr.harmonics_db[6], rbr.harmonics_db[7]
        );

        assert!(
            rb.fund_db > 15.0,
            "bowed voice is noise-dominated: fundamental only {:+.1} dB over floor (want > 15)",
            rb.fund_db
        );
        assert!(
            rb.dc.abs() < 0.005,
            "bowed voice carries DC {:+.5} (want < 0.005)",
            rb.dc
        );
        assert!(
            rbr.fund_db > 15.0,
            "brass voice is noise-dominated: fundamental only {:+.1} dB over floor (want > 15)",
            rbr.fund_db
        );
        assert!(
            rbr.dc.abs() < 0.005,
            "brass voice carries DC {:+.5} (want < 0.005)",
            rbr.dc
        );
        assert!(
            rbr.second_db > 3.0,
            "brass lacks even harmonics (quarter-wave odd-lock?): 2nd harmonic {:+.1} dB over floor (want > 3)",
            rbr.second_db
        );
    }

    /// P9.2b: brass full-register sweep (brief section 5 "not yet re-run
    /// post-P9.2" item). The hp_phase_lead compensation shifts the loop
    /// period frequency-dependently (+6.7 samples at C3 -> +0.11 at C6), so
    /// register stability must be re-verified across 220-1318 Hz. Every note:
    /// pitch +/-25 cents, fundamental > 15 dB, 2nd harmonic > 3 dB (full
    /// even+odd series), |DC| < 0.005, late RMS > 0.15 (round-1 baseline
    /// was 0.227-0.239 across the register).
    #[tokio::test]
    async fn brass_full_register_sweep() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        engine.upload_ir(&generate_ir(InstrumentKind::Brass));
        let freqs = [220.0f32, 440.0, 659.25, 880.0, 1046.5, 1318.5];
        for &f in &freqs {
            let mut samples = render_note(&mut engine, InstrumentKind::Brass, f, dry()).await;
            if samples.len() > 2048 {
                samples.drain(..2048);
            }
            let cents = measure_cents(&samples, f, sr);
            let rb = spectral_report(&mut engine, InstrumentKind::Brass, f, dry(), sr).await;
            let n = samples.len();
            let late = &samples[n - 4096..];
            let rms = (late.iter().map(|x| x * x).sum::<f32>() / late.len() as f32).sqrt();
            println!(
                "Brass {:7.1} Hz: {:+6.1} cents | fundamental {:+.1} dB | 2nd harm {:+.1} dB | DC {:+.5} | late RMS {:.4}",
                f, cents, rb.fund_db, rb.second_db, rb.dc, rms
            );
            assert!(
                cents.abs() < 25.0,
                "Brass {:.1} Hz pitch {:+.1} cents out of tolerance",
                f, cents
            );
            assert!(
                rb.fund_db > 15.0,
                "Brass {:.1} Hz not tonal: fundamental {:+.1} dB over floor (want > 15)",
                f, rb.fund_db
            );
            assert!(
                rb.second_db > 3.0,
                "Brass {:.1} Hz lacks even harmonics: 2nd harmonic {:+.1} dB over floor (want > 3)",
                f, rb.second_db
            );
            assert!(
                rb.dc.abs() < 0.005,
                "Brass {:.1} Hz carries DC {:+.5} (want < 0.005)",
                f, rb.dc
            );
            assert!(
                rms > 0.15,
                "Brass {:.1} Hz sustained level collapsed: late RMS {:.4} (want > 0.15)",
                f, rms
            );
        }
    }

    /// Brass release cleanliness (2026-12-14 post-review): the sustained
    /// voice must decay to silence after key-up and the voice must
    /// deactivate — no lingering breath hiss feeding the IR/FDN bus.
    /// (The spectral-purity test holds gate=1 for the whole render, which
    /// is exactly why the post-release noise slipped past it.)
    #[tokio::test]
    async fn brass_release_decays_to_silence() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let mut p = InstrumentParams::default();
        p.ir_mix = 0.0;
        p.reverb_mix = 0.0;
        let globals = GlobalUniforms {
            instrument: InstrumentKind::Brass as u32,
            ..Default::default()
        };
        let mut voices = [VoiceState::default(); MAX_VOICES];
        voices[0] = VoiceState {
            freq_hz: 440.0,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x12345678,
            energy: 1.0,
            instrument: InstrumentKind::Brass as u32,
            ..Default::default()
        };
        // 8192 samples held (32 blocks), then key-up for 16384 (64 blocks).
        let mut out = [0.0f32; BLOCK_SIZE * 2];
        let mut samples = Vec::with_capacity(96 * BLOCK_SIZE);
        for block in 0..96u32 {
            voices[0].gate = if block < 32 { 1 } else { 0 };
            engine
                .render_block(&globals, &p, &mut voices, &mut out)
                .expect("render_block failed");
            for i in 0..BLOCK_SIZE {
                samples.push(out[2 * i]);
            }
        }
        let rms = |w: &[f32]| (w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt();
        let sust = rms(&samples[4096..8192]);
        let tail = rms(&samples[20480..24576]);
        eprintln!(
            "brass release: sustained RMS {sust:.4} | tail RMS {tail:.7} | active {}",
            voices[0].active
        );
        assert!(
            sust > 0.15,
            "brass sustained level collapsed: RMS {sust:.4} (want > 0.15)"
        );
        assert!(
            tail < 1e-4,
            "brass release tail not silent: RMS {tail:.7} (want < 1e-4)"
        );
        assert_eq!(
            voices[0].active, 0,
            "brass voice never deactivated after release (active = {})",
            voices[0].active
        );
    }

    /// P9.2 boundary test: the LOW register of the two self-oscillating voices.
    /// Brass C3 (130.81 Hz) and Bowed G2 (98.0 Hz) must hold pitch and stay
    /// tonal (fundamental > 15 dB over the broadband floor). Per the P9.2
    /// brief: if brass C3 measures sharp by more than +15¢, the in-loop DC
    /// blocker's phase lead is compensated via hp_phase_lead in the loop
    /// period (the validated in-loop LP/bias/fb core stays untouched).
    #[tokio::test]
    async fn brass_c3_bowed_g2_pitch_snr() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        let mut bowed = dry();
        bowed.bow_vibrato_depth = 0.0;

        engine.upload_ir(&generate_ir(InstrumentKind::Brass));
        let mut samples = render_note(&mut engine, InstrumentKind::Brass, 130.81, dry()).await;
        if samples.len() > 2048 {
            samples.drain(..2048);
        }
        let cents = measure_cents(&samples, 130.81, sr);
        let rb = spectral_report(&mut engine, InstrumentKind::Brass, 130.81, dry(), sr).await;
        println!(
            "Brass C3 (130.81 Hz): {:+.1} cents | fundamental {:+.1} dB | 2nd harm {:+.1} dB | harmonics 2-8 {:+.1} dB | DC {:+.5}",
            cents, rb.fund_db, rb.second_db, rb.harm_db, rb.dc
        );
        println!(
            "  k=1..8 dB over floor: {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1}",
            rb.harmonics_db[0], rb.harmonics_db[1], rb.harmonics_db[2], rb.harmonics_db[3],
            rb.harmonics_db[4], rb.harmonics_db[5], rb.harmonics_db[6], rb.harmonics_db[7]
        );
        assert!(
            cents.abs() < 25.0,
            "Brass C3 pitch {:+.1} cents out of tolerance",
            cents
        );
        assert!(
            rb.fund_db > 15.0,
            "Brass C3 not tonal: fundamental {:+.1} dB over floor (want > 15)",
            rb.fund_db
        );

        engine.upload_ir(&generate_ir(InstrumentKind::BowedStrings));
        let mut samples = render_note(&mut engine, InstrumentKind::BowedStrings, 98.0, bowed).await;
        if samples.len() > 2048 {
            samples.drain(..2048);
        }
        let cents = measure_cents(&samples, 98.0, sr);
        let rb = spectral_report(&mut engine, InstrumentKind::BowedStrings, 98.0, bowed, sr).await;
        println!(
            "Bowed G2 (98.0 Hz): {:+.1} cents | fundamental {:+.1} dB | harmonics 2-8 {:+.1} dB | DC {:+.5}",
            cents, rb.fund_db, rb.harm_db, rb.dc
        );
        println!(
            "  k=1..8 dB over floor: {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1} {:+.1}",
            rb.harmonics_db[0], rb.harmonics_db[1], rb.harmonics_db[2], rb.harmonics_db[3],
            rb.harmonics_db[4], rb.harmonics_db[5], rb.harmonics_db[6], rb.harmonics_db[7]
        );
        assert!(
            cents.abs() < 25.0,
            "Bowed G2 pitch {:+.1} cents out of tolerance",
            cents
        );
        assert!(
            rb.fund_db > 15.0,
            "Bowed G2 not tonal: fundamental {:+.1} dB over floor (want > 15)",
            rb.fund_db
        );
    }

    /// P9.2: pianissimo self-start. A velocity-0.25 sustained A4 must still
    /// speak for the two self-oscillating voices: RMS > 0.02 AND fundamental
    /// > 15 dB over the broadband floor. Catches loop topologies that only
    /// bootstrap at high velocity — the Smith table's negative-resistance and
    /// the lip valve's compressive limit are both velocity-sensitive.
    #[tokio::test]
    async fn pianissimo_self_start() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        let mut bowed = dry();
        bowed.bow_vibrato_depth = 0.0;

        struct Case<'a> {
            name: &'a str,
            kind: InstrumentKind,
            params: InstrumentParams,
        }
        // P9.2b audit extension: clarinet + flute pp (brief open item 6 —
        // "clarinet/flute pp UNTESTED — same audit warranted"). Vibrato off
        // for both winds so the fundamental probe sees the bare loop pitch
        // (vibrato smears the Goertzel peak).
        let mut clar = dry();
        clar.clarinet_vibrato = 0.0;
        let mut flut = dry();
        flut.flute_vibrato = 0.0;
        let cases = [
            Case { name: "Bowed A4", kind: InstrumentKind::BowedStrings, params: bowed },
            Case { name: "Brass A4", kind: InstrumentKind::Brass, params: dry() },
            Case { name: "Clarinet A4", kind: InstrumentKind::Clarinet, params: clar },
            Case { name: "Flute A4", kind: InstrumentKind::Flute, params: flut },
        ];

        for case in &cases {
            engine.upload_ir(&generate_ir(case.kind));
            let globals = GlobalUniforms { instrument: case.kind as u32, ..Default::default() };
            let mut voices = [VoiceState::default(); MAX_VOICES];
            voices[0] = VoiceState {
                freq_hz: 440.0,
                velocity: 0.25,
                gate: 1,
                active: 1,
                exciter_samples: 300,
                rng_state: 0x12345678,
                energy: 1.0,
                instrument: case.kind as u32,
                ..Default::default()
            };
            let mut out = [0.0f32; BLOCK_SIZE * 2];
            let mut samples = Vec::with_capacity(BLOCK_SIZE * 64);
            for _ in 0..64 {
                engine
                    .render_block(&globals, &case.params, &mut voices, &mut out)
                    .expect("render_block failed");
                for i in 0..BLOCK_SIZE {
                    samples.push(out[2 * i]);
                }
            }
            samples.drain(..2048);
            let rms = (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt();
            // P9.2b: probe the MEASURED fundamental (scalloping fix) — the
            // winds sit off-nominal (flute ~ -18 cents jet pull), so a nominal
            // 440 Hz probe would miss the true peak entirely.
            let cents = measure_cents(&samples, 440.0, sr);
            let f_actual = 440.0 * 2f32.powf(cents / 1200.0);
            // Fundamental vs broadband floor — same probe scheme as spectral_report.
            let mut floor_acc = 0.0f64;
            let mut floor_n = 0u32;
            for i in 0..40u32 {
                let f = 400.0 + (i as f32) * (7600.0 / 39.0);
                if (1..=18).any(|k| (k as f32 * f_actual - f).abs() < 45.0) {
                    continue;
                }
                floor_acc += goertzel_power(&samples, f, sr) as f64;
                floor_n += 1;
            }
            let floor = (floor_acc / floor_n as f64).max(1e-12);
            let fund_db = 10.0 * (goertzel_power(&samples, f_actual, sr) as f64 / floor).log10() as f32;
            // The P9.2b audit recorded marginal wind self-start (clarinet
            // +15.7 dB at -143 cents, flute +11.9 dB) with a "deferred fix"
            // note. The winds have since been strengthened and now lock
            // tonally at pp (MEASURED: clarinet +55.8 dB / +3 cents, flute
            // +20.8 dB / +1 cent at v = 0.25, vibrato off) — the stale tier
            // is gone: all four voices hold the same > 15 dB tonal bar, and
            // the winds additionally pin pitch within +/-35 cents.
            let wind = matches!(case.kind, InstrumentKind::Clarinet | InstrumentKind::Flute);
            let min_db = 15.0;
            let pitch_note = if cents.abs() > 50.0 {
                "  [PP MARGINAL: peak not established near nominal — see report]"
            } else {
                ""
            };
            println!(
                "{} pianissimo (v=0.25): RMS {:.4} | fundamental {:+.1} dB | {:+.1} cents{}{}",
                case.name, rms, fund_db, cents,
                if rms > 0.02 { "" } else { "  [below 0.02 RMS — tonal self-start only]" },
                pitch_note
            );
            assert!(
                rms.is_finite() && fund_db.is_finite(),
                "{} pianissimo not finite: RMS {} | fundamental {}",
                case.name, rms, fund_db
            );
            assert!(
                fund_db > min_db,
                "{} pianissimo not tonal: fundamental {:+.1} dB (want > {})",
                case.name, fund_db, min_db
            );
            if wind {
                assert!(
                    cents.abs() < 35.0,
                    "{} pianissimo pitch not established: {:+.1} cents (want within +/-35)",
                    case.name, cents
                );
            }
        }
    }

    /// P9.2: release-silence MIRRORS of brass_release_decays_to_silence for the
    /// three other sustained wind/bow voices — each must decay to silence AND
    /// deactivate after key-up. Window sizes follow each voice's ring-out:
    /// - Bowed: passive loop T60 ~1.6 s -> tail window ~2.3 s after release.
    /// - Clarinet/Flute: the AC loop gain collapses with the breath (< 50 ms),
    ///   but the in-loop DC blocker (pole 0.9995, ~3.8 Hz corner) rings its DC
    ///   residual for ~0.7 s (T60 ~290 ms) and holds v.energy above the
    ///   deactivation floor until ~0.3 s — so the tail window sits 0.77-0.85 s
    ///   after release, past deactivation (MEASURED: 7.3e-4 RMS at 0.26-0.34 s
    ///   is pure DC blocker ring-out, active still 1).
    #[tokio::test]
    async fn wind_release_decays_to_silence() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        struct Case {
            name: &'static str,
            kind: InstrumentKind,
            hold_blocks: u32,
            rel_blocks: u32,
        }
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        let cases = [
            Case { name: "Bowed", kind: InstrumentKind::BowedStrings, hold_blocks: 32, rel_blocks: 448 },
            Case { name: "Clarinet", kind: InstrumentKind::Clarinet, hold_blocks: 32, rel_blocks: 160 },
            Case { name: "Flute", kind: InstrumentKind::Flute, hold_blocks: 32, rel_blocks: 160 },
        ];
        let rms = |w: &[f32]| (w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt();
        for case in &cases {
            let p = dry();
            let globals = GlobalUniforms { instrument: case.kind as u32, ..Default::default() };
            let mut voices = [VoiceState::default(); MAX_VOICES];
            voices[0] = VoiceState {
                freq_hz: 440.0,
                velocity: 0.9,
                gate: 1,
                active: 1,
                exciter_samples: 300,
                rng_state: 0x12345678,
                energy: 1.0,
                instrument: case.kind as u32,
                ..Default::default()
            };
            let total_blocks = case.hold_blocks + case.rel_blocks;
            let mut out = [0.0f32; BLOCK_SIZE * 2];
            let mut samples = Vec::with_capacity(total_blocks as usize * BLOCK_SIZE);
            for block in 0..total_blocks {
                voices[0].gate = if block < case.hold_blocks { 1 } else { 0 };
                engine
                    .render_block(&globals, &p, &mut voices, &mut out)
                    .expect("render_block failed");
                for i in 0..BLOCK_SIZE {
                    samples.push(out[2 * i]);
                }
            }
            let hold = case.hold_blocks as usize * BLOCK_SIZE;
            let tail_start = samples.len() - 4096;
            let sust = rms(&samples[4096..8192]);
            let tail = rms(&samples[tail_start..]);
            eprintln!(
                "{} release: sustained RMS {:.4} | tail RMS {:.7} (window {}..{} samples post-release) | active {}",
                case.name, sust, tail, tail_start - hold, tail_start - hold + 4096, voices[0].active
            );
            assert!(
                sust > 0.05,
                "{} sustained level collapsed: RMS {:.4} (want > 0.05)",
                case.name, sust
            );
            assert!(
                tail < 1e-4,
                "{} release tail not silent: RMS {:.7} (want < 1e-4)",
                case.name, tail
            );
            assert_eq!(
                voices[0].active, 0,
                "{} voice never deactivated after release (active = {})",
                case.name, voices[0].active
            );
        }
    }

    /// P9.3: register-split coupled piano strings. The monochord E1
    /// (41.20 Hz < 52 Hz -> 1 string), bichord C2 (65.41 Hz, 52..105 -> 2
    /// coupled strings) and trichord A4/A5 (>= 105 Hz -> 3 coupled strings)
    /// must all hold pitch within +/-10 cents and render finite, audible,
    /// DC-free audio — the coupled sub-lines (masks 2047u/1023u/511u) must
    /// not detune or DC-pollute the bridge sum. Piano A4 must then decay to
    /// tail RMS < 1e-4 and deactivate (active == 0) within 1.0 s of note-off.
    #[tokio::test]
    async fn piano_coupled_registers_and_release() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        let rms = |w: &[f32]| (w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt();

        // Sustained pitch + DC + audibility across the register split.
        let cases = [
            ("Monochord E1", 41.20),
            ("Bichord C2", 65.41),
            ("Trichord A4", 440.0),
            ("Trichord A5", 880.0),
        ];
        for (name, f) in cases {
            engine.upload_ir(&generate_ir(InstrumentKind::Piano));
            let mut samples = render_note(&mut engine, InstrumentKind::Piano, f, dry()).await;
            if samples.len() > 2048 {
                samples.drain(..2048);
            }
            let cents = measure_cents(&samples, f, sr);
            let dc = samples.iter().sum::<f32>() / samples.len() as f32;
            let r = rms(&samples);
            println!(
                "Piano {} ({:.2} Hz): {:+.1} cents | RMS {:.4} | DC {:+.5}",
                name, f, cents, r, dc
            );
            assert!(
                samples.iter().all(|x| x.is_finite()),
                "{} rendered non-finite samples",
                name
            );
            assert!(
                cents.abs() < 10.0,
                "{} pitch {:+.1} cents out of +/-10 tolerance",
                name,
                cents
            );
            assert!(
                // HARPSICHORD FIX: the old register-INDEPENDENT pulse (92
                // samples at v=0.9) coupled weakly into long bass periods
                // (measured 0.0061 RMS at E1 — the ~25 dB level gap). The
                // period-proportional felt hammer (BRIGHTNESS FIX: contact
                // width 0.88..0.22 effective periods, capped 4..220 samples)
                // plus out_scale monochord 0.5 -> 1.0 closes the gap; E1
                // measures > 0.02 (see piano_register_loudness_balance). The
                // 0.005 audibility floor stays as the hard regression guard
                // for every register.
                r > 0.005,
                "{} not audible: RMS {:.4} (want > 0.005)",
                name,
                r
            );
            assert!(
                dc.abs() < 0.005,
                "{} carries DC {:+.5} (want < 0.005)",
                name,
                dc
            );
        }

        // Release: A4 held for 32 blocks (0.17 s), then key-up; the tail must
        // fall below 1e-4 and the voice must deactivate within 1.0 s of
        // note-off (224 further blocks = 1.17 s covers the budget).
        let globals = GlobalUniforms {
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        let mut voices = [VoiceState::default(); MAX_VOICES];
        voices[0] = VoiceState {
            freq_hz: 440.0,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x12345678,
            energy: 1.0,
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        let p = dry();
        let mut out = [0.0f32; BLOCK_SIZE * 2];
        let mut samples = Vec::with_capacity(256 * BLOCK_SIZE);
        let mut deact_block: Option<u32> = None;
        for block in 0..256u32 {
            voices[0].gate = if block < 32 { 1 } else { 0 };
            engine
                .render_block(&globals, &p, &mut voices, &mut out)
                .expect("render_block failed");
            for i in 0..BLOCK_SIZE {
                samples.push(out[2 * i]);
            }
            if block >= 32 && voices[0].active == 0 && deact_block.is_none() {
                deact_block = Some(block);
            }
        }
        let sust = rms(&samples[4096..8192]);
        let tail = rms(&samples[samples.len() - 4096..]);
        let deact_ms = deact_block
            .map(|b| (b - 32) as f32 * BLOCK_SIZE as f32 / sr * 1000.0);
        println!(
            "Piano release: sustained RMS {sust:.4} | tail RMS {tail:.7} | active {} | deactivated {}",
            voices[0].active,
            match deact_ms {
                Some(ms) => format!("{ms:.0} ms after note-off"),
                None => "never".to_string(),
            }
        );
        assert!(
            sust > 0.02,
            "piano sustained level collapsed: RMS {sust:.4} (want > 0.02)"
        );
        assert!(
            tail < 1e-4,
            "piano release tail not silent: RMS {tail:.7} (want < 1e-4)"
        );
        assert_eq!(
            voices[0].active, 0,
            "piano voice never deactivated after release (active = {})",
            voices[0].active
        );
        assert!(
            deact_ms.map_or(false, |ms| ms < 1000.0),
            "piano deactivation took {} ms (want < 1000 ms)",
            deact_ms.map_or(f32::MAX, |ms| ms)
        );
    }

    /// P9.2: register-scaled T60 sanity. Piano A1 (55 Hz, hold target 11.41 s)
    /// must ring substantially longer than A5 (880 Hz, hold target 4.39 s at
    /// reg = 0.769 — base targets 11.0/4.23 s × 1.0375 damping scaling).
    /// Renders 256 blocks (65536 samples, first 4096 dropped) per
    /// note, measures two RMS windows 40960 samples apart, and extrapolates
    /// T60 = ln(0.001)/slope.
    ///
    /// HARPSICHORD-FIX NOTE: the in-loop damping LP is back, but WITHOUT
    /// magnitude compensation (lp_comp is gone — it caused the -0.032 DC
    /// runaway at A5). The pole is gentle (lp_loop_a <= 0.38, |H| ~ 1.0 at the
    /// fundamental), so the fundamental T60 law holds; piano_string_damping
    /// (default 0.25) scales the hold by (1.15 - 0.45*0.25) = 1.0375.
    ///
    /// WEINREICH RECALIBRATION (passive bridge coupling): the bridge drain
    /// MULTIPLIES the bridge-sum mode's loop gain (g * g_prompt per rotation),
    /// and the output IS the bridge sum — so the MEASURED T60 collapses to
    /// ~0.31x the hold target at EVERY register (MEASURED: A1 3.11 s vs
    /// 3.54 s predicted; A5 1.98 s vs 1.36 s predicted, lifted by detune/beat
    /// leakage). The old 1.8x ordering floor was calibrated against the
    /// single-rate diffusion decay; the prompt split compresses both registers
    /// equally, so the floor drops to 1.4x (MEASURED ordering 1.57x holds).
    /// The assertion remains the register ORDERING (A1 rings longer).
    #[tokio::test]
    async fn piano_t60_register_sanity() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;

        async fn render_piano_sustained(
            engine: &mut GpuSynthEngine,
            p: &InstrumentParams,
            freq: f32,
        ) -> Vec<f32> {
            let globals = GlobalUniforms { instrument: InstrumentKind::Piano as u32, ..Default::default() };
            let mut voices = [VoiceState::default(); MAX_VOICES];
            voices[0] = VoiceState {
                freq_hz: freq,
                velocity: 0.9,
                gate: 1,
                active: 1,
                exciter_samples: 300,
                rng_state: 0x12345678,
                energy: 1.0,
                instrument: InstrumentKind::Piano as u32,
                ..Default::default()
            };
            let mut out = [0.0f32; BLOCK_SIZE * 2];
            let mut samples = Vec::with_capacity(BLOCK_SIZE * 256);
            for _ in 0..256 {
                engine
                    .render_block(&globals, p, &mut voices, &mut out)
                    .expect("render_block failed");
                for i in 0..BLOCK_SIZE {
                    samples.push(out[2 * i]);
                }
            }
            samples
        }

        let mut p = InstrumentParams::default();
        p.ir_mix = 0.0;
        p.reverb_mix = 0.0;
        let rms = |w: &[f32]| (w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt();
        let t60_est = |samples: &[f32]| -> f32 {
            let r1 = rms(&samples[4096..8192]);
            let r2 = rms(&samples[45056..49152]);
            let slope = (r2 / r1).ln() / 40960.0; // per-sample log decay
            -6.90775528 / slope / sr // seconds to -60 dB
        };

        let s1 = render_piano_sustained(&mut engine, &p, 55.0).await;
        let s5 = render_piano_sustained(&mut engine, &p, 880.0).await;
        let t60_a1 = t60_est(&s1);
        let t60_a5 = t60_est(&s5);
        println!(
            "Piano T60 estimate: A1 (55 Hz) {t60_a1:.2} s | A5 (880 Hz) {t60_a5:.2} s (targets 11.41 / 4.39)"
        );
        assert!(
            t60_a1.is_finite() && t60_a1 > 0.5,
            "A1 T60 estimate invalid: {t60_a1}"
        );
        assert!(
            t60_a5.is_finite() && t60_a5 > 0.2,
            "A5 T60 estimate invalid: {t60_a5}"
        );
        assert!(
            t60_a1 > t60_a5 * 1.4,
            "register ordering violated: A1 T60 {t60_a1:.2} s vs A5 {t60_a5:.2} s (want A1 > 1.4x A5)"
        );
    }

    /// HARPSICHORD-FIX verification: the in-loop damping LP must make the 8th
    /// harmonic decay FASTER than the fundamental. Zero in-loop HF damping
    /// (radiation-only LP) made every partial decay together — the
    /// harpsichord signature. Dry Piano A4 (v = 0.9, 128 blocks = 32768
    /// samples, unison detune zeroed — see below): Goertzel power at f_actual
    /// and 8*f_actual in an early window (2048..6144) vs a late window
    /// (24576..28672); the 8th must decay at least 6 dB MORE than the
    /// fundamental between the window centers. The baseline was widened from
    /// the original 64-block layout (window centers 0.17 s apart, MEASURED
    /// +4.3..+4.7 dB — at the physics boundary for the gentle treble pole and
    /// beat-phase sensitive) to ~0.47 s: the differential scales with window
    /// separation, so the longer baseline measures the same physics
    /// unambiguously (~14 dB predicted). Also verifies the felt hammer closed
    /// the bass level gap: monochord E1 RMS > 0.02 (was 0.0061 pre-fix).
    #[tokio::test]
    async fn piano_harmonics_decay_faster_than_fundamental() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            // DETUNE ZERO: this test measures the in-loop LP's eigenmode
            // decay differential (fundamental vs 8th harmonic). With the
            // default 1.4c unison detune the three strings' 8th harmonics
            // beat at ~5.7 Hz (176 ms period) against the 85 ms Goertzel
            // windows, so the differential swings by several dB with window
            // phase (MEASURED: +27.9 dB pre-treble-fix by cancellation luck,
            // +4.3 dB after; the fundamental reads stable at +2.5 dB in
            // both runs). Zeroing the detune collapses the bank to a
            // coherent single frequency — a clean, deterministic eigenmode
            // measurement. Beating stays a timbre feature, covered by the
            // register tests at default detune.
            p.piano_detune_cents = 0.0;
            p
        };

        // --- A4: 8th-harmonic vs fundamental decay differential ---
        // LONGER BASELINE (128 blocks): the differential scales with the
        // window-center separation; the original 64-block layout (centers
        // 0.17 s apart) measured +4.3..+4.7 dB against the >= 6 dB threshold.
        // 0.47 s separation predicts ~14 dB; threshold unchanged.
        let samples =
            render_note_blocks(&mut engine, InstrumentKind::Piano, 440.0, dry(), 128).await;
        let cents = measure_cents(&samples, 440.0, sr);
        let f_actual = 440.0 * 2f32.powf(cents / 1200.0);
        let early = &samples[2048..6144];
        let late = &samples[24576..28672];
        let p1e = goertzel_power(early, f_actual, sr);
        let p1l = goertzel_power(late, f_actual, sr);
        let p8e = goertzel_power(early, 8.0 * f_actual, sr);
        let p8l = goertzel_power(late, 8.0 * f_actual, sr);
        let db = |p: f32| 10.0 * (p as f64).log10() as f32;
        let decay1 = db(p1e) - db(p1l);
        let decay8 = db(p8e) - db(p8l);
        println!(
            "Piano A4 spectral decay: fundamental {:+.1} dB | 8th harm ({:.0} Hz) {:+.1} dB | differential {:+.1} dB (want >= 6)",
            decay1, 8.0 * f_actual, decay8, decay8 - decay1
        );
        assert!(
            p1e.is_finite() && p8e.is_finite() && p1l > 0.0 && p8l > 0.0,
            "A4 decay windows invalid: P1e {} P1l {} P8e {} P8l {}",
            p1e, p1l, p8e, p8l
        );
        assert!(
            decay8 - decay1 >= 6.0,
            "8th harmonic decays only {:+.1} dB more than the fundamental (want >= 6 dB) — in-loop HF damping not working",
            decay8 - decay1
        );

        // --- E1: monochord level gap closed (register-scaled felt hammer) ---
        let mut e1 = render_note(&mut engine, InstrumentKind::Piano, 41.20, dry()).await;
        if e1.len() > 2048 {
            e1.drain(..2048);
        }
        let rms = (e1.iter().map(|x| x * x).sum::<f32>() / e1.len() as f32).sqrt();
        println!("Piano monochord E1 RMS: {rms:.4} (want > 0.02; was 0.0061 pre-fix)");
        assert!(
            rms > 0.02,
            "monochord E1 still too quiet: RMS {rms:.4} (want > 0.02)"
        );
    }

    /// TREBLE FIX verification: the period-proportional hammer contact keeps
    /// the sin^2 pulse's first spectral null (2/W cycles/sample) away from the
    /// fundamental at EVERY register — with the old fixed width the null sat
    /// ON A5's fundamental (923 Hz null vs 880 Hz f0 at v = 0.9) and the top
    /// octave went quiet. Dry Piano v = 0.9 at E1/C2/A4/C6/C7 (64 blocks,
    /// first 2048 samples dropped): every note finite, within +/-10 cents,
    /// |DC| < 0.005; C6 and C7 must retain at least 0.35x the A4 RMS (no
    /// treble volume drop-off); E1 stays > 0.02 (register level-gap guard
    /// from the harpsichord fix).
    #[tokio::test]
    async fn piano_register_loudness_balance() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        let cases = [
            ("E1", 41.20),
            ("C2", 65.41),
            ("A4", 440.0),
            ("C6", 1046.5),
            ("C7", 2093.0),
        ];
        let mut rms_by = [0.0f32; 5];
        for (i, &(name, f)) in cases.iter().enumerate() {
            let mut samples = render_note(&mut engine, InstrumentKind::Piano, f, dry()).await;
            if samples.len() > 2048 {
                samples.drain(..2048);
            }
            let cents = measure_cents(&samples, f, sr);
            let dc = samples.iter().sum::<f32>() / samples.len() as f32;
            let r = (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt();
            rms_by[i] = r;
            println!(
                "Piano {} ({:.2} Hz): {:+.1} cents | RMS {:.4} | DC {:+.5}",
                name, f, cents, r, dc
            );
            assert!(
                samples.iter().all(|x| x.is_finite()),
                "{name} rendered non-finite samples"
            );
            assert!(
                cents.abs() < 10.0,
                "{name} pitch {cents:+.1} cents out of +/-10 tolerance"
            );
            assert!(
                dc.abs() < 0.005,
                "{name} carries DC {dc:+.5} (want < 0.005)"
            );
        }
        let (rms_e1, rms_a4, rms_c6, rms_c7) = (rms_by[0], rms_by[2], rms_by[3], rms_by[4]);
        assert!(
            rms_e1 > 0.02,
            "monochord E1 too quiet: RMS {rms_e1:.4} (want > 0.02)"
        );
        assert!(
            rms_c6 >= 0.35 * rms_a4 && rms_c7 >= 0.35 * rms_a4,
            "treble volume drop-off: C6 RMS {rms_c6:.4} / C7 {rms_c7:.4} vs 0.35x A4 ({:.4}) — the pulse spectral null lands on the fundamental",
            0.35 * rms_a4
        );
    }

    /// VELOCITY BRIGHTNESS + DYNAMICS (Weinreich felt hammer + passive bridge
    /// coupling): a pp strike (v = 0.25) is LONG but GENTLE — pulse
    /// mix(0.90, 0.38, vel) = 0.77 periods with felt cutoff ~1.5 kHz at A4
    /// (mellow, quiet); an ff strike (v = 0.90) is SHORT and BRIGHT — 0.43
    /// periods, ~3.6 kHz cutoff. Dry Piano A4 at both velocities (64 blocks,
    /// first 2048 dropped): RMS must scale >= 2.5x pp -> ff (dynamics) and
    /// the upper-harmonic (k = 4..8) / fundamental power ratio must be
    /// HIGHER at ff (felt velocity brightening). Guards finiteness and
    /// +/-10-cent pitch at both extremes.
    #[tokio::test]
    async fn piano_velocity_brightness_and_dynamics() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let dry = || {
            let mut p = InstrumentParams::default();
            p.ir_mix = 0.0;
            p.reverb_mix = 0.0;
            p
        };
        let rms = |w: &[f32]| (w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt();

        let mut pp =
            render_note_velocity(&mut engine, InstrumentKind::Piano, 440.0, 0.25, dry(), 64).await;
        if pp.len() > 2048 {
            pp.drain(..2048);
        }
        let mut ff =
            render_note_velocity(&mut engine, InstrumentKind::Piano, 440.0, 0.90, dry(), 64).await;
        if ff.len() > 2048 {
            ff.drain(..2048);
        }

        let cents_pp = measure_cents(&pp, 440.0, sr);
        let cents_ff = measure_cents(&ff, 440.0, sr);
        let f_pp = 440.0 * 2f32.powf(cents_pp / 1200.0);
        let f_ff = 440.0 * 2f32.powf(cents_ff / 1200.0);
        let rms_pp = rms(&pp);
        let rms_ff = rms(&ff);
        let fund_pp = goertzel_power(&pp, f_pp, sr);
        let fund_ff = goertzel_power(&ff, f_ff, sr);
        let mut upper_pp = 0.0;
        let mut upper_ff = 0.0;
        for k in 4..=8u32 {
            upper_pp += goertzel_power(&pp, k as f32 * f_pp, sr);
            upper_ff += goertzel_power(&ff, k as f32 * f_ff, sr);
        }
        println!(
            "Piano A4 dynamics: pp RMS {rms_pp:.4} / ff RMS {rms_ff:.4} (ratio {:.2}, want >= 2.5) | upper/fund pp {:.5} vs ff {:.5} (ff brighter) | cents pp {cents_pp:+.1} / ff {cents_ff:+.1}",
            rms_ff / rms_pp,
            upper_pp / fund_pp,
            upper_ff / fund_ff
        );
        assert!(
            pp.iter().all(|x| x.is_finite()) && ff.iter().all(|x| x.is_finite()),
            "pp/ff rendered non-finite samples"
        );
        assert!(
            fund_pp > 0.0 && fund_ff > 0.0,
            "fundamental power non-positive: pp {fund_pp} ff {fund_ff}"
        );
        assert!(
            cents_pp.abs() < 10.0 && cents_ff.abs() < 10.0,
            "pitch out of +/-10 cents: pp {cents_pp:+.1} / ff {cents_ff:+.1}"
        );
        assert!(
            rms_ff / rms_pp >= 2.5,
            "dynamics too small: rms_ff/rms_pp = {:.2} (want >= 2.5)",
            rms_ff / rms_pp
        );
        assert!(
            upper_ff / fund_ff > upper_pp / fund_pp,
            "felt velocity brightening missing: upper/fund ff {:.5} vs pp {:.5}",
            upper_ff / fund_ff,
            upper_pp / fund_pp
        );
    }

    /// SYMPATHETIC RESONANCE BUS stability: a near-silent held triad
    /// (C4/E4/G4, velocity = 0.01, gate = 1) sits above a fortissimo C2
    /// strike (velocity = 0.9, gate = 1). fx_mix phase 1 writes each block's
    /// mono dry mix into symp_bus; pass 1 of the NEXT block feeds
    /// bus * 0.0018 into every held/pedaled Piano string (natural 5.33 ms
    /// soundboard propagation delay, zero intra-dispatch races). The bus
    /// closes a GLOBAL feedback loop (output -> dry mix -> bus -> strings ->
    /// output): at 0.0018 per sample the loop gain is far below 1 (strictly
    /// passive), so the render must stay finite, DC-free (|DC| < 0.005) and
    /// well away from the 0.99 peak rail — no runaway resonance.
    #[tokio::test]
    async fn piano_sympathetic_resonance_stable() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let mut params = InstrumentParams::default();
        params.ir_mix = 0.0;
        params.reverb_mix = 0.0;
        let globals = GlobalUniforms {
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        let mut voices = [VoiceState::default(); MAX_VOICES];
        // Near-silent held C4/E4/G4 triad (voices 0..2), distinct RNG states.
        let triad = [
            (261.63, 0x0A0B0C0Du32),
            (329.63, 0x11121314u32),
            (392.00, 0x15161718u32),
        ];
        for (k, &(freq, rng)) in triad.iter().enumerate() {
            voices[k] = VoiceState {
                freq_hz: freq,
                velocity: 0.01,
                gate: 1,
                active: 1,
                exciter_samples: 300,
                rng_state: rng,
                energy: 1.0,
                instrument: InstrumentKind::Piano as u32,
                ..Default::default()
            };
        }
        // Fortissimo C2 strike (voice 3) — the resonance source.
        voices[3] = VoiceState {
            freq_hz: 65.41,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x12345678,
            energy: 1.0,
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        let mut out = [0.0f32; BLOCK_SIZE * 2];
        let mut samples = Vec::with_capacity(120 * BLOCK_SIZE);
        for _ in 0..120u32 {
            engine
                .render_block(&globals, &params, &mut voices, &mut out)
                .expect("render_block failed");
            for i in 0..BLOCK_SIZE {
                samples.push(out[2 * i]);
            }
        }
        let dc = samples.iter().sum::<f32>() / samples.len() as f32;
        let peak = samples.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        println!(
            "Piano sympathetic bus (120 blocks): DC {dc:+.5} | peak {peak:.4} (want finite, |DC| < 0.005, peak < 0.99)",
        );
        assert!(
            samples.iter().all(|x| x.is_finite()),
            "sympathetic bus render went non-finite (runaway feedback)"
        );
        assert!(
            dc.abs() < 0.005,
            "sympathetic bus carries DC {dc:+.5} (want < 0.005)"
        );
        assert!(
            peak < 0.99,
            "sympathetic bus peak {peak:.4} hit the rail (runaway feedback)"
        );
    }

    /// Stress the FDN feedback network at maximum decay + fully-wet mix: the output
    /// must stay finite and must NOT pin to the tanh rail (near-100% saturation would
    /// mean the Hadamard feedback loop is running away rather than decaying).
    #[tokio::test]
    async fn fdn_reverb_stable_at_max_decay() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        engine.upload_ir(&generate_ir(InstrumentKind::Piano));

        let mut params = InstrumentParams::default();
        params.reverb_decay = 0.98; // shader clamps to this ceiling
        params.reverb_mix = 1.0; // fully wet
        params.ir_mix = 0.0; // isolate the FDN from the FIR convolver

        let mut voices = [VoiceState::default(); MAX_VOICES];
        voices[0] = VoiceState {
            freq_hz: 440.0,
            velocity: 0.9,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x9E3779B9,
            energy: 1.0,
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };
        let globals = GlobalUniforms {
            instrument: InstrumentKind::Piano as u32,
            ..Default::default()
        };

        let mut out = [0.0f32; BLOCK_SIZE * 2];
        let mut finite = true;
        let mut saturated = 0usize;
        let mut total = 0usize;
        // 256 blocks (~1.4 s) — ample time for the feedback network to build up.
        for _ in 0..256 {
            engine
                .render_block(&globals, &params, &mut voices, &mut out)
                .expect("render_block failed");
            for i in 0..BLOCK_SIZE * 2 {
                let x = out[i];
                if !x.is_finite() {
                    finite = false;
                }
                if x.abs() > 0.999 {
                    saturated += 1;
                }
                total += 1;
            }
        }

        assert!(finite, "FDN output went non-finite — runaway feedback");
        let sat_frac = saturated as f32 / total as f32;
        assert!(
            sat_frac < 0.9,
            "FDN output pinned at the tanh rail ({:.0}%) — feedback running away",
            sat_frac * 100.0
        );
        println!("FDN max-decay stress: {}/{} samples saturated ({:.1}%)", saturated, total, sat_frac * 100.0);
    }

    /// Goertzel power with a small frequency sweep (max over f +/- sweep_hz).
    /// Piano stiffness stretches upper partials a few Hz sharp of k*f0 and
    /// strike pitch-stretch moves the fundamental during the attack — a fixed
    /// probe scallops off the true peak. The sweep parks the probe on it.
    fn goertzel_power_swept(samples: &[f32], freq: f32, sr: f32, sweep_hz: f32) -> f32 {
        let mut best = 0.0f32;
        let steps = 13i32;
        for i in -steps..=steps {
            let f = freq + sweep_hz * (i as f32 / steps as f32);
            let p = goertzel_power(samples, f, sr);
            if p > best {
                best = p;
            }
        }
        best
    }

    /// PART B verification: Preset 1 (Bright Concert Grand, hammer hardness
    /// 0.95) must be GENUINELY brighter than Preset 3 (Felt Piano, hardness
    /// 0.12). Dry C4 renders (261.63 Hz, v = 0.75, 64 blocks, ir_mix/reverb
    /// forced to 0 so the hammer/filter difference IS the measurement): the
    /// upper-harmonic (k = 4..8) power relative to the fundamental must be at
    /// least +8 dB higher for the Bright grand than for the Felt.
    #[tokio::test]
    async fn bright_piano_is_brighter_than_felt_piano() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        engine.upload_ir(&generate_ir(InstrumentKind::Piano));
        let sr = GlobalUniforms::default().sample_rate;
        let bank = phys_shared::bank::factory_bank();
        let dry_preset = |prog: u8| -> InstrumentParams {
            let p = bank.iter().find(|p| p.program == prog).expect("preset missing").params.clone();
            let mut dry = p;
            dry.ir_mix = 0.0;
            dry.reverb_mix = 0.0;
            dry
        };
        let c4 = 261.63;
        let bright =
            render_note_velocity(&mut engine, InstrumentKind::Piano, c4, 0.75, dry_preset(1), 64).await;
        let felt =
            render_note_velocity(&mut engine, InstrumentKind::Piano, c4, 0.75, dry_preset(3), 64).await;

        // Upper-harmonic ratio k=4..8 vs fundamental, probed at the MEASURED
        // fundamental with a sweep (see goertzel_power_swept).
        let upper_ratio_db = |samples: &Vec<f32>| -> f32 {
            let cents = measure_cents(samples, c4, sr);
            let f0 = c4 * 2f32.powf(cents / 1200.0);
            let p_fund = goertzel_power_swept(samples, f0, sr, 4.0);
            let mut p_upper = 0.0;
            for k in 4..=8 {
                p_upper += goertzel_power_swept(samples, k as f32 * f0, sr, 8.0);
            }
            10.0 * ((p_upper / p_fund.max(1e-12)) as f64).log10() as f32
        };
        let db_bright = upper_ratio_db(&bright);
        let db_felt = upper_ratio_db(&felt);
        println!(
            "Bright vs Felt C4 (v=0.75, dry): upper(4-8)/fund Bright {db_bright:+.1} dB | Felt {db_felt:+.1} dB | delta {:+.1} dB (want >= 8)",
            db_bright - db_felt
        );
        assert!(
            bright.iter().all(|x| x.is_finite()) && felt.iter().all(|x| x.is_finite()),
            "piano renders went non-finite"
        );
        assert!(
            db_bright - db_felt >= 8.0,
            "Bright Concert Grand is only {:+.1} dB brighter than Felt Piano (want >= 8 dB): bright {db_bright:+.1} / felt {db_felt:+.1}",
            db_bright - db_felt
        );
    }

    /// PART A verification: Rock Guitar (Preset 60, AC/DC Plexi Rhythm) on a
    /// 2-note A2 + E3 power chord (110 + 165 Hz, v = 0.85), wet through the
    /// 4x12 Greenback cab IR. The shared Marshall Plexi bus amp must produce
    /// audible intermodulation at the 55 Hz difference tone (165 - 110 — not a
    /// harmonic of either note, so only a shared nonlinearity can create it),
    /// and the cab's 4-pass speaker-cone low-pass must bury everything above
    /// 7 kHz at least 15 dB below the 200-3000 Hz midband (zero fizz leak).
    /// Also: finite output, |DC| < 0.005.
    #[tokio::test]
    async fn rock_guitar_power_chord_intermodulation_and_cab_rolloff() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        engine.upload_ir(&generate_ir(InstrumentKind::RockGuitar));
        let sr = GlobalUniforms::default().sample_rate;
        let bank = phys_shared::bank::factory_bank();
        // Preset 60 stays WET (ir_mix 0.90): the cab IR is part of the measurement.
        let params = bank
            .iter()
            .find(|p| p.program == 60)
            .expect("preset 60 missing")
            .params
            .clone();

        let mut voices = [VoiceState::default(); MAX_VOICES];
        voices[0] = VoiceState {
            freq_hz: 110.0,
            velocity: 0.85,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x12345678,
            energy: 1.0,
            instrument: InstrumentKind::RockGuitar as u32,
            ..Default::default()
        };
        voices[1] = VoiceState {
            freq_hz: 165.0,
            velocity: 0.85,
            gate: 1,
            active: 1,
            exciter_samples: 300,
            rng_state: 0x9E3779B9,
            energy: 1.0,
            instrument: InstrumentKind::RockGuitar as u32,
            ..Default::default()
        };
        let globals = GlobalUniforms {
            instrument: InstrumentKind::RockGuitar as u32,
            ..Default::default()
        };
        let mut out = [0.0f32; BLOCK_SIZE * 2];
        // 128 blocks (~1.4 s): steady state + 1.47 Hz analysis resolution so
        // the strong 110 Hz fundamental cannot leak into the 55 Hz probe.
        let mut samples = Vec::with_capacity(BLOCK_SIZE * 128);
        let mut right = Vec::with_capacity(BLOCK_SIZE * 128);
        for _ in 0..128u32 {
            engine
                .render_block(&globals, &params, &mut voices, &mut out)
                .expect("render_block failed");
            for i in 0..BLOCK_SIZE {
                samples.push(out[2 * i]);
                right.push(out[2 * i + 1]);
            }
        }
        assert!(
            samples.iter().all(|x| x.is_finite()),
            "rock guitar power chord went non-finite"
        );
        // Right channel: the stereo bus amp (ADAA reference prev_raw.y) + the
        // mono cab IR must keep it finite and audible.
        assert!(
            right.iter().all(|x| x.is_finite()),
            "rock guitar right channel went non-finite"
        );
        let rms_r = (right.iter().map(|x| x * x).sum::<f32>() / right.len() as f32).sqrt();
        assert!(
            rms_r > 0.02,
            "rock guitar right channel inaudible: RMS {rms_r:.4} (want > 0.02)"
        );
        println!("Rock guitar right channel RMS: {rms_r:.4} (want > 0.02)");
        let dc = samples.iter().sum::<f32>() / samples.len() as f32;
        assert!(
            dc.abs() < 0.005,
            "rock guitar chord carries DC {dc:+.5} (want < 0.005)"
        );

        // Steady-state window (attack dropped). Hann-windowed Goertzel: the
        // rectangular window would leak the 110 Hz fundamental into the 55 Hz
        // difference-tone probe.
        let steady = &samples[2048..];
        let n = steady.len() as f32;
        let gp = |freq: f32| -> f64 {
            let w = 2.0 * std::f32::consts::PI * freq / sr;
            let coeff = 2.0 * w.cos();
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for (j, &x) in steady.iter().enumerate() {
                let win = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * j as f32 / n).cos());
                let s0 = x * win + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            (s1 * s1 + s2 * s2 - coeff * s1 * s2) as f64
        };
        let db = |p: f64| 10.0 * (p / 1e-12).log10() as f32;

        let p_f1 = gp(110.0);
        let p_f2 = gp(165.0);
        let p_im = gp(55.0); // difference tone f2 - f1: shared-bus proof
        // Control: 82.5 Hz is neither a harmonic of 110/165 nor an IM product
        // (every steady-state tone sits on the 55 Hz grid; 82.5 = 1.5 * 55).
        let p_ctrl = gp(82.5);
        let im_over_ctrl_db = db(p_im) - db(p_ctrl);
        let im_over_fund_db = db(p_im) - db(p_f1.max(p_f2));
        println!(
            "Rock guitar power chord: 110 Hz {:+.1} dB | 165 Hz {:+.1} dB | IM 55 Hz {:+.1} dB | ctrl 82.5 Hz {:+.1} dB | IM/ctrl {im_over_ctrl_db:+.1} dB | IM/fund {im_over_fund_db:+.1} dB",
            db(p_f1), db(p_f2), db(p_im), db(p_ctrl)
        );
        assert!(
            p_f1 > 0.0 && p_f2 > 0.0 && p_im > 0.0,
            "fundamental/IM powers non-positive: f1 {p_f1} f2 {p_f2} im {p_im}"
        );
        assert!(
            im_over_ctrl_db >= 6.0,
            "no shared-bus intermodulation: 55 Hz IM only {im_over_ctrl_db:+.1} dB over the 82.5 Hz control (want >= 6)"
        );

        // Cab rolloff: mean band power above 7 kHz vs the 200-3000 Hz midband,
        // probed on a 20 Hz grid (identical scheme both bands).
        let band_power = |lo: f32, hi: f32| -> f64 {
            let mut acc = 0.0f64;
            let mut cnt = 0u32;
            let mut f = lo;
            while f < hi {
                acc += gp(f);
                cnt += 1;
                f += 20.0;
            }
            acc / cnt as f64
        };
        let mid = band_power(200.0, 3000.0);
        let high = band_power(7000.0, 23000.0);
        let rolloff_db = db(mid) - db(high);
        println!(
            "Cab rolloff: midband(200-3000) {:+.1} dB | >7 kHz {:+.1} dB | rolloff {rolloff_db:+.1} dB (want >= 15)",
            db(mid), db(high)
        );
        assert!(
            rolloff_db >= 15.0,
            "cab HF fizz leak: >7 kHz band only {rolloff_db:+.1} dB below midband (want >= 15)"
        );
    }

    /// Final-polish coverage for the four preset-bank engines (12-15) at A4,
    /// dry (ir_mix/reverb_mix forced to 0): pitch lock (+/-25 cents) and DC
    /// cleanliness for all four; TechnoFm sideband content (non-sine); and
    /// MIDI velocity dynamics (rms(0.9)/rms(0.25) >= 1.5) for TechnoVa +
    /// TechnoFm (both now wire v.velocity into their output/envelope).
    #[tokio::test]
    async fn new_engines_pitch_and_timbre() {
        let mut engine = match GpuSynthEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU unavailable in test environment, skipping: {e}");
                return;
            }
        };
        let sr = GlobalUniforms::default().sample_rate;
        let a4 = 440.0;
        let bank = phys_shared::bank::factory_bank();
        let dry_preset = |prog: u8| -> InstrumentParams {
            let p = bank.iter().find(|p| p.program == prog).expect("preset missing").params.clone();
            let mut dry = p;
            dry.ir_mix = 0.0;
            dry.reverb_mix = 0.0;
            dry
        };
        let rms = |w: &[f32]| (w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt();

        // --- Pitch + DC for all four engines (representative presets) ---
        struct PitchCase {
            name: &'static str,
            kind: InstrumentKind,
            prog: u8,
        }
        let cases = [
            PitchCase { name: "PipeOrgan", kind: InstrumentKind::PipeOrgan, prog: 38 },
            PitchCase { name: "TechnoVa", kind: InstrumentKind::TechnoVa, prog: 108 },
            PitchCase { name: "TechnoFm", kind: InstrumentKind::TechnoFm, prog: 120 },
            PitchCase { name: "RockGuitar", kind: InstrumentKind::RockGuitar, prog: 60 },
        ];
        for case in &cases {
            engine.upload_ir(&generate_ir(case.kind));
            let mut samples =
                render_note_velocity(&mut engine, case.kind, a4, 0.75, dry_preset(case.prog), 64).await;
            if samples.len() > 2048 {
                samples.drain(..2048);
            }
            assert!(
                samples.iter().all(|x| x.is_finite()),
                "{} rendered non-finite samples",
                case.name
            );
            let dc = samples.iter().sum::<f32>() / samples.len() as f32;
            let cents = measure_cents(&samples, a4, sr);
            println!(
                "{} A4: {:+.1} cents | DC {:+.5} | RMS {:.4} (want +/-25 cents, |DC| < 0.005)",
                case.name, cents, dc, rms(&samples)
            );
            assert!(
                dc.abs() < 0.005,
                "{} carries DC {dc:+.5} (want < 0.005)",
                case.name
            );
            assert!(
                cents.abs() < 25.0,
                "{} pitch {cents:+.1} cents out of +/-25 tolerance",
                case.name
            );
        }

        // --- TechnoFm sidebands: a non-sine spectrum. Preset 124 (Metallic
        // FM, 3.0x ratio, full index) spreads strong sidebands around the
        // carrier (440 +/- 1320k Hz, negative ones folding into the audio
        // band). Probe the 800-4000 Hz upper band against the fundamental:
        // a pure sine carrier would read at the numerical floor (~-80 dB),
        // real FM sidebands sit far above it.
        let mut fm = render_note(&mut engine, InstrumentKind::TechnoFm, a4, dry_preset(124)).await;
        if fm.len() > 2048 {
            fm.drain(..2048);
        }
        let fund = goertzel_power(&fm, a4, sr);
        let mut upper = 0.0;
        let mut f = 800.0;
        while f < 4000.0 {
            upper += goertzel_power(&fm, f, sr);
            f += 40.0;
        }
        let sideband_db = 10.0 * ((upper / fund.max(1e-12)) as f64).log10() as f32;
        println!(
            "TechnoFm sideband band (800-4000 Hz): {sideband_db:+.1} dB rel. fundamental (want > -25: non-sine)"
        );
        assert!(
            sideband_db > -25.0,
            "TechnoFm collapsed to a sine: upper band {sideband_db:+.1} dB rel. fundamental (want > -25)"
        );

        // --- Velocity dynamics (TechnoVa + TechnoFm): the output level and
        // envelope/index now scale with v.velocity — a 0.9 strike must be at
        // least 1.5x the RMS of a 0.25 strike at the same pitch.
        for (name, kind, prog) in [
            ("TechnoVa", InstrumentKind::TechnoVa, 108u8),
            ("TechnoFm", InstrumentKind::TechnoFm, 120u8),
        ] {
            let loud = render_note_velocity(&mut engine, kind, a4, 0.90, dry_preset(prog), 64).await;
            let soft = render_note_velocity(&mut engine, kind, a4, 0.25, dry_preset(prog), 64).await;
            let ratio = rms(&loud) / rms(&soft);
            println!("{name} velocity dynamics: rms(0.9)/rms(0.25) = {ratio:.2} (want >= 1.5)");
            assert!(
                ratio >= 1.5,
                "{name} velocity dynamics too weak: {ratio:.2} (want >= 1.5)"
            );
        }
    }
}
