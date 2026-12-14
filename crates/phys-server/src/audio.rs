use anyhow::Result;
use rtrb::Consumer;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use pipewire as pw;

const CHANNELS: usize = 2;
const STRIDE: usize = std::mem::size_of::<f32>() * CHANNELS; // 8 bytes, F32LE stereo
const SAMPLE_RATE: u32 = 48_000;
const FALLBACK_QUANTUM: usize = 256;

/// User data owned by the PipeWire RT callback. RT-1: only lock-free pieces here
/// (rtrb Consumer + atomics); no Vec/Box/String/locks/logging in the callback.
struct RtAudioState {
    rx: Consumer<f32>,
    last_l: f32,
    last_r: f32,
    period_frames: Arc<AtomicU32>,
    underruns: Arc<AtomicU64>,
    buffers: Arc<AtomicU64>,
}

/// Spawn the real-time PipeWire output thread.
///
/// Fills ONLY the frames the graph requested this cycle (`Buffer::requested()`),
/// publishes the negotiated quantum via `period_frames` for render-thread pacing,
/// and holds the last sample pair on underrun (never emits silence clicks).
pub fn spawn_audio_thread(
    rx: Consumer<f32>,
    period_frames: Arc<AtomicU32>,
    underruns: Arc<AtomicU64>,
    buffers: Arc<AtomicU64>,
) -> Result<()> {
    std::thread::Builder::new()
        .name("pipewire-audio".to_string())
        .spawn(move || {
            if let Err(e) = run_pipewire(rx, period_frames, underruns, buffers) {
                // Outside the RT callback — logging allowed here.
                eprintln!("PipeWire audio thread error: {e:#}");
            }
        })?;
    Ok(())
}

fn run_pipewire(
    rx: Consumer<f32>,
    period_frames: Arc<AtomicU32>,
    underruns: Arc<AtomicU64>,
    buffers: Arc<AtomicU64>,
) -> Result<()> {
    pw::init();
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let core = context.connect_rc(None)?;

    let stream = pw::stream::StreamBox::new(
        &core,
        "phys-mod-gpu-v2",
        pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => "Audio",
            *pw::keys::MEDIA_ROLE => "Music",
            *pw::keys::MEDIA_CATEGORY => "Playback",
            *pw::keys::AUDIO_CHANNELS => "2",
            // PW-3: request latency via node.latency — NEVER node.force-quantum
            // (force-quantum silently overrides node.latency).
            *pw::keys::NODE_LATENCY => "256/48000",
        },
    )?;

    // PW-4: RT_PROCESS clears node.async and requests real-time scheduling.
    let _listener = stream
        .add_local_listener_with_user_data(RtAudioState {
            rx,
            last_l: 0.0,
            last_r: 0.0,
            period_frames,
            underruns,
            buffers,
        })
        .process(process_callback)
        .register()?;

    // Negotiate F32LE stereo @ 48 kHz.
    let mut audio_info = pw::spa::param::audio::AudioInfoRaw::new();
    audio_info.set_format(pw::spa::param::audio::AudioFormat::F32LE);
    audio_info.set_rate(SAMPLE_RATE);
    audio_info.set_channels(CHANNELS as u32);
    let mut position = [0; pw::spa::param::audio::MAX_CHANNELS];
    position[0] = pw::spa::sys::SPA_AUDIO_CHANNEL_FL;
    position[1] = pw::spa::sys::SPA_AUDIO_CHANNEL_FR;
    audio_info.set_position(position);

    let values: Vec<u8> = pw::spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &pw::spa::pod::Value::Object(pw::spa::pod::Object {
            type_: pw::spa::sys::SPA_TYPE_OBJECT_Format,
            id: pw::spa::sys::SPA_PARAM_EnumFormat,
            properties: audio_info.into(),
        }),
    )?
    .0
    .into_inner();

    let mut params = [pw::spa::pod::Pod::from_bytes(&values)
        .ok_or_else(|| anyhow::anyhow!("failed to parse format Pod"))?];

    stream.connect(
        pw::spa::utils::Direction::Output,
        None,
        pw::stream::StreamFlags::AUTOCONNECT
            | pw::stream::StreamFlags::MAP_BUFFERS
            | pw::stream::StreamFlags::RT_PROCESS,
        &mut params,
    )?;

    mainloop.run();
    Ok(())
}

/// THE real-time PipeWire process callback. STRICT RULES: zero heap allocations,
/// zero locks, zero logging (RT-1). Only rtrb pops, atomics, and buffer writes.
fn process_callback(stream: &pw::stream::Stream, st: &mut RtAudioState) {
    // RT-2: no buffer this cycle -> return immediately.
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };

    // PW-1 (the critical clamp): fill ONLY the frames the graph requested this
    // cycle. Filling the whole allocation queues excess frames and creates a
    // ~261 ms latency floor no stream property can fix.
    let requested = buffer.requested() as usize;
    let mut period = 0u32;

    for data in buffer.datas_mut().iter_mut() {
        let Some(slice) = data.data() else { continue };
        let max_frames = slice.len() / STRIDE;
        let n = if requested > 0 {
            requested.min(max_frames)
        } else {
            // No hint yet (first callbacks): pick a sane fallback.
            max_frames.min(FALLBACK_QUANTUM)
        };
        period = n as u32;

        for i in 0..n {
            // RT-3: on underrun hold the last sample pair (never silence/click)
            // and count the event in the atomic (no local flag -> no lint).
            let (l, r) = match (st.rx.pop(), st.rx.pop()) {
                (Ok(l), Ok(r)) => (l, r),
                (l, r) => {
                    st.underruns.fetch_add(1, Ordering::Relaxed);
                    (l.unwrap_or(st.last_l), r.unwrap_or(st.last_r))
                }
            };
            st.last_l = l;
            st.last_r = r;
            let o = i * STRIDE;
            slice[o..o + 4].copy_from_slice(&l.to_le_bytes());
            slice[o + 4..o + 8].copy_from_slice(&r.to_le_bytes());
        }

        // PW-6: chunk geometry — size is n_frames * stride, NEVER the slice length.
        let chunk = data.chunk_mut();
        *chunk.offset_mut() = 0;
        *chunk.stride_mut() = STRIDE as _;
        *chunk.size_mut() = (STRIDE * n) as _;
    }

    // RT-4: publish the negotiated quantum every callback; render thread paces
    // against it (only store when > 0).
    if period > 0 {
        st.period_frames.store(period, Ordering::Relaxed);
    }
    // RT-5 diagnostic: callback count (rate must equal SAMPLE_RATE / quantum).
    st.buffers.fetch_add(1, Ordering::Relaxed);
}