# Low-Latency Real-Time GPU/Vulkan Soft Synth — Coding Agent Guide

> Hard-won lessons from building `dx7-gpu-synth` (64-voice DX7 FM synth: wgpu/Vulkan
> compute DSP, PipeWire output, `rtrb` lock-free ring, MIDI + WebSocket IPC).
> Every rule below was **verified by measurement** on a real system: PipeWire 1.6.12,
> Arch Linux, Rust `pipewire` 0.10.1, rustc 1.100, AMD RX 580 (RADV), HDA codec
> (hw 44.1 kHz, graph 48 kHz). Follow this guide and you skip a multi-week latency
> investigation whose root cause turned out to be **one client-side line of code**.

---

## 0. The one-paragraph version

PipeWire allocates stream buffers at a worst-case **ceiling** (`spa_data.maxsize` —
12288 frames / 98304 bytes in our case) but tells you how many frames it actually wants
each cycle via `pw_buffer->requested()`. **Fill ONLY the requested frames.** If you fill
the whole allocation, PipeWire queues every extra frame and drains them at one graph
quantum per cycle *without calling your callback again* — a silent latency floor
(observed: 12288-frame batches at ~4 callbacks/s ≈ **261 ms**) that **no stream-property
knob can fix**. Clamp to `requested()`, ask for a small `node.latency`, pace your GPU
renderer against a ring buffer driven by the negotiated quantum, and verify everything
by measurement: **callback rate must equal SAMPLE_RATE ÷ quantum**. The daemon was never
the problem; do not touch PipeWire daemon config for latency.

---

## 1. Reference architecture (what worked)

```
 MIDI/IPC thread ──cmd ring──► Render thread (GPU) ──audio ring (rtrb SPSC)──► PipeWire RT callback
                                   │ wgpu/Vulkan compute                          │ dequeues, pops ring,
                                   │ fixed 128-sample blocks                      │ sets chunk, returns
                                   ▼ paced by ring occupancy target
                              telemetry (TUI / Web GUI)
```

- **RT callback** (`audio.rs::process_callback`): zero allocations, zero locks, zero
  logging. Pops interleaved f32 from an `rtrb::Consumer`, writes exactly `requested()`
  frames, publishes the negotiated quantum via an atomic.
- **Render thread** (`main.rs::render_thread`): owns the wgpu engine; drains commands;
  renders one fixed block (128 samples/channel) at a time, paced by ring occupancy;
  pushes into the ring. All GPU polling happens here, never in the callback.
- **Ring**: `rtrb`, capacity ≫ target occupancy (see §4).
- Reference files: `crates/dx7-server/src/audio.rs`, `crates/dx7-server/src/main.rs`,
  instrumented example `crates/dx7-server/examples/pw_probe.rs`.

---

## 2. PipeWire client rules (the critical ones)

**PW-1 — NEVER fill the buffer; fill `requested()` only.**
The allocated `Data` slice (`data.data()`) spans the full `maxsize` ceiling. The graph
states its per-cycle demand in `pw_buffer->requested` (frames). Filling more than
`requested` makes the daemon queue the excess and drain it at 1 quantum/cycle without
re-invoking process — the 261 ms floor. This is THE bug that caused our entire
investigation.

**PW-2 — Enable the crate feature that exposes `requested()`.**
`pipewire-rs` ≥ 0.10 gates `Buffer::requested()` behind the `v0_3_49` feature:

```toml
pipewire = { version = "0.10", features = ["v0_3_49"] }   # requires libpipewire >= 0.3.49
```

`requested()` returns `u64` frames (0 = no hint yet; pick a sane fallback, e.g.
`min(max_frames, 256)`).

**PW-3 — Request latency with `node.latency`, NOT `node.force-quantum`.**
Verified trap: **`node.force-quantum` OVERRIDES `node.latency`** (set both to
1024/`128/48000` → `requested` stayed 1024). Use only:

```rust
*pw::keys::NODE_LATENCY => "256/48000",   // 256-frame quantum ≈ 5.3 ms
```

`node.latency` of `128/48000` also works (~375 callbacks/s) if you want less latency;
256 is a good robustness/latency balance. Other knobs (`node.lock-quantum`,
`node.max-latency`, `node.rate`, `clock.quantum-limit`) do not control delivery size —
don't bother.

**PW-4 — Keep `PW_STREAM_FLAG_RT_PROCESS`.**
It clears `node.async` and requests real-time scheduling for the callback. Note: it does
**NOT** fix batching by itself — the clamp (PW-1) is what fixes batching. Use both.

**PW-5 — `cap_frames` staying at the ceiling is NORMAL.**
After the fix, stats show `valid=256 cap=12288 chunks=1`. The allocation ceiling never
shrinks; only the *filled* amount matters. Do not chase the ceiling.

**PW-6 — Chunk geometry.**
`stride = size_of::<f32>() * channels` (8 bytes for F32 stereo). Per chunk set
`offset=0`, `stride=stride`, `size = n_frames * stride`. Never set `size` to the slice
length.

**PW-7 — Client-side first, daemon-side never (without consent).**
Every "daemon-side" lead we pursued (buffer negotiation, `recalc_latency`, ALSA
chunking, async links, the 48k↔44.1k resample path) was a red herring. The entire
latency floor was client-side overfilling. Daemon config (`pipewire.conf.d`,
wireplumber rules) was never needed and requires user consent + disruptive restarts.

**PW-8 — Rate mismatch is normal and harmless.**
Graph clock 48 kHz vs ALSA hardware 44.1 kHz: the *sink* resamples downstream; your
stream is untouched by it. It was not a latency cause. Don't restructure rates to
chase latency.

**PW-9 — The `pipewire-rs` 0.10 API surface is small.**
Stream flags: `AUTOCONNECT, MAP_BUFFERS, DRIVER, RT_PROCESS, NO_CONVERT, TRIGGER`.
There is no buffer-size API. Pattern:
`StreamBox::new` → `connect(Output, None, flags, &params)` →
`add_local_listener_with_user_data(state).process(cb).register()` (keep the listener
handle alive!) → `dequeue_buffer()` per callback.

---

## 3. RT callback rules

- **RT-1** Zero heap allocations (`Vec`/`Box`/`String`/`format!`), zero mutexes/locks,
  zero blocking channels, zero logging inside the PipeWire process callback. Use
  `rtrb::Consumer` and atomics ONLY. (`SystemTime::now()` is fine — vDSO, no alloc.)
- **RT-2** `dequeue_buffer()` returning `None` → return immediately.
- **RT-3** On ring underrun, **hold the last sample pair** (never emit silence, never
  click). Count the event in an atomic.
- **RT-4** Publish the negotiated quantum (`period_frames`) via an atomic every callback
  — the render thread paces against it. Only store when > 0.
- **RT-5** Keep per-callback diagnostics: `valid_frames`, `cap_frames`, `chunks`,
  `last_cb_ns`. They are how you *measure* correctness (§6).

### Minimal callback skeleton (verified)

```rust
fn process_callback(stream: &pw::stream::Stream, st: &mut RingState) {
    let Some(mut buffer) = stream.dequeue_buffer() else { return };

    // THE critical clamp: fill only what the graph requested this cycle.
    let requested = buffer.requested() as usize;
    let stride = (std::mem::size_of::<f32>() * CHANNELS as usize) as u32;

    let mut underrun = false;
    let mut period_frames = 0u32;
    for data in buffer.datas_mut().iter_mut() {
        let Some(slice) = data.data() else { continue };
        let max_frames = slice.len() / stride as usize;
        let n = if requested > 0 { requested.min(max_frames) }
                else { max_frames.min(256) };          // no hint yet
        period_frames = n as u32;
        for i in 0..n {
            let l = st.rx.pop().unwrap_or({ underrun = true; st.last_l });
            let r = st.rx.pop().unwrap_or({ underrun = true; st.last_r });
            st.last_l = l; st.last_r = r;
            let o = i * stride as usize;
            slice[o..o + 4].copy_from_slice(&l.to_le_bytes());
            slice[o + 4..o + 8].copy_from_slice(&r.to_le_bytes());
        }
        let chunk = data.chunk_mut();
        *chunk.offset_mut() = 0;
        *chunk.stride_mut() = stride as _;
        *chunk.size_mut() = (stride * n) as _;          // n_frames, NOT slice len
    }
    st.stats.buffers.fetch_add(1, Ordering::Relaxed);
    if underrun { st.stats.underruns.fetch_add(1, Ordering::Relaxed); }
    if period_frames > 0 {
        st.stats.period_frames.store(period_frames, Ordering::Relaxed);
    }
    // ... store last_cb_ns / valid / cap / chunks diagnostics ...
}
```

---

## 4. Ring buffer & render-thread pacing rules

- **RP-1 — Dynamic occupancy target, never a hardcoded ring depth.**
  The callback publishes `period_frames`; the render thread computes:

  ```rust
  let target = period_frames * CHANNELS + OCCUPANCY_MARGIN;   // in ring slots
  ```

  with a pre-first-callback fallback (we use 512 frames). When delivery quantum changes,
  the target adapts automatically — zero edits needed.

- **RP-2 — Margin = several render blocks of headroom, not just one period.**
  `OCCUPANCY_MARGIN` must absorb render-thread stalls: command drains (MIDI/IPC with a
  mutex), GPU hiccups, and **back-to-back callback bursts** (PipeWire can deliver two
  quanta close together). Observed: with a 2-block margin, occupancy dipped to a single
  block during note-playing bursts — one hiccup from a real glitch. We use
  `BLOCK_SIZE * 8` (= 4 render blocks ≈ 10.7 ms margin; target ≈ 16 ms total at
  quantum 256). Target 2–4× the quantum is the right zone.

- **RP-3 — Ring capacity ≫ target** (≥ 8×): capacity absorbs bursts; pacing (not
  capacity) sets latency. Ours: 32768 slots capacity vs 1536-slot target (~5%).

- **RP-4 — Pace with a short sleep when above target** (e.g. `sleep(250 µs)`), render
  continuously when below. The render thread must never block the callback.

- **RP-5 — Startup underruns are normal and inaudible** (ring warming from empty;
  hold-last-sample holds silence before any sound). Judge health by *steady-state*:
  the underrun counter must stay **constant** across consecutive stats lines. A rising
  counter = broken pacing.

---

## 5. GPU / Vulkan rules

- **GPU-1 — Fixed render block size** (128 samples/channel), decoupled from the audio
  quantum. The ring absorbs the mismatch.
- **GPU-2 — Budget check:** measure GPU µs per block (telemetry: `gpu_time_us`). Keep
  ≥ 2× realtime headroom. Reference: RX 580 renders a 128-sample 64-voice block in
  ~785 µs vs a 2.67 ms budget = 3.4× headroom. If `gpu_time_us / block_budget > 50 %`,
  voices are dropping or the shader is wrong — investigate before adding latency.
- **GPU-3 — All `poll`/submit work on the render thread**, never in the RT callback.
- **GPU-4 — Render failure must not kill audio**: on engine error emit silence and
  `warn!` once; keep the callback path alive.
- **GPU-5 — Vulkan layer noise is harmless** (`Failed to find vkGetDeviceProcAddr ...`,
  missing validation layer): ignore unless it's a real device-creation error.

---

## 6. Verification checklist (measure, don't assume)

Run these after ANY change to the audio path:

1. **Callback rate == SAMPLE_RATE ÷ quantum.** Count `buffers` over time: quantum 256
   → 187.5 callbacks/s; quantum 1024 → 46.9/s; the old bug showed ~4/s. This single
   number distinguishes healthy per-quantum delivery from batching.
2. **`valid == requested`, `cap` = ceiling, `chunks == 1`** in the stats line.
3. **`pw-top -b -n 3`** (take warm snapshots): your stream must show **non-zero QUANT**
   matching the sink (broken delivery shows `QUANT=0 RATE=0`).
4. **Underruns constant across consecutive stats lines** (startup transient OK).
5. **`ring_used` min stays ≥ one period of demand** (e.g. ≥ 512 slots at quantum 256).
6. **`cargo check --workspace && cargo test --workspace` after every edit.**
7. **Keep an instrumented probe example** (`pw_probe` pattern): opens a plain stream,
   logs `requested` vs filled vs cap per callback, supports raw property overrides
   (`lat`, `maxlat`, `lockq`, `rate44`, `frate44`, `qlim=N`). It is the fastest way to
   test PipeWire behavior without touching the real synth.

### Methodology lesson (why we wasted weeks)

When testing stream knobs, **measure the right signal**. We compared *delivered chunk
sizes* while the callback filled the ceiling — so every knob "did nothing", which looked
like a daemon bug. The correct signal is `requested()` inside the callback. Instrument
the client first; only then suspect the daemon.

---

## 7. Symptom → cause → fix table

| Symptom | Cause | Fix |
|---|---|---|
| Huge chunks (~4 callbacks/s), big latency floor | Callback fills `maxsize` ceiling | Clamp to `requested()` (PW-1) |
| `valid == cap` in stats | Same — you're filling the allocation | Clamp; `valid` should equal the quantum |
| `pw-top` shows `QUANT=0` for your stream | Not quantum-locked / overfilled | `node.latency` + clamp (PW-1/PW-3) |
| All property knobs "do nothing" | Measuring the wrong signal | Log `requested()` in the callback (§6) |
| `force-quantum` seems to override everything | It overrides `node.latency` | Remove `force-quantum`, use `node.latency` (PW-3) |
| `RT_PROCESS` didn't fix batching | Batching was client overfill | RT_PROCESS + clamp together (PW-1/PW-4) |
| Steady underruns, audio glitches | Ring target/margin too thin | Bigger `OCCUPANCY_MARGIN` (RP-2) |
| Underruns constant across logs | Startup transient only | Nothing — inaudible (RP-5) |
| 48k stream vs 44.1k sound card | Sink resamples downstream | Nothing — harmless (PW-8) |
| GPU time > 50 % of block budget | Too many voices / slow shader | Optimize DSP, don't add latency (GPU-2) |

---

## 8. Tooling & workflow notes

- **Killing processes:** `pkill -9 -x dx7-server` / `pkill -9 -x pw_probe` — NEVER
  `pkill -f` (it matched the agent's own shell once). Verify with `pgrep -cx`.
- **Stats logging:** keep a periodic RT-health line (~10 s: `STATS_LOG_BLOCKS = 3_750`
  at 375 blocks/s). Debug value 250 (~0.7 s) spams logs — always restore it.
- **PipeWire sources:** `gitlab.freedesktop.org` is bot-blocked; use the GitHub raw
  mirror (`raw.githubusercontent.com/pipewire/pipewire/<tag>/...`). Key files studied:
  `stream.c` (node.async when !RT_PROCESS), `impl-node.c` (reset_position/clock
  duration), `impl-port.c` + `impl-link.c` (buffer negotiation/async flags),
  `spa/plugins/audioconvert/audioconvert.c` (maxsize/quantum_limit),
  `spa/plugins/alsa/alsa-pcm.c` (per-quantum ALSA processing).
- **Evidence to collect when debugging:** `pw-dump` (node props: `node.async`,
  `node.max-latency`, `clock.quantum-limit`), `pw-top -b -n 3`, callback-rate counts.

---

## 9. Reference numbers (measured, this machine)

| Quantity | Value |
|---|---|
| Buffer allocation ceiling (`maxsize`) | 12288 frames = 98304 B (F32 stereo, stride 8) |
| Negotiated quantum after fix | 256 frames (`node.latency = "256/48000"`) |
| Callback rate after fix | ~187.5/s (= 48000/256) — was ~4/s |
| Latency floor before fix | ~261 ms (ring 25088 slots) |
| Ring target after fix + margin | 1536 slots ≈ 16 ms (was 1024 ≈ 10.7 ms before margin bump) |
| Ring capacity | 32768 slots (`RING_BLOCKS=128`, BLOCK_SIZE=128, 2 ch) |
| Occupancy margin | `BLOCK_SIZE*8` = 1024 slots ≈ 4 render blocks |
| GPU block time (RX 580, 64 voices) | ~785 µs per 128-sample block (3.4× realtime) |
| Graph clock / hardware | 48 kHz quantum 256 (after fix) / ALSA hw 44.1 kHz, period 1024 |
| Steady-state underruns | 0 (startup transient 6–15, inaudible) |
| Probe at 128/48000 | `requested=128`, ~375 callbacks/s, ring target ~8 ms |

---

## 10. Golden rules for the next agent

1. **Clamp to `requested()` — always.** One line; it is the whole latency fix.
2. **Measure callback rate first** (`buffers`/second). It tells you everything in one
   number: 48000/quantum = healthy; a low rate = batching.
3. **Don't blame the daemon** until the client callback is instrumented and proven
   correct.
4. **`node.latency`, not `node.force-quantum`.**
5. **Pace the renderer dynamically** from the published quantum; margin = several
   render blocks.
6. **Hold-last-sample on underrun**; judge health by a *constant* underrun counter.
7. **Verify with `pw-top` QUANT and cargo test after every edit.**
8. **Never apply daemon-side audio config without explicit user consent.**
