# physmod-gpu-synth

A **256-voice polyphonic physical-modeling synthesizer** written in Rust. Every
voice is a per-sample physics state machine computed on the GPU in Vulkan
compute shaders (`wgpu`); audio flows out through **PipeWire**, hardware MIDI
in through **midir**, and frontends (TUI + zero-build web GUI) talk to the
engine over a local **WebSocket JSON API**.

| Web GUI | TUI |
| --- | --- |
| ![Web GUI](docs/screenshots/web-ui.png) | ![TUI](docs/screenshots/tui.png) |

## The 16 engines

Real physics models, not samples or subtractive synthesis — see
[`PHYSICS.md`](PHYSICS.md) for the full algorithm documentation. Engines
13-16 back the 128-program factory preset bank (MIDI Program Change /
`select_preset` IPC).

| # | Instrument | Physics model |
|---|------------|---------------|
| 1 | Grand Piano | Thiran waveguide + 2-stage stiffness dispersion all-pass + Weinreich velocity hammer + 3-string unison chorus + 2048-tap soundboard IR |
| 2 | Electric Guitar | Extended Karplus-Strong waveguide + pluck/pickup comb filters + per-voice tube preamp + 4x12 cabinet IR |
| 3 | Hammond B3 Organ | 9-drawbar additive + harmonic percussion + key click + foldback HP + ballistic dual-rotor Doppler Leslie (horn/drum motor inertia) |
| 4 | Bowed Strings | Dual traveling-wave lines + Smith stick-slip bow table + startup rosin + in-loop DC servo + wooden body IR |
| 5 | Brass | Full-period non-inverting bore + biased compressive lip valve + in-loop DC blocker/output servo + chiff + gated breath with ring-out crossfade |
| 6 | Mallet Percussion | 8-mode coupled 2-pole modal bank + mallet hardness + vibraphone tremolo motor |
| 7 | Clarinet | Quarter-wave reed loop (odd harmonics) + chiff + DC blocker |
| 8 | Flute | Compressive air-jet saturation + open-open bore + DC blocker |
| 9 | Timpani | 4-mode stretched membrane bank (1 : 1.5 : 2 : 2.5) + air boom |
| 10 | Rhodes EP | Stretched tine modes + tone-bar ring modulation + tremolo |
| 11 | Glockenspiel | Free-free bar modes (1 : 2.756 : 5.404 : 8.933) |
| 12 | Harp | Plucked waveguide + 3 fixed soundboard resonances (bridge-force coupled) |
| 13 | Pipe Organ | Additive flue/reed stops with flue spectral tilt + speech chiff + wind noise (preset bank engine) |
| 14 | Techno VA Synth | 5x polyBLEP supersaw + sub square + DC-blocked passband-normalized resonant 2-pole LP with velocity-keyed log-cutoff env + ADAA grit (preset bank engine) |
| 15 | Techno FM Synth | 2-op FM with velocity-scaled decaying index envelope + bounded phase feedback; true inharmonic bell ratios (preset bank engine) |
| 16 | Rock Guitar | Bright humbucker KS waveguide + shared Marshall Plexi bus crunch (fx_mix) + 4x12 Greenback cab IR (preset bank engine) |

Voices are **multi-timbral**: the instrument is stamped at note allocation, so
a ringing voice keeps its physics when you switch instruments mid-note.

## Architecture

```
crates/
  phys-shared/   # [repr(C)] POD structs shared with WGSL (16-byte aligned,
                 # bytemuck Pod/Zeroable), IPC protocol, procedural IR generator
  phys-server/   # wgpu Vulkan compute engine, PipeWire output, MIDI in,
                 # axum WebSocket IPC on ws://127.0.0.1:9001/ws
  phys-tui/      # ratatui frontend
web-ui/          # zero-build web GUI (single index.html, no bundler)
```

Per 256-sample block (5.33 ms @ 48 kHz) the GPU runs two compute passes:

1. **`phys_synth.wgsl`** — 256 voice threads, one `VoiceState` (160 B) +
   2048-sample delay-line slice per thread; branches per-voice on instrument.
2. **`fx_mix.wgsl`** — 256 sample threads: dry mixdown/pan, 256/2048-tap FIR
   convolution with instrument IRs, 8-channel FDN reverb (Walsh/Hadamard
   mixer, pairwise-prime delays), Doppler Leslie, tanh output.

Real-time discipline (enforced, never violated):

- Audio callback does **no heap allocation, no locks, no logging** — only
  `rtrb` lock-free ring buffers.
- All delay reads are **age-guarded** (stolen/retriggered voices can't feed
  stale waveform into a feedback loop); every sustaining loop carries a
  1-pole DC blocker; read-before-write buffers are zeroed at init.

## Build & run

Prerequisites: Rust (stable), a Vulkan adapter, PipeWire. MIDI hardware is
optional — the test keyboard in either frontend works without it.

```bash
cargo build --release
./target/release/phys-server        # run from the workspace root
```

Frontends (each connects to `ws://127.0.0.1:9001/ws`):

```bash
./target/release/phys-tui           # terminal UI
make web                            # serves web-ui/ on :8080, open http://localhost:8080
```

Makefile targets: `make check` `make test` `make server` `make tui` `make web` `make fmt`.

Tests: `cargo test --workspace --release` (GPU tests skip gracefully when no
Vulkan adapter is present). Shader changes require a rebuild — WGSL is
embedded via `include_str!`.

## TUI controls

| Key | Action |
|-----|--------|
| `1`–`9` | Select instrument |
| `Tab` | Cycle all 16 engines |
| `PgUp` / `PgDn` | Preset prev/next (128-program factory bank) |
| `[` / `]` | Cycle MIDI input port |
| `z x c v b n m` | C4–B4 note blips |
| `Space` | Sustain pedal |
| `Up` / `Down` | Master gain |
| `Left` / `Right` | IR / cab mix |
| `p` | Panic (all notes off) |
| `q` | Quit |

## WebSocket API

`ws://127.0.0.1:9001/ws`, JSON messages tagged by `type`:

- Client → server: `get_state`, `set_instrument`, `update_params`,
  `set_master_gain`, `set_sustain`, `set_mod_wheel`, `select_midi_port`,
  `note_on`, `note_off`, `panic`
- Server → client: `state_snapshot`, `telemetry` (active voices, GPU time,
  peak L/R), `error`

## Documentation

- [`PHYSICS.md`](PHYSICS.md) — per-instrument physics: waveguides, bow
  scattering, lip valves, modal banks, dispersion, IRs, FX chain.
- [`AGENTS.md`](AGENTS.md) — development rules (real-time/GPU invariants).
