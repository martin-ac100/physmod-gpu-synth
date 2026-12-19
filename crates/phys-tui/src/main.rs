use anyhow::Result;
use crossterm::{
    event::{self, Event, KeyCode},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use futures_util::{SinkExt, StreamExt};
use phys_shared::{
    gpu_types::{InstrumentKind, InstrumentParams, MAX_VOICES},
    ipc::{ClientMsg, FullSynthState, ServerMsg},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    widgets::{Block, Borders, Paragraph},
    Terminal,
};
use std::{
    io,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;

const WS_URL: &str = "ws://127.0.0.1:9001/ws";

#[derive(Clone, Copy, Debug, Default)]
struct Telemetry {
    active_voices: usize,
    gpu_time_us: u32,
    peak_l: f32,
    peak_r: f32,
}

#[derive(Clone, Debug, Default)]
struct SharedState {
    synth: FullSynthState,
    telemetry: Telemetry,
    connected: bool,
    last_error: Option<String>,
}

impl SharedState {
    fn sustain_down(&self) -> bool {
        self.synth.globals.sustain_pedal != 0
    }
    fn master_gain(&self) -> f32 {
        self.synth.globals.master_gain
    }
    fn ir_mix(&self) -> f32 {
        self.synth.params.ir_mix
    }
}

#[derive(Clone, Debug)]
enum OutboundKeyAction {
    SetInstrument(InstrumentKind),
    CycleInstrument,
    SelectPreset(u8),
    SetSustain(bool),
    NoteBlip(u8),
    SetMasterGain(f32),
    SetUpdateParams(InstrumentParams),
    SelectMidiPort(String),
    Panic,
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

fn all_kinds() -> [InstrumentKind; 16] {
    [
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
    ]
}

fn key_to_outbound(
    key: KeyCode,
    sustain: bool,
    gain: f32,
    ir_mix: f32,
    params: &InstrumentParams,
    ports: &[String],
    selected: Option<&str>,
    preset_index: u8,
) -> Vec<OutboundKeyAction> {
    match key {
        KeyCode::Char('1') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::Piano)],
        KeyCode::Char('2') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::ElectricGuitar)],
        KeyCode::Char('3') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::Organ)],
        KeyCode::Char('4') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::BowedStrings)],
        KeyCode::Char('5') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::Brass)],
        KeyCode::Char('6') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::Mallet)],
        KeyCode::Char('7') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::Clarinet)],
        KeyCode::Char('8') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::Flute)],
        KeyCode::Char('9') => vec![OutboundKeyAction::SetInstrument(InstrumentKind::Timpani)],
        KeyCode::Tab => vec![OutboundKeyAction::CycleInstrument],
        // Factory preset bank navigation (wraps at the ends; the server
        // clamps anyway — 128 programs, 0..127).
        KeyCode::PageUp => vec![OutboundKeyAction::SelectPreset(preset_index.saturating_sub(1))],
        KeyCode::PageDown => vec![OutboundKeyAction::SelectPreset(preset_index.saturating_add(1).min(127))],
        KeyCode::Char(' ') => vec![OutboundKeyAction::SetSustain(!sustain)],
        KeyCode::Char('z') => vec![OutboundKeyAction::NoteBlip(60)], // C4
        KeyCode::Char('x') => vec![OutboundKeyAction::NoteBlip(62)], // D4
        KeyCode::Char('c') => vec![OutboundKeyAction::NoteBlip(64)], // E4
        KeyCode::Char('v') => vec![OutboundKeyAction::NoteBlip(65)], // F4
        KeyCode::Char('b') => vec![OutboundKeyAction::NoteBlip(67)], // G4
        KeyCode::Char('n') => vec![OutboundKeyAction::NoteBlip(69)], // A4
        KeyCode::Char('m') => vec![OutboundKeyAction::NoteBlip(71)], // B4
        KeyCode::Up => vec![OutboundKeyAction::SetMasterGain(clamp01(gain + 0.05))],
        KeyCode::Down => vec![OutboundKeyAction::SetMasterGain(clamp01(gain - 0.05))],
        KeyCode::Left => {
            let mut p = *params;
            p.ir_mix = clamp01(ir_mix - 0.05);
            vec![OutboundKeyAction::SetUpdateParams(p)]
        }
        KeyCode::Right => {
            let mut p = *params;
            p.ir_mix = clamp01(ir_mix + 0.05);
            vec![OutboundKeyAction::SetUpdateParams(p)]
        }
        // MIDI input port cycling (wraps around; nothing to do if no ports).
        KeyCode::Char(']') => {
            if ports.is_empty() {
                vec![]
            } else {
                let cur = selected.and_then(|s| ports.iter().position(|p| p == s));
                let next = match cur {
                    Some(i) => (i + 1) % ports.len(),
                    None => 0,
                };
                vec![OutboundKeyAction::SelectMidiPort(ports[next].clone())]
            }
        }
        KeyCode::Char('[') => {
            if ports.is_empty() {
                vec![]
            } else {
                let cur = selected.and_then(|s| ports.iter().position(|p| p == s));
                let next = match cur {
                    Some(0) => ports.len() - 1,
                    Some(i) => i - 1,
                    None => ports.len() - 1,
                };
                vec![OutboundKeyAction::SelectMidiPort(ports[next].clone())]
            }
        }
        KeyCode::Char('p') => vec![OutboundKeyAction::Panic],
        _ => vec![],
    }
}

fn short_name(kind: InstrumentKind) -> &'static str {
    match kind {
        InstrumentKind::Piano => "Grand Piano",
        InstrumentKind::ElectricGuitar => "Electric Guitar",
        InstrumentKind::Organ => "Hammond B3 Organ",
        InstrumentKind::BowedStrings => "Bowed Strings",
        InstrumentKind::Brass => "Brass",
        InstrumentKind::Mallet => "Mallet Percussion",
        InstrumentKind::Clarinet => "Clarinet",
        InstrumentKind::Flute => "Flute",
        InstrumentKind::Timpani => "Timpani",
        InstrumentKind::Rhodes => "Rhodes EP",
        InstrumentKind::Glockenspiel => "Glockenspiel",
        InstrumentKind::Harp => "Harp",
        InstrumentKind::PipeOrgan => "Pipe Organ",
        InstrumentKind::TechnoVa => "Techno VA",
        InstrumentKind::TechnoFm => "Techno FM",
        InstrumentKind::RockGuitar => "Rock Guitar",
    }
}

async fn run_ws_actor(state: Arc<Mutex<SharedState>>, mut rx: mpsc::UnboundedReceiver<ClientMsg>) {
    loop {
        match connect_async(WS_URL).await {
            Ok((ws, _resp)) => {
                if let Ok(mut s) = state.lock() {
                    s.connected = true;
                    s.last_error = None;
                }
                let (mut writer, mut reader) = ws.split();

                // Reader task: deserialize ServerMsg and update shared state.
                let state_r = state.clone();
                let reader_handle = tokio::spawn(async move {
                    while let Some(msg) = reader.next().await {
                        match msg {
                            Ok(tokio_tungstenite::tungstenite::Message::Text(text)) => {
                                if let Ok(server_msg) = serde_json::from_str::<ServerMsg>(&text) {
                                    let mut s = state_r.lock().unwrap();
                                    match server_msg {
                                        ServerMsg::StateSnapshot { state: snap } => {
                                            s.synth = snap;
                                        }
                                        ServerMsg::Telemetry { active_voices, gpu_time_us, peak_l, peak_r } => {
                                            s.telemetry = Telemetry { active_voices, gpu_time_us, peak_l, peak_r };
                                        }
                                        ServerMsg::Error { message } => {
                                            s.last_error = Some(message);
                                        }
                                    }
                                } else if let Ok(mut s) = state_r.lock() {
                                    s.last_error = Some(format!("Bad JSON: {}", text));
                                }
                            }
                            Ok(tokio_tungstenite::tungstenite::Message::Close(_)) => break,
                            Err(_) => break,
                            _ => {}
                        }
                    }
                });

                // Writer loop inline (main task of this connection).
                let mut writer_failed = false;
                while let Some(msg) = rx.recv().await {
                    if let Ok(json) = serde_json::to_string(&msg) {
                        let frame = tokio_tungstenite::tungstenite::Message::Text(json);
                        if writer.send(frame).await.is_err() {
                            writer_failed = true;
                            break;
                        }
                    }
                }

                reader_handle.abort();
                if let Ok(mut s) = state.lock() {
                    s.connected = false;
                }
                if rx.is_closed() && !writer_failed {
                    break; // caller dropped the channel => quit
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
            Err(e) => {
                if let Ok(mut s) = state.lock() {
                    s.connected = false;
                    s.last_error = Some(format!("Connect failed: {}", e));
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let shared = Arc::new(Mutex::new(SharedState::default()));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let (outbound_tx, outbound_rx) = mpsc::unbounded_channel::<ClientMsg>();
    let ws_handle = tokio::spawn(run_ws_actor(shared.clone(), outbound_rx));

    loop {
        // ---- render ----
        let st = shared.lock().unwrap().clone();
        terminal.draw(|f| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(3), Constraint::Min(10), Constraint::Length(3)])
                .split(f.area());

            let status = if st.connected { "CONNECTED" } else { "DISCONNECTED" };
            let voices_used = st.telemetry.active_voices.max(st.synth.active_voices);
            let gpu_us = if st.telemetry.gpu_time_us > 0 { st.telemetry.gpu_time_us } else { st.synth.gpu_time_us };
            let header = Paragraph::new(format!(
                " GPU PHYSICAL SYNTH v2 | [{}] {} | Voices: {}/{} | GPU: {} us ",
                status,
                short_name(st.synth.instrument),
                voices_used,
                MAX_VOICES,
                gpu_us
            ))
            .block(Block::default().borders(Borders::ALL).title("Status"));
            f.render_widget(header, chunks[0]);

            let mut ports = String::new();
            if st.synth.midi_ports.is_empty() {
                ports = "  (none discovered)\n".to_string();
            } else {
                for p in &st.synth.midi_ports {
                    let mark = if st.synth.selected_midi_port.as_deref() == Some(p.as_str()) { ">" } else { " " };
                    ports.push_str(&format!("  {} {}\n", mark, p));
                }
            }
            let sel = st.synth.selected_midi_port.as_deref().unwrap_or("(none)");
            let sustain = st.sustain_down();
            let gain = st.master_gain();
            let ir = st.ir_mix();
            let err_line = st.last_error.as_deref().map(|e| format!("Last error: {}", e)).unwrap_or_default();
            let preset_label = match st.synth.presets.get(st.synth.preset_index as usize) {
                Some(p) => format!("{:3} {}", st.synth.preset_index, p.name),
                None => format!("{:3} (bank empty)", st.synth.preset_index),
            };
            let help = "Keys: 1-9 instrument, Tab cycles all 16 | PgUp/PgDn preset | [ ] MIDI port | zxcvbnm C4-B4 scale (blip) | Space sustain | Up/Down gain | Left/Right IR mix | p panic | q quit";
            let body = format!(
                " Connection: {}\n\nMIDI PORTS   Selected: {}\n{}\nTELEMETRY   Voices: {}/{}  GPU: {} us  Peak L: {:.2}  R: {:.2}\n\nPARAMS      Gain: {:.2}  Sustain: {}  IR mix: {:.2}  Reverb: {:.2}  Instrument: {} ({})\nPRESET       {}\n\n{}\n{}",
                if st.connected { "connected" } else { "disconnected — retrying every 2s" },
                sel,
                ports,
                voices_used,
                MAX_VOICES,
                gpu_us,
                st.telemetry.peak_l,
                st.telemetry.peak_r,
                gain,
                if sustain { "DOWN" } else { "UP" },
                ir,
                st.synth.params.reverb_mix,
                short_name(st.synth.instrument),
                st.synth.instrument.display_name(),
                preset_label,
                err_line,
                help,
            );
            let body_block = Paragraph::new(body).block(Block::default().borders(Borders::ALL).title("Physical Modeling Engine"));
            f.render_widget(body_block, chunks[1]);

            let footer = Paragraph::new(" [1..9] Instrument  [Tab] Cycle all 16  [PgUp/PgDn] Preset  [[ / ]] MIDI port  [zxcvbnm] C-scale  [Space] Sustain  [Up/Down] Gain  [Left/Right] IR mix  [p] Panic  [q] Quit ")
                .block(Block::default().borders(Borders::ALL));
            f.render_widget(footer, chunks[2]);
        })?;

        if event::poll(Duration::from_millis(33))? {
            if let Event::Key(key) = event::read()? {
                if key.code == KeyCode::Char('q') { break; }
                let st = shared.lock().unwrap().clone();
                for action in key_to_outbound(
                    key.code,
                    st.sustain_down(),
                    st.master_gain(),
                    st.ir_mix(),
                    &st.synth.params,
                    &st.synth.midi_ports,
                    st.synth.selected_midi_port.as_deref(),
                    st.synth.preset_index,
                ) {
                    match action {
                        OutboundKeyAction::CycleInstrument => {
                            let kinds = all_kinds();
                            let cur = kinds.iter().position(|&k| k == st.synth.instrument).unwrap_or(0);
                            let _ = outbound_tx.send(ClientMsg::SetInstrument { instrument: kinds[(cur + 1) % kinds.len()] });
                        }
                        OutboundKeyAction::SetInstrument(k) => {
                            let _ = outbound_tx.send(ClientMsg::SetInstrument { instrument: k });
                        }
                        OutboundKeyAction::SelectPreset(program) => {
                            let _ = outbound_tx.send(ClientMsg::SelectPreset { program });
                        }
                        OutboundKeyAction::SetSustain(down) => {
                            let _ = outbound_tx.send(ClientMsg::SetSustain { down });
                        }
                        OutboundKeyAction::NoteBlip(note) => {
                            let _ = outbound_tx.send(ClientMsg::NoteOn { note, velocity: 100 });
                            let tx2 = outbound_tx.clone();
                            tokio::spawn(async move {
                                tokio::time::sleep(Duration::from_millis(300)).await;
                                let _ = tx2.send(ClientMsg::NoteOff { note });
                            });
                        }
                        OutboundKeyAction::SetMasterGain(g) => {
                            let _ = outbound_tx.send(ClientMsg::SetMasterGain { gain: g });
                        }
                        OutboundKeyAction::SetUpdateParams(p) => {
                            let _ = outbound_tx.send(ClientMsg::UpdateParams { params: p });
                        }
                        OutboundKeyAction::SelectMidiPort(name) => {
                            let _ = outbound_tx.send(ClientMsg::SelectMidiPort { name });
                        }
                        OutboundKeyAction::Panic => {
                            let _ = outbound_tx.send(ClientMsg::Panic);
                        }
                    }
                }
            }
        }
    }

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    ws_handle.abort();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_1_to_9_instrument_switch() {
        for (k, kind) in [
            ('1', InstrumentKind::Piano),
            ('2', InstrumentKind::ElectricGuitar),
            ('3', InstrumentKind::Organ),
            ('4', InstrumentKind::BowedStrings),
            ('5', InstrumentKind::Brass),
            ('6', InstrumentKind::Mallet),
            ('7', InstrumentKind::Clarinet),
            ('8', InstrumentKind::Flute),
            ('9', InstrumentKind::Timpani),
        ] {
            let acts = key_to_outbound(KeyCode::Char(k), false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
            assert!(matches!(acts.as_slice(), [OutboundKeyAction::SetInstrument(k2)] if *k2 == kind));
        }
    }

    #[test]
    fn tab_produces_cycle_instrument() {
        let acts = key_to_outbound(KeyCode::Tab, false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::CycleInstrument]));
    }

    #[test]
    fn pageup_pagedown_preset_navigation() {
        // PageDown: next program; PageUp: previous, saturating at 0 and
        // clamping at 127 (the server clamps too — belt and braces).
        let acts = key_to_outbound(KeyCode::PageDown, false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 41);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectPreset(p)] if *p == 42));
        let acts = key_to_outbound(KeyCode::PageUp, false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 41);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectPreset(p)] if *p == 40));
        let acts = key_to_outbound(KeyCode::PageUp, false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectPreset(p)] if *p == 0));
        let acts = key_to_outbound(KeyCode::PageDown, false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 127);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectPreset(p)] if *p == 127));
    }

    #[test]
    fn sustain_toggle() {
        let acts = key_to_outbound(KeyCode::Char(' '), false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SetSustain(b)] if *b));
        let acts = key_to_outbound(KeyCode::Char(' '), true, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SetSustain(b)] if !*b));
    }

    #[test]
    fn c_major_scale_mapping() {
        let expected = [
            ('z', 60u8), ('x', 62), ('c', 64), ('v', 65), ('b', 67), ('n', 69), ('m', 71),
        ];
        for (k, note) in expected {
            let acts = key_to_outbound(KeyCode::Char(k), false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
            assert!(matches!(acts.as_slice(), [OutboundKeyAction::NoteBlip(n)] if *n == note));
        }
    }

    #[test]
    fn gain_arrow_up_down_clamping() {
        let acts = key_to_outbound(KeyCode::Up, false, 1.0, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SetMasterGain(g)] if (*g - 1.0).abs() < 1e-6));
        let acts = key_to_outbound(KeyCode::Down, false, 0.0, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SetMasterGain(g)] if (*g - 0.0).abs() < 1e-6));
        let acts = key_to_outbound(KeyCode::Up, false, 0.5, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SetMasterGain(g)] if (*g - 0.55).abs() < 1e-6));
        let acts = key_to_outbound(KeyCode::Down, false, 0.5, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SetMasterGain(g)] if (*g - 0.45).abs() < 1e-6));
    }

    #[test]
    fn ir_mix_arrow_left_right_clamping() {
        let mut p = InstrumentParams::default();
        p.ir_mix = 1.0;
        let acts = key_to_outbound(KeyCode::Right, false, 0.45, 1.0, &p, &[], None, 0);
        match &acts[0] {
            OutboundKeyAction::SetUpdateParams(q) => assert!((q.ir_mix - 1.0).abs() < 1e-6),
            other => panic!("expected SetUpdateParams, got {:?}", other),
        }
        p.ir_mix = 0.0;
        let acts = key_to_outbound(KeyCode::Left, false, 0.45, 0.0, &p, &[], None, 0);
        match &acts[0] {
            OutboundKeyAction::SetUpdateParams(q) => assert!((q.ir_mix - 0.0).abs() < 1e-6),
            other => panic!("expected SetUpdateParams, got {:?}", other),
        }
        let mut p2 = InstrumentParams::default();
        p2.ir_mix = 0.5;
        let acts = key_to_outbound(KeyCode::Right, false, 0.45, 0.5, &p2, &[], None, 0);
        match &acts[0] {
            OutboundKeyAction::SetUpdateParams(q) => {
                assert!((q.ir_mix - 0.55).abs() < 1e-6);
                assert!((q.piano_hammer_hardness - p2.piano_hammer_hardness).abs() < 1e-6);
            }
            other => panic!("expected SetUpdateParams, got {:?}", other),
        }
    }

    #[test]
    fn midi_port_cycling_bracket_keys() {
        let ports: Vec<String> = vec!["A".into(), "B".into(), "C".into()];
        // Next: wraps around from the last port, picks first when nothing selected.
        let acts = key_to_outbound(KeyCode::Char(']'), false, 0.45, 0.7, &InstrumentParams::default(), &ports, Some("C"), 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectMidiPort(s)] if s == "A"));
        let acts = key_to_outbound(KeyCode::Char(']'), false, 0.45, 0.7, &InstrumentParams::default(), &ports, Some("A"), 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectMidiPort(s)] if s == "B"));
        let acts = key_to_outbound(KeyCode::Char(']'), false, 0.45, 0.7, &InstrumentParams::default(), &ports, None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectMidiPort(s)] if s == "A"));
        // Prev: wraps around from the first port, picks last when nothing selected.
        let acts = key_to_outbound(KeyCode::Char('['), false, 0.45, 0.7, &InstrumentParams::default(), &ports, Some("A"), 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectMidiPort(s)] if s == "C"));
        let acts = key_to_outbound(KeyCode::Char('['), false, 0.45, 0.7, &InstrumentParams::default(), &ports, Some("B"), 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectMidiPort(s)] if s == "A"));
        let acts = key_to_outbound(KeyCode::Char('['), false, 0.45, 0.7, &InstrumentParams::default(), &ports, None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectMidiPort(s)] if s == "C"));
        // No ports discovered: keys are inert.
        let acts = key_to_outbound(KeyCode::Char(']'), false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(acts.is_empty());
        let acts = key_to_outbound(KeyCode::Char('['), false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(acts.is_empty());
        // Unknown selection (stale snapshot): next picks first, prev picks last.
        let acts = key_to_outbound(KeyCode::Char(']'), false, 0.45, 0.7, &InstrumentParams::default(), &ports, Some("ZZZ"), 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectMidiPort(s)] if s == "A"));
        let acts = key_to_outbound(KeyCode::Char('['), false, 0.45, 0.7, &InstrumentParams::default(), &ports, Some("ZZZ"), 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::SelectMidiPort(s)] if s == "C"));
    }

    #[test]
    fn panic_action_and_unknown_key_ignored() {
        let acts = key_to_outbound(KeyCode::Char('p'), false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(matches!(acts.as_slice(), [OutboundKeyAction::Panic]));
        let acts = key_to_outbound(KeyCode::F(13), false, 0.45, 0.7, &InstrumentParams::default(), &[], None, 0);
        assert!(acts.is_empty());
    }
}
