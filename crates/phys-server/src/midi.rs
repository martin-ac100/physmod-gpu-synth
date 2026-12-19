use anyhow::Result;
use midir::{MidiInput, MidiInputConnection};
use std::sync::mpsc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MidiEvent {
    NoteOn { note: u8, velocity: u8 },
    NoteOff { note: u8 },
    Sustain { down: bool },
    ModWheel { value: f32 },
    PitchBend { value: f32 },
    ProgramChange { program: u8 },
}

pub struct MidiManager {
    // `input` is moved into `connect` (midir consumes it), so we swap in a fresh
    // instance after a successful connect to keep the struct usable.
    input: Option<MidiInput>,
    conn: Option<MidiInputConnection<()>>,
}

impl Default for MidiManager {
    fn default() -> Self { Self::new() }
}

impl MidiManager {
    pub fn new() -> Self {
        let input = MidiInput::new("physmod-gpu-synth-v2").expect("failed to create MIDI input");
        Self { input: Some(input), conn: None }
    }

    pub fn list_ports() -> Result<Vec<String>> {
        let midi_in = MidiInput::new("physmod-gpu-v2-scanner")?;
        let mut names = Vec::new();
        for p in midi_in.ports() {
            if let Ok(name) = midi_in.port_name(&p) {
                names.push(name);
            }
        }
        Ok(names)
    }

    pub fn connect_port(&mut self, name: &str, tx: mpsc::Sender<MidiEvent>) -> Result<()> {
        let input = self.input.take().ok_or_else(|| anyhow::anyhow!("MIDI input unavailable"))?;
        let port = input.ports().into_iter().find(|p| {
            input.port_name(p).map(|n| n == name).unwrap_or(false)
        }).ok_or_else(|| anyhow::anyhow!("MIDI port not found: {}", name))?;

        let mut running: Option<u8> = None;
        let name_owned = name.to_string();
        let conn = input.connect(
            &port,
            &name_owned,
            move |_ts, bytes, _data: &mut ()| {
                let mut events = Vec::new();
                parse_midi(bytes, &mut running, &mut events);
                for ev in events {
                    // std::sync::mpsc is unbounded, so send never blocks the ALSA thread
                    let _ = tx.send(ev);
                }
            },
            (),
        ).map_err(|e| anyhow::anyhow!("MIDI connect failed: {:?}", e))?;
        self.conn = Some(conn);
        // Re-initialize so the manager can be used again after this connection errors out.
        self.input = match MidiInput::new("physmod-gpu-synth-v2") {
            Ok(new) => Some(new),
            Err(_) => None,
        };
        Ok(())
    }
}

pub fn parse_midi(data: &[u8], running_status: &mut Option<u8>, out: &mut Vec<MidiEvent>) {
    let mut i = 0usize;
    while i < data.len() {
        let b = data[i];
        if b & 0x80 != 0 {
            if (b & 0xF0) == 0xF0 {
                // System messages: ignore byte-by-byte; resync on 0xF7
                if b == 0xF7 { *running_status = None; }
                i += 1;
                continue;
            }
            *running_status = Some(b & 0xF0);
            i += 1;
            continue;
        }
        let status = match *running_status {
            Some(s) => s,
            None => { i += 1; continue; }
        };
        // 0x80/0x90/0xA0/0xB0/0xE0 carry 2 data bytes; 0xC0/0xD0 carry 1
        let need = if status == 0xC0 || status == 0xD0 { 1 } else { 2 };
        if i + need > data.len() { break; }
        let d1 = data[i];
        let d2 = if need >= 2 { data[i + 1] } else { 0 };
        match status {
            0x80 => out.push(MidiEvent::NoteOff { note: d1 }),
            0x90 => {
                if d2 == 0 {
                    out.push(MidiEvent::NoteOff { note: d1 });
                } else {
                    out.push(MidiEvent::NoteOn { note: d1, velocity: d2 });
                }
            }
            0xB0 => {
                if d1 == 64 {
                    out.push(MidiEvent::Sustain { down: d2 >= 64 });
                } else if d1 == 1 {
                    out.push(MidiEvent::ModWheel { value: d2 as f32 / 127.0 });
                }
            }
            0xC0 => {
                out.push(MidiEvent::ProgramChange { program: d1 & 0x7F });
            }
            0xE0 => {
                let raw = ((d2 as u16) << 7) | (d1 as u16);
                let value = (raw as f32 - 8192.0) / 8192.0;
                out.push(MidiEvent::PitchBend { value });
            }
            _ => {}
        }
        i += need;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(data: &[u8]) -> Vec<MidiEvent> {
        let mut rs = None;
        let mut out = Vec::new();
        parse_midi(data, &mut rs, &mut out);
        out
    }

    #[test]
    fn note_on() {
        assert_eq!(run(&[0x90, 60, 100]), vec![MidiEvent::NoteOn { note: 60, velocity: 100 }]);
    }

    #[test]
    fn note_off() {
        assert_eq!(run(&[0x80, 60, 40]), vec![MidiEvent::NoteOff { note: 60 }]);
    }

    #[test]
    fn note_on_velocity_zero_is_note_off() {
        assert_eq!(run(&[0x90, 60, 0]), vec![MidiEvent::NoteOff { note: 60 }]);
    }

    #[test]
    fn sustain_down_and_up() {
        let mut rs = None;
        let mut out = Vec::new();
        parse_midi(&[0xB0, 64, 127], &mut rs, &mut out);
        parse_midi(&[0xB0, 64, 0], &mut rs, &mut out);
        assert_eq!(out, vec![MidiEvent::Sustain { down: true }, MidiEvent::Sustain { down: false }]);
    }

    #[test]
    fn modwheel_scaling() {
        assert_eq!(run(&[0xB0, 1, 127]), vec![MidiEvent::ModWheel { value: 1.0 }]);
        assert_eq!(run(&[0xB0, 1, 0]), vec![MidiEvent::ModWheel { value: 0.0 }]);
    }

    #[test]
    fn pitch_bend_center_and_extremes() {
        // center raw = 8192 => msb=64, lsb=0
        let ev = run(&[0xE0, 0, 64]);
        assert!(matches!(ev[0], MidiEvent::PitchBend { value } if (value - 0.0).abs() < 1e-6));
        // full down raw = 0
        let ev = run(&[0xE0, 0, 0]);
        assert!(matches!(ev[0], MidiEvent::PitchBend { value } if (value + 1.0).abs() < 1e-3));
        // full up raw = 16383 => msb=127, lsb=127
        let ev = run(&[0xE0, 127, 127]);
        assert!(matches!(ev[0], MidiEvent::PitchBend { value } if (value - 1.0).abs() < 1e-3));
    }

    #[test]
    fn running_status_across_split_messages() {
        let mut rs = None;
        let mut out = Vec::new();
        parse_midi(&[0x90, 60, 100], &mut rs, &mut out);
        parse_midi(&[62, 90], &mut rs, &mut out); // running status note on
        assert_eq!(out, vec![MidiEvent::NoteOn { note: 60, velocity: 100 }, MidiEvent::NoteOn { note: 62, velocity: 90 }]);
    }

    #[test]
    fn program_change() {
        assert_eq!(run(&[0xC0, 42]), vec![MidiEvent::ProgramChange { program: 42 }]);
        assert_eq!(run(&[0xC0, 0]), vec![MidiEvent::ProgramChange { program: 0 }]);
        // running status carries program change too
        let mut rs = None;
        let mut out = Vec::new();
        parse_midi(&[0xC0, 5], &mut rs, &mut out);
        parse_midi(&[9], &mut rs, &mut out);
        assert_eq!(out, vec![MidiEvent::ProgramChange { program: 5 }, MidiEvent::ProgramChange { program: 9 }]);
    }

    #[test]
    fn truncated_and_garbage_ignored() {
        let mut rs = None;
        let mut out = Vec::new();
        parse_midi(&[0x90], &mut rs, &mut out); // truncated
        parse_midi(&[0xFF, 0x00], &mut rs, &mut out); // garbage
        assert!(out.is_empty());
    }
}
