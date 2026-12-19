use serde::{Deserialize, Serialize};
use crate::gpu_types::{GlobalUniforms, InstrumentKind, InstrumentParams};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FullSynthState {
    pub instrument: InstrumentKind,
    pub globals: GlobalUniforms,
    pub params: InstrumentParams,
    pub midi_ports: Vec<String>,
    pub selected_midi_port: Option<String>,
    pub active_voices: usize,
    pub gpu_time_us: u32,
}

impl Default for FullSynthState {
    fn default() -> Self {
        Self {
            instrument: InstrumentKind::Piano,
            globals: GlobalUniforms::default(),
            params: InstrumentParams::default(),
            midi_ports: vec![],
            selected_midi_port: None,
            active_voices: 0,
            gpu_time_us: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMsg {
    GetState,
    SelectMidiPort { name: String },
    /// Rescan ALSA for MIDI input ports (hot-plug support): the server
    /// refreshes `FullSynthState.midi_ports` and broadcasts a new snapshot.
    RefreshMidiPorts,
    SetInstrument { instrument: InstrumentKind },
    UpdateParams { params: InstrumentParams },
    SetMasterGain { gain: f32 },
    SetSustain { down: bool },
    SetModWheel { value: f32 },
    NoteOn { note: u8, velocity: u8 },
    NoteOff { note: u8 },
    Panic,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMsg {
    StateSnapshot { state: FullSynthState },
    Telemetry { active_voices: usize, gpu_time_us: u32, peak_l: f32, peak_r: f32 },
    Error { message: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the JSON wire format the zero-build web UI depends on:
    /// `tag = "type"` + snake_case variants. If these strings drift, the
    /// web UI's MIDI input switching silently breaks.
    #[test]
    fn client_msg_wire_format() {
        let v: ClientMsg =
            serde_json::from_str(r#"{"type":"select_midi_port","name":"USB Keyboard"}"#).unwrap();
        assert!(matches!(v, ClientMsg::SelectMidiPort { name } if name == "USB Keyboard"));
        let v: ClientMsg = serde_json::from_str(r#"{"type":"refresh_midi_ports"}"#).unwrap();
        assert!(matches!(v, ClientMsg::RefreshMidiPorts));
        let j = serde_json::to_string(&ClientMsg::SelectMidiPort { name: "X".to_string() }).unwrap();
        assert_eq!(j, r#"{"type":"select_midi_port","name":"X"}"#);
        let j = serde_json::to_string(&ClientMsg::RefreshMidiPorts).unwrap();
        assert_eq!(j, r#"{"type":"refresh_midi_ports"}"#);
    }
}
