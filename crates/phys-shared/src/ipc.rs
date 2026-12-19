use serde::{Deserialize, Serialize};
use crate::bank::PresetInfo;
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
    /// Factory preset bank (128 programs, 0..127) — populated at startup from
    /// `bank::factory_bank()`; the web UI renders it as a program list.
    pub presets: Vec<PresetInfo>,
    /// Index of the currently selected preset (MIDI Program Change / IPC
    /// SelectPreset). Direct param tweaks do NOT clear it — it tracks the
    /// last bank selection, not param provenance.
    pub preset_index: u8,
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
            presets: vec![],
            preset_index: 0,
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
    /// Select factory preset by program number (0..127; clamped server-side).
    /// Loads the preset's engine + params and uploads its IR.
    SelectPreset { program: u8 },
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
        let v: ClientMsg = serde_json::from_str(r#"{"type":"select_preset","program":42}"#).unwrap();
        assert!(matches!(v, ClientMsg::SelectPreset { program: 42 }));
        let j = serde_json::to_string(&ClientMsg::SelectPreset { program: 7 }).unwrap();
        assert_eq!(j, r#"{"type":"select_preset","program":7}"#);
    }
}
