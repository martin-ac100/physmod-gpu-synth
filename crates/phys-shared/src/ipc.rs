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
