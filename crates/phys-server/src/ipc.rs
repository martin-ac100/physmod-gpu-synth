use anyhow::Result;
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    response::IntoResponse,
    routing::get,
    Router,
};
use phys_shared::ipc::{ClientMsg, FullSynthState, ServerMsg};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::broadcast;
use tracing::info;

use crate::midi::{MidiEvent, MidiManager};
use crate::{SynthCommand, SynthShared};

/// Shared handles for all WebSocket client sessions + the telemetry task.
#[derive(Clone)]
pub struct IpcHub {
    /// Synth command stream consumed by the GPU render thread.
    pub cmd_tx: std::sync::mpsc::Sender<SynthCommand>,
    /// RT-shared state (quantum, underruns, snapshot).
    pub shared: Arc<SynthShared>,
    /// Broadcast channel for `ServerMsg` JSON fan-out to all clients.
    pub events: broadcast::Sender<ServerMsg>,
    /// MIDI manager (kept for dynamic port selection).
    pub midi: Arc<Mutex<MidiManager>>,
    /// MIDI event bridge sender (used when reconnecting ports).
    pub midi_tx: std::sync::mpsc::Sender<MidiEvent>,
}

pub async fn run_ipc_server(addr: &str, hub: IpcHub) -> Result<()> {
    let app = Router::new()
        .route("/ws", get(ws_handler))
        .with_state(hub);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("WebSocket IPC listening on ws://{}/ws", addr);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(hub): State<IpcHub>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, hub))
}

async fn handle_socket(mut socket: WebSocket, hub: IpcHub) {
    let mut rx = hub.events.subscribe();

    // Send the current state snapshot immediately on connect.
    send_msg(&mut socket, &ServerMsg::StateSnapshot {
        state: read_snapshot(&hub),
    })
    .await;

    loop {
        tokio::select! {
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        if let Ok(client) = serde_json::from_str::<ClientMsg>(&text) {
                            handle_client_msg(&hub, client, &mut socket).await;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Err(_)) => break,
                    // Ping/Pong/Binary are handled by axum internals or ignored.
                    Some(Ok(_)) => {}
                }
            }
            broadcast = rx.recv() => {
                match broadcast {
                    Ok(msg) => send_msg(&mut socket, &msg).await,
                    Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    }
}

async fn handle_client_msg(hub: &IpcHub, msg: ClientMsg, socket: &mut WebSocket) {
    match msg {
        ClientMsg::GetState => {
            send_msg(
                socket,
                &ServerMsg::StateSnapshot {
                    state: read_snapshot(hub),
                },
            )
            .await;
        }
        ClientMsg::SelectMidiPort { name } => {
            let tx = hub.midi_tx.clone();
            let result = {
                let mut midi = hub.midi.lock().unwrap();
                midi.connect_port(&name, tx)
            };
            match result {
                Ok(()) => {
                    hub.shared.state.lock().unwrap().full.selected_midi_port = Some(name);
                    let _ = hub.events.send(ServerMsg::StateSnapshot {
                        state: read_snapshot(hub),
                    });
                }
                Err(e) => {
                    let _ = hub.events.send(ServerMsg::Error {
                        message: format!("MIDI connect failed: {e:#}"),
                    });
                }
            }
        }
        ClientMsg::RefreshMidiPorts => {
            // Hot-plug support: rescan ALSA input ports and push the fresh
            // list to every client (the web UI's MIDI dropdown repopulates
            // from the snapshot). The selection itself is untouched — the
            // user re-picks from the refreshed list if their port vanished.
            match MidiManager::list_ports() {
                Ok(ports) => {
                    hub.shared.state.lock().unwrap().full.midi_ports = ports;
                    let _ = hub.events.send(ServerMsg::StateSnapshot {
                        state: read_snapshot(hub),
                    });
                }
                Err(e) => {
                    let _ = hub.events.send(ServerMsg::Error {
                        message: format!("MIDI port scan failed: {e:#}"),
                    });
                }
            }
        }
        // Everything else is routed to the render thread as a synth command.
        // Note: SetInstrument is applied (incl. GPU IR upload) by the render
        // thread on the next block.
        ClientMsg::SetInstrument { instrument } => {
            let _ = hub.cmd_tx.send(SynthCommand::SetInstrument(instrument));
        }
        ClientMsg::SelectPreset { program } => {
            let _ = hub.cmd_tx.send(SynthCommand::SelectPreset(program));
        }
        ClientMsg::UpdateParams { params } => {
            let _ = hub.cmd_tx.send(SynthCommand::UpdateParams(params));
        }
        ClientMsg::SetMasterGain { gain } => {
            let _ = hub.cmd_tx.send(SynthCommand::SetMasterGain(gain));
        }
        ClientMsg::SetSustain { down } => {
            let _ = hub.cmd_tx.send(SynthCommand::SetSustain(down));
        }
        ClientMsg::SetModWheel { value } => {
            let _ = hub.cmd_tx.send(SynthCommand::SetModWheel(value));
        }
        ClientMsg::NoteOn { note, velocity } => {
            let _ = hub.cmd_tx.send(SynthCommand::NoteOn(note, velocity));
        }
        ClientMsg::NoteOff { note } => {
            let _ = hub.cmd_tx.send(SynthCommand::NoteOff(note));
        }
        ClientMsg::Panic => {
            let _ = hub.cmd_tx.send(SynthCommand::Panic);
        }
    }
}

fn read_snapshot(hub: &IpcHub) -> FullSynthState {
    hub.shared.state.lock().unwrap().full.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use phys_shared::gpu_types::InstrumentKind;
    use std::sync::atomic::Ordering;

    /// Regression: when the render thread applies a display-affecting command
    /// (instrument switch, etc.) it bumps `snap_gen`; the telemetry task must
    /// then push a fresh StateSnapshot so frontends update without a reconnect.
    #[tokio::test]
    async fn telemetry_pushes_snapshot_when_gen_changes() {
        let shared = Arc::new(SynthShared::new());
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let (midi_tx, midi_rx) = std::sync::mpsc::channel();
        let events = broadcast::channel::<ServerMsg>(16).0;
        let hub = IpcHub {
            cmd_tx,
            shared: shared.clone(),
            events: events.clone(),
            midi: Arc::new(Mutex::new(MidiManager::new())),
            midi_tx,
        };
        let mut rx = events.subscribe();
        spawn_telemetry(hub);
        drop(cmd_rx);
        drop(midi_rx);

        // Wait for the first tick to prove the task is alive.
        let msg = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("telemetry task produced nothing within 2s")
            .expect("broadcast recv failed");
        assert!(matches!(msg, ServerMsg::Telemetry { .. }));

        // Simulate the render thread applying an instrument change.
        {
            let mut snap = shared.state.lock().unwrap();
            snap.full.instrument = InstrumentKind::Organ;
        }
        shared.snap_gen.fetch_add(1, Ordering::Relaxed);

        // The next tick must deliver a StateSnapshot carrying the new instrument.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            let msg = tokio::time::timeout_at(deadline, rx.recv())
                .await
                .expect("no snapshot pushed within 2s of gen bump")
                .expect("broadcast recv failed");
            match msg {
                ServerMsg::StateSnapshot { state } => {
                    assert_eq!(state.instrument, InstrumentKind::Organ);
                    break;
                }
                _ => continue, // interleaved telemetry ticks are fine
            }
        }
    }
}

async fn send_msg(socket: &mut WebSocket, msg: &ServerMsg) {
    if let Ok(json) = serde_json::to_string(msg) {
        let _ = socket.send(Message::Text(json)).await;
    }
}

/// Periodically broadcast telemetry (voices, GPU time, output peaks) to all clients.
/// When the render thread bumps `snap_gen` (instrument/sustain/params/gain changes),
/// a fresh StateSnapshot is pushed instead of waiting for a client reconnect.
pub fn spawn_telemetry(hub: IpcHub) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        let mut last_gen = 0u64;
        loop {
            interval.tick().await;
            let snap = hub.shared.state.lock().unwrap();
            let gen = hub.shared.snap_gen.load(std::sync::atomic::Ordering::Relaxed);
            if gen != last_gen {
                last_gen = gen;
                let _ = hub.events.send(ServerMsg::StateSnapshot {
                    state: snap.full.clone(),
                });
            }
            let _ = hub.events.send(ServerMsg::Telemetry {
                active_voices: snap.full.active_voices,
                gpu_time_us: snap.full.gpu_time_us,
                peak_l: snap.peak_l,
                peak_r: snap.peak_r,
            });
        }
    });
}