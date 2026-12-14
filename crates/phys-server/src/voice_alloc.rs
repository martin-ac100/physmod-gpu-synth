use phys_shared::gpu_types::{VoiceState, MAX_VOICES};

pub struct VoiceAllocator {
    pub voices: [VoiceState; MAX_VOICES],
    notes: [Option<u8>; MAX_VOICES],
    sustained: [bool; MAX_VOICES],
    ages: [u64; MAX_VOICES],
    tick: u64,
    pub sustain_pedal: bool,
}

impl Default for VoiceAllocator {
    fn default() -> Self {
        Self {
            voices: [VoiceState::default(); MAX_VOICES],
            notes: [None; MAX_VOICES],
            sustained: [false; MAX_VOICES],
            ages: [0; MAX_VOICES],
            tick: 0,
            sustain_pedal: false,
        }
    }
}

impl VoiceAllocator {
    /// P8: `instrument` stamps the voice's own physics branch (multi-timbral —
    /// the shader branches on this field, not the global uniform).
    pub fn note_on(&mut self, note: u8, velocity: u8, instrument: u32) -> usize {
        self.tick += 1;
        let idx = self
            .voices
            .iter()
            .position(|v| v.active == 0)
            .unwrap_or_else(|| {
                self.ages
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, &age)| age)
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            });

        let freq_hz = 440.0 * 2.0_f32.powf((note as f32 - 69.0) / 12.0);
        let exciter_samples = ((48_000.0 / freq_hz).clamp(32.0, 1024.0)) as u32;

        self.voices[idx] = VoiceState {
            freq_hz,
            velocity: (velocity as f32 / 127.0).clamp(0.05, 1.0),
            gate: 1,
            active: 1,
            write_pos: 0,
            exciter_samples,
            rng_state: (self.tick as u32).wrapping_mul(2654435761) ^ (note as u32 + 1),
            age_samples: 0,
            lp_state: 0.0,
            ap_state1: 0.0,
            ap_state2: 0.0,
            env_level: 0.0,
            phase_main: 0.0,
            phase_sub: 0.0,
            phase_sup: 0.0,
            energy: 1.0,
            modal_y1: [0.0; 4],
            modal_y2: [0.0; 4],
            modal_y3: [0.0; 4],
            modal_y4: [0.0; 4],
            fd_x_prev: 0.0,
            fd_y_prev: 0.0,
            fd2_x_prev: 0.0,
            fd2_y_prev: 0.0,
            instrument,
            _p1: 0,
            _p2: 0,
            _p3: 0,
        };
        self.notes[idx] = Some(note);
        self.sustained[idx] = false;
        self.ages[idx] = self.tick;
        idx
    }

    pub fn note_off(&mut self, note: u8) {
        for (i, n) in self.notes.iter().enumerate() {
            if *n == Some(note) && self.voices[i].gate == 1 {
                if self.sustain_pedal {
                    self.sustained[i] = true;
                } else {
                    self.voices[i].gate = 0;
                }
            }
        }
    }

    pub fn set_sustain(&mut self, down: bool) {
        self.sustain_pedal = down;
        if !down {
            for i in 0..MAX_VOICES {
                if self.sustained[i] {
                    self.sustained[i] = false;
                    self.voices[i].gate = 0;
                }
            }
        }
    }

    pub fn panic(&mut self) {
        self.sustain_pedal = false;
        for i in 0..MAX_VOICES {
            self.voices[i] = VoiceState::default();
            self.notes[i] = None;
            self.sustained[i] = false;
        }
    }

    pub fn active_count(&self) -> usize {
        self.voices.iter().filter(|v| v.active != 0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sustain_pedal_and_256_voice_stealing() {
        let mut alloc = VoiceAllocator::default();
        alloc.set_sustain(true);
        let idx = alloc.note_on(60, 100, 4);
        alloc.note_off(60);
        assert_eq!(alloc.voices[idx].gate, 1);
        // P8: the voice carries its own instrument stamp.
        assert_eq!(alloc.voices[idx].instrument, 4);

        alloc.set_sustain(false);
        assert_eq!(alloc.voices[idx].gate, 0);

        // Fill every remaining slot: 255 fresh voices + the released sustain
        // voice at idx = 256 active.
        for i in 0..255 {
            alloc.note_on(36 + (i as u8 % 48), 90, 0);
        }
        assert_eq!(alloc.active_count(), 256);

        // One more note with all slots busy steals the OLDEST voice (the
        // released sustain voice, tick 1) — capacity stays pinned at 256.
        alloc.note_on(60, 100, 0);
        assert_eq!(alloc.active_count(), 256);
        assert_eq!(alloc.voices[idx].active, 1);
        assert_eq!(alloc.notes[idx], Some(60));
    }
}
