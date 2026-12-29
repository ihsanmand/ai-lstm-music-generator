"""
Task 3: MIDI data collection & preprocessing with music21.
Automatically creates a starter classical-style MIDI dataset if data/midi is empty.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from music21 import chord, converter, instrument, note, stream


def generate_starter_midi_dataset(midi_dir: Path) -> List[Path]:
    """Generate a starter collection of classical/melodic MIDI files using music21."""
    midi_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # Define several classical-inspired chord progressions & melodic motifs
    progressions = [
        ("bach_prelude_c", ["C4", "E4", "G4", "C5", "E5", "G4", "C5", "E5"], [["C3", "E3", "G3"], ["F3", "A3", "C4"], ["G3", "B3", "D4"], ["C3", "E3", "G3"]]),
        ("minor_sonata", ["A4", "C5", "E5", "A5", "G#5", "E5", "C5", "A4"], [["A2", "C3", "E3"], ["D3", "F3", "A3"], ["E3", "G#3", "B3"], ["A2", "C3", "E3"]]),
        ("waltz_in_g", ["G4", "B4", "D5", "G5", "F#5", "D5", "B4", "G4"], [["G3", "B3", "D4"], ["C3", "E3", "G3"], ["D3", "F#3", "A3"], ["G3", "B3", "D4"]]),
        ("canon_motif", ["F#5", "E5", "D5", "C#5", "B4", "A4", "B4", "C#5"], [["D3", "F#3", "A3"], ["A2", "C#3", "E3"], ["B2", "D3", "F#3"], ["F#2", "A2", "C#3"]]),
        ("nocturne_eb", ["Eb4", "G4", "Bb4", "Eb5", "D5", "C5", "Bb4", "G4"], [["Eb3", "G3", "Bb3"], ["Ab3", "C4", "Eb4"], ["Bb3", "D4", "F4"], ["Eb3", "G3", "Bb3"]]),
        ("baroque_dm", ["D4", "F4", "A4", "D5", "C#5", "A4", "F4", "D4"], [["D3", "F3", "A3"], ["G3", "Bb3", "D4"], ["A3", "C#4", "E4"], ["D3", "F3", "A3"]]),
        ("pastoral_f", ["F4", "A4", "C5", "F5", "E5", "D5", "C5", "A4"], [["F3", "A3", "C4"], ["Bb3", "D4", "F4"], ["C4", "E4", "G4"], ["F3", "A3", "C4"]]),
        ("etude_em", ["E4", "G4", "B4", "E5", "D#5", "B4", "G4", "E4"], [["E3", "G3", "B3"], ["A3", "C4", "E4"], ["B3", "D#4", "F#4"], ["E3", "G3", "B3"]]),
    ]

    for name, melody, chords in progressions:
        s = stream.Stream()
        s.append(instrument.Piano())
        offset = 0.0
        for repeat in range(3):
            for ch_notes in chords:
                c = chord.Chord(ch_notes)
                c.quarterLength = 1.0
                c.offset = offset
                s.append(c)
                # Add 2 melody notes over each chord
                idx1 = (repeat * 2) % len(melody)
                idx2 = (idx1 + 1) % len(melody)
                for sub_i, pitch_name in enumerate([melody[idx1], melody[idx2]]):
                    n = note.Note(pitch_name)
                    n.quarterLength = 0.5
                    n.offset = offset + sub_i * 0.5
                    s.append(n)
                offset += 1.0

        out_path = midi_dir / f"{name}.mid"
        s.write("midi", fp=str(out_path))
        created.append(out_path)

    return created


def extract_notes_from_midi(midi_dir: Path) -> List[str]:
    """Parse all .mid/.midi files in midi_dir and extract note/chord tokens."""
    midi_files = sorted(list(midi_dir.glob("*.mid")) + list(midi_dir.glob("*.midi")))
    if not midi_files:
        print(f"No MIDI files found in {midi_dir}. Generating starter classical dataset...")
        midi_files = generate_starter_midi_dataset(midi_dir)

    notes: List[str] = []
    for file_path in midi_files:
        try:
            midi = converter.parse(str(file_path))
        except Exception as exc:
            print(f"Skipping {file_path.name}: {exc}")
            continue

        parts = instrument.partitionByInstrument(midi)
        elements = parts.parts[0].recurse() if parts else midi.flatten().notes

        for element in elements:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append(".".join(str(n) for n in element.normalOrder))

    if len(notes) < 40:
        raise ValueError("Not enough notes extracted from MIDI dataset to form training sequences.")
    return notes


def prepare_sequences(
    notes: List[str], seq_length: int = 32
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], Dict[int, str]]:
    """Encode note tokens into integer input/target sequences."""
    pitchnames = sorted(set(notes))
    note_to_int = {token: idx for idx, token in enumerate(pitchnames)}
    int_to_note = {idx: token for idx, token in enumerate(pitchnames)}

    network_input: List[List[int]] = []
    network_output: List[int] = []

    for i in range(len(notes) - seq_length):
        seq_in = notes[i : i + seq_length]
        seq_out = notes[i + seq_length]
        network_input.append([note_to_int[ch] for ch in seq_in])
        network_output.append(note_to_int[seq_out])

    x = np.array(network_input, dtype=np.int64)
    y = np.array(network_output, dtype=np.int64)
    return x, y, note_to_int, int_to_note
