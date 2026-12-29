"""
Task 3: Generate new music sequences from the trained LSTM,
export to MIDI (.mid), and synthesize playable WAV audio (.wav).
"""

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
from music21 import chord, instrument, note, pitch, stream
from scipy.io import wavfile

from model import MusicLSTM


def tokens_to_stream(tokens: List[str], step_duration: float = 0.5) -> stream.Stream:
    """Convert generated note/chord tokens into a music21 Stream."""
    output_notes = []
    offset = 0.0

    for pattern in tokens:
        if ("." in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split(".")
            chord_notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                chord_notes.append(new_note)
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            new_chord.quarterLength = step_duration
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.quarterLength = step_duration
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
        offset += step_duration

    midi_stream = stream.Stream(output_notes)
    return midi_stream


def synthesize_wav_from_stream(
    midi_stream: stream.Stream, wav_path: Path, sample_rate: int = 22050, bpm: float = 120.0
) -> None:
    """Synthesize a clean piano-like WAV audio file directly from a music21 Stream."""
    sec_per_quarter = 60.0 / bpm
    total_quarters = float(midi_stream.highestTime) + 1.0
    total_samples = int(total_quarters * sec_per_quarter * sample_rate)
    audio = np.zeros(total_samples, dtype=np.float32)

    for element in midi_stream.flatten().notes:
        start_sec = float(element.offset) * sec_per_quarter
        dur_sec = max(0.15, float(element.quarterLength) * sec_per_quarter)
        start_idx = int(start_sec * sample_rate)
        num_samples = int(dur_sec * sample_rate)
        if start_idx + num_samples > total_samples:
            num_samples = total_samples - start_idx
        if num_samples <= 0:
            continue

        t = np.linspace(0, dur_sec, num_samples, endpoint=False)
        # Simple piano-like ADSR envelope
        attack = max(1, int(0.02 * sample_rate))
        env = np.exp(-3.0 * t / dur_sec)
        env[: min(attack, num_samples)] *= np.linspace(0, 1, min(attack, num_samples))

        if isinstance(element, note.Note):
            freqs = [element.pitch.frequency]
        elif isinstance(element, chord.Chord):
            freqs = [p.frequency for p in element.pitches]
        else:
            continue

        tone = np.zeros(num_samples, dtype=np.float32)
        for f in freqs:
            # Fundamental + soft 2nd & 3rd harmonics
            tone += (
                0.70 * np.sin(2 * np.pi * f * t)
                + 0.20 * np.sin(2 * np.pi * 2 * f * t)
                + 0.10 * np.sin(2 * np.pi * 3 * f * t)
            )
        tone = (tone / max(1, len(freqs))) * env * 0.4
        audio[start_idx : start_idx + num_samples] += tone

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.85

    pcm = (audio * 32767).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(wav_path), sample_rate, pcm)


def generate_music(
    checkpoint_path: Path,
    midi_out: Path,
    wav_out: Path,
    num_notes: int = 80,
    temperature: float = 0.85,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = MusicLSTM(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    int_to_note = ckpt["int_to_note"]
    pattern = list(ckpt["seed_sequence"])
    generated_tokens: List[str] = []

    with torch.no_grad():
        for _ in range(num_notes):
            x = torch.tensor([pattern], dtype=torch.long, device=device)
            logits = model(x) / max(0.1, temperature)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            next_idx = int(torch.multinomial(probs, num_samples=1).item())
            generated_tokens.append(int_to_note[next_idx])
            pattern = pattern[1:] + [next_idx]

    midi_stream = tokens_to_stream(generated_tokens)
    midi_out.parent.mkdir(parents=True, exist_ok=True)
    midi_stream.write("midi", fp=str(midi_out))
    synthesize_wav_from_stream(midi_stream, wav_out)

    print(f"Generated {len(generated_tokens)} musical tokens.")
    print(f"Saved MIDI file : {midi_out}")
    print(f"Saved WAV audio : {wav_out}")


def main() -> None:
    base_dir = Path(__file__).parent
    parser = argparse.ArgumentParser(description="Generate MIDI & WAV music using trained LSTM")
    parser.add_argument("--checkpoint", type=str, default=str(base_dir / "checkpoints" / "music_lstm.pt"))
    parser.add_argument("--midi-out", type=str, default=str(base_dir / "output" / "generated_music.mid"))
    parser.add_argument("--wav-out", type=str, default=str(base_dir / "output" / "generated_music.wav"))
    parser.add_argument("--num-notes", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.85)
    args = parser.parse_args()

    generate_music(
        checkpoint_path=Path(args.checkpoint),
        midi_out=Path(args.midi_out),
        wav_out=Path(args.wav_out),
        num_notes=args.num_notes,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
