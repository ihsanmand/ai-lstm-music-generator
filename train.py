"""
Task 3: Train the LSTM music generation model on MIDI data.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import extract_notes_from_midi, prepare_sequences
from model import MusicLSTM


def train(
    midi_dir: Path,
    checkpoint_path: Path,
    seq_length: int = 16,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 0.003,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    notes = extract_notes_from_midi(midi_dir)
    x_np, y_np, note_to_int, int_to_note = prepare_sequences(notes, seq_length=seq_length)
    vocab_size = len(note_to_int)
    print(f"Extracted {len(notes)} tokens | Vocab size: {vocab_size} | Sequences: {len(x_np)}")

    dataset = TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = MusicLSTM(vocab_size=vocab_size, embed_dim=64, hidden_dim=192, num_layers=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)

        avg_loss = total_loss / len(dataset)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d}/{epochs:03d} | Loss: {avg_loss:.4f}")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab_size": vocab_size,
            "embed_dim": 64,
            "hidden_dim": 192,
            "num_layers": 2,
            "seq_length": seq_length,
            "note_to_int": note_to_int,
            "int_to_note": int_to_note,
            "seed_sequence": x_np[0].tolist(),
        },
        checkpoint_path,
    )
    print(f"Saved trained model checkpoint to {checkpoint_path}")


def main() -> None:
    base_dir = Path(__file__).parent
    parser = argparse.ArgumentParser(description="Train LSTM for AI Music Generation")
    parser.add_argument("--midi-dir", type=str, default=str(base_dir / "data" / "midi"))
    parser.add_argument("--checkpoint", type=str, default=str(base_dir / "checkpoints" / "music_lstm.pt"))
    parser.add_argument("--seq-length", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()

    train(
        midi_dir=Path(args.midi_dir),
        checkpoint_path=Path(args.checkpoint),
        seq_length=args.seq_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
