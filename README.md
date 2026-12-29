# Task 3: Music Generation with AI

A PyTorch **LSTM** music generator trained on MIDI note & chord sequences parsed with `music21`. It exports newly composed music as both `.mid` (MIDI) and `.wav` (synthesized audio).

## Files
- `dataset.py` — Loads `.mid`/`.midi` files from `data/midi/` (auto-generates a starter classical dataset if empty) and builds note/chord training sequences.
- `model.py` — `MusicLSTM` PyTorch neural network.
- `train.py` — Trains the LSTM and saves `checkpoints/music_lstm.pt`.
- `generate.py` — Samples new note sequences and writes `output/generated_music.mid` and `output/generated_music.wav`.

## How to Run

1. Train the model:
```powershell
..\.venv\Scripts\python.exe train.py --epochs 40
```

2. Generate new music (MIDI + WAV):
```powershell
..\.venv\Scripts\python.exe generate.py --num-notes 80
```
