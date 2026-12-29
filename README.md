# AI LSTM Music Generator

A deep learning **symbolic music generation system** built with **PyTorch** and **music21**. It learns melodic and harmonic patterns from MIDI files using a multi-layer **LSTM (Long Short-Term Memory)** network, composes original note and chord sequences, and exports them as both **MIDI (`.mid`)** and **synthesized WAV audio (`.wav`)**.

---

## Key Features

- **Automatic MIDI Dataset Handling**: Reads `.mid` / `.midi` files from `data/midi/`. If the folder is empty, it automatically generates a starter corpus of 8 classical-inspired piano pieces (Bach-style preludes, waltzes, canons, and nocturnes) so training works out of the box.
- **Symbolic Preprocessing (`music21`)**: Extracts individual note pitches (e.g., `C4`, `F#5`) and polyphonic chords (encoded via `normalOrder`), builds vocabulary mappings (`note_to_int` / `int_to_note`), and constructs sliding-window training sequences.
- **PyTorch LSTM Architecture**: `MusicLSTM` combines a learned token embedding layer (`nn.Embedding`), a 2-layer stacked `nn.LSTM` with dropout regularization, and a linear projection head trained with `CrossEntropyLoss` and `Adam`.
- **Temperature-Controlled Generation**: Samples new musical sequences from the trained model with configurable `--temperature` (controlling creativity vs. predictability) and `--num-notes`.
- **Built-in MIDI & WAV Audio Export**: Saves generated compositions as standard `.mid` files **and** synthesizes playable polyphonic `.wav` audio directly using NumPy & SciPy (additive harmonics + ADSR envelope)—no external SoundFont or FluidSynth installation required.

---

## Pipeline Architecture

1. **Data Collection (`dataset.py`)**: Loads MIDI files from `data/midi/` (or creates the starter dataset).
2. **Sequence Encoding (`dataset.py`)**: Tokenizes notes/chords and creates `(seq_length -> next_token)` training pairs.
3. **Model Training (`train.py`, `model.py`)**: Trains `MusicLSTM` on CPU or CUDA GPU and saves weights + vocabulary to `checkpoints/music_lstm.pt`.
4. **Music Generation & Synthesis (`generate.py`)**: Autoregressively samples new tokens, reconstructs a `music21.stream.Stream`, writes `output/generated_music.mid`, and renders `output/generated_music.wav`.

---

## Project Structure

```text
ai-lstm-music-generator/
├── dataset.py                  # MIDI parsing, starter corpus generator & sequence builder
├── model.py                    # MusicLSTM PyTorch neural network
├── train.py                    # Training loop & checkpoint saving
├── generate.py                 # Sequence sampling, MIDI export & WAV synthesizer
├── requirements.txt            # Python dependencies
├── data/midi/                  # Training MIDI files
├── checkpoints/                # Saved model checkpoints (music_lstm.pt)
├── output/                     # Generated .mid and .wav files
└── README.md
```

---

## Installation & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py --epochs 40 --seq-length 16 --batch-size 32
```
*(To train on your own music, place `.mid` or `.midi` files into `data/midi/` and re-run `train.py`.)*

### 3. Generate New Music (MIDI + WAV)
```bash
python generate.py --num-notes 80 --temperature 0.85
```
Outputs are saved to:
- `output/generated_music.mid`
- `output/generated_music.wav`

---

## Tech Stack

- **Python 3.11+**
- **PyTorch** (`nn.Embedding`, `nn.LSTM`, `Adam`)
- **music21** (MIDI parsing & stream construction)
- **NumPy & SciPy** (Array processing & WAV audio synthesis)
