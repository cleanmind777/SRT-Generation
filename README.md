---
license: mit
---

## Introduction

This repository contains ONNX models for
[Paraformer](https://arxiv.org/abs/2206.08317) and a small Python utility
script to run offline speech recognition and generate `.srt` subtitle files.

The actual recognition logic is powered by
[`sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx).

## Files in this folder

- **`model.onnx`**: Paraformer acoustic model.
- **`tokens.txt`**: Token list used by the model.
- **`test_paraformer.py`**: Python script to:
  - Transcribe 16‑bit PCM WAV files using the Paraformer model.
  - Generate `.srt` subtitle files with multiple segments per file.
- **`requirements.txt`**: Python dependencies needed to run the script.
- **`test_wavs/`**: Example WAV files and generated subtitles.

## Requirements

- Python 3.8 or newer
- `pip` available on your PATH
- (Optional but recommended) [`ffmpeg`](https://ffmpeg.org/) installed and on PATH,
  for converting video/audio files to WAV.

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Basic usage (single WAV file)

From this directory:

```bash
python test_paraformer.py path/to/audio.wav
```

This expects:

- `audio.wav` is a 16‑bit PCM WAV file (any sample rate is OK).
- It can be mono or multi‑channel; multi‑channel audio is automatically
  down‑mixed to mono inside the script.

After running, you will get:

- The transcription printed in the terminal.
- A subtitle file next to the audio, e.g.:
  - Input: `audio.wav`
  - Output: `audio.srt`

The `.srt` file contains multiple numbered subtitle entries. Since the model
does not provide word‑level timestamps, the script:

- Splits the text into short segments (using punctuation and length).
- Distributes the total audio duration across segments proportionally to
  their text length.

This produces **approximate** subtitle timings that are usually acceptable
for quick viewing or initial editing.

## Batch processing many WAV files

You can pass multiple WAV files at once:

```bash
python test_paraformer.py test_wavs/*.wav
```

Each input `xyz.wav` will produce a corresponding `xyz.srt`.

## Using video or non‑WAV audio files

This project does not read video files directly. Instead, convert or extract
audio to WAV with `ffmpeg`, then run `test_paraformer.py` on the WAV files.

Examples:

```bash
# Convert a single MP4 video to 16 kHz mono WAV
ffmpeg -i input.mp4 -ac 1 -ar 16000 -acodec pcm_s16le input.wav

# Convert all MP4 files in the current directory
for f in *.mp4; do
  ffmpeg -i "$f" -ac 1 -ar 16000 -acodec pcm_s16le "${f%.*}.wav"
done
```

Then run:

```bash
python test_paraformer.py *.wav
```

## References

- `sherpa-onnx` usage and docs:
  - https://github.com/k2-fsa/sherpa-onnx
  - https://k2-fsa.github.io/sherpa/onnx/
- How `model.onnx` was obtained:
  - https://huggingface.co/csukuangfj/paraformer-onnxruntime-python-example
- Original Paraformer and related tools:
  - https://arxiv.org/abs/2206.08317
  - https://github.com/alibaba-damo-academy/FunASR

