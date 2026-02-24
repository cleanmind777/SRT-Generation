import sys
import time
import wave
from pathlib import Path
from typing import Tuple, List

import numpy as np
import sherpa_onnx


def assert_file_exists(path: str):
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} does not exist")


def read_wave(wave_filename: str) -> Tuple[np.ndarray, int]:
    """
    Read a 16-bit WAV and return (mono_samples_float32, sample_rate).
    If the file is multi-channel, it is converted to mono by averaging channels.
    """
    try:
        with wave.open(wave_filename, "rb") as f:
            num_channels = f.getnchannels()
            assert f.getsampwidth() == 2, "WAV must be 16-bit (sampwidth=2)"
            num_frames = f.getnframes()
            data = f.readframes(num_frames)
            sample_rate = f.getframerate()
    except wave.Error as e:
        raise ValueError(
            f"{wave_filename} is not a valid PCM WAV file: {e}"
        ) from e

    samples_int16 = np.frombuffer(data, dtype=np.int16)

    if num_channels > 1:
        # Convert multi-channel audio to mono by averaging channels
        samples_int16 = samples_int16.reshape(-1, num_channels).mean(axis=1).astype(
            np.int16
        )

    samples_float32 = samples_int16.astype("float32") / 32768.0
    return samples_float32, sample_rate


def seconds_to_srt_timestamp(seconds: float) -> str:
    """
    Convert seconds (float) to SRT timestamp format HH:MM:SS,mmm.
    """
    if seconds < 0:
        seconds = 0.0
    millis_total = int(round(seconds * 1000))
    hours, remainder = divmod(millis_total, 3600 * 1000)
    minutes, remainder = divmod(remainder, 60 * 1000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def split_text_into_sentences(text: str) -> List[str]:
    """
    Split text into rough "sentences" for subtitle segments.
    This is a simple heuristic based on punctuation and does not use
    true word-level timestamps.
    """
    if not text:
        return []

    delimiters = set(".!?。？！")
    sentences: List[str] = []
    buf: List[str] = []

    for ch in text:
        buf.append(ch)
        if ch in delimiters:
            sentence = "".join(buf).strip()
            if sentence:
                sentences.append(sentence)
            buf = []

    # Remainder without terminal punctuation
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)

    # Fallback: ensure at least one sentence
    if not sentences:
        sentences = [text.strip()]

    return sentences


def build_srt_content(text: str, total_duration: float) -> str:
    """
    Create multi-segment SRT content from recognized text and total duration.
    Segments are approximate: we distribute time across sentences
    proportionally to their character length.
    """
    sentences = split_text_into_sentences(text)
    if not sentences or total_duration <= 0:
        return ""

    # Further split long sentences so that each subtitle line is not too long,
    # even when there is no punctuation.
    max_chars = 40
    normalized: List[str] = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(s) <= max_chars:
            normalized.append(s)
            continue

        # Prefer splitting on spaces (for English).
        words = s.split()
        if len(words) > 1:
            current: List[str] = []
            current_len = 0
            for w in words:
                add_len = len(w) + (1 if current else 0)
                if current and current_len + add_len > max_chars:
                    normalized.append(" ".join(current).strip())
                    current = [w]
                    current_len = len(w)
                else:
                    current.append(w)
                    current_len += add_len
            if current:
                normalized.append(" ".join(current).strip())
        else:
            # No spaces (e.g., some languages) – cut by character length.
            for i in range(0, len(s), max_chars):
                chunk = s[i : i + max_chars].strip()
                if chunk:
                    normalized.append(chunk)

    sentences = normalized
    if not sentences:
        return ""

    total_chars = sum(len(s) for s in sentences)
    if total_chars == 0:
        return ""

    lines: List[str] = []
    current_time = 0.0

    for idx, s in enumerate(sentences, start=1):
        # Proportional duration by text length
        frac = len(s) / total_chars
        seg_dur = total_duration * frac

        start_ts = seconds_to_srt_timestamp(current_time)
        end_ts = seconds_to_srt_timestamp(current_time + seg_dur)

        lines.append(str(idx))
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(s.strip())
        lines.append("")  # blank line between entries

        current_time += seg_dur

    return "\n".join(lines).rstrip() + "\n"


def main(wav_paths: List[str]):
    # Adjust these names if your files are different
    tokens_path = "tokens.txt"
    paraformer_model = "model.onnx"

    assert_file_exists(tokens_path)
    assert_file_exists(paraformer_model)

    # Typical config for these models; change if your model uses others
    sample_rate = 16000
    feature_dim = 80
    num_threads = 2
    decoding_method = "greedy_search"

    recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=paraformer_model,
        tokens=tokens_path,
        num_threads=num_threads,
        sample_rate=sample_rate,
        feature_dim=feature_dim,
        decoding_method=decoding_method,
        debug=False,
    )

    print("Started decoding ...")
    start_time = time.time()

    streams: List[sherpa_onnx.OfflineStream] = []
    durations: List[float] = []
    total_duration = 0.0

    for wav in wav_paths:
        assert_file_exists(wav)
        samples, sr = read_wave(wav)
        duration = len(samples) / sr
        durations.append(duration)
        total_duration += duration

        s = recognizer.create_stream()
        s.accept_waveform(sr, samples)
        streams.append(s)

    recognizer.decode_streams(streams)
    elapsed = time.time() - start_time

    print("Decoding done.\n")

    for wav, stream, duration in zip(wav_paths, streams, durations):
        text = stream.result.text
        print(f"File: {wav}")
        print(f"Result: {text}")
        print("-" * 40)

        # Write multi-segment SRT file with the same base name as the WAV.
        wav_path = Path(wav)
        srt_path = wav_path.with_suffix(".srt")
        srt_content = build_srt_content(text, duration)
        if srt_content:
            srt_path.write_text(srt_content, encoding="utf-8")
            print(f"Wrote subtitles to: {srt_path}")
        else:
            print(f"Empty recognition result, skipped SRT for: {wav_path}")

    if total_duration > 0:
        rtf = elapsed / total_duration
        print(f"Total audio duration: {total_duration:.3f} s")
        print(f"Elapsed time: {elapsed:.3f} s")
        print(f"RTF: {rtf:.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_paraformer.py path\\to\\audio1.wav [audio2.wav ...]")
        sys.exit(1)

    main(sys.argv[1:])

