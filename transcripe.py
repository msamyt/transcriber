# pip install faster-whisper

import argparse
from pathlib import Path

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel

MODEL_NAME = "large-v3"


def get_audio_path():
    parser = argparse.ArgumentParser(description="Transcribe Arabic/English audio to a text file.")
    parser.add_argument("-u", "--audio", help="Path to the audio file")
    args = parser.parse_args()

    raw = args.audio
    while True:
        if not raw:
            raw = input("Enter the audio file path: ")
        path = Path(raw.strip().strip('"').strip("'"))
        if path.is_file():
            return path
        print(f"File not found: {path}\nPlease try again.\n")
        raw = None


def try_load_gpu():
    """Load the model on GPU and run a tiny test. Returns the model, or None if anything fails."""
    try:
        if ctranslate2.get_cuda_device_count() < 1:
            return None
        model = WhisperModel(MODEL_NAME, device="cuda", compute_type="float16")
        # Run a short silent clip so missing CUDA libraries (cuBLAS, cuDNN...) fail here, not later.
        silence = np.zeros(16000, dtype=np.float32)
        segments, _ = model.transcribe(silence, language="en", vad_filter=False)
        list(segments)
        return model
    except Exception:
        return None


def load_model():
    print("Checking GPU support...")
    model = try_load_gpu()
    if model is not None:
        print("Great news! Everything checks out, running on the GPU. Buckle up, it's going to be fast!")
        return model

    print("No usable GPU found, no worries! Running on the CPU instead. It may take a bit longer.")
    return WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")


def main():
    audio = get_audio_path()

    print("Loading model (the first run downloads it, please wait)...")
    model = load_model()

    print("Transcribing...")
    segments, info = model.transcribe(
        str(audio),
        language=None,  # auto-detect Arabic / English
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    print(f"Detected language: {info.language} ({info.language_probability:.0%})\n")

    lines = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            print(text)
            lines.append(text)

    out_path = audio.with_suffix(".txt")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDone! Transcript saved to: {out_path}")


if __name__ == "__main__":
    main()
