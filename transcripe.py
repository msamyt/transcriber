# pip install faster-whisper

import argparse
import os
import site
from pathlib import Path


def add_nvidia_dll_paths():
    """pip installs the CUDA DLLs under site-packages/nvidia/*/bin, but Windows does not search there. Add them."""
    roots = site.getsitepackages() + [site.getusersitepackages()]
    for root in roots:
        nvidia_dir = Path(root) / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(bin_dir))


add_nvidia_dll_paths()

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel
from tqdm import tqdm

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
        # int8_float16 keeps large-v3 well under 4 GB of VRAM with almost no quality loss
        model = WhisperModel(MODEL_NAME, device="cuda", compute_type="int8_float16")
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
    with tqdm(total=round(info.duration), unit="s", desc="Progress", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} sec [{elapsed}<{remaining}]") as bar:
        for seg in segments:
            text = seg.text.strip()
            if text:
                lines.append(text)
            bar.n = min(round(seg.end), bar.total)
            bar.refresh()
        bar.n = bar.total
        bar.refresh()

    out_path = audio.with_suffix(".txt")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDone! Transcript saved to: {out_path}")


if __name__ == "__main__":
    main()
