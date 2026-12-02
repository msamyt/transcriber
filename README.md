# Audio Transcriber

A simple Python script that converts audio to text. It supports **Arabic** and **English**, and detects the language automatically.

When it finishes, it saves the transcript as a `.txt` file next to the audio file.

## What it uses

- **Library:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- **Model:** Whisper `large-v3` (downloaded automatically on the first run, about 3 GB)

## How to run

1. Install the library:

   ```
   pip install faster-whisper
   ```

2. Run the script with the path to your audio file:

   ```
   python transcribe.py -u "C:\path\to\audio.mp3"
   ```

   Or run it without `-u` and enter the path when asked:

   ```
   python transcribe.py
   ```

The transcript will be saved in the same folder, with the same name as the audio file. For example, `audio.mp3` becomes `audio.txt`.

## Notes

- The script tests your GPU first. If everything works, it runs on the GPU (NVIDIA + CUDA 12). Otherwise, it falls back to the CPU automatically.
- The CPU is slower for long files, so you can change `MODEL_NAME` from `"large-v3"` to `"medium"` for faster results.
- If you see an error about `metadata_errors`, run `pip install "av<16"`.
