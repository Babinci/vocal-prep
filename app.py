"""Hugging Face Space / local demo: upload a vocal (and optionally the beat), hear the cleaned take.

  uv run --with gradio==5.49.1 python app.py          # local; then open the printed URL

A thin wrapper around `vocal_prep.clean.clean`, the same code path as `vocal-prep clean`. Clips are capped at
45 s so a shared GPU stays responsive. It shows which stages ran, which were skipped and why.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path


from vocal_prep import audio_io, clean, pipeline

MAX_SECONDS = 45.0


def process(vocal_path: str, beat_path: str | None, chain: str = "auto") -> tuple[str, str]:
    """Returns (cleaned WAV path, a short Markdown report)."""
    if not vocal_path:
        raise ValueError("upload a vocal recording first")
    cfg, sha = pipeline.load_config(pipeline.default_config_path())
    work = Path(tempfile.mkdtemp(prefix="vocal-prep-space-"))
    cfg["work_dir"] = str(work / "runs")
    y, fs = audio_io.read(Path(vocal_path))
    y = y[: int(MAX_SECONDS * fs)]
    vocal = work / "vocal.wav"
    audio_io.write(vocal, y, fs, "FLOAT")
    beat = None
    if beat_path:
        b, bfs = audio_io.read(Path(beat_path))
        beat = work / "beat.wav"
        audio_io.write(beat, b[: int((MAX_SECONDS + 5) * bfs)], bfs, "FLOAT")
    info = clean.clean(vocal, beat, work / "cleaned.wav", cfg, sha, chain=chain)
    lines = [f"**Preset:** `{info['chain']}` (beat found in the take: {bool(info['bleed'].get('detectable'))})", ""]
    for s in info["steps"]:
        lines.append(f"- `{s['stage']}`: " + (f"skipped: {s['reason']}" if s.get("skipped") else "ran"))
    lines += ["", f"Output SHA-256 `{info['output_sha256'][:16]}…`; the same input always gives the same output."]
    return str(work / "cleaned.wav"), "\n".join(lines)


def ui():
    import gradio as gr
    with gr.Blocks(title="vocal-prep") as demo:
        gr.Markdown("# vocal-prep\nClean up a vocal recorded on a phone: beat bleed from a speaker, room echo, "
                    "noise. Up to 45 s. Files are processed in a temporary folder on this server and are not "
                    "stored or shared anywhere else.")
        with gr.Row():
            v = gr.Audio(type="filepath", label="Vocal (required)")
            b = gr.Audio(type="filepath", label="Beat that was playing (optional, for speaker takes)")
        c = gr.Radio(["auto", "headphones", "speaker", "raw"], value="auto", label="Preset")
        go = gr.Button("Clean")
        out = gr.Audio(label="Cleaned vocal")
        rep = gr.Markdown()
        go.click(process, [v, b, c], [out, rep])
    return demo


if __name__ == "__main__":
    ui().launch()
