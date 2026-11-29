"""Measurement gates: decide which stages a take needs, before any model runs.

Every neural stage is expensive and can damage a take that doesn't need it (a dereverb model on a dry voice,
a denoiser on a clean one, a separator with no beat to remove). The gates read the take's own measurements
(``analysis.measure``) and the beat-bleed detection (``analysis.detect_bleed``) and return a reason to skip,
or ``None`` to run. The reasons end up in the manifest, so every output says why a stage did or didn't run.

``choose_preset`` makes the one per-project decision of the ``auto`` chain: the ``speaker`` preset when the beat
is audible in the take (found by the aligner, or reported by the recording app), otherwise ``headphones``.

Order matters: removing the beat (AEC, separation) before dereverb and denoise. A dereverb or denoise model
run on a take that still has a loud beat in it turns the beat into voice-like artefacts, and speech recognition
then "hears" words that were never sung (see the benchmark in README.md). The presets encode that order; the
gates only switch stages off, never reorder them.
"""

from __future__ import annotations

from typing import Protocol


class _Ctx(Protocol):
    bleed: dict
    analysis: dict
    force: bool


def skip_no_bleed(ctx: _Ctx, auto: bool = True, **_) -> str | None:
    """AEC and separation: only when the beat was found in the take."""
    if auto and not ctx.force and not ctx.bleed.get("detectable"):
        return "beat bleed not detectable (headphones, or far below the room noise)"
    return None


def skip_dry(ctx: _Ctx, auto: bool = True, skip_if_decay_p10_below: float = 0.045, **_) -> str | None:
    """Dereverb: only when the voice's own decay shows a room (10th percentile of measured decays)."""
    rt = ctx.analysis.get("decay_rt60_p10")
    if auto and not ctx.force and rt is not None and rt < skip_if_decay_p10_below:
        return f"room already dry (voice decay p10 {rt:.3f} s)"
    return None


def skip_quiet(ctx: _Ctx, auto: bool = True, skip_if_snr_above_db: float = 50.0, **_) -> str | None:
    """Denoise: only when the noise floor is within reach of the voice."""
    snr = ctx.analysis.get("snr_db")
    if auto and not ctx.force and snr is not None and snr > skip_if_snr_above_db:
        return f"noise floor already low (SNR {snr:.1f} dB)"
    return None


def choose_preset(per_file: dict, auto_map: dict | None = None) -> dict:
    """One decision per project (one session, one playback route).

    per_file: {key: {"bleed": {"detectable": bool, ...}, "sidecar": {"heard": bool, ...} | None}}
    Returns {"chain", "bleed_found_in", "rec_booth_heard_in"}.
    """
    auto_map = auto_map or {"bleed": "speaker", "no_bleed": "headphones"}
    found = [k for k, v in per_file.items() if v["bleed"].get("detectable")]
    heard = [k for k, v in per_file.items() if (v.get("sidecar") or {}).get("heard") is True]
    chain = auto_map["bleed"] if (found or heard) else auto_map["no_bleed"]
    return dict(chain=chain, bleed_found_in=found, rec_booth_heard_in=heard)
