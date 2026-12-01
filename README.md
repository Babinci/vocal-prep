# vocal-prep

Clean up vocals recorded on a phone, offline, without touching the original recording.

You rapped or sang into a phone while the beat played, through headphones or a Bluetooth speaker. The take has
the beat leaking into it, the sound of the room, and some noise. vocal-prep removes what it measures, in the right
order, and gives you back a cleaned take next to the original:

- **REAPER projects** (for example a [rec_booth](https://github.com/Babinci/rec_booth) export):
  `vocal-prep run song.rpp` writes `song_enhanced.rpp`, where every vocal item has a second, cleaned take selected.
  Press T in REAPER to compare. The original project and its WAVs are never written to (checked by hash).
- **Any other DAW:** `vocal-prep clean vocal.wav --beat beat.wav` writes `vocal [prep speaker].wav`.

It runs on your own machine (a GPU with 2 GB free helps; the CPU works, slower), costs nothing per take, and gives
**bit-identical output** for the same input and settings.

## What it does

`auto` picks one preset per project:

| Preset | When | Stages, in order |
|---|---|---|
| `speaker` | the beat is found in the take (or rec_booth says it was heard) | echo canceller → Kim Mel-RoFormer separation → room dereverb* → DeepFilterNet3 (max 12 dB) → de-plosive → 40 Hz high-pass |
| `headphones` | no beat in the take | room dereverb* → DeepFilterNet3 (max 12 dB) → de-plosive → 40 Hz high-pass |

Every neural stage **skips itself** when the take doesn't need it, and the manifest says why: no beat found
(echo canceller and separation), room already dry (dereverb), noise already low (denoiser). Level: one gain to the
original's loudness, true peak at most −1 dBTP. No compressor, limiter, EQ or resynthesis.

\* The dereverb model's weights are GPL-3.0, so it ships as a separate, optional program,
[vocal-prep-anvuew](https://github.com/Babinci/vocal-prep-anvuew). Without it that stage is skipped; see
"Optional dereverb".

**The order matters.** The echo canceller finds the beat in the take, follows the Bluetooth delay as it drifts and
jumps (re-buffering), and subtracts it; separation then removes what's left. Running dereverb or denoise on a take
that still has a loud beat in it turns the beat into voice-like artefacts, and speech recognition starts "hearing"
words that were never sung. The benchmark below shows it.

## Install (Linux; Windows/macOS untested, help welcome)

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
git clone https://github.com/Babinci/vocal-prep.git && cd vocal-prep
uv sync                                     # the main package (numpy/scipy CPU stages)
uv sync --project runtimes/dfn              # DeepFilterNet3, CPU
uv sync --project runtimes/roformer         # torch + Kim separation (CUDA 13 wheels; edit the index for others)
uv run vocal-prep models fetch              # Kim (MIT, 913 MB) + DeepFilterNet3 (8 MB), SHA-256 checked
uv run vocal-prep models                    # status
```

Model weights are never in this repository; `models fetch` downloads them from their upstream pages, pinned to a
revision. Machine-specific settings (paths, GPU) go in `~/.config/vocal-prep/config.yaml` (a copy of
`configs/default.yaml`), or pass `--config`.

### Optional dereverb

```bash
uv tool install ../vocal-prep-anvuew        # a clone of github.com/Babinci/vocal-prep-anvuew (GPL-3.0)
uv run vocal-prep models fetch --with-optional
```

## Use

```bash
uv run vocal-prep run "path/to/song.rpp"                              # auto preset
uv run vocal-prep run "song.rpp" --verify                             # also prove a repeat run is bit-identical
uv run vocal-prep run "song.rpp" --chains raw,headphones,speaker --label "[cmp {chain}]"   # compare as takes
uv run vocal-prep clean vocal.wav --beat beat.wav                     # any DAW
```

Output next to the input: the cleaned WAV(s) (24-bit, same rate and **same sample count** as the original, so it
lines up exactly), and a manifest JSON with input/output hashes, the config's SHA-256, every stage's parameters and
timing, peak VRAM, and each skip decision with its reason.

## Benchmark (reproducible)

`scripts/bench_public.py` builds six phone-style recordings with known ground truth from a **CC0** voice
(LibriVox, Polish) and a **procedurally generated** beat, played through a simulated Bluetooth speaker (230 ms
latency, 60 ppm clock drift, one 15 ms re-buffer jump, a room, phone microphone colouring and noise). Every
condition is a REAPER export, so the benchmark runs the real command. Re-run it:

```bash
uv run python scripts/bench_public.py /tmp/vp-bench          # downloads the CC0 voice (SHA-1 checked)
uv run python scripts/bench_dereverb.py /tmp/vp-bench        # the dereverb comparison below (reuses that folder)
```

Results (29 Nov 2026, config SHA-256 `f4975503…`, RTX 3060 Ti; 40 s per condition; `spk_ser±N` = beat from a BT
speaker, voice N dB louder than the beat at the microphone):

| condition | beat found → preset | SI-SDR dB (raw → headphones → speaker) | LSD dB (raw → auto) | beat left in pauses, dB (headphones / speaker) |
|---|---|---|---|---|
| spk_ser-5 | yes → speaker | -6.9 → 3.4 → 7.4 | 22.9 → 6.7 | -9 / -47 |
| spk_ser0 | yes → speaker | -2.7 → 4.6 → 8.3 | 20.1 → 5.1 | -9 / -35 |
| spk_ser+5 | yes → speaker | 0.6 → 4.6 → 7.9 | 16.8 → 4.2 | -11 / -32 |
| spk_ser+10 | yes → speaker | 3.8 → 7.5 → 7.8 | 13.3 → 3.8 | -13 / -19 |
| headphones_leak | no → headphones | 11.1 → 9.4 → 9.4 | 4.9 → 3.3 | -10 / -10 |
| noisy_room | no → headphones | 1.7 → 2.7 → 2.7 | 10.6 → 6.5 | – / – |

How to read it:
- **SI-SDR** (higher is better) is against the dry voice. **LSD** (lower is better) is the spectral distance to the
  dry voice. "Beat left in pauses" is the beat still coherent in the output where nobody sings, relative to the
  bleed that went in (0 dB = untouched).
- With a speaker, the `speaker` preset removes **32–47 dB** of beat at SER ≤ +5 dB. The `headphones` preset, which
  has no echo canceller, removes only about 10 dB. That's why `auto` picks `speaker` whenever the beat is found.
- `auto` picked the right preset in 6 of 6 conditions, and every skip is logged with its reason (e.g. `noisy_room`:
  "room already dry", so the dereverb didn't run).
- **Not every number goes up.** On the nearly clean headphone take (`headphones_leak`), SI-SDR drops 11.1 → 9.4 while
  LSD improves 4.9 → 3.3: the dereverb and denoiser change a take that needed little. If your takes are already
  clean, compare with `--chains raw,auto` and keep what sounds better.

### Why a dereverb stage? (`scripts/bench_dereverb.py`)

The same chains with only the dereverb step changed: the optional GPL plugin (anvuew), classical WPE (`nara-wpe`, MIT),
or none. 12 paired conditions (the 6 above + 6 with other seeds and excerpts), on the preset `auto` picked:

| vs no dereverb | SI-SDR dB, mean [95% CI] | LSD dB | room decay p25, s |
|---|---|---|---|
| anvuew (optional plugin, GPL-3.0) | **+1.74** [+0.54, +2.93] | −0.29 [−0.48, −0.10] | **−0.026** [−0.033, −0.018] |
| WPE (MIT, in this package) | +0.57 [+0.39, +0.75] | −0.11 [−0.15, −0.08] | −0.001 [−0.005, +0.004] |
| **shipped presets** (anvuew, WPE on nearly dry takes) | **+2.04** [+1.08, +2.99] | −0.31 [−0.49, −0.13] | **−0.023** [−0.033, −0.014] |

In plain words: the neural dereverb makes the room you recorded in sound smaller. The echo after each word is about
30% shorter (0.089 → 0.063 s), and the voice measures 1.7 dB closer to a dry studio take. WPE is consistently a
little cleaner (+0.6 dB), but it doesn't shorten the echo. The exception: on takes that are already nearly dry
(close headphones), the neural dereverb slightly *lowers* the score (−1.3 and −0.4 dB on the two such takes), and WPE
does better there.

So the `speaker` and `headphones` presets run WPE instead of the neural model when the take's voice decay (p25) is
under 0.09 s, and also whenever the optional plugin isn't installed (an Apache-only install gets the WPE row above).
With that rule no condition scores below "no dereverb" (worst case 0.0 dB, was −1.3). The two nearly dry takes
reproduce the WPE outputs bit for bit (same SHA-256), and the other ten are unchanged. The 0.09 s threshold was chosen
on these same 12 conditions (between 0.079 and 0.101 s), so treat the preset row as in-sample until more rooms are added.
Each output's manifest says which dereverb ran and why.

No permissively licensed neural dereverb that works at full band was found: on Hugging Face (29 Nov) the candidates
are GPL-3.0 (anvuew), non-commercial (CC BY-NC-SA), unlicensed, or 16 kHz speech models.

These are synthetic conditions. They show what each stage does on known ground truth; they don't promise how your
room will sound. Not measured here: ViSQOL and speech-recognition error rate (`scripts/visqol_bench.py` and
`scripts/cer_bench.py` need extra environments).

## Tests

```bash
uv run --group dev pytest -q tests      # CPU only, no models, a few minutes: aligner, renderer, RPP takes, determinism,
                                        # no absolute paths in outputs, WAV mode, gates, model hash check
```

## Licence

Apache-2.0 (`LICENSE`). Model weights and their licences: `THIRD_PARTY_LICENSES.md`. Rendered audio is yours
to release.
