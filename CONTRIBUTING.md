# Contributing

Thanks for helping. Small, focused pull requests are easiest to review.

- **Run the tests** before you push: `uv run --group dev pytest -q tests` (CPU only, no model downloads; the four end-to-end tests run the echo canceller on a 30 s take, so allow several minutes).
- **Keep it deterministic.** The same input and config must give bit-identical output. If you add a stage, add it
  to `stages.STAGES` with a skip rule in `gate.py` (or `None`), keep the sample count, and add a test.
- **Licences.** Only models whose weights have a clear, OSI-compatible licence, fetched at run time with a
  SHA-256 pin, never committed. GPL-licensed models go in a separate program behind the subprocess boundary
  (see `THIRD_PARTY_LICENSES.md`), not in this package.
- **No personal audio in issues or PRs** unless it's yours and you're happy for it to be public. A short take of
  you counting over the procedural test beat is ideal for bug reports.
- Bluetooth/phone timing problems with rec_booth recordings: include the `.wav.bt.json` sidecar if there is one;
  it has timing numbers only, no audio.

Questions and install help: GitHub Discussions. Bugs: an issue with the command, the manifest JSON and your
OS/GPU/driver.
