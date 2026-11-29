"""vocal_prep: deterministic offline clean-up of phone-recorded vocals.

Takes a REAPER project (for example a rec_booth export), removes beat bleed / room / noise with a
configurable chain, and writes the result as a second take inside the existing
vocal item of a sibling ``*_enhanced.rpp``. The original project and media are
never modified.
"""

import os as _os

# A fixed BLAS/OpenMP thread count keeps float reductions in the same order on every run (bit-identical
# results on a given machine) and leaves CPU for other audio work. Must be set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")

__version__ = "0.1.0"
