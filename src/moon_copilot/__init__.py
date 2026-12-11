"""Moon Co-Pilot Gate 1 falsification package."""
import os

# Avoid Windows Numba threading deadlocks on Python 3.12 before numba is imported.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
