"""What every test shares. It runs before NumPy and PyTorch are imported."""

import os

# The networks and signals of the tests are tiny: with a thread per core they would only wait for each other
os.environ.setdefault("OMP_NUM_THREADS", "1")
