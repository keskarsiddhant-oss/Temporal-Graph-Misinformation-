"""
src/training/seeds.py (README Section 7.4).

Sets Python's `random`, NumPy's, and PyTorch's (CPU + CUDA, if
available) global RNG state from one seed value.

**Ordering requirement, discovered while designing `experiments/runner.py`,
not an incidental detail:** this must be called BEFORE a model is
constructed, not merely before `train_model()` is called. PyTorch draws
a layer's initial weights from the global RNG at construction time
(`nn.Linear`/`GCNConv`/etc.'s default init). `trainer.py`'s own
`torch.manual_seed(seed)` runs inside `train_model()`, which receives an
already-constructed model as an argument -- by that point, the model's
initial weights have already been drawn, and re-seeding cannot retroactively
change them. If a caller seeded only via `trainer.py`, every one of
Section 6.6's "3 seeds" for a given (dataset, model) combination would
silently share IDENTICAL initial weights, differing only in later
training-time stochasticity (dropout masks, batch shuffling) -- which
would quietly undermine the entire premise of using multiple seeds to
estimate variance, without producing any error or obviously wrong output.
`experiments/runner.py` calls `set_all_seeds(seed)` immediately before
constructing each seed's model, specifically to close this gap; see
`tests/unit/test_runner.py::TestSeedOrdering` for a direct confirmation
this ordering actually matters (not merely asserted).
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
