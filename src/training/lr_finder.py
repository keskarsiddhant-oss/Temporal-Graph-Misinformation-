"""
src/training/lr_finder.py (README Section 6.6/7.2).

Formalises, as a repeatable automated check, the ad hoc empirical
process used by hand across sessions 20-24 to pick a working learning
rate per model. That by-hand process is exactly what this module's own
first real use caught being unreliable: session 22 diagnosed GraphSAGE
stalling at lr=0.1 as a dying-ReLU failure mode and "fixed" it by
switching to 0.01 -- a plausible, specific, and (confirmed session 25)
INCORRECT explanation. The actual cause was a test-fixture bug (every
record's root node embedded identically regardless of label, so the
model had nothing to learn from at any learning rate); with that fixed,
GraphSAGE converges fine at 0.1 too. The by-hand diagnosis was wrong in
a way that looked right. A single fixed learning rate assumed to
transfer across all five essential models -- or across all three
datasets for a given model -- has never actually been verified to hold
either way; this module exists so that verification happens once,
automatically, for every one of the 15 (model, dataset) combinations
before the real 3-seed runs begin, against whatever real batch is
actually used, rather than trusting a by-hand diagnosis or a value
learned from one earlier session's fixture.

**Not** a full exponential LR-range sweep (e.g. the fastai/Smith-style
LR finder) -- that's disproportionate for this project's scale and
budget (Section 8). Instead, a small, fixed candidate grid is checked
against a concrete, already-validated pass criterion: does loss
meaningfully decrease (`final_loss < initial_loss * pass_threshold`)
over a short, fixed number of gradient steps on a real data batch, with
dropout disabled (`.eval()`) so the pass/fail decision isn't itself
contaminated by dropout noise -- the exact criterion every model's own
unit tests already use for their gradient-flow sanity checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
from torch_geometric.data import Batch

DEFAULT_CANDIDATE_LRS: tuple[float, ...] = (0.1, 0.01, 0.001)
DEFAULT_NUM_STEPS = 100
DEFAULT_PASS_THRESHOLD = 0.7


@dataclass
class LRFinderResult:
    chosen_lr: float
    per_lr_results: dict[float, dict] = field(default_factory=dict)


def find_learning_rate(
    model_factory: Callable[[], torch.nn.Module],
    batch: Batch,
    candidate_lrs: tuple[float, ...] = DEFAULT_CANDIDATE_LRS,
    num_steps: int = DEFAULT_NUM_STEPS,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    seed: int = 0,
) -> LRFinderResult:
    """
    model_factory: a zero-argument callable returning a FRESH, untrained
        model instance. Called once per candidate LR -- each candidate
        must be evaluated against an independently-initialised model,
        never a model partially trained by a previous, larger candidate.
        Reusing one instance across candidates would make a smaller
        LR's result depend on whatever the previous (larger) LR's steps
        already did to the weights, contaminating the comparison this
        function exists to make clean.
    batch: a real data batch (small is fine and expected -- this mirrors
        the scale already used in every model's own gradient-flow unit
        test, not a full training set).

    Returns the LARGEST candidate LR that passes, checked largest-first
    (the SMALLEST passing candidate is preferred -- see the correction
    note below). Raises `RuntimeError` (never silently falls back to an
    arbitrary default) if no candidate passes -- that combination needs
    manual investigation before real runs, exactly as session 22's
    GraphSAGE finding needed manual investigation rather than being
    silently absorbed.

    **Correction (session 29, 2026-08-06): this used to prefer the
    LARGEST passing candidate ("faster convergence, all else equal").**
    Real Batch 2 results (TGAT on Twitter16) showed "all else equal" was
    false: `lr=0.1` cleared this function's probe (a trivial overfit of
    a 32-example batch over 100 steps -- a real signal that gradients
    flow, but a weak one for whether an LR is *stable* over many real
    epochs of batched training) while causing TGAT's real full training
    run to collapse into predicting a single constant class
    (`val_macro_f1=0.409`); `lr=0.01`, also passing, gave genuine
    learning (`val_macro_f1=0.849`, confirmed directly, not estimated).
    The smallest passing candidate is the strictly safer choice among
    options that all clear the probe: the only cost of a smaller LR is
    somewhat slower convergence, which `EarlyStopping`/`max_epochs`
    already absorb, while a larger one carries a real, now-demonstrated
    collapse risk for at least one of the five essential architectures.
    """
    per_lr_results: dict[float, dict] = {}

    for lr in sorted(candidate_lrs, reverse=True):
        torch.manual_seed(seed)
        model = model_factory()
        model.eval()  # dropout noise must not contaminate the pass/fail decision
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = torch.nn.CrossEntropyLoss()

        losses = []
        for _ in range(num_steps):
            optimizer.zero_grad()
            logits = model(batch)
            loss = loss_fn(logits, batch.y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        finite = all(torch.isfinite(torch.tensor(losses)))
        initial_loss, final_loss = losses[0], losses[-1]
        passed = bool(finite and final_loss < initial_loss * pass_threshold)
        per_lr_results[lr] = {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "finite": finite,
            "passed": passed,
        }

    passing_lrs = [lr for lr, r in per_lr_results.items() if r["passed"]]
    chosen = min(passing_lrs) if passing_lrs else None

    if chosen is None:
        raise RuntimeError(
            f"No candidate learning rate in {candidate_lrs} passed the "
            f"gradient-flow criterion (final_loss < initial_loss * "
            f"{pass_threshold}) after {num_steps} steps. Per-LR results: "
            f"{per_lr_results}. This (model, dataset) combination needs "
            "manual investigation before real runs -- not a silent "
            "fallback to an arbitrary default learning rate."
        )

    return LRFinderResult(chosen_lr=chosen, per_lr_results=per_lr_results)
