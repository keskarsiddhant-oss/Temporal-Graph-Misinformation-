"""
src/training/trainer.py (README Section 6.3/6.6/7.2).

Owns the training loop only -- loss, optimizer, early stopping,
per-epoch train/val metric logging, checkpointing. Per Section 7.2's
explicit training/evaluation split: this module may compute train/val
metrics for its own early-stopping decision and for the learning-curve
record, but **these are never the dissertation's reported numbers** --
test-set metrics belong exclusively to `src/evaluation/` (not yet
built), operating on a saved checkpoint, never retraining.

This module does NOT decide:
- the train/val/test split (`src/training/splits.py` -- computed once
  per dataset by the caller and passed in here as plain lists of
  already-built `Data` objects; this module has no access to a full,
  unsplit dataset or a splitting seed, so it cannot recompute or vary
  the split even by accident -- the structural enforcement requested in
  review, not just a documented intention);
- the learning rate (`src/training/lr_finder.py` -- run once per (model,
  dataset) beforehand; passed in here as a plain float);
- regularisation strength (dropout is a constructor argument the caller
  passes when building the model; `weight_decay` is a plain float
  argument here) -- Section 6.6's "scaled inversely with dataset size,
  Twitter16 strongest" principle lives entirely in per-dataset
  configuration the caller (eventually `experiments/runner.py`)
  supplies, never hardcoded in this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from sklearn.metrics import f1_score
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader


@dataclass
class EarlyStopping:
    """Tracks validation loss across epochs and decides when to stop.

    Exposed as its own small, independently-testable class (README's
    standing principle, reinforced explicitly this session) specifically
    so its stopping *logic* can be verified against engineered val-loss
    sequences with a known, unambiguous answer -- separately from
    whether `train_model()`'s loop actually consults and obeys it.
    """

    patience: int = 10
    min_delta: float = 0.0
    best_val_loss: float = field(default=float("inf"), init=False)
    best_epoch: int = field(default=-1, init=False)
    _epochs_since_improvement: int = field(default=0, init=False)

    def update(self, val_loss: float, epoch: int) -> None:
        if val_loss < self.best_val_loss - self.min_delta:
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            self._epochs_since_improvement = 0
        else:
            self._epochs_since_improvement += 1

    @property
    def should_stop(self) -> bool:
        return self._epochs_since_improvement >= self.patience


@dataclass
class TrainingHistory:
    """The learning-curve record (README Section 6.6's required
    evidence) -- one of these per run. `evaluation/report.py` (not yet
    built) is the thing that turns this, plus test-set metrics computed
    separately, into the required "train/val/test reported together"
    table; this dataclass only carries the numbers."""

    train_loss: list[float] = field(default_factory=list)
    train_macro_f1: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_macro_f1: list[float] = field(default_factory=list)
    stopped_epoch: int = -1
    best_epoch: int = -1


def _run_epoch_train(model, loader, optimizer, loss_fn) -> tuple[float, float]:
    model.train()
    total_loss, total_examples = 0.0, 0
    all_preds, all_labels = [], []
    for batch in loader:
        optimizer.zero_grad()
        logits = model(batch)
        loss = loss_fn(logits, batch.y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        total_examples += batch.num_graphs
        all_preds.extend(logits.argmax(dim=1).tolist())
        all_labels.extend(batch.y.tolist())

    avg_loss = total_loss / total_examples
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, macro_f1


@torch.no_grad()
def _run_epoch_eval(model, data: list[Data], loss_fn) -> tuple[float, float]:
    model.eval()
    batch = Batch.from_data_list(data)
    logits = model(batch)
    loss = loss_fn(logits, batch.y).item()
    preds = logits.argmax(dim=1).tolist()
    labels = batch.y.tolist()
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return loss, macro_f1


def train_model(
    model: torch.nn.Module,
    train_data: list[Data],
    val_data: list[Data],
    lr: float,
    weight_decay: float = 0.0,
    batch_size: int = 32,
    max_epochs: int = 100,
    class_weights: torch.Tensor | None = None,
    early_stopping: EarlyStopping | None = None,
    seed: int = 0,
) -> TrainingHistory:
    """
    train_data / val_data: already-split, already-built `Data` objects
        (`src/training/splits.py` + `src/graphs/builder.py`) -- this
        function never sees the full unsplit dataset.
    class_weights: optional inverse-frequency class weights (README
        Section 6.3), computed by the caller from the TRAIN split's own
        label distribution -- this function does not compute them
        itself, consistent with owning training mechanics only.
    early_stopping: optional pre-constructed `EarlyStopping`. Injectable
        (dependency injection, not constructed unconditionally inside
        this function) specifically so tests can supply a controlled
        stand-in and verify this loop's *wiring* to it in isolation from
        whether a specific real training run happens to overfit --
        exactly the class of test-integration concern flagged after the
        Text baseline/Bi-GCN sessions. Defaults to `EarlyStopping(patience=10)`
        if omitted.
    """
    if early_stopping is None:
        early_stopping = EarlyStopping(patience=10)

    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    history = TrainingHistory()

    for epoch in range(max_epochs):
        train_loss, train_f1 = _run_epoch_train(model, train_loader, optimizer, loss_fn)
        val_loss, val_f1 = _run_epoch_eval(model, val_data, loss_fn)

        history.train_loss.append(train_loss)
        history.train_macro_f1.append(train_f1)
        history.val_loss.append(val_loss)
        history.val_macro_f1.append(val_f1)

        early_stopping.update(val_loss, epoch)
        if early_stopping.should_stop:
            history.stopped_epoch = epoch
            break
    else:
        history.stopped_epoch = max_epochs - 1

    history.best_epoch = early_stopping.best_epoch
    return history
