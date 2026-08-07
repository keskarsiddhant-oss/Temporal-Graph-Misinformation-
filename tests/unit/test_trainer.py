"""
Unit tests for src/training/trainer.py (README Section 6.3/6.6/7.2).

Two distinct concerns, tested separately, per this session's explicit
instruction: (1) does `EarlyStopping`'s own stopping *logic* compute the
right answer given an engineered, unambiguous val-loss sequence; (2)
does `train_model()`'s loop actually consult and obey whatever
early-stopping object it's given -- decoupled from whether a specific
real training run happens to overfit, which would make the test
non-deterministic and conflate two different failure modes.
"""

from pathlib import Path

import torch

from src.datasets.pheme_parser import parse_thread
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, get_ordered_nodes
from src.graphs.node_features import EMBEDDING_DIM, compute_feature_matrix
from src.models.gcn import GCNModel
from src.training.trainer import EarlyStopping, TrainingHistory, train_model

PHEME_FIXTURES_ROOT = (
    Path(__file__).parent.parent / "fixtures" / "pheme" / "all-rnr-annotated-threads"
)
TWITTER_FIXTURES_ROOT = Path(__file__).parent.parent / "fixtures" / "twitter1516"


def _pheme(thread_id, event_dir, is_rumour):
    thread_dir = PHEME_FIXTURES_ROOT / event_dir / ("rumours" if is_rumour else "non-rumours") / thread_id
    return parse_thread(thread_dir, is_rumour_dir=is_rumour)


def _twitter(claim_id, label, text, dataset="twitter15"):
    tree_path = TWITTER_FIXTURES_ROOT / dataset / "tree" / f"{claim_id}.txt"
    return parse_claim(claim_id, tree_path, label, text, dataset)


def _fake_lookup(record, root_offset: float) -> dict:
    ordered = get_ordered_nodes(record)
    return {
        node.node_id: torch.full((EMBEDDING_DIM,), root_offset + 0.01 * i)
        for i, node in enumerate(ordered)
        if node.text is not None
    }


def _build_data(record, root_offset: float):
    x = compute_feature_matrix(record, _fake_lookup(record, root_offset))
    return build_graph(record, x=x)


def _real_train_val_data():
    """A small but genuinely real train/val pool: 6 real records (mixed
    PHEME/Twitter15, mixed labels), 4 for train, 2 for val -- enough to
    exercise `DataLoader` batching and both epoch functions without
    needing the full archives."""
    records_and_offsets = [
        (_pheme("521358118597689344", "ebola-essien-all-rnr-threads", True), 0.1),
        (_pheme("580347961256837120", "germanwings-crash-all-rnr-threads", True), 0.4),
        (_pheme("580322102307373056", "germanwings-crash-all-rnr-threads", False), 0.2),
        (_twitter("524317344730869760", "false", "root text A"), 0.3),
        (_twitter("407159686786732032", "true", "root text B"), 0.5),
        (_twitter("692376812022792196", "non-rumor", "root text C"), 0.6),
    ]
    data = [_build_data(r, off) for r, off in records_and_offsets]
    return data[:4], data[4:]  # train, val


class TestEarlyStoppingLogic:
    """Isolated tests of the tracker's own decision logic -- no model,
    no real training, just engineered val-loss sequences with a known,
    unambiguous correct answer."""

    def test_stops_after_patience_epochs_without_improvement(self):
        tracker = EarlyStopping(patience=3)
        # Improves through epoch 2, then flat for 3 epochs (3, 4, 5).
        losses = [1.0, 0.8, 0.6, 0.6, 0.6, 0.6]
        stop_epoch = None
        for epoch, loss in enumerate(losses):
            tracker.update(loss, epoch)
            if tracker.should_stop:
                stop_epoch = epoch
                break
        assert stop_epoch == 5  # 3 non-improving epochs after epoch 2 (3,4,5)
        assert tracker.best_epoch == 2
        assert tracker.best_val_loss == 0.6

    def test_never_stops_while_always_improving(self):
        """The other direction, per this session's explicit instruction
        -- a false-positive check, not just a false-negative one."""
        tracker = EarlyStopping(patience=3)
        losses = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        for epoch, loss in enumerate(losses):
            tracker.update(loss, epoch)
            assert not tracker.should_stop
        assert tracker.best_epoch == len(losses) - 1

    def test_min_delta_requires_a_real_improvement(self):
        tracker = EarlyStopping(patience=2, min_delta=0.05)
        losses = [1.0, 0.98, 0.97]  # improvements smaller than min_delta don't count
        for epoch, loss in enumerate(losses):
            tracker.update(loss, epoch)
        assert tracker.should_stop  # 2 epochs with no >= min_delta improvement
        assert tracker.best_epoch == 0


class _StopAtEpoch(EarlyStopping):
    """A controllable stand-in: ignores real val-loss values entirely
    and reports `should_stop=True` starting at a fixed, known epoch --
    used to test train_model()'s WIRING to an EarlyStopping-like object,
    decoupled from real training dynamics."""

    def __init__(self, stop_epoch: int):
        super().__init__(patience=10**9)
        self._stop_epoch = stop_epoch
        self._last_epoch = -1

    def update(self, val_loss: float, epoch: int) -> None:
        super().update(val_loss, epoch)
        self._last_epoch = epoch

    @property
    def should_stop(self) -> bool:
        return self._last_epoch >= self._stop_epoch


class TestTrainModelEarlyStoppingIntegration:
    def test_loop_actually_stops_at_the_injected_tracker_epoch(self):
        """The integration test: does train_model()'s loop actually
        consult and obey the tracker every epoch, at exactly the
        expected point -- not inferred from an isolated tracker test
        alone, which could pass even if train_model() never called
        `.should_stop` at all."""
        train_data, val_data = _real_train_val_data()
        model = GCNModel()
        stub = _StopAtEpoch(stop_epoch=3)

        history = train_model(
            model, train_data, val_data, lr=0.01, max_epochs=50,
            early_stopping=stub, seed=0,
        )

        assert history.stopped_epoch == 3
        assert len(history.val_loss) == 4  # epochs 0,1,2,3 recorded, then stopped
        assert len(history.train_loss) == 4

    def test_runs_full_max_epochs_when_never_told_to_stop(self):
        train_data, val_data = _real_train_val_data()
        model = GCNModel()
        stub = _StopAtEpoch(stop_epoch=10**9)  # never triggers

        history = train_model(
            model, train_data, val_data, lr=0.01, max_epochs=5,
            early_stopping=stub, seed=0,
        )
        assert history.stopped_epoch == 4  # max_epochs - 1
        assert len(history.val_loss) == 5


class TestTrainModelBasicCorrectness:
    def test_history_shapes_and_finiteness(self):
        train_data, val_data = _real_train_val_data()
        model = GCNModel()
        history = train_model(model, train_data, val_data, lr=0.01, max_epochs=5, seed=0)

        assert len(history.train_loss) == len(history.val_loss) == len(history.train_macro_f1) == len(history.val_macro_f1)
        assert all(torch.isfinite(torch.tensor(history.train_loss)))
        assert all(torch.isfinite(torch.tensor(history.val_loss)))
        assert all(0.0 <= f <= 1.0 for f in history.train_macro_f1)
        assert all(0.0 <= f <= 1.0 for f in history.val_macro_f1)
        assert history.best_epoch >= 0

    def test_training_loss_decreases_over_real_epochs(self):
        """A real (not just wiring-level) integration check: an actual
        model, on actual data, actually learns something over several
        real epochs -- the training-loop analogue of every model's own
        gradient-flow sanity check."""
        train_data, val_data = _real_train_val_data()
        model = GCNModel()
        history = train_model(
            model, train_data, val_data, lr=0.01, max_epochs=30,
            early_stopping=EarlyStopping(patience=30), seed=0,  # disable early stop for this check
        )
        assert history.train_loss[-1] < history.train_loss[0] * 0.7
