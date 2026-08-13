"""
Unit tests for experiments/runner.py (README Section 6.5/6.6/7.2/9).

Mocks exactly the two things that are slow or require full real
archives/network access (`get_or_create_split`, `build_graphs`) --
everything else (LR finding, training, evaluation, log writing) runs
for real, against small real PHEME/Twitter15 fixture-built graphs and a
real cheap model, matching this project's standing "real data, not
synthetic" discipline wherever it's feasible at unit-test speed.

Four orchestrator-specific failure modes, per the reviewed plan, each
with its own test and sanity-check:
(a) config resolution silently instantiating the wrong model,
(b) a combination silently skipped or double-run,
(c) resumability incorrectly skipping/not-skipping,
(d) one run's failure aborting the whole batch.
Plus a fifth: the seed-before-construction ordering `runner.py` and
`seeds.py` depend on for Section 6.6's "3 independent seeds" premise.
"""

import json
from pathlib import Path

import pytest
import torch

import experiments.runner as runner
from src.datasets.pheme_parser import parse_thread
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, get_ordered_nodes
from src.graphs.node_features import EMBEDDING_DIM, compute_feature_matrix
from src.models.bigcn import BiGCNModel
from src.models.gcn import GCNModel
from src.models.graphsage import GraphSAGEModel
from src.models.text_baseline import TextBaselineModel
from src.models.tgat import TGATModel
from src.models.tgat_bidirectional import BiTGATModel
from src.models.tgn import TGNModel
from src.training.seeds import set_all_seeds
from src.training.splits import DatasetSplit

PHEME_FIXTURES_ROOT = (
    Path(__file__).parent.parent / "fixtures" / "pheme" / "all-rnr-annotated-threads"
)
TWITTER_FIXTURES_ROOT = Path(__file__).parent.parent / "fixtures" / "twitter1516"


def _pheme_record_false():
    thread_dir = (
        PHEME_FIXTURES_ROOT / "ebola-essien-all-rnr-threads" / "rumours"
        / "521358118597689344"
    )
    return parse_thread(thread_dir, is_rumour_dir=True)


def _pheme_record_true():
    thread_dir = (
        PHEME_FIXTURES_ROOT / "germanwings-crash-all-rnr-threads" / "rumours"
        / "580347961256837120"
    )
    return parse_thread(thread_dir, is_rumour_dir=True)


def _twitter_record_false():
    claim_id = "524317344730869760"
    tree_path = TWITTER_FIXTURES_ROOT / "twitter15" / "tree" / f"{claim_id}.txt"
    return parse_claim(claim_id, tree_path, "false", "root text A", "twitter15")


def _twitter_record_true():
    claim_id = "407159686786732032"
    tree_path = TWITTER_FIXTURES_ROOT / "twitter15" / "tree" / f"{claim_id}.txt"
    return parse_claim(claim_id, tree_path, "true", "root text B", "twitter15")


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


def _tiny_real_graphs():
    return [
        _build_data(_pheme_record_false(), 0.1),
        _build_data(_pheme_record_true(), 0.4),
        _build_data(_twitter_record_false(), 0.2),
        _build_data(_twitter_record_true(), 0.5),
    ]


def _stub_get_or_create_split(dataset):
    return DatasetSplit(train=["r1", "r2"], val=["r3"], test=["r4"])


def _stub_build_graphs(dataset, records):
    return _tiny_real_graphs(), []


_SMALL_CONFIG_DEFAULTS = {
    "regularization": {"dropout": 0.3, "weight_decay": 1e-5},
    "max_epochs": 2,
    "patience": 5,
    "batch_size": 32,
}


def _config(dataset, model, seeds):
    return {"dataset": dataset, "model": model, "seeds": seeds, **_SMALL_CONFIG_DEFAULTS}


@pytest.fixture(autouse=True)
def _fast_dataset_stubs(monkeypatch):
    monkeypatch.setattr(runner, "get_or_create_split", _stub_get_or_create_split)
    monkeypatch.setattr(runner, "build_graphs", _stub_build_graphs)


@pytest.fixture
def tmp_logs_root(tmp_path, monkeypatch):
    logs_root = tmp_path / "logs"
    monkeypatch.setattr(runner, "LOGS_ROOT", logs_root)
    monkeypatch.setattr(runner, "SPLITS_ROOT", logs_root / "splits")
    return logs_root


class _FakeGraphWithLabel:
    """A minimal stand-in for a PyG Data object -- compute_class_weights
    only ever reads `.y`, so nothing else needs to be real here."""

    def __init__(self, label: int):
        self.y = torch.tensor([label])


class TestComputeClassWeights:
    """Session 28 correction: inverse-frequency class weighting
    (README Section 6.3) was missing from runner.py entirely -- caught
    from real PHEME results (majority-class-only macro-F1 matched
    actual scores almost exactly). Verified here by hand, same
    discipline as metrics.py's hand-calculated macro-F1 test, not
    trusted from the formula's implementation alone.

    8 examples: 6 of class 0, 2 of class 1 (matches PHEME's real,
    confirmed severe imbalance in kind, just smaller numbers).
    Balanced formula: weight_c = N / (num_classes * count_c).
      weight_0 = 8 / (2 * 6) = 8/12 = 0.6667
      weight_1 = 8 / (2 * 2) = 8/4  = 2.0
    """

    def test_matches_hand_calculated_inverse_frequency_weights(self):
        train_data = [_FakeGraphWithLabel(0)] * 6 + [_FakeGraphWithLabel(1)] * 2
        weights = runner.compute_class_weights(train_data)
        assert weights[0].item() == pytest.approx(2 / 3, abs=1e-6)
        assert weights[1].item() == pytest.approx(2.0, abs=1e-6)

    def test_balanced_classes_give_equal_weights(self):
        train_data = [_FakeGraphWithLabel(0)] * 5 + [_FakeGraphWithLabel(1)] * 5
        weights = runner.compute_class_weights(train_data)
        assert weights[0].item() == pytest.approx(1.0)
        assert weights[1].item() == pytest.approx(1.0)

    def test_matches_real_pheme_train_split_imbalance(self):
        """Direct confirmation against the real numbers that surfaced
        this bug: PHEME's actual train split (n=4200, class0=3768,
        class1=432)."""
        train_data = [_FakeGraphWithLabel(0)] * 3768 + [_FakeGraphWithLabel(1)] * 432
        weights = runner.compute_class_weights(train_data)
        assert weights[0].item() == pytest.approx(4200 / (2 * 3768), abs=1e-6)
        assert weights[1].item() == pytest.approx(4200 / (2 * 432), abs=1e-6)
        # The minority class (1) must be weighted meaningfully higher.
        assert weights[1].item() > 8 * weights[0].item()


class TestModelRegistryResolution:
    """(a): config resolution must instantiate the EXACT expected
    class, not just something shape-compatible -- GCN and GraphSAGE
    produce identically-shaped output, so a shape-only check would not
    catch a swapped registry entry."""

    def test_all_seven_models_resolve_to_the_correct_exact_class(self):
        expected = {
            "text_baseline": TextBaselineModel,
            "gcn": GCNModel,
            "graphsage": GraphSAGEModel,
            "bigcn": BiGCNModel,
            "tgat": TGATModel,
            "bitgat": BiTGATModel,
            "tgn": TGNModel,
        }
        assert runner.MODEL_REGISTRY == expected
        for name, cls in expected.items():
            instance = runner.MODEL_REGISTRY[name](dropout=0.3)
            assert type(instance) is cls


class TestNoSkippedOrDuplicatedCombination:
    """(b): the SET of (dataset, model, seed) triples actually
    processed must exactly equal the expected set -- not a count (a
    duplicate+omission pair could cancel out and pass a count check)."""

    def test_full_batch_processes_exactly_the_expected_set(self, tmp_logs_root):
        configs = [
            _config("pheme", "text_baseline", [0, 1]),
            _config("twitter15", "gcn", [0, 1, 2]),
        ]
        runner.run_batch(configs)

        expected = {
            ("pheme", "text_baseline", 0), ("pheme", "text_baseline", 1),
            ("twitter15", "gcn", 0), ("twitter15", "gcn", 1), ("twitter15", "gcn", 2),
        }
        actual = set()
        for log_file in tmp_logs_root.glob("*.json"):
            entry = json.loads(log_file.read_text())
            actual.add((entry["dataset"], entry["model"], entry["random_seed"]))
        assert actual == expected


class TestResumability:
    """(c): a genuinely completed log entry must be skipped (not
    overwritten), while every OTHER triple in the same batch still runs."""

    def test_skips_a_combination_with_an_existing_log_entry(self, tmp_logs_root):
        tmp_logs_root.mkdir(parents=True, exist_ok=True)
        pre_existing = tmp_logs_root / "pheme__gcn__seed0.json"
        pre_existing.write_text(json.dumps({
            "experiment_id": "pheme__gcn__seed0", "dataset": "pheme", "model": "gcn",
            "random_seed": 0, "sentinel": "PRE_EXISTING_DO_NOT_OVERWRITE",
        }))

        runner.run_config(_config("pheme", "gcn", [0, 1]))

        content = json.loads(pre_existing.read_text())
        assert content.get("sentinel") == "PRE_EXISTING_DO_NOT_OVERWRITE"
        assert (tmp_logs_root / "pheme__gcn__seed1.json").exists()


class TestFailureIsolation:
    """(d): one seed's injected failure must be recorded, and every
    OTHER seed in the same config must still complete normally."""

    def test_one_failing_seed_does_not_abort_the_others(self, tmp_logs_root, monkeypatch):
        real_train_model = runner.train_model

        def flaky_train_model(model, train_data, val_data, **kwargs):
            if kwargs.get("seed") == 1:
                raise RuntimeError("INJECTED FAILURE for seed 1")
            return real_train_model(model, train_data, val_data, **kwargs)

        monkeypatch.setattr(runner, "train_model", flaky_train_model)

        runner.run_config(_config("pheme", "gcn", [0, 1, 2]))

        assert (tmp_logs_root / "pheme__gcn__seed0.json").exists()
        assert not (tmp_logs_root / "pheme__gcn__seed1.json").exists()
        assert (tmp_logs_root / "pheme__gcn__seed2.json").exists()

        failures_content = (tmp_logs_root / "failures.log").read_text()
        assert "INJECTED FAILURE for seed 1" in failures_content


class TestSeedOrdering:
    """The mechanism experiments/runner.py depends on (see seeds.py's
    docstring): calling set_all_seeds() BEFORE constructing a model
    genuinely controls its initial weights."""

    @staticmethod
    def _flatten_all_params(model) -> torch.Tensor:
        """All parameters concatenated, not just the first one -- GCNConv's
        bias is zero-initialised by default, so comparing only
        `next(model.parameters())` can pick a bias tensor that's zero
        (and therefore identical) regardless of seed, which would make
        this test vacuously pass/fail for the wrong reason."""
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    def test_different_seeds_before_construction_give_different_initial_weights(self):
        set_all_seeds(0)
        model_a = GCNModel()
        set_all_seeds(1)
        model_b = GCNModel()
        assert not torch.allclose(self._flatten_all_params(model_a), self._flatten_all_params(model_b))

    def test_same_seed_before_construction_gives_identical_initial_weights(self):
        set_all_seeds(7)
        model_a = GCNModel()
        set_all_seeds(7)
        model_b = GCNModel()
        assert torch.equal(self._flatten_all_params(model_a), self._flatten_all_params(model_b))
