# A Temporal-Graph Framework for Social Media Misinformation Narrative Detection and Evolution Tracking

This project designs and evaluates a temporal-graph framework for misinformation narrative detection, testing whether temporal graph neural networks capture propagation and narrative-evolution patterns better than static graph models. Misinformation is modelled as a rumour cascade, one source claim plus its full reply/retweet propagation tree, rather than as an isolated post. Seven architectures (four static, three temporal) are evaluated across three real Twitter-based rumour-cascade datasets (PHEME, Twitter15, Twitter16), in 63 real training and evaluation runs across three seeds each.

## Key finding

The result is genuinely mixed, not a clean confirmation or refutation of the primary hypothesis. On PHEME, the static, bidirectional Bi-GCN architecture significantly outperforms all three temporal variants (TGAT, BiTGAT, TGN), and neither correcting for directionality nor replacing attention with memory closes any meaningful part of that gap. On Twitter15 and Twitter16, the opposite pattern holds: both BiTGAT and TGN substantially close the gap to Bi-GCN, and on Twitter16 specifically, TGN statistically ties the strongest static baseline outright ($p=0.9412$). Whether a temporal mechanism helps depends on properties of the dataset that this project's evidence does not, by itself, resolve. Full results: [docs/Dissertation_SupportingDocument.pdf](docs/Dissertation_SupportingDocument.pdf).

## Files in this submission

**Included:**
- `src/` — all source code (dataset parsers, graph construction, model architectures, training, evaluation).
- `tests/` — the full unit test suite (216 tests).
- `experiments/configs/` and `experiments/logs/` — every experiment's configuration and its real, complete result (the actual reproducibility record; not regenerated, these are the runs the paper's numbers come from).
- `scripts/` — smoke tests and the figure-generation script used to build the paper's plots directly from `experiments/logs/`.
- `docs/Dissertation_SupportingDocument.pdf` — the 20-page supporting document with the full engineering and decision record. (The 8-page paper is submitted separately via QM+, not through this repo.)
- `plots/` — the real figures used in the paper, generated from the real logs.
- `requirements.txt` — exact-pinned dependencies.

**Deliberately excluded** (see `.gitignore`):
- `data/raw/`, `data/processed/`, `data/cache/` — raw dataset archives are not redistributed, since PHEME, Twitter15/16, and MuMiN's original sources each carry their own licensing or Twitter/X terms-of-service restrictions on redistribution. Each is freely obtainable from its own original source (cited in the paper); the parsers in `src/datasets/` regenerate `processed/` and `cache/` from a freshly acquired `raw/` archive. Nothing in these three folders is required to read or evaluate this submission, since `experiments/logs/` already contains every real result.

## Repository structure

```
src/datasets/    dataset parsers (PHEME, Twitter15/16, MuMiN) and the shared label-mapping/timestamp-normalisation logic
src/graphs/      builds PyTorch Geometric graph objects and the narrative-evolution measures from parsed records
src/models/      the seven model architectures (text baseline, GCN, GraphSAGE, Bi-GCN, TGAT, BiTGAT, TGN)
src/training/    the training loop, learning-rate selection, and stratified/event-level dataset splitting
src/evaluation/  metrics, significance testing, and result-report aggregation, always on an already-trained checkpoint
experiments/     one config per (dataset, model); runner.py executes them; logs/ holds every real completed result
docs/            the 20-page supporting document (Dissertation_SupportingDocument.pdf); the 8-page paper is submitted separately via QM+
tests/           the unit test suite (216 tests) validating every module above against real data fixtures
scripts/         smoke tests and scripts/generate_paper_figures.py, which builds every plot directly from experiments/logs/
plots/           the real, current figures referenced by the paper
```

## How to run

This is a Python research pipeline, run from the command line, not a packaged application or notebook-only project.

**1. Environment setup:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Run the test suite** (validates every module against real data fixtures, no training required):
```bash
python -m pytest -q
```
Expected: 216 passed.

**3. Run a real experiment.** `experiments/runner.py` reads every config in `experiments/configs/` (one JSON file per dataset/model combination, each specifying its own seed list and hyperparameters) and runs the full pipeline, parsing, graph construction, training, evaluation, once per seed, writing one result file per `(dataset, model, seed)` to `experiments/logs/`. It is resumable: a config whose result already exists on disk is skipped, not re-run.
```bash
python -m experiments.runner
```
This requires the corresponding raw dataset archive to already be downloaded under `data/raw/<dataset>/` (see `src/datasets/` for each parser's expected format, and the paper for each dataset's original source). Every result already reported in this project's paper and in `experiments/logs/` was produced by exactly this command.

## Results summary

Test macro-F1 (mean ± std, $n=3$ seeds), all 7 models, all 3 active datasets:

| Model | PHEME | Twitter15 | Twitter16 |
|---|---|---|---|
| Text baseline | 0.486 ± 0.080 | 0.826 ± 0.050 | 0.859 ± 0.036 |
| GCN | 0.437 ± 0.059 | 0.837 ± 0.024 | **0.875 ± 0.038** |
| GraphSAGE | 0.410 ± 0.032 | 0.827 ± 0.068 | 0.839 ± 0.037 |
| Bi-GCN | **0.560 ± 0.019** | **0.884 ± 0.017** | 0.867 ± 0.018 |
| TGAT | 0.433 ± 0.014 | 0.799 ± 0.077 | 0.715 ± 0.020 |
| BiTGAT | 0.422 ± 0.015 | 0.861 ± 0.022 | 0.845 ± 0.003 |
| TGN | 0.406 ± 0.010 | 0.846 ± 0.026 | 0.872 ± 0.027 |

Bold marks the best model per dataset. Full significance testing (paired $t$-test, each temporal model vs. TGAT and vs. best static baseline) is in [docs/Dissertation_SupportingDocument.pdf](docs/Dissertation_SupportingDocument.pdf).

## Key engineering findings and decisions

This is a curated summary of the project's most significant real findings and decisions. Every item traces to the actual project history; full detail on any item is in [docs/Dissertation_SupportingDocument.pdf](docs/Dissertation_SupportingDocument.pdf), the 20-page supporting document.

- **Missing class-weighting bug.** An early version of the training pipeline omitted inverse-frequency class weighting entirely. PHEME's initially-low scores for several static models were found, on direct hand-calculation against the real training-split imbalance, to match a naive majority-class-only baseline almost exactly, before the correction was made and all affected runs re-executed.
- **PHEME split-assignment collapse.** An early version of PHEME's event-to-split assignment algorithm scored candidate assignments in a way that biased the single largest event into validation or test on every run, producing a literally empty training split on the real archive. Caught by a unit test built against the real PHEME archive, not a synthetic case; fixed with a largest-deficit-first greedy bin-balancing algorithm.
- **BiTGAT's sign-convention fix.** TGAT's attention layer computes its time delta with a non-negative clamp, correct only for bottom-up aggregation. Feeding the same layer the reversed, top-down direction (needed for BiTGAT) made that assumption false by construction, and would have silently zeroed every top-down edge's temporal signal. Caught by tracing the arithmetic before any training run; fixed with an absolute-value computation scoped to the new branch only.
- **TGN's message-function gap.** An early version of TGN's message function built messages from memory state alone. Since most nodes in these cascades participate in exactly one event, their memory is zero at the point a neighbour needs to be informed, so the model was architecturally blind to reply content for first-time interactions, the majority case across these cascades. Fixed by including each node's own raw feature in the message function's input.
- **TGAT's 0.054% edge-level time-delta anomaly.** Verifying BiTGAT's own fix surfaced that 130 of 242,283 real Twitter15/16 edges violate an assumption the original, already-published TGAT architecture's time-delta clamp silently relied on. This affects a small part of the already-reported TGAT results; the decision not to reopen those results is stated explicitly as a limitation, not silently corrected.
- **PHEME's "unclear" label anomaly.** One of 4,023 non-rumour PHEME threads carries an `is_rumour` value of `"unclear"` rather than the otherwise-universal `"nonrumour"`, found via real-data unit testing. Handled as an explicit exclusion from the primary label, not silently folded into either class.
- **Twitter15/16's node-identifier collision.** A tweet's raw `tid` field is not a unique node identifier within a tree file, since retweet edges frequently reuse the cascade root's `tid`. One real fixture claim has 232 retweet edges but only 9 distinct `tid` values. Fixed with a composite `uid:tid` node key before this could silently collapse real cascade structure at the full-archive scale.
- **Twitter15/16's malformed-root anomaly.** A small number of claims' tree files (17 of 1,490 Twitter15, 10 of 818 Twitter16) do not root at their own claim identifier, found only on the full-archive run after all fixture tests passed. Handled by skipping each affected claim individually with a diagnostic warning, not by silently including it with an incorrect root.
- **MuMiN's timestamp-absence finding.** A live inspection of MuMiN's installed package schema found no per-tweet or per-reply timestamp exists anywhere in its non-hydrated data, only a single per-claim date field. This was the single most consequential dataset finding across all datasets investigated, and is the direct reason MuMiN was excluded from this project's active scope entirely.
- **UPFD dropped before any model was trained.** UPFD was investigated as a candidate secondary, cross-domain generalisation check, but its parser was never built. It was deprioritised in favour of completing a rigorous primary hypothesis test on the three-dataset core scope, and contributes no results to this project.
- **The three-stage temporal-modelling progression.** The primary hypothesis test (TGAT) found a significant gap to Bi-GCN, confounded by directionality. BiTGAT was built to isolate that confound; its own results (bidirectionality helping on two datasets but not the third) raised a further question that motivated TGN, a genuinely different temporal mechanism (persistent memory rather than attention). Each stage was a direct response to a specific, unresolved question the previous stage's results raised, not a pre-planned block of work.
- **Bi-GCN literature-comparability retraction.** This project's real, post-filtering buildable-graph counts for Twitter15 (485) and Twitter16 (287) are roughly one-third and two-fifths of the scale Bi-GCN's own published evaluation uses on the same two datasets. An earlier informal assumption of rough comparability was checked directly against the source paper and retracted for both datasets, not just the smaller one; no valid external published comparison exists for this project's exact experimental setup on any active dataset.

## Key documents

- [docs/Dissertation_SupportingDocument.pdf](docs/Dissertation_SupportingDocument.pdf) — the 20-page supporting document: the complete methodology, full rejected-alternatives reasoning for every major design decision, the full dataset-engineering record (including MuMiN and UPFD's investigations in full), and the complete results and discussion.
- [docs/Siddhant_Keskar_PG_Project_Presentation.pdf](docs/Siddhant_Keskar_PG_Project_Presentation.pdf) — the project presentation slides.

## Testing and validation note

Every model and data-processing component has an independent unit test, run against small real data fixtures, never synthetic toy data. Each significant bug fix in this project was validated with the same discipline: the specific mechanism is deliberately broken in a way that exercises exactly that failure, the corresponding test is confirmed to fail as a result, and only then is the fix restored and the suite reconfirmed passing, guarding against a test that appears to cover a bug but would pass regardless of whether the bug were present. The current suite is 216 tests, all passing (`python -m pytest -q`).
