# fraud-delayed-labels

**Fraud detection on a public synthetic card-transaction dataset: delayed-label simulation, gradient boosting, a PyTorch tabular challenger and a pre-registered promotion rule (A); network features (B); and a real-time scoring service with velocity features, one shared feature code path, shadow scoring, rollback and CI (C).**

Michael Samuel, November 2026. Personal portfolio project, built with an AI coding assistant.

| Part | Result (out-of-time test set, 166,400 transactions, Oct–Dec 2016) |
|---|---|
| A. Delayed labels | A random split overstates ROC-AUC by 2.23 pp (0.7756 vs 0.7533). PyTorch challenger led on validation (0.767 vs 0.754) but fell short on test (0.7505): not promoted. |
| B. Network features | +2.72 pp ROC-AUC (0.7533 → 0.7805); average precision 0.0425 → 0.1805; PREVENT bucket 285 frauds at 53% precision vs 16 at 14%. |
| C. Real-time service | Velocity model (+0.53 pp, 0.7586) promoted under A's rule and served live; training matrix equals the live API's output on 2,000 real rows; median 24 ms, p99 38 ms at 20 concurrent clients vs a 300 ms target. |
| Tests | 97, all passing (37 A, 24 B, 36 C). |

---

## What it is

A complete fraud-detection pipeline built from requirements to a deployable champion model, demonstrating the methodology used by real-time fraud teams (Ravelin, Stripe, Adyen):

- **Temporal split** — training on the past, evaluating on the future; never leaking future information.
- **Delayed-label simulation** — chargebacks typically arrive 30 days after a transaction. Labels for the last 30 days of the training window are masked at fit time, as they would be in production.
- **Naive-vs-temporal gap** — naive random split overstates ROC-AUC by **2.23 percentage points** on this dataset. Documented in `output/naive_vs_temporal.json`.
- **LightGBM champion** — trained on the delayed-label split.
- **PyTorch tabular MLP challenger** — entity embeddings for categoricals, batch norm, dropout.
- **Allow / review / prevent thresholds** — set from the precision-recall curve on the validation set, following Ravelin's three-bucket decision design.
- **Pre-registered champion/challenger rule** — written before training begins; the challenger must beat the champion by at least 0.2 pp AUC *and* achieve equal precision at the same review rate.
- **37 tests**, all passing.

---

## Data

**Capital One data-science recruiting dataset**: `github.com/CapitalOneRecruiting/DS`. The repository states that it "contains synthetic data", so every result here is on synthetic transactions. The IEEE-CIS dataset (real transactions) was the first choice but its download was blocked; the methods carry over unchanged.

| Measure | Value |
|---|---|
| Total transactions | 786,363 |
| Fraud transactions | 12,417 (1.58%) |
| Date range | 1 Jan 2016 – 30 Dec 2016 |
| Features | amount, credit limit, available money, CVV match, card present, POS entry mode, merchant category, hour, day-of-week, utilisation ratio, and more |

The data is not included in this repository. Run `python3 data/fetch_data.py` to download it, or place `transactions.txt` in the `data/` folder.

---

## Results

### Naive vs temporal evaluation gap

| Evaluation method | Test ROC-AUC | Test Avg Precision |
|---|---|---|
| Naive random split (70/30) | 0.7756 | 0.0591 |
| **Temporal split + delayed labels** | **0.7533** | **0.0425** |
| **Overstatement** | **+2.23 pp** | — |

The naive split is misleading because: (1) future transactions are included in the training set; (2) labels for recent transactions are revealed immediately, ignoring chargeback delay.

### Champion and challenger

| Model | Val ROC-AUC | Test ROC-AUC | Test Avg Precision |
|---|---|---|---|
| LightGBM champion | 0.7541 | **0.7533** | **0.0425** |
| PyTorch MLP challenger | 0.7671 | 0.7505 | 0.0468 |

### Promotion decision

**Challenger NOT promoted.** AUC delta −0.003 is below the pre-registered threshold of +0.002. Champion LightGBM retained.

The pre-registered rule requires both:
1. Challenger ROC-AUC exceeds champion by > 0.002 on the held-out test set.
2. At the same review rate (10%), challenger precision ≥ champion precision.

Neither condition can be waived after results are known.

### Allow / review / prevent thresholds (test set)

Thresholds are set on the **validation set** (never on test) and applied to the test set:

| Bucket | Transactions | % of total | Fraud | Fraud rate |
|---|---|---|---|---|
| ALLOW (score < 0.0011) | 88,840 | 53.4% | 458 | 0.52% |
| REVIEW (0.0011 ≤ score < 0.0036) | 77,449 | 46.5% | 1,981 | 2.56% |
| PREVENT (score ≥ 0.0036) | 111 | 0.1% | 16 | 14.4% |

PREVENT precision (14.4%) is 9× the base rate (1.58%). Higher precision would require richer features (velocity, network graph, device fingerprint) not present in this dataset.

### Top 10 features (by LightGBM gain)

| Feature | Gain |
|---|---|
| transaction amount | 29,260 |
| POS entry mode | 17,073 |
| merchant category | 14,430 |
| month | 13,349 |
| current balance | 10,846 |
| card present | 8,584 |
| credit utilisation | 8,452 |
| available money | 7,984 |
| amount / limit ratio | 7,773 |
| hour of day | 7,267 |

---

## B. Network features (`src/graph_features.py`, `src/pipeline_b.py`)

Transactions are linked through shared customers, cards and merchants into a customer–merchant graph (7,414 nodes, 164,016 edges, built with NetworkX from the delayed-label training window). Device, email and IP fields do not exist in this dataset, so they could not be linked. Fifteen features are added to Project A's 24: fraud counts and rates per customer, card and merchant; connected-component size; hops to the nearest known-fraud node (one multi-source breadth-first search); and a fraud-neighbour flag. **Only labels available at training time are used**: validation and test rows get features from the training-window graph, never from their own outcomes. Network growth over time was not built.

| Model (same split, same LightGBM parameters) | Test ROC-AUC | Test avg precision | PREVENT bucket on test |
|---|---|---|---|
| A: tabular, 24 features | 0.7533 | 0.0425 | 111 transactions, 16 fraud (14.4%) |
| **B: + 15 network features** | **0.7805** | **0.1805** | **535 transactions, 285 fraud (53.3%)** |

Most of the lift comes from the fraud history of the linked customer, merchant and card (top three features by gain); the topology features add little on this dataset. 24 tests (TC-G01 … TC-G24) cover the graph, the BFS distances, temporal correctness and JSON round-trips.

---

## C. Real-time scoring service (`app/`, `src/pipeline_c.py`)

**One feature code path.** `app/feature_serving.featurise_and_record()` turns a raw transaction into the model's 42 features: Project A's 24 tabular features plus 18 velocity features (count and amount per card, customer and merchant over 1 hour, 24 hours and 7 days, from a sliding-window store; the transaction never counts towards itself). The service calls it once per request. Training calls the same function once per row, replaying all 786,363 transactions in time order through a fresh store (142 s). There is no second implementation to drift.

**Parity tests.** TC-S29 and TC-S30 build the training matrix for a synthetic sequence and for the first 2,000 real rows of the dataset, then send the same transactions one by one to the live API over HTTP: the feature vectors are identical and the scores match to 1e-6. TC-S30 found a real bug: the API rejected zero-value `ADDRESS_VERIFICATION` checks (`transactionAmount > 0`) that training had included; the schema now accepts them.

**Velocity model, promoted under the rule written in advance.** Same split and parameters as A:

| | Test ROC-AUC | Precision at a 10% review rate |
|---|---|---|
| A champion (24 features) | 0.7533 | 0.047 |
| C velocity model (42 features) | 0.7586 | 0.050 |

Both conditions of `src/thresholds.evaluate_promotion` hold (AUC +0.53 pp > 0.2 pp; precision not lower), so version **c** is the live model and **a** is the shadow and rollback target. The lift is small; B's network features were worth far more, but they are not served yet.

**Shadow, rollback, metrics.** `SHADOW_MODE=request` (default) shadow-scores requests sent with `shadow=true`; `SHADOW_MODE=all` shadow-scores every request. The shadow model scores the same feature vector after the live decision is made, so it can never change it; `/metrics` reports shadow requests, decision agreement and mean score difference. Rollback is `MODEL_VERSION=a` and a restart (`make rollback`); an unknown version refuses to start (TC-S35).

**Load test** (`locustfile.py`, stand-alone mode): 1,000 `/score` requests from 20 concurrent clients after 20 warm-up requests, one uvicorn worker on a 2-vCPU sandbox, end-to-end HTTP latency:

| Configuration | Median | p95 | p99 | Target |
|---|---|---|---|---|
| Live model c only | 23.7 ms | 32.3 ms | 38.4 ms | 300 ms |
| Shadow-scoring every request | 27.9 ms | 36.5 ms | 40.3 ms | 300 ms |

**Docker and CI.** The Dockerfile (multi-stage, non-root, `libgomp1` for LightGBM) and `docker-compose.yml` package the service; the image could not be built in the sandbox where this was written (Docker Hub was blocked), so build it with `make build` before relying on it. `.github/workflows/ci.yml` runs lint, unit tests, training and all tests, then builds the image with the trained models, load-tests the container (failing above 300 ms) and checks rollback.

**Production gaps, stated plainly.** The in-memory store holds state in one process (use the Redis store for several workers); thresholds for model c leave a very small PREVENT bucket; and all data is synthetic.

---

## What is in the folder

```
src/
  data.py            load, temporal and naive splits, delayed-label masking, Project A features
  lgbm_model.py      LightGBM training and evaluation
  torch_model.py     PyTorch MLP with entity embeddings (challenger)
  thresholds.py      allow/review/prevent thresholds; the pre-registered promotion rule
  pipeline.py        Project A runner
  graph_features.py  Project B network features (NetworkX)
  pipeline_b.py      Project B runner and lift over A
  pipeline_c.py      Project C velocity model, trained through the serving code path
app/
  feature_serving.py featurise_and_record(): the one feature code path
  velocity.py        sliding-window velocity store (in-memory; Redis option)
  main.py            FastAPI service: live model, shadow model, rollback, /metrics
  models.py          request and response schemas
tests/               97 tests: A (TC-01…37), B (TC-G01…G24), C (TC-S01…S36)
docs/test_register.csv
Dockerfile, docker-compose.yml, Makefile, locustfile.py, ruff.toml
.github/workflows/ci.yml
output/              results.json, results_b.json, results_c.json, lift_comparison.json,
                     load_test_default.json, load_test_shadow_all.json, feature importances
models/              lgbm_champion.txt (a), lgbm_velocity.txt (c), lgbm_champion_b.txt,
                     torch_challenger.pt, cat_mappings.json, feature_names*.json, graph_builder.json
```

---

## How to run

```bash
pip install lightgbm torch networkx scikit-learn pandas numpy pytest fastapi uvicorn httpx
python3 data/fetch_data.py       # download the dataset into data/
make train train-b train-c       # Projects A, B and C (about 2, 1 and 4 minutes)
make test                        # 97 tests
uvicorn app.main:app --port 8000 # serve: live model c, shadow a
make load-test                   # in another terminal
make build && make up            # Docker (image not yet built by the author)
make rollback                    # live model a
```

Deterministic: given the same data, every number above is reproduced.

---

## Methodology notes

### Why delayed labels matter

A fraud model trained on a random split sees future transactions in its training set, and their labels are already resolved (the chargeback has arrived). In production, neither is true. The right approach is a time-based split and masking the most-recent labels — this is what `src/data.py::make_splits` implements. The gap (2.23 pp in this run) is what a team would naively be congratulating itself for in a model review meeting before this methodology was applied.

### Why the champion/challenger rule must be pre-registered

If the promotion rule is written after seeing both models' test scores, there is an implicit degree of freedom: the analyst can tune the thresholds to get the preferred outcome. Writing the rule first (and fixing it in `src/thresholds.py` before training) removes that choice. The challenger was not promoted here — a real team would continue operating the champion while investigating why the challenger's test AUC was weaker.

### Limitations

- One year of one portfolio. Results will not transfer directly to other issuers or geographies.
- Synthetic data: results show method, not real-world performance.
- No device, email or IP fields, so the network links only customers, cards and merchants.
- Rule-based threshold-setting on a relatively small validation set (81,434 rows) produces wide confidence intervals on the threshold values.
