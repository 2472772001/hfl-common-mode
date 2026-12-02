# Removing the common mode from hierarchical gradient correction

Code for the paper *Robust Multi-Timescale Gradient Correction for Hierarchical Federated Learning under Partial Participation and Uplink Compression* (under review).

Multi-timescale gradient correction (MTGC) corrects client drift and edge drift in client–edge–cloud federated learning. Its edge–cloud correction is updated incrementally and carries a component shared by all edges, the *common mode*, which accumulates under partial participation, compressed uplinks and asynchronous edge–cloud contacts. The paper removes it in two ways: by re-centring the corrections at the cloud (exact uplinks), or with a correction table shared by the edges and the cloud and updated by differentially compressed messages (compressed uplinks). The paper calls the method ZS-MTGC; the scripts print it as "Ours".

## Contents

| Path | Purpose |
|---|---|
| `utils_libs.py`, `utils_dataset.py`, `utils_models.py`, `utils_general.py`, `utils_methods.py` | Unmodified files of the [official MTGC implementation](https://github.com/wenzhifang/MTGC) (MIT License, see `LICENSE_MTGC_official_code.md`): data partitioning, models (including ResNet-18 with GroupNorm), and the official training loop that the self-tests compare against |
| `mobile_hfl.py` | Simulator for partial participation |
| `contact_hfl.py` | Simulator for compressed uplinks and asynchronous edge–cloud contacts |
| `extra_models.py` | Models that are not in the official code: the CNN with a 100-class output and the GroupNorm CNN |
| `grid.py`, `grid_common.py`, `grid_read.py` | Main experiments (Tables 5, 6 and 9, Figs. 4–6): runner, run plan and tables |
| `supp.py`, `supp_plan.py`, `supp_read.py` | Supplementary experiments (ResNet-18 and sensitivity; Tables 7, 8 and E.1, Fig. 7): probe, runner and tables |
| `selftest*.py` | Self-tests on tiny synthetic data (see below) |
| `analysis/` | Figures (Figs. 1–3 in TikZ, Figs. 4–8 in Python) and the numerical checks of Sections 3–6 |

Method names used in the scripts:

| Key | Method |
|---|---|
| `hfedavg` | HFedAvg (no correction) |
| `mtgc` | MTGC |
| `mtgc_u` | MTGC with uniform edge weights |
| `mtgc_c` | MTGC with coordinated sampling |
| `scaffold` | SCAFFOLD applied at a single level |
| `mtgc_x` | Ours, shared correction table |
| `mtgc_rc` | Ours, cloud re-centring |

## Requirements

- Python 3.8 or later; PyTorch 2.0 or later (`torch.func` is used); torchvision, NumPy, SciPy, Matplotlib, pandas.
- SymPy for the exact derivation of the theorem's constants in `analysis/`.
- `pip install -r requirements.txt`
- CIFAR-10 and CIFAR-100 are downloaded automatically at the first run.
- The CNN experiments are small. The ResNet-18 experiments need a GPU with at least 12 GB of memory.

## Self-tests (about 5–10 minutes, CPU is enough)

```bash
for t in selftest.py selftest_i.py selftest_pp.py selftest_k.py selftest_k2.py selftest_lean.py; do python $t | tail -1; done
```

Each of the six lines should read `ALL ... SELF-TESTS PASSED`.

| Test | Checks |
|---|---|
| `selftest.py` | The partial-participation simulator reproduces the official MTGC training loop when every client participates, and its batched local update equals the official one |
| `selftest_pp.py` | With full participation the table form coincides with MTGC; under dropout its edge–cloud corrections sum to zero |
| `selftest_i.py` | Coordinated participation gives uniform aggregation weights, under which MTGC and the table form coincide |
| `selftest_k.py` | Uniform edge weights |
| `selftest_k2.py` | Cloud re-centring; with synchronous, uncompressed contacts MTGC, re-centring and the table form coincide |
| `selftest_lean.py` | The memory-saving paths used for ResNet-18 give the same results as the default paths, bit for bit |

## Running the experiments

Every run is recognised by its settings; finished runs are skipped, so the scripts can be stopped and restarted at any time. Results are written to `results_*/` (one JSON file per run with the accuracy curve) and logs to `logs/`.

Main experiments:

```bash
python grid.py --dry        # what is still missing, with an hour estimate (runs nothing)
python grid.py              # tiers 1, 2, 3: main tables, generality, robustness and ablations
python grid_read.py         # prints the tables and writes grid_tables.csv
```

Supplementary experiments (ResNet-18 and sensitivity):

```bash
python supp.py --probe                    # self-tests and short timing runs (about 15-25 minutes)
python supp.py --dry                      # what is still missing, per tier
python supp.py --tier 1                   # ResNet-18 runs, one at a time
python supp.py --tier 2,3 --workers 2     # CNN runs, two at a time
python supp.py --status                   # progress
python supp_read.py > supp_tables.md      # tables; also writes supp_tables.csv
```

## Figures

```bash
python analysis/fig_paper.py .                          # Figs. 4-6 from results_*/
python analysis/fig_participation.py supp_tables.csv    # Fig. 7
cd analysis
python fig_quadratic.py                                 # Fig. 8 from fig_quadratic.json
python fig_quadratic_data.py                            # recomputes fig_quadratic.json (about 1 minute on a CPU)
for f in fig_system fig_mechanism fig_workflow; do pdflatex $f.tex; done   # Figs. 1-3
```

## Numerical checks

Run from `analysis/`; each takes seconds to about a minute.

| Script | Checks |
|---|---|
| `identity_check.py` | The displacement identity and the accumulation of MTGC's direction error, in exact float64 algebra |
| `quad_check.py` – `quad_check7.py` | The statements of Sections 4–5 on heterogeneous quadratics: failure mechanism, lock-in of the first round's weights, no common mode under uniform weights, cloud re-centring equals the table form; each file states its check at the top |
| `constants.py`, `analytic_constants.py` | Exact derivation of the constants of Theorem 1 (SymPy rational arithmetic) |
| `check_lemmas.py`, `check_theorem.py` | Numerical checks of the lemmas of Theorem 1 and of its stationary error |

## Reproducibility

As in the official MTGC code, the data partitions (`Data/`) and initial models (`Output/`) are generated at the first run without a fixed random seed. A fresh run therefore uses a new partition and reproduces the results of the paper statistically rather than exactly. The partitions, initial models and logs of our runs are available from the corresponding author on request.

## License

Our code is released under the MIT License (`LICENSE`). The files `utils_*.py` come from the official MTGC implementation, which builds on the FedDyn code, and are distributed under its MIT License (`LICENSE_MTGC_official_code.md`).

## Citation

The citation will be added when the paper is published.
