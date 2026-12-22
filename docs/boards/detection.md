# Failure Detection on SWE-Gym and tau-bench

Predict whether a run failed, scored by ROC-AUC. The comparison asks whether the dependency
structure of a run predicts failure beyond its raw size and event counts. Compare `auditable (size+deps)` against
`size (flat)`.

SWE-Gym, 376 runs (188 failed, 188 resolved), one run per issue and the same number of failed and
resolved runs in every repository (see [SWE-Gym Board Selector](../swegym-board-selector.md)):

| Method | ROC-AUC |
|---|---|
| random | 0.483 |
| size (flat) | 0.523 |
| PyOD-flatten (ECOD) | 0.733 |
| PyGOD-DOMINANT (graph AD) | 0.780 |
| GUARDIAN (recon-AE) | 0.575 |
| `auditable` (size+deps) | 0.732 |
| full (reference) | 0.758 |
| G-Safeguard (supervised GNN) | 0.759 |

tau-bench, 660 runs (363 failed, 297 resolved):

| Method | ROC-AUC |
|---|---|
| random | 0.498 |
| size (flat) | 0.619 |
| PyOD-flatten (ECOD) | 0.555 |
| PyGOD-DOMINANT (graph AD) | 0.550 |
| GUARDIAN (recon-AE) | 0.542 |
| `auditable` (size+deps) | 0.665 |
| full (reference) | 0.665 |
| G-Safeguard (supervised GNN) | 0.626 |

How to read it. The size-normalized dependency block scores above the size-and-counts baseline on both
corpora (+0.202 on SWE-Gym, +0.046 on tau-bench, paired differences of the seed-averaged predictions
under the linear specification). On tau-bench the
structural block and full-feature reference tie at the displayed precision (0.665), so the full vector
shows no displayed gain there. On SWE-Gym the linear size model sits near chance at 0.523, and PyOD
ECOD and the dependency-structure method both score far above it, at 0.733 and 0.732.

CatchBench runs a wider unsupervised arena behind the headline table: the PyOD tabular family
(Isolation Forest, KNN, LOF, COPOD, HBOS) and the PyGOD graph family (DOMINANT, CONAD, AnomalyDAE,
GAAN). On SWE-Gym the tabular detectors span ROC-AUC 0.532 to 0.713, all above the 0.523 size
baseline, and the graph family spans 0.561 to 0.818, with CONAD on top. On tau-bench both families stay
below the 0.619 size baseline, 0.504 to 0.593 for the tabular set and 0.490 to 0.552 for the graph
set. GUARDIAN, the agent-specific reconstruction autoencoder, scores 0.575 on SWE-Gym, below ECOD at
0.733.

Read that SWE-Gym graph maximum carefully. CONAD's 0.818 is a single-seed number: across five seeds
it ranges from 0.417 to 0.818, and scoring only between runs of exactly equal node count gives 0.515 to
0.809 on the matchable subset (`tools/pygod_seed_stability.py`). The same family fares worse on the
other boards. DOMINANT lands under the random floor on Who&When localization, and every PyGOD entry
stays below the size baseline on tau-bench. On SWE-Gym the task-aware structural method matches ECOD
(0.732 against 0.733) and scores well above GUARDIAN (0.575). G-Safeguard is the supervised graph
comparator, at 0.757 +/- 0.007 over five cross-validation seeds.

## Baselines and Lineage

The graph-AD baselines are ports of published methods onto the dependency graph, in the ADBench /
BOND tradition of running a method on the benchmark's representation rather than gesturing at it.
PyGOD's DOMINANT (Ding et al., 2019, *Deep Anomaly Detection on Attributed Networks*, SDM) is an
unsupervised graph autoencoder that scores nodes by reconstruction error. GUARDIAN (Zhou et al.,
2025, arXiv:2505.19234), which safeguards multi-agent collaborations with a reconstruction-error
temporal graph autoencoder, is implemented here as a directed-GCN attribute-reconstruction
autoencoder over the per-run graph; the explicit adjacency-reconstruction term and the
information-bottleneck compression are simplified, as the code documents. G-Safeguard (Wang et al.,
2025, arXiv:2502.11127) uses a GNN to detect anomalies on a multi-agent utterance graph; here it is
implemented as a supervised graph-classification GNN over the dependency graph. On SWE-Gym its 0.759
sits beside the 0.758 full-feature reference.
