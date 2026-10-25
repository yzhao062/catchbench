"""The PyOD and torch entries of ``catchbench.via_auditable``, and the library's PyGOD scorer.

The board computes its 15 PyOD, PyGOD, GUARDIAN and G-Safeguard entries through auditable. The
first tests lock, on the library's ``auditable.methods._pygod``, the fix that
``test_graph_ad_scores_every_node.py`` locks on the retained ``catchbench.graph_ad`` (which tools
still use): a chunk joined for PyGOD carries no ``batch_size``, and every node of every run gets
its own score, in the run's node order. The rest are the consumption checks of
``test_via_auditable.py`` for these entries: with the original scoring cores replaced by raising
sentinels each entry still scores, and with the library outputs perturbed it changes. The graph-ad
job runs this file with ``test_graph_ad_scores_every_node.py`` in one pytest invocation.
"""
import numpy as np
import pytest

try:
    import pygod  # noqa: F401
    import pyod  # noqa: F401
    import torch
    from torch_geometric.data import Data

    from auditable.methods._pygod import chunked_node_scores, flat_disconnected
except ImportError as exc:
    _GRAPH_STACK_ERROR = exc
else:
    _GRAPH_STACK_ERROR = None

# A module marker, not a module-level importorskip, keeps every node collectible without the
# optional stack (see test_graph_ad_scores_every_node.py).
pytestmark = pytest.mark.skipif(
    _GRAPH_STACK_ERROR is not None,
    reason=f"needs the graph-ad extra: {_GRAPH_STACK_ERROR}",
)

import _via_auditable_tasks as tasks  # noqa: E402
import board_consumption as bc  # noqa: E402
from catchbench.via_auditable import rows  # noqa: E402
from test_via_auditable import FACTORY_MODULES, HEAVY, _consumed, sentinels  # noqa: E402,F401

HEAVY_ROWS = [r for r in rows.ROWS if r.method_id in HEAVY]


def _toy_graphs(n_graphs=6, n_nodes=12, n_feat=3, seed=0):
    rng = np.random.RandomState(seed)
    return [(rng.randn(n_nodes, n_feat),
             np.stack([rng.randint(0, n_nodes, 20), rng.randint(0, n_nodes, 20)]))
            for _ in range(n_graphs)]


def test_the_library_joins_a_chunk_without_a_batch_size_and_keeps_edges_in_their_block():
    rng = np.random.RandomState(1)
    sizes = [3, 5, 2]
    datas = [Data(x=torch.tensor(rng.randn(n, 2), dtype=torch.float),
                  edge_index=torch.tensor([[0, n - 1], [n - 1, 0]], dtype=torch.long))
             for n in sizes]

    joined, membership = flat_disconnected(datas, [0, 1, 2])

    assert getattr(joined, "batch_size", None) is None
    assert joined.x.shape[0] == 10
    src, dst = joined.edge_index.numpy()
    assert (np.asarray(membership)[src] == np.asarray(membership)[dst]).all()


def test_the_library_pygod_scores_vary_within_a_run():
    """``max_chunk_nodes`` forces several chunks, so a membership indexed globally instead of
    within the chunk would fail."""
    scores = chunked_node_scores("DOMINANT", _toy_graphs(), hid_dim=8, epoch=5, max_chunk_nodes=24)

    assert len(scores) == 6
    assert all(len(s) == 12 for s in scores)
    varying = sum(float(np.ptp(s)) > 0 for s in scores)
    assert varying == 6, f"only {varying}/6 runs received a non-constant score"


def test_the_library_pygod_scores_come_back_in_each_run_node_order(monkeypatch):
    import pygod.detector

    class _EchoFirstFeature:
        def __init__(self, **kwargs):
            pass

        def fit(self, data):
            self.decision_score_ = data.x[:, 0].numpy()

    monkeypatch.setattr(pygod.detector, "DOMINANT", _EchoFirstFeature)

    from sklearn.preprocessing import StandardScaler

    empty = np.empty((2, 0), dtype=np.int64)
    features = [np.array(v, dtype=float)[:, None] for v in ([10, 11, 12], [20], [30, 31, 32, 33], [40, 41])]
    got = chunked_node_scores("DOMINANT", [(x, empty) for x in features], epoch=1, max_chunk_nodes=4)

    assert [len(x) for x in got] == [3, 1, 4, 2]
    want = StandardScaler().fit_transform(np.vstack(features))[:, 0]
    np.testing.assert_allclose(np.concatenate(got), want, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("row", HEAVY_ROWS, ids=lambda r: f"{r.task_id}-{r.method_id}")
def test_a_graph_ad_entry_scores_without_its_original_core_and_reads_the_library(row, sentinels, monkeypatch):
    task = tasks.BUILDERS[row.task_id]()
    module = FACTORY_MODULES[row.factory]
    _consumed(monkeypatch, lambda: tasks.outputs(tasks.entry(module, row.factory, row.label), task))


def test_the_heavy_rows_are_the_pyod_and_torch_entries():
    assert len(HEAVY_ROWS) == 15
    assert {r.method_id for r in HEAVY_ROWS} == HEAVY
    assert len(bc.SENTINELS) == 54
