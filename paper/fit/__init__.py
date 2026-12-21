"""Fits of the paper's trained and structural readers on the repository-balanced board.

These stages rebuild the inputs, fit the readers, and check the resulting scores against ``paper/data``:

- ``structural``  the size curve (R0), size curve + dependencies (R-dep), and agent-model reader (R1)
- ``pools``, ``texts``  the outside training pools of the text and embedding classifiers, and their texts
- ``r2``, ``r2_c2``  the error-string count, the TF-IDF classifier, and the request classifier
- ``r5``  the embedding classifier, from vectors of the texts ``embed_manifest`` lists
- ``run``, ``check``  every stage in order, and the comparison with ``paper/data``

The modules ``boards``, ``folds`` and ``_grade`` give the scripts the interface of the experiments' ``cbi``
package (run groups, agent models, fold dealing) on top of ``paper.views.boards``, which fetches the runs and
checks them against ``data/firstk/folds.json``. The readers' fold file is ``paper/data/folds.json``.
"""

SEED = 20261128
KS = (4, 6, 8, 12, 16, 24, 32)
POST = "post"
