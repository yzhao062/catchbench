# How a Method Plugs In

One scenario is one `Task`; a `Method` scores a `Task`; `RunPipeline` runs every valid
`(Task, Method)` pair and prints the leaderboard. A new entry is one small class:

```python
class MyDetector:
    method_id = "my-detector"
    supports = {"post_detection"}          # the task_ids it runs on

    def evaluate(self, task):
        task.setup()                        # loads the corpus once
        scores = my_model(task.layers["flat"])
        return {"roc_auc": roc_auc(task.y, scores)}
```

The class above shows the shape rather than a working entrant: `my_model` and `roc_auc` stand in
for whatever you are scoring. For a version that runs,
[`examples/add_a_method.py`](../examples/add_a_method.py) scores a real method on the offline PRE board
against the `flag_all` and `flag_none` floors, in under a second, with no key, no corpus download,
no GRADE checkout and no torch:

```bash
python examples/add_a_method.py      # from a clone; also runs against an installed release
```

It lands below the floor, which is the honest outcome for a keyword rule and the reason to read that
row first. The same `Task` feeds every method, so the comparison is apples to apples and the dataset,
not the method, is the fixed point. See `src/catchbench/core.py` for the contract,
[`CONTRIBUTING.md`](../CONTRIBUTING.md) for task IDs, registration and held-out scoring, and
`detection.py` / `post.py` for the implemented baselines.
