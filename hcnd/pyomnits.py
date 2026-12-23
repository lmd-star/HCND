"""Export a local PyOmniTS task without recomputing splits or normalization."""
from pathlib import Path

import numpy as np
import pandas as pd

from hcnd.clinical import clinical_graph
from hcnd.cohort import SPLITS
from hcnd.prepare import P12_ALIASES


def export_task(task, dataset, path, *, fold=0, channel_map=None):
    """Convert task.dataset (indexed by stay and normalized time) into local Parquet.

    For anonymous source columns pass a verified {source: YAML name} mapping.
    Do not assume the input channel order or expose source identifiers.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    names, _ = clinical_graph(dataset)
    frame = task.dataset
    if not isinstance(frame.index, pd.MultiIndex) or frame.index.nlevels != 2:
        raise ValueError("Expected a (stay, normalized time) index")
    mapping = dict(P12_ALIASES) if dataset == "physionet12" else {}
    mapping.update(channel_map or {})
    columns = [mapping.get(c, c) for c in frame.columns]
    if len(set(columns)) != len(columns) or set(columns) != set(names):
        raise ValueError(
            "Verify all source channel labels against the YAML before export"
        )
    by_stay = {}
    for label in SPLITS:
        for key in task.folds[fold][label]:
            if key in by_stay:
                raise ValueError("Overlapping split identifiers")
            by_stay[key] = label
    keys, times = (frame.index.get_level_values(i) for i in range(2))
    if set(keys) != set(by_stay) or not frame.index.is_unique:
        raise ValueError("Inconsistent partition or duplicate timestamp")
    times = np.asarray(times, dtype=np.float32)
    if not np.isfinite(times).all() or times.min() < 0 or times.max() > 1:
        raise ValueError("Expected timestamps normalized to [0, 1]")
    out = (
        frame.set_axis(columns, axis=1, copy=False).loc[:, names].reset_index(drop=True)
    )
    out.insert(0, "hours", times * 48)
    out.insert(0, "split", keys.map(by_stay))
    out.insert(0, "stay_id", pd.factorize(keys)[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.sort_values(["stay_id", "hours"]).to_parquet(path, index=False)
