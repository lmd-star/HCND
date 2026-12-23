"""Clinical hypergraph specifications for the two ICU cohorts."""
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1] / "configs" / "HCND" / "hypergraphs"
# channels, groups, overlapping channels, stays in the reported cohort
COHORTS = {"mimic_iv": (100, 17, 45, 17874), "physionet12": (36, 9, 16, 11981)}


def clinical_graph(dataset):
    n, m, overlap, _ = COHORTS[dataset]
    spec = yaml.safe_load((ROOT / f"{dataset}.yaml").read_text(encoding="utf-8"))
    names, groups = spec["variables"], spec["hyperedges"]
    if (spec["index_base"], spec["source_time_unit"], spec["source_time_scale"]) != (
        1,
        "hour",
        48,
    ):
        raise ValueError("Expected one-based indices and a 48-hour time scale")
    if len(names) != n or len(set(names)) != n or len(groups) != m:
        raise ValueError("Unexpected clinical graph dimensions or repeated channel")
    # File order defines e1, e2, ... in Supplementary Appendix C.
    incidence = torch.zeros(n, m)
    for j, (group, nodes) in enumerate(groups.items()):
        if len(set(nodes)) != len(nodes) or len(nodes) < 2:
            raise ValueError(f"Invalid or repeated members in {group}")
        if any(type(i) is not int or not 1 <= i <= n for i in nodes):
            raise ValueError(f"Invalid channel index in {group}")
        incidence[torch.tensor(nodes) - 1, j] = 1
    degrees = incidence.sum(1)
    if (degrees == 0).any() or int((degrees > 1).sum()) != overlap:
        raise ValueError("Unexpected coverage or overlap")
    return names, incidence
