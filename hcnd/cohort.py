"""Validate de-identified, admission-level time series and batch irregular samples."""
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from hcnd.clinical import COHORTS, clinical_graph

SPLITS = ("train", "val", "test")


def make_sample(hours, values):
    """Use the first 36 h as history and up to three later observed timestamps."""
    t = torch.as_tensor(hours, dtype=torch.float32)
    v = torch.as_tensor(values, dtype=torch.float32)
    if t.ndim != 1 or v.ndim != 2 or len(t) != len(v):
        raise ValueError("Expected aligned timestamps and a time-by-variable array")
    if not t.isfinite().all() or (t < 0).any() or (t > 48).any() or v.isinf().any():
        raise ValueError("Expected hours in [0, 48] and finite values or NaN")
    if (t[1:] <= t[:-1]).any():
        raise ValueError("Group simultaneous measurements before forecasting")
    valid = v.isfinite().any(1)
    t, v = t[valid], v[valid]
    n = int((t < 36).sum())
    if n == 0 or n == len(t):
        return None
    return t[:n] / 48, v[:n], t[n : n + 3] / 48, v[n : n + 3]


def collate(samples):
    times, xs, queries, ys = zip(*samples)
    batch = {}
    for prefix, ts, values in [("x", times, xs), ("y", queries, ys)]:
        padded = pad_sequence(values, batch_first=True, padding_value=float("nan"))
        batch[prefix] = padded.nan_to_num()
        batch[prefix + "_mask"] = padded.isfinite()
        marks = pad_sequence(ts, batch_first=True)
        if prefix == "y":
            # Predictions receive no mask. Keep padded queries after the history.
            for i, row in enumerate(ts):
                marks[i, len(row) :] = row[-1]
        batch[prefix + "_mark"] = marks.unsqueeze(-1)
    return batch


def synthetic(dataset, seed=7):
    """Tiny independent records for exercising the entire pipeline on CPU."""
    rng = np.random.default_rng(seed)
    parts = {s: [] for s in SPLITS}
    for i, split in enumerate(["train"] * 4 + ["val"] * 2 + ["test"] * 2):
        t = [0, 3, 15, 35, 36, 39, 47][: 7 - i % 2]
        v = rng.normal(size=(len(t), COHORTS[dataset][0])).astype("float32")
        v[rng.random(v.shape) < 0.7] = np.nan
        v[:, 0] = rng.normal(size=len(t))
        parts[split].append(make_sample(t, v))
    return parts


def load_cohort(path, dataset, allow_other=False):
    import pandas as pd

    names, _ = clinical_graph(dataset)
    frame = pd.read_parquet(path)
    columns = ["stay_id", "split", "hours", *names]
    if list(frame.columns) != columns:
        raise ValueError("Unexpected columns or channel order. See REPRODUCE.md")
    if frame.stay_id.isna().any() or not frame.split.isin(SPLITS).all():
        raise ValueError("Missing stay identifier or invalid split")
    if frame.groupby("stay_id").split.nunique().max() != 1:
        raise ValueError("A stay occurs in multiple partitions")
    expected = COHORTS[dataset][3]
    n = frame.stay_id.nunique()
    if n != expected and not allow_other:
        raise ValueError(
            f"Found {n} stays, expected {expected}. Use --allow-other-cohort for a separate run."
        )
    parts = {s: [] for s in SPLITS}
    skipped = dict.fromkeys(SPLITS, 0)
    for _, stay in frame.groupby("stay_id", sort=False):
        split = stay.split.iloc[0]
        sample = make_sample(
            stay.hours.to_numpy(), stay.iloc[:, 3:].to_numpy(dtype=np.float32)
        )
        if sample is None:
            skipped[split] += 1
        else:
            parts[split].append(sample)
    print(
        "Input stays:",
        n,
        "eligible:",
        {k: len(v) for k, v in parts.items()},
        "without history or targets:",
        skipped,
    )
    if any(not part for part in parts.values()):
        raise ValueError("Each split needs at least one eligible stay")
    return parts
