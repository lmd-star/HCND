"""Create local HCND files from benchmark tables or PhysioNet Challenge archives."""
import argparse
import csv
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from hcnd.clinical import COHORTS, clinical_graph
from hcnd.cohort import SPLITS

P12_ALIASES = {"Urine": "Urine output", "TroponinI": "TropI", "TroponinT": "TropT"}


def challenge_records(directory, names):
    """Average repeated measurements within each hour, excluding static features."""
    rows = []
    for letter in "abc":
        with tarfile.open(directory / f"set-{letter}.tar.gz", "r:gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".txt"):
                    continue
                stay = Path(member.name).stem
                if not stay.isdigit():
                    continue
                hours = {}
                with archive.extractfile(member) as stream:
                    for row in csv.DictReader(
                        io.TextIOWrapper(stream, encoding="ascii")
                    ):
                        name = P12_ALIASES.get(row["Parameter"], row["Parameter"])
                        if name not in names:
                            continue
                        hour, minute = map(int, row["Time"].split(":"))
                        if not (0 <= minute < 60 and 0 <= hour * 60 + minute <= 2880):
                            raise ValueError("Timestamp outside the 48-hour window")
                        hours.setdefault(hour, {}).setdefault(name, []).append(
                            float(row["Value"])
                        )
                for t, values in hours.items():
                    rows.append(
                        dict(
                            stay_id=int(stay),
                            hours=t,
                            **{k: sum(v) / len(v) for k, v in values.items()},
                        )
                    )
    return pd.DataFrame(rows, columns=["stay_id", "hours", *names])


def read_table(path, dataset, names, channel_map):
    if path.is_dir() and dataset == "physionet12":
        return challenge_records(path, names)
    df = pd.read_parquet(path)
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    if dataset == "mimic_iv":
        df = df.rename(columns={"hadm_id": "stay_id"})
        if "time_stamp" in df:
            if "hours" in df:
                raise ValueError("Ambiguous time columns")
            df["hours"] = df.pop("time_stamp") / 60.0
        if channel_map:
            labels = pd.read_csv(channel_map).sort_values("variable_index")
            if (
                labels.variable_index.tolist() != list(range(len(names)))
                or labels.label.tolist() != names
            ):
                raise ValueError(
                    "The MIMIC channel map disagrees with the released graph"
                )
            df = df.rename(columns={f"Value_{i:03d}": n for i, n in enumerate(names)})
    else:
        df = df.rename(columns={"RecordID": "stay_id", "Time": "hours", **P12_ALIASES})
    if not df.columns.is_unique or not set(["stay_id", "hours", *names]).issubset(df):
        raise ValueError(
            "Expected named benchmark columns. Check units and the channel map."
        )
    if "split" in df:
        raise ValueError(
            "For pre-split files use the training entry directly or supply a separate split CSV"
        )
    return df[["stay_id", "hours", *names]]


def prepare(frame, dataset, split_file=None, seed=0):
    """Preserve a supplied split or create a deterministic 8:1:1 reference split."""
    names, _ = clinical_graph(dataset)
    if frame.stay_id.isna().any() or not frame.hours.between(0, 48).all():
        raise ValueError("Invalid admission key or time")
    if frame.duplicated(["stay_id", "hours"]).any():
        raise ValueError("Expected a single row per stay and timestamp")
    df = frame.sort_values(["stay_id", "hours"]).reset_index(drop=True)
    ids = df.stay_id.unique()
    if split_file:
        splits = pd.read_csv(split_file).set_index("stay_id", verify_integrity=True)[
            "split"
        ]
        if set(splits.index) != set(ids) or not splits.isin(SPLITS).all():
            raise ValueError("Provide exactly one valid split per stay")
    else:
        order = np.random.default_rng(seed).permutation(ids)
        parts = np.split(order, [int(0.8 * len(ids)), int(0.9 * len(ids))])
        splits = {i: label for label, part in zip(SPLITS, parts) for i in part}
    df.insert(1, "split", df.stay_id.map(splits))
    if set(df.split) != set(SPLITS):
        raise ValueError("All three partitions are required")
    train = df.split.eq("train")
    for name in names:
        col = df[name].astype("float64")
        if np.isinf(col).any():
            raise ValueError(f"Infinite measurement in {name}")
        observed = col[train].dropna()
        if observed.empty:
            raise ValueError(f"No training measurements for {name}")
        z = (col - observed.mean()) / (observed.std(ddof=0) or 1.0)
        if dataset == "mimic_iv":
            z = z.where(z.abs() <= 5)
        df[name] = z.astype("float32")
    # Retain stay boundaries without writing hospital identifiers.
    df["stay_id"] = pd.factorize(df.stay_id)[0]
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=COHORTS)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--channel-map", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists. Choose a new local path.")
    names, _ = clinical_graph(args.dataset)
    source = read_table(args.source, args.dataset, names, args.channel_map)
    result = prepare(source, args.dataset, args.splits, args.split_seed)
    print("Stays per split:", result.groupby("split").stay_id.nunique().to_dict())
    print("Reported cohort size:", COHORTS[args.dataset][3])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
