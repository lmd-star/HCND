import io
import re
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from hcnd import HCND, HCNDConfig, HCNDLoss
from hcnd.clinical import COHORTS, clinical_graph
from hcnd.cohort import collate, load_cohort, make_sample, synthetic
from hcnd.pyomnits import export_task
from hcnd.prepare import prepare, read_table
from hcnd.train import evaluate

torch.set_num_threads(1)


class ReleaseTests(unittest.TestCase):
    def test_appendix_c(self):
        text = (
            Path(__file__).resolve().parents[1] / "GITHUB_HYPERGRAPH_TABLES.md"
        ).read_text(encoding="utf-8")
        sizes = [
            [8, 16, 9, 11, 9, 7, 11, 7, 14, 6, 9, 12, 13, 13, 6, 7, 6],
            [9, 7, 7, 7, 6, 4, 4, 6, 7],
        ]
        for dataset, section, expected in zip(
            COHORTS, text.split("\n## ")[1:], sizes, strict=True
        ):
            names, h = clinical_graph(dataset)
            self.assertEqual(h.sum(0).tolist(), expected)
            rows = [
                line.split("|")
                for line in section.splitlines()
                if line.startswith("| `v")
            ]
            self.assertEqual(len(rows), len(names))
            for i, row in enumerate(rows):
                self.assertEqual(row[1].strip(), f"`v{i+1}`")
                self.assertTrue(
                    row[2].strip().startswith(names[i].replace("Asparate", "Aspartate"))
                )
                self.assertTrue(row[3].strip())
                edges = [int(j) for j in re.findall(r"e(\d+)", row[4])]
                self.assertEqual(edges, (h[i].nonzero().flatten() + 1).tolist())

    def test_cutoff_and_missing_data(self):
        t, x, q, y = make_sample(
            [1, 35, 36, 37, 38, 39, 40], [[1], [2], [3], [np.nan], [4], [5], [6]]
        )
        self.assertEqual(x.flatten().tolist(), [1, 2])
        self.assertEqual(y.flatten().tolist(), [3, 4, 5])
        torch.testing.assert_close(q, torch.tensor([36.0, 38.0, 39.0]) / 48)
        self.assertIsNone(make_sample([1], [[1]]))
        with self.assertRaises(ValueError):
            make_sample([0, 0, 37], [[1], [2], [3]])

    def test_checkpoint_gradients_and_padding(self):
        for dataset in COHORTS:
            names, graph = clinical_graph(dataset)
            model = HCND(
                HCNDConfig(len(names), latent_dim=8, residual_chunk_size=2), graph
            )
            a, b = synthetic(dataset)["test"]
            batch = collate([a, (b[0][:-1], b[1][:-1], b[2], b[3])])

            def gradients():
                torch.manual_seed(3405)
                model.zero_grad()
                loss = HCNDLoss()(**model(**batch))["loss"]
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                return [v.grad.clone() for v in model.parameters()]

            actual = gradients()

            def direct(func, *args, use_reentrant=False, **kwargs):
                return func(*args, **kwargs)

            with patch("hcnd.rollout.checkpoint", direct):
                for x, y in zip(actual, gradients(), strict=True):
                    torch.testing.assert_close(x, y)
            result = evaluate(model, [batch], "cpu")
            self.assertEqual(result["observations"], int(batch["y_mask"].sum()))
            batch["y"][~batch["y_mask"]] = 999
            self.assertEqual(result, evaluate(model, [batch], "cpu"))

    def test_challenge_archives(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for i, key in enumerate("abc"):
                content = (
                    b"Time,Parameter,Value\n00:00,Age,60\n01:00,HR,60\n"
                    b"01:10,HR,80\n36:00,Urine,10\n47:59,TroponinI,1\n"
                )
                with tarfile.open(path / f"set-{key}.tar.gz", "w:gz") as out:
                    entry = tarfile.TarInfo(f"set-{key}/{i}.txt")
                    entry.size = len(content)
                    out.addfile(entry, io.BytesIO(content))
            names, _ = clinical_graph("physionet12")
            df = read_table(path, "physionet12", names, None)
            self.assertEqual(df.shape, (9, 38))
            self.assertEqual(df.iloc[0].HR, 70)
            self.assertEqual(df.iloc[1]["Urine output"], 10)
            self.assertEqual(df.iloc[2].TropI, 1)

    def test_pyomnits_export(self):
        names, _ = clinical_graph("physionet12")
        idx = pd.MultiIndex.from_product([[123, 456, 789], [0.0, 0.25, 0.8, 1.0]])
        df = pd.DataFrame(np.arange(12 * 36).reshape(12, 36), index=idx, columns=names)
        task = SimpleNamespace(
            dataset=df[names[::-1]],
            folds=[{"train": [123], "val": [456], "test": [789]}],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.parquet"
            export_task(task, "physionet12", path)
            saved = pd.read_parquet(path)
            self.assertEqual(set(saved.stay_id), {0, 1, 2})
            self.assertEqual(saved.columns[3:].tolist(), names)
            self.assertEqual(saved.iloc[0, 3], 0)
            self.assertEqual(saved.iloc[-1, 2], 48.0)
            self.assertEqual(
                saved.split.tolist(), ["train"] * 4 + ["val"] * 4 + ["test"] * 4
            )

    def test_local_parquet_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            names, _ = clinical_graph("mimic_iv")
            table = pd.DataFrame(
                {f"Value_{i:03d}": np.arange(30) + i for i in range(100)}
            )
            table["hadm_id"] = np.repeat(np.arange(10), 3)
            table["time_stamp"] = [0, 2100, 2160] * 10
            table.to_parquet(path / "input.parquet")
            labels = pd.DataFrame({"variable_index": range(100), "label": names})
            labels.to_csv(path / "channels.csv", index=False)
            raw = read_table(
                path / "input.parquet", "mimic_iv", names, path / "channels.csv"
            )
            df = prepare(raw, "mimic_iv")
            self.assertAlmostEqual(
                float(df[df.split == "train"][names[0]].mean()), 0, places=6
            )
            file = path / "ready.parquet"
            df.to_parquet(file)
            with self.assertRaisesRegex(ValueError, "expected 17874"):
                load_cohort(file, "mimic_iv")
            data = load_cohort(file, "mimic_iv", True)
            self.assertEqual([len(v) for v in data.values()], [8, 1, 1])
            df.loc[0, "split"] = "val" if df.loc[0, "split"] == "train" else "train"
            df.to_parquet(file)
            with self.assertRaisesRegex(ValueError, "multiple partitions"):
                load_cohort(file, "mimic_iv", True)


if __name__ == "__main__":
    unittest.main()
