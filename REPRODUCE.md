# Reproducing the ICU forecasting experiments

Use 36 hours of ICU observations to forecast the next three observation times within the first 48 hours of admission. The training script evaluates HCND on MIMIC-IV and PhysioNet 2012 using masked MSE and MAE.

## 1. Environment and checks

Use a clean Python 3.10 environment. The tested stack uses PyTorch 2.5.1, NumPy 1.24.4, PyYAML 6.0.3, pandas 2.0.3 and PyArrow 14.0.2. Run commands at the repository root.

```bash
git clone https://github.com/lmd-star/HCND.git
cd HCND
python -m venv .venv
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1
source .venv/bin/activate
python -m pip install -r requirements-data.txt
python -m unittest discover -s tests -v
python -m hcnd.train mimic_iv --smoke --output runs/check
python -m hcnd.train physionet12 --smoke --output runs/check
```

The tests compare every clinical membership against the [variable tables](GITHUB_HYPERGRAPH_TABLES.md), check both input pipelines, reject split leakage and check gradients and metrics under padding. Smoke tests use eight generated stays per dataset, width 8, batch size 2 and one epoch. Their scores have no clinical interpretation.

## 2. Data access

Obtain each dataset under its data use agreement. The examples store data in `data/` and checkpoints in `runs/`. Git ignores both directories.

- [MIMIC-IV on PhysioNet](https://physionet.org/content/mimiciv/) requires credentialed access. Record the dataset release, inclusion criteria, variable mapping and preprocessing revision. The [Biloš et al. preprocessing notebooks](https://github.com/mbilos/neural-flows-experiments/tree/master/nfe/experiments/gru_ode_bayes/data_preproc) and [PyOmniTS](https://github.com/qianlima-lab/PyOmniTS) provide background on the benchmark tables.
- [PhysioNet/Computing in Cardiology Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) provides sets A, B and C. Use all three observation archives. Mortality labels and static admission descriptors are unnecessary.

Use **A** to retain existing benchmark partitions or **B** to prepare an 8:1:1 split from measurements.

### A. Preserve a prepared benchmark or PyOmniTS fold

The trainer reads a Parquet table with the following columns in order.

| Column | Contract |
|---|---|
| `stay_id` | A local admission key. Each stay belongs to one partition. |
| `split` | `train`, `val` or `test`, fixed across seeds. |
| `hours` | Time since admission in [0, 48], strictly increasing within each stay. |
| Clinical columns | Standardized numeric values in YAML order, with NaN denoting missing observations. Use the exact keys in the YAML `variables` array. |

If you already have a configured PyOmniTS task, use the following code in that environment with the HCND checkout on your Python path. Run it after task construction. The exporter expects a `task.dataset` DataFrame indexed by (stay, normalized time) and a `task.folds` sequence with train/val/test IDs.

```python
from hcnd.pyomnits import export_task

# task is an initialized Physionet2012 task from data.dependencies.tsdm.tasks.P12
export_task(task, "physionet12", "data/physionet12.parquet", fold=0)
```

For MIMIC-IV, call `export_task(task, "mimic_iv", "data/mimic_iv.parquet", fold=0)`. For coded columns, pass a `channel_map` dictionary from source labels to YAML variable names. The exporter aligns channels, converts normalized time to hours and preserves the input fold and standardized values. To follow the manuscript protocol, select a fixed 8:1:1 fold for all five seeds.

### B. Prepare a new reference split from source measurements

The preparation commands accept an existing split CSV or generate a fixed partition. The repository includes the preprocessing code and graph definitions. Supply the clinical records and any original split files locally.

**MIMIC-IV.** Start with a wide Biloš-style benchmark table derived from the first 48 hours. Raw hospital module dumps require upstream cohort selection and feature extraction. Use one row per admission and measurement minute, with `hadm_id`, `time_stamp` in minutes and the 100 unstandardized measurements. Preserve NaNs for missing values. A MultiIndex with those two keys is also accepted. For named columns, use YAML names. For columns `Value_000` through `Value_099`, supply a verified CSV with fields `variable_index,label` (0-based). The v65 legacy spelling is documented in the variable table. Verify the clinical meaning of every channel before supplying a map.

```bash
python -m hcnd.prepare mimic_iv data/timeseries_100.parquet data/mimic_iv.parquet --channel-map data/variable_map_100.csv
```

Omit `--channel-map` for named inputs.

**PhysioNet 2012.** Place `set-a.tar.gz`, `set-b.tar.gz` and `set-c.tar.gz` under `data/challenge/`. Records are read directly from the archives. This converter averages repeated readings for each channel in each hour, uses just the 36 dynamic variables and retains the last occupied hour. A pre-aggregated Parquet table with `RecordID`, `Time` in hours and named measurements is also supported. The converter maps Urine, TroponinI and TroponinT to their YAML names.

```bash
python -m hcnd.prepare physionet12 data/challenge data/physionet12.parquet
```

**Partitioning.** Supply `--splits data/splits.csv` with one `stay_id,split` row per admission. Otherwise the converter shuffles sorted admission keys with `--split-seed 0` and allocates 80%, 10% and 10% to training, validation and testing. Use the same partition for all model seeds.

**Normalization.** The converter estimates each variable's mean and population standard deviation from training observations. Constant channels use scale 1. MIMIC-IV z-scores outside [−5, 5] are masked as missing.

**Forecast windows.** The trainer skips fully missing rows, uses observations before hour 36 as history and selects up to three observed timestamps from hour 36 onward. It reports and excludes stays without history or targets.

## 3. Train and evaluate

```bash
python -m hcnd.train mimic_iv --data data/mimic_iv.parquet --output runs/main
python -m hcnd.train physionet12 --data data/physionet12.parquet --output runs/main
```

The trainer checks for 17,874 MIMIC-IV stays or 11,981 PhysioNet 2012 stays. For a custom cohort, pass `--allow-other-cohort`. CUDA is selected when available. Use `--device cpu` for CPU execution.

| Setting | Value |
|---|---|
| Model seeds | 3405, 3406, 3407, 3408, 3409 |
| Latent and embedding dimension | 128 |
| Time input | hours divided by 48, model time scale 1 |
| Collocation | 4 stratified points per interval |
| Initial coupling / dynamics weight | 0.1 / 1.0 |
| Decoder / solution dropout | 0.05 / 0 |
| Optimizer | AdamW, initial LR 0.001, weight decay 0.01 |
| Batch size / maximum epochs / patience | 32 / 300 / 10 |

At zero-based epoch `e`, the trainer multiplies the initial learning rate by `0.8 ** max(0, e - 2)`. It restores the checkpoint with the lowest validation MSE for testing. Each seed has its own directory containing `config.json`, `validation.jsonl`, `best.pt` and `test.json`. Use a fresh output path for each experiment.

Training combines observed state loss and a dynamics residual. Evaluation supplies only the history, its observation mask and future query times to the model. It divides total squared and absolute errors by the count of observed target scalars across the entire partition. Padded values contribute zero. For multiple seeds the command prints the arithmetic mean and sample standard deviation of the per-seed metrics.

To check individual components, repeat a training command with `--no-coupling`, `--no-residual` or `--points 1` (also 2, 4, 8 or 16), using a different output path for each variant. Use `--seeds 3405 --epochs 1` for a short integration run. Keep the data file fixed across variants.

## 4. Minimal model call

```python
from hcnd import HCND, HCNDConfig, HCNDLoss
from hcnd.clinical import clinical_graph
from hcnd.cohort import collate, synthetic

names, incidence = clinical_graph("physionet12")
model = HCND(HCNDConfig(n_variables=len(names)), incidence)
batch = collate(synthetic("physionet12")["train"][:2])
loss = HCNDLoss()(**model(**batch, stage="train"))["loss"]
loss.backward()
```

Values and masks have shape `[batch, time, channel]`. Timestamp tensors have shape `[batch, time, 1]`. At inference set `model.eval()` and use `stage="predict"` with `x`, `x_mask`, `x_mark` and `y_mark`. The returned `pred` tensor uses the YAML channel order.
