# Hypergraph-Constrained Neural Dynamics for Irregular Clinical Time-Series Forecasting

**HCND** forecasts physiological measurements at irregular query times. Each observed value updates its variable's latent state. Between observations, a conditional neural solution describes how that state evolves. A clinical hypergraph couples variables that belong to overlapping physiological systems during training.

[Reproduction guide](REPRODUCE.md) · [Clinical variables and units](GITHUB_HYPERGRAPH_TABLES.md) · [Model API](hcnd/model.py) · [Framework PDF](fig/fig2.pdf)

![HCND architecture showing observation updates, the clinical hypergraph, continuous dynamics and query-time decoding](fig/fig2-readme.png)

## Quick start

From a checkout of this repository with Python 3.10, run the following commands in a fresh environment. The two smoke tests use synthetic records and run on CPU.

```bash
python -m pip install -r requirements.txt
python -m hcnd.train mimic_iv --smoke --output runs/smoke
python -m hcnd.train physionet12 --smoke --output runs/smoke
```

Each command trains for one epoch, selects and restores a checkpoint, and evaluates masked forecast error. Use a new output directory for repeat runs. For real cohorts, see [data preparation, five-seed training and evaluation](REPRODUCE.md).

## Clinical hypergraphs

The graph files below define the incidence matrices used in Supplementary Appendix C. Each variable can participate in several groups. Channel numbers start at 1 in YAML and at 0 in tensors.

| Cohort | Stays in paper | Variables | Hyperedges | Variables in multiple groups | Specification |
|---|---:|---:|---:|---:|---|
| MIMIC-IV | 17,874 | 100 | 17 | 45 | [mimic_iv.yaml](configs/HCND/hypergraphs/mimic_iv.yaml) |
| PhysioNet 2012 | 11,981 | 36 | 9 | 16 | [physionet12.yaml](configs/HCND/hypergraphs/physionet12.yaml) |

[Full tables](GITHUB_HYPERGRAPH_TABLES.md) list channel indices, clinical units, subsystem definitions and all memberships. The [loader](hcnd/clinical.py) checks graph coverage, index bounds and overlap counts.

## Forecasting results reported in the manuscript

The first 36 hours of a 48-hour ICU window provide the history. The task is to forecast the next three irregular observation times. Errors are measured over observed target entries in standardized units. Lower values indicate better forecasts.

| Cohort | MSE (mean ± SD) | MAE (mean ± SD) |
|---|---:|---:|
| MIMIC-IV | 0.211 ± 0.002 | 0.283 ± 0.001 |
| PhysioNet 2012 | 0.279 ± 0.001 | 0.346 ± 0.003 |

These values come from the five HCND runs reported in the manuscript. The public runner has been checked on synthetic inputs. Independent five-seed replication on the original clinical cohorts remains unverified. The repository excludes patient records, admission identifiers and trained clinical checkpoints.

## Implementation

| Component | Source |
|---|---|
| Sparse measurement updates | [event_update.py](hcnd/event_update.py) |
| Hypergraph Laplacian and node-local dynamics | [hypergraph.py](hcnd/hypergraph.py), [dynamics.py](hcnd/dynamics.py) |
| Continuous trajectories and collocation | [conditional_solution.py](hcnd/conditional_solution.py), [objective.py](hcnd/objective.py) |
| Event sequence, variable-specific forecasts and objective | [rollout.py](hcnd/rollout.py), [decoder.py](hcnd/decoder.py), [loss.py](hcnd/loss.py) |
| Data preparation and experiments | [prepare.py](hcnd/prepare.py), [pyomnits.py](hcnd/pyomnits.py), [train.py](hcnd/train.py) |

**Manuscript authors**

Mengdi Liu, Qiang Li, Weijie Wang, Shaopeng Zhang, Qingliang Chen, and Weizhi Nie.
