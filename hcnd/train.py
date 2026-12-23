"""Train HCND and score observed future values on the two ICU benchmarks."""
import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from hcnd import HCND, HCNDConfig, HCNDLoss
from hcnd.clinical import COHORTS, clinical_graph
from hcnd.cohort import collate, load_cohort, synthetic


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for batch in loader:
        batch = to_device(batch, device)
        target, mask = batch.pop("y"), batch.pop("y_mask")
        # Only query times, never future values or masks, enter the forecast.
        pred = model(**batch, stage="predict")["pred"]
        errors = (pred[mask] - target[mask]).double()
        totals += torch.stack((errors.square().sum(), errors.abs().sum(), mask.sum()))
    sse, sae, count = totals.tolist()
    if count == 0 or not np.isfinite(sse):
        raise ValueError("No observed targets or non-finite forecasts")
    return {"mse": sse / count, "mae": sae / count, "observations": int(count)}


def run(args, data, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    names, graph = clinical_graph(args.dataset)
    config = HCNDConfig(
        n_variables=len(names),
        latent_dim=args.width,
        residual_chunk_size=4,
        n_collocation_points=args.points,
        use_hypergraph_coupling=not args.no_coupling,
        use_dynamics_residual=not args.no_residual,
    )
    model = HCND(config, graph if config.use_hypergraph_coupling else None).to(
        args.device
    )
    objective = HCNDLoss()
    loaders = {
        key: DataLoader(
            part, batch_size=args.batch_size, shuffle=key == "train", collate_fn=collate
        )
        for key, part in data.items()
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: 0.8 ** max(0, e - 2)
    )
    dest = args.output / args.dataset / str(seed)
    dest.mkdir(parents=True, exist_ok=False)
    info = dict(
        model=asdict(config),
        seed=seed,
        synthetic=args.smoke,
        stays={k: len(v) for k, v in data.items()},
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        torch_version=str(torch.__version__),
        device=args.device,
    )
    (dest / "config.json").write_text(json.dumps(info, indent=2))
    best, stale = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            output = model(**to_device(batch, args.device), stage="train")
            loss = objective(**output)["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        val = evaluate(model, loaders["val"], args.device)
        record = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], **val)
        print("validation", seed, record, flush=True)
        with (dest / "validation.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        if val["mse"] < best:
            best, stale, best_epoch = val["mse"], 0, epoch
            torch.save(model.state_dict(), dest / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break
        schedule.step()
    model.load_state_dict(
        torch.load(dest / "best.pt", map_location=args.device, weights_only=True)
    )
    metrics = evaluate(model, loaders["test"], args.device)
    result = dict(seed=seed, best_epoch=best_epoch, synthetic=args.smoke, **metrics)
    (dest / "test.json").write_text(json.dumps(result, indent=2))
    print("test", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=COHORTS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data", type=Path)
    mode.add_argument("--smoke", action="store_true", help="small synthetic CPU run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(3405, 3410)))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--points", type=int, default=4)
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--no-coupling", action="store_true")
    parser.add_argument("--allow-other-cohort", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.width, args.batch_size, args.points) < 1:
        parser.error("Training counts must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    if args.smoke:
        print("Synthetic smoke test only")
        args.epochs, args.width, args.batch_size = 1, 8, 2
        args.seeds, args.device = [3405], "cpu"
        torch.set_num_threads(1)
        data = synthetic(args.dataset)
    else:
        data = load_cohort(args.data, args.dataset, args.allow_other_cohort)
    results = [run(args, data, seed) for seed in args.seeds]
    if len(results) > 1:
        for key in ("mse", "mae"):
            values = [m[key] for m in results]
            print(key, "mean", np.mean(values), "sample SD", np.std(values, ddof=1))


if __name__ == "__main__":
    main()
