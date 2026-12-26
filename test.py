import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from lib.models import SimpleNN
from lib.pinn import PINN


def load_model(dims, weights, device):
    model = PINN(SimpleNN(dims, np.zeros(2), np.ones(2)), None)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def scores(net,x,y,target):
    net.eval()
    with torch.no_grad():
        pred=net(x,y)
        mae=(pred-target).abs().mean().item()
        mse=((pred-target)**2).mean().item()
        return [mae,mse,(pred-target).abs().max().item(),
                mae/target.abs().mean().item(),math.sqrt(mse)/torch.sqrt((target**2).mean()).item()]


def load_data(directory, device):
    data = np.loadtxt(directory / "solution.txt", comments="%")
    return tuple(torch.from_numpy(x).to(device=device, dtype=torch.float32)
                 for x in (data[:, 0:1], data[:, 1:2], data[:, 2:]))


def checkpoints(directory):
    models = {}
    for path in directory.glob("seed_*.pt"):
        seed = path.stem[5:]
        if not seed.isdecimal() or str(int(seed)) != seed:
            raise ValueError(f"Expected seed_<integer>.pt, got {path.name}")
        models[int(seed)] = path
    if not models:
        raise FileNotFoundError(f"No seed_*.pt checkpoints in {directory}")
    return sorted(models.items())


def main():
    parser = argparse.ArgumentParser(description="Evaluate all checkpoints in a PINN experiment")
    parser.add_argument("--data", type=Path, required=True, help="Directory containing solution.txt")
    parser.add_argument("--experiment", type=Path, required=True, help="Directory containing config.yaml and seed_*.pt")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = parser.parse_args()
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(1)

    config = yaml.safe_load((args.experiment / "config.yaml").read_text())
    reference = args.data / "config.yaml"
    if reference.is_file():
        problem = yaml.safe_load(reference.read_text())
        if any(config[key] != problem[key] for key in ("name", "equation")):
            parser.error("The reference data and experiment describe different problems.")

    dims = config["model"]["dims"]
    data = load_data(args.data, device)
    if data[2].shape[1] != dims[-1]:
        parser.error("The number of reference fields does not match the model output.")

    rows = []
    for seed, weights in checkpoints(args.experiment):
        model = load_model(dims, weights, device)
        rows.append([seed, *scores(model, *data)])

    header = ["seed", "MAE", "MSE", "MXE", "L1Re", "L2Re"]
    with (args.experiment / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

    print(*header, sep="\t")
    for row in rows:
        print(*row, sep="\t")
    means = [math.fsum(column) / len(rows) for column in zip(*(row[1:] for row in rows))]
    print("mean", *means, sep="\t")


if __name__ == "__main__":
    main()
