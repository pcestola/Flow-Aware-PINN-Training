import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from lib.models import SimpleNN
from lib.pinn import PINN


def load_model(directory, weights, device):
    dims = yaml.safe_load((directory / "config.yaml").read_text())["model"]["dims"]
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate one PINN checkpoint")
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(1)

    data = load_data(args.path, device)
    model = load_model(args.path, args.weights, device)
    mae, mse, mxe, l1re, l2re = scores(model, *data)
    with args.weights.with_name("metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["MAE", "MSE", "MXE", "L1Re", "L2Re"])
        writer.writerow([mae, mse, mxe, l1re, l2re])
    print(f"MAE {mae}  MSE {mse}  MXE {mxe}  L1Re {l1re}  L2Re {l2re}")


if __name__ == "__main__":
    main()
