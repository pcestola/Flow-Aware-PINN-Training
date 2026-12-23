import os
import yaml
import torch
import random
import logging
import argparse
import numpy as np

from lib.models import SimpleNN
from lib.trainer import Trainer
from lib.pinn import (
    PINN, Burgers_1D, WaveEquation,
    Poisson_2D_C, NS_2D_C, NS_2D_CG,
    RegularizedEikonalEquation, EikonalEquation
)
from lib.meshes import mesh_preprocessing, visualize_scalar_field


# UTILS
def make_deterministic(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args():
    parser = argparse.ArgumentParser(description="Flow-Aware Training for PINN")
    parser.add_argument("--path", required=True, type=str, help="Path to the equation configuration folder")
    parser.add_argument("--layers", type=int, default=1, help="Number of decomposition layers to use")
    parser.add_argument("--repeat", type=int, default=1, help="Number of training runs with different seeds")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--reversed", action="store_true", help="Activate occupied layers from farthest to nearest")
    parser.add_argument("--output", help="Output root (default: results or results_reversed)")
    args = parser.parse_args()
    if args.output is None:
        args.output = "results_reversed" if args.reversed else "results"
    return args

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def setup_logging(log_cfg, path):
    os.makedirs(path, exist_ok=True)
    log_file = os.path.join(path, "training.log")
    logging.basicConfig(
        filename=log_file,
        force=True,
        level=getattr(logging, log_cfg["level"]),
        format="%(asctime)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

def get_equation(name: str):
    equations = {
        "wave": WaveEquation,
        "poisson": Poisson_2D_C,
        "burgers": Burgers_1D,
        "eikonal": EikonalEquation,
        "navier_stokes_1": NS_2D_C,
        "navier_stokes_2": NS_2D_CG,
        "regular_eikonal": RegularizedEikonalEquation,
    }
    cls = equations.get(name)
    if cls is None:
        raise ValueError(f"Unknown equation: {name!r}. Available: {', '.join(equations)}")
    return cls()


# PIPELINE
def setup_experiment(cfg, args, run_id, seed):
    name = cfg["name"]
    n = cfg["decomposition"]["subdomains"]
    run_dir = os.path.join(args.output, name, f"n{n}", f"seed_{seed}")
    if os.path.exists(run_dir):
        raise FileExistsError(f"{run_dir} exists. Choose a fresh directory with --output.")
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "config.yaml"), "w") as stream:
        yaml.safe_dump(dict(cfg, seed=seed), stream, sort_keys=False)

    if cfg["logging"]["enabled"]:
        setup_logging(cfg["logging"], run_dir)
        logging.info(f"Esecuzione {run_id+1}/{args.repeat} con seed={seed}")

    if torch.cuda.is_available():
        gpu_id = args.device
        device = torch.device(f"cuda:{gpu_id}")
        logging.info(f'Using GPU: {device}')
    else:
        device = torch.device("cpu")
        logging.info('Using CPU')

    return device, run_dir

def prepare_data(cfg, args, device, seed):
    mesh, bulk_points, boundary_points, initial_points, indices = mesh_preprocessing(
        path            = os.path.join(args.path,'mesh.obj'),
        epochs          = cfg["training"]["epochs"],
        layers          = cfg["decomposition"]["subdomains"],
        time_axis       = cfg["decomposition"]["time_axis"],
        directed_axis   = cfg["decomposition"]["directed_axis"],
        boundary_type   = cfg["decomposition"]["information_boundary"],
        bulk_n          = cfg["mesh"]["bulk_points"],
        boundary_n      = cfg["mesh"]["boundary_points"],
        init_n          = cfg["mesh"]["initial_points"],
        seed            = seed
    )

    equation = get_equation(cfg["equation"])

    # Bulk Data
    bulk_data = (
        torch.from_numpy(bulk_points[:, 0:1]).to(device=device, dtype=torch.float32).requires_grad_(),
        torch.from_numpy(bulk_points[:, 1:2]).to(device=device, dtype=torch.float32).requires_grad_()
    )
    data_min = bulk_points.min(axis=0)
    data_max = bulk_points.max(axis=0)

    # Boundary Data
    if not boundary_points is None:
        boundary_value = equation.boundary_condition(boundary_points)
        boundary_data = (
            torch.from_numpy(boundary_points[:, 0:1]).to(device=device, dtype=torch.float32).requires_grad_(),
            torch.from_numpy(boundary_points[:, 1:2]).to(device=device, dtype=torch.float32).requires_grad_(),
            torch.from_numpy(boundary_value).to(device=device, dtype=torch.float32)
        )
    else:
        boundary_data = None

    # Initial Data
    if not initial_points is None:
        initial_value, initial_velocity = equation.initial_condition(initial_points)
        if not initial_velocity is None:
            initial_data = (
                torch.from_numpy(initial_points[:, 0:1]).to(device=device, dtype=torch.float32).requires_grad_(),
                torch.from_numpy(initial_points[:, 1:2]).to(device=device, dtype=torch.float32).requires_grad_(),
                torch.from_numpy(initial_value).to(device=device, dtype=torch.float32),
                torch.from_numpy(initial_velocity).to(device=device, dtype=torch.float)
            )
        else:
            initial_data = (
                torch.from_numpy(initial_points[:, 0:1]).to(device=device, dtype=torch.float32).requires_grad_(),
                torch.from_numpy(initial_points[:, 1:2]).to(device=device, dtype=torch.float32).requires_grad_(),
                torch.from_numpy(initial_value).to(device=device, dtype=torch.float32)
            )
    else:
        initial_data = None

    return mesh, bulk_data, boundary_data, initial_data, data_min, data_max, indices, equation

def build_network(cfg, data_min=None, data_max=None):
    return SimpleNN(cfg["model"]["dims"], data_min, data_max)

def run_train(cfg, trainer, pinn, device, bulk_data, boundary_data, initial_data, mesh, indices, img_dir):
    trainer.train(
        bulk_data       = bulk_data,
        bdry_data       = boundary_data,
        init_data       = initial_data,
        indices         = indices,
        weights         = cfg["training"]["weights"],
        epochs          = int(cfg["training"]["epochs"]),
        layers          = int(cfg["decomposition"]["subdomains"]),
        divide_mode     = cfg["decomposition"]["epochs_scheduling"],
        extra_epochs    = int(cfg["decomposition"]["epochs_extra"]),
        lr_start        = float(cfg["training"]["scheduler"]["lr_start"]),
        lr_end          = float(cfg["training"]["scheduler"]["lr_end"]),
        profiling       = True,
        reverse         = cfg["decomposition"].get("reversed", False)
    )

    if cfg["draw"]["enabled"]:
        solution = pinn.network(torch.tensor(mesh.vertices[:,:2], dtype=torch.float32, device=device))
        solution = solution.detach().cpu()
        if solution.shape[1] >= 1:
            solution = solution[:,0]
        solution = solution.flatten().numpy()
        image_name = f'solution_{cfg["decomposition"]["subdomains"]}'
        visualize_scalar_field(mesh, solution, save_path = os.path.join(img_dir,image_name))



# MAIN
def main():
    # Arguments
    args = parse_args()
    config_path = os.path.join(args.path,'config.yaml')

    # Configurations
    cfg = load_config(config_path)
    if args.layers > 0:
        cfg["decomposition"]["subdomains"] = args.layers
    if args.reversed:
        cfg["decomposition"]["reversed"] = True

    for run_id in range(args.repeat):
        seed = 42 + run_id
        make_deterministic(seed)

        # Folders Setup
        device, run_dir = setup_experiment(cfg, args, run_id, seed)

        # Data Preparation
        mesh, bulk_data, boundary_data, initial_data, data_min, data_max, indices, equation = prepare_data(cfg, args, device, seed)

        # Costruzione modello
        network = build_network(cfg, data_min, data_max)

        # Costruzione PINN
        pinn = PINN(network, equation)
        pinn.to(device)

        # Trainer
        trainer = Trainer(
            pinn,
            device=device,
        )

        # Training
        run_train(
            cfg, trainer, pinn, device,
            bulk_data, boundary_data, initial_data,
            mesh, indices,
            run_dir
        )

        torch.save(pinn.state_dict(), os.path.join(run_dir, "model.pt"))


if __name__ == "__main__":
    main()
