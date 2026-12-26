# Flow-Aware PINN Training

<p align="center">
  <img src="assets/wave.gif" alt="Progressive domain activation for the wave equation" width="50%" align="middle">
  &emsp;&emsp;&emsp;&ensp;
  <img src="assets/laplace.gif" alt="Progressive domain activation for Laplace's equation" width="30%" align="middle">
</p>

## Training

Train a physics-informed neural network with progressive domain activation.

```bash
python train.py --data data/<problem> --layers <n_layers> --repeat <n_runs> --device <gpu_id> --output <output_dir>
```

| Argument | Description | Default |
|---|---|---|
| `--data` | Directory containing `config.yaml` and `mesh.obj` | Required |
| `--layers` | Number of geodesic layers. Set to `1` for standard training | `1` |
| `--repeat` | Number of runs with consecutive seeds starting from 42 | `1` |
| `--device` | CUDA device index | `0` |
| `--output` | Root directory for training outputs | `results/` |
| `--reversed` | Activate occupied layers from farthest to nearest | Disabled |

The activation schedule (`exponential`, `linear` or `proportional`)
is specified in `config.yaml` under `decomposition.epochs_scheduling`.

Each experiment stores a shared `config.yaml` and one `seed_<seed>.pt`
and `seed_<seed>.log` per run, organized by problem, number of layers
and activation direction. Use a separate output root for each schedule.

## Evaluation

Evaluate all models in an experiment against the reference solution.

```bash
python test.py --data data/<problem> --experiment <experiment_dir> --device <gpu_id>
```

| Argument | Description | Default |
|---|---|---|
| `--data` | Directory containing `solution.txt` | Required |
| `--experiment` | Directory containing `config.yaml` and `seed_*.pt` | Required |
| `--device` | CUDA device index | `0` |

Evaluation prints individual and mean errors and replaces `metrics.csv`
in the experiment directory, with one row per seed and columns for
MAE, MSE, MXE, L1Re and L2Re.

## Pretrained models

Pretrained models, training configurations, logs and evaluation metrics
for all seven benchmark problems are available in the
[release](https://github.com/pcestola/Flow-Aware-PINN-Training/releases/tag/v1.0.0).
