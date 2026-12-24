# Flow-Aware PINN Training

<p align="center">
  <img src="assets/wave.gif" alt="Progressive domain activation for the wave equation" width="50%" align="middle">
  &emsp;&emsp;&emsp;&ensp;
  <img src="assets/laplace.gif" alt="Progressive domain activation for Laplace's equation" width="30%" align="middle">
</p>

Train a physics-informed neural network with progressive domain activation or evaluate a pretrained model.

```bash
python main.py --path data/Burgers_1d --layers 32 --output runs
```

Use `--reversed` to activate occupied layers from farthest to nearest with
the same stage durations. Both directions repeat the full dataset at the
end if any layers are empty. Reversed runs default to `results_reversed/`.

```bash
python main.py --path data/Burgers_1d --layers 32 --repeat 10 --reversed
```

```bash
python test.py --path data/Burgers_1d --weights results/burgers_1d/n32/seed_42/model.pt
```
