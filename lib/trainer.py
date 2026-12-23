import torch
import logging
from time import perf_counter
import numpy as np
import torch.profiler
from tqdm import tqdm

from typing import Tuple
from torch.optim.lr_scheduler import LinearLR


def activation_slices(indices, reverse=False):
    """Select prefixes or suffixes of the same points sorted by layer."""
    if not reverse:
        return [slice(None, end) for end in indices]

    # Repeated final endpoints pad the schedule, not the occupied layers.
    total = indices[-1]
    starts = [end for end in reversed(indices) if end < total]
    starts.extend([0] * (len(indices) - len(starts)))
    return [slice(start, None) for start in starts]


# TRAINER
class Trainer():
    def __init__(self, pinn, device=None):
        self.pinn = pinn
        self.device = device if device else torch.device('cpu')
        self.logger = logging.getLogger(__name__)

    def divide_epochs_linear(self, epochs: int, layers: int):
        base = [epochs // layers] * layers
        for i in range(epochs % layers):
            base[-(i + 1)] += 1  # assegna gli extra dalla fine
        scaled_parts = np.cumsum([0] + base).tolist()
        return scaled_parts

    def divide_epochs_exponential_growth(self, epochs:int, layers:int):
        base = np.exp(np.linspace(0, 1, layers))
        base = base / base.sum()
        scaled_parts = (base * epochs).round().astype(int)
        adjustment = epochs - scaled_parts.sum()
        scaled_parts[-1] += adjustment
        scaled_parts = list(scaled_parts.cumsum())
        scaled_parts.insert(0,0)
        return scaled_parts

    def divide_epochs_proportional(self, epochs: int, indices: list, minimo: int = 1):
        
        # Calcola quanti punti ha ogni layer
        counts = np.diff([0] + indices)
        total = sum(counts)

        # Calcola percentuali da conteggi
        percentuali = 100 * np.array(counts) / total

        # Assegna le epoche
        raw = epochs * percentuali / 100.0
        floored = np.floor(raw).astype(int)
        floored = np.maximum(floored, minimo)

        diff = epochs - floored.sum()
        if diff > 0:
            remainders = raw - floored
            indices_max = np.argsort(-remainders)
            for i in indices_max[:diff]:
                floored[i] += 1

        # Output: cumsum con 0 iniziale
        return np.cumsum([0] + floored.tolist()).tolist()

    def train(self,
        bulk_data: Tuple[torch.Tensor],
        bdry_data: Tuple[torch.Tensor],
        init_data: Tuple[torch.Tensor],
        indices: list,
        weights: dict,
        epochs: int,
        layers: int,
        divide_mode: str,
        extra_epochs: int,
        lr_start: float,
        lr_end: float,
        profiling: bool = False,
        reverse: bool = False):

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = perf_counter()

        if divide_mode == 'linear':
            decomposition_epochs = self.divide_epochs_linear(epochs, layers)
        elif divide_mode == 'exponential':
            decomposition_epochs = self.divide_epochs_exponential_growth(epochs, layers)
        elif divide_mode == 'proportional':
            decomposition_epochs = self.divide_epochs_proportional(epochs, indices, minimo=100)
        decomposition_epochs[-1] += extra_epochs

        optimizer = torch.optim.Adam(self.pinn.parameters(), lr=lr_start)
        scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=(lr_end/lr_start), total_iters=decomposition_epochs[-1])

        self.logger.info(f"{'Epoch':>5} {'Layer':>6} {'GFLOPs':>20} {'Total loss':>12} {'Bulk Loss':>12} {'Boundary Loss':>15} {'Initial Loss':>13} {'Learning rate':>14}")

        # --- TRACKING ---
        cumulative_flops = 0.0
        flops_per_step = None
        epoch_global = 0

        for layer, active in enumerate(activation_slices(indices, reverse)):
            bulk_data_temp = tuple(x[active] for x in bulk_data)

            epoch_start = decomposition_epochs[layer]
            epoch_end = decomposition_epochs[layer + 1]

            profiling_done = False

            for epoch in tqdm(range(epoch_start, epoch_end)):

                # --- TRAIN STEP ---
                if profiling and (not profiling_done or epoch_global == 500):
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=True,
                        with_flops=True,
                        with_stack=False
                    ) as prof:

                        optimizer.zero_grad()

                        bulk_loss = self.pinn.bulk_loss(bulk_data_temp)
                        total_loss = weights.get('bulk', 1.0) * bulk_loss

                        if bdry_data is not None:
                            boundary_loss = self.pinn.boundary_loss(bdry_data)
                            total_loss += weights.get('boundary', 1.0) * boundary_loss
                        else:
                            boundary_loss = torch.tensor(0.0, device=self.device)

                        if init_data is not None:
                            initial_loss = self.pinn.initial_loss(init_data)
                            total_loss += weights.get('initial', 1.0) * initial_loss
                        else:
                            initial_loss = torch.tensor(0.0, device=self.device)

                        total_loss.backward()
                        optimizer.step()
                        scheduler.step()

                    try:
                        prof_flops = sum((e.flops or 0) for e in prof.key_averages() if e.flops is not None) / 1e9
                    except Exception as e:
                        raise RuntimeError("Profiling FLOPs failed") from e

                    # aggiorna la stima per i prossimi step
                    flops_per_step = prof_flops
                    profiling_done = True

                else:
                    optimizer.zero_grad()

                    bulk_loss = self.pinn.bulk_loss(bulk_data_temp)
                    total_loss = weights.get('bulk', 1.0) * bulk_loss

                    if bdry_data is not None:
                        boundary_loss = self.pinn.boundary_loss(bdry_data)
                        total_loss += weights.get('boundary', 1.0) * boundary_loss
                    else:
                        boundary_loss = torch.tensor(0.0, device=self.device)

                    if init_data is not None:
                        initial_loss = self.pinn.initial_loss(init_data)
                        total_loss += weights.get('initial', 1.0) * initial_loss
                    else:
                        initial_loss = torch.tensor(0.0, device=self.device)

                    total_loss.backward()
                    optimizer.step()
                    scheduler.step()

                if flops_per_step is None:
                    pass
                else:
                    cumulative_flops += flops_per_step

                if epoch % 100 == 0 or epoch == decomposition_epochs[-1] - 1:
                    current_train_loss = float(total_loss.item())
                    self.logger.info(
                        f"{epoch:5d} {layer:6d} {cumulative_flops:20.17g} {current_train_loss:12.6f} {bulk_loss.item():12.6f} "
                        f"{boundary_loss.item():15.6f} {initial_loss.item():13.6f} "
                        f"{scheduler.get_last_lr()[0]:14.6f}"
                    )

                epoch_global += 1

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.logger.info("training_s %.9f", perf_counter() - start)
