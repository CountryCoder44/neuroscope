"""Send events from a full-batch PyTorch regression loop to Monitor."""

import numpy as np
import torch
from torch import nn

from neuroscope.contracts import BatchEnd, EpochEnd, TrainBegin, TrainEnd
from neuroscope.monitor import Monitor
from neuroscope.monitor.pytorch import PyTorchAdapter


def main() -> None:
    """Fit a quadratic and print the final loss and active findings."""
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, size=(128, 1))
    y = X**2
    torch.manual_seed(int(rng.integers(2**31)))
    model = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1)).double()
    objective = nn.MSELoss()
    rate = 0.03
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    adapter = PyTorchAdapter(model, objective)
    monitor = Monitor(interval=5)
    epochs = 100
    monitor.on_train_begin(TrainBegin(adapter, X, y, epochs, len(X)))
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = objective(model(torch.from_numpy(X)), torch.from_numpy(y))
        loss.backward()
        finite = all(
            bool(torch.isfinite(p.grad).all())
            for p in model.parameters()
            if p.grad is not None
        )
        if finite:
            optimizer.step()
        monitor.on_batch_end(BatchEnd(adapter, epoch, 1, loss.item(), finite))
        metrics = {"loss": loss.item()}
        monitor.on_epoch_end(EpochEnd(adapter, epoch, metrics, rate, lambda: None))
        if not finite:
            break
    reason = "completed" if finite else "non-finite gradients"
    monitor.on_train_end(TrainEnd(adapter, epoch, reason))
    print(reason, "final MSE", adapter.inspect(X, y).loss)
    for finding in monitor.report().anomalies:
        if finding.active:
            print(finding.detector, finding.layer, finding.neuron)


if __name__ == "__main__":
    main()
