# NeuroScope

NeuroScope helps you see what individual neurons are doing while a neural
network trains, find the ones that look wrong, and test whether they matter.

It is three Python packages that work separately or together:

| Package | What it does |
| --- | --- |
| **Core** | Builds and trains feedforward networks. All mathematics is written directly in NumPy. |
| **Monitor** | Records statistics for every neuron, flags unusual ones, and measures the effect of disabling them. |
| **Studio** | A local web app to build, train, inspect, and experiment. |

![The Network Inspector, showing dead neurons in a ReLU network](docs/images/inspector.png)

Everything runs on your computer. There are no accounts, paid services, or
telemetry.

## Install

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/). From this
folder in PowerShell:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$PWD\.venv"
uv sync
```

On macOS or Linux, use `export UV_PROJECT_ENVIRONMENT="$PWD/.venv"`.

> **Do not skip the first line if you already use uv elsewhere.** `uv sync`
> removes packages it does not recognise from the environment it targets. If
> `UV_PROJECT_ENVIRONMENT` already points to another project, that project's
> packages would be deleted.

## Open Studio

```
uv run neuroscope-studio
```

Then try this:

1. On **Dashboard**, load *Dead neurons*.
2. On **Training**, press **Start**.
3. On **Network Inspector**, click an orange triangle to read why it was flagged.
4. On **Experiments**, choose the flagged neurons to see what disabling them does.
5. Load *Healthy Two Moons* and train it to compare.
6. On **Playback**, press **Play** to watch how it learned.

![Playback, showing the decision boundary partway through training](docs/images/playback.png)

## Use it from Python

```python
from neuroscope.core import Dense, Network
from neuroscope.core.datasets import load_dataset
from neuroscope.monitor import Monitor

data = load_dataset("two_moons", samples=500, noise=0.2, seed=42)

model = Network(input_size=2, seed=42)
model.add(Dense(16, activation="relu"))
model.add(Dense(8, activation="relu"))
model.add(Dense(1, activation="sigmoid"))
model.compile(optimizer="sgd", loss="binary_crossentropy", learning_rate=0.1)

monitor = Monitor()
history = model.fit(
    data.X_train,
    data.y_train,
    epochs=100,
    validation_data=(data.X_val, data.y_val),
    callbacks=[monitor],
)
print(history["val_accuracy"][-1])
print(monitor.report().summary())
monitor.export("diagnostics.json")
model.save("model.nscope")
```

Complete scripts are in [examples](examples). Run one with
`uv run python examples/xor.py`.

| Example | Result |
| --- | --- |
| `xor.py` | All four inputs correct |
| `two_moons.py` | 96.8% validation accuracy, no neurons flagged at the end |
| `dead_neurons.py` | 87.2% validation accuracy. Disabling the 9 dead neurons changes nothing; disabling the 1 dominant neuron costs 36.8 points of accuracy |

These use fixed seeds. Results were measured on Windows with Python 3.12 and may
differ slightly on other systems. The Two Moons validation set has 125 samples,
so one prediction is worth 0.8 percentage points.

## What it detects

| Detector | Flags | Default |
| --- | --- | --- |
| Dead neuron | ReLU neurons that output zero | 99% of samples, 5 epochs |
| Saturated neuron | Hidden sigmoid or tanh neurons stuck near a limit | 95% of samples, 5 epochs |
| Inactive neuron | Nearly the same output for every sample | Under 1% variation, 5 epochs |
| Redundant neuron | Neurons that mirror another in their layer (informational) | Correlation of 0.98, 5 epochs |
| Dominant neuron | One neuron supplying most of a layer's output | Over 50%, 5 epochs |
| Unstable neuron | Activations, weights, or gradients that keep swinging | Median change over 10 epochs, for 5 epochs |
| Vanishing gradient | Layers learning far slower than the rest | Under 1/1000 of the largest, 5 epochs |
| Exploding gradient | Sudden or extreme gradients | 10 times the recent median or the weights, 2 epochs |
| Weight outlier | Weights much larger than the rest of the layer | Robust score above 3.5 and twice the median, 3 epochs |
| Numerical failure | NaN or infinite values | Immediately |

A flag is a reason to look, not proof of a defect.
[How detection works](docs/diagnostics/methodology.md) explains the reasoning.

## Limitations

- Networks are fully connected. Your own data must be a table of numbers
  with [at most 16 features and 8 classes](docs/api/csv.md).
- Saved models start further training with a fresh optimizer.
  [Checkpoints](docs/api/checkpoints.md) continue exactly, but not diagnostics or
  playback.
- Studio opens models whose inputs and output layer fit one of its datasets, or your own data, with at
  most 6 hidden layers of 256 neurons.
- Playback keeps at most about 250 epochs or 64 MB, so long runs are recorded every
  second, fourth, or later epoch. Recordings are not saved with models.
- In Studio, training advances only while the Training page is open.
- Network diagrams show at most 16 neurons per layer.
- The Dockerfile and CI workflow have not been run yet.

## Learn and contribute

- [The mathematics](docs/mathematics/README.md), with worked numbers and links to code
- [Architecture](ARCHITECTURE.md) and [design decisions](docs/decisions/README.md)
- Using [your own data](docs/api/csv.md), the [built-in datasets](docs/api/datasets.md),
  and [PyTorch models](docs/api/pytorch.md)
- Saving [models](docs/api/model-files.md) and [checkpoints](docs/api/checkpoints.md)
- [Neuron ablation](docs/diagnostics/ablation.md) and [what monitoring costs](docs/benchmarks.md)
- [Roadmap](ROADMAP.md), [current status](STATUS.md), [open tasks](TASKS.md), and [release steps](RELEASING.md)
- [Contributing](CONTRIBUTING.md), and [rules for AI agents](AGENTS.md)

## License

[Apache 2.0](LICENSE). You may use, change, and distribute NeuroScope, including
commercially, under its terms.
