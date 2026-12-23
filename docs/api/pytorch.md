# Monitoring a PyTorch model

Install the optional `neuroscope-monitor[pytorch]` extra. For a single
snapshot, pass NumPy arrays to Monitor. This example uses a binary classifier
with one logit per sample.

```python
import numpy as np
import torch
from torch import nn

from neuroscope.monitor import Monitor
from neuroscope.monitor.pytorch import PyTorchAdapter

rng = np.random.default_rng(42)
X = rng.normal(size=(64, 2))
y = (X[:, :1] > 0).astype(float)
torch.manual_seed(int(rng.integers(2**31)))
model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1))
adapter = PyTorchAdapter(model, nn.BCEWithLogitsLoss())
monitor = Monitor()
monitor.examine(adapter, X, y)
print(adapter.layer_info()[-1].activation)
print(adapter.predict(X, disabled={0: [1]}).shape)
```

This prints `linear` and `(64, 1)`. A single snapshot cannot establish
persistent problems. The [training example](../../examples/pytorch_monitoring.py)
sends `TrainBegin` once, `BatchEnd` after each attempted update, `EpochEnd`
after each epoch and `TrainEnd` at completion. Reuse the same adapter so
Monitor sees parameter updates and keeps its diagnostic sample fixed.

## Loss and targets

Pass a differentiable `loss(output, target)` returning the scalar mean of
independent sample losses. The adapter multiplies activation gradients by
the sample count to undo batch averaging. Weight and bias gradients retain
the mean. Custom losses must satisfy this rule and have no side effects.
Batch-dependent objectives and sum reductions are unsupported.

| Output | Loss | NumPy targets |
| --- | --- | --- |
| Linear logits | `nn.CrossEntropyLoss()` | Zero-based class numbers shaped `(N,)` or `(N, 1)`, converted to `torch.long`. No class weights or ignored samples. |
| Linear logits | `nn.BCEWithLogitsLoss()` | Binary targets matching the output |
| Sigmoid | `nn.BCELoss()` | Binary targets matching the output |
| Linear | `nn.MSELoss()` | Regression targets matching the output |
| Softmax | Custom probability loss such as `lambda p, t: -(t * p.log()).sum(1).mean()` | One-hot rows matching the output |

Except for the class-number case, targets use the model dtype and device.
A vector becomes a column for a single output. Place any loss buffers on
the same device. A final Linear without an activation always reports
`linear`. Predictions remain raw logits when the loss applies the link
function internally. Use probability outputs for classification metrics
in `AblationStudy`, which takes its own NumPy `loss(y, predictions)`.

## Supported models

Use a flat `nn.Sequential` of biased `nn.Linear` layers. Each may have
one ReLU, Tanh or Sigmoid. A final Softmax must use dimension 1 or -1.
Convolutions, dropout, batch normalization, shared layers or storage,
nested models and custom layer subclasses are rejected.

Inputs have shape `(samples, features)`. Use one device and one dtype
throughout. CPU float32 and float64 are tested. Inspection uses private
copies on the parameter device, including for frozen parameters and under
`torch.no_grad()`. It bypasses model hooks, so hooks that change the
computation are unsupported. Returned arrays are independent float64
copies with weights ordered as `(inputs, units)`. Omit targets from
`inspect(X)` to skip gradients. Masks count Linear layers and neurons from
zero and replace post-activation outputs with zero for one prediction.
