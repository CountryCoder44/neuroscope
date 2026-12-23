"""Optional PyTorch support for dense sequential models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import (
    AblationMask,
    FloatArray,
    LayerInfo,
    LayerObservation,
    NetworkObservation,
)

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:
    raise ImportError(
        "Install PyTorch with pip install 'neuroscope-monitor[pytorch]'"
    ) from exc


@dataclass
class _Layer:
    module: nn.Linear
    activation: str = "linear"


def _layers(model: nn.Sequential) -> list[_Layer]:
    if type(model) is not nn.Sequential or "forward" in vars(model):
        raise ValueError(f"Expected plain nn.Sequential, got {type(model).__name__}")
    layers: list[_Layer] = []
    seen: set[int] = set()
    storage: set[int] = set()
    # named_children() would silently drop repeated modules.
    for i, (name, module) in enumerate(model._modules.items()):
        label = f"Layer {name} ({type(module).__name__})"
        if id(module) in seen:
            raise ValueError(f"{label}: shared module")
        seen.add(id(module))
        if module is None or module._modules or "forward" in vars(module):
            raise ValueError(f"{label}: expected a plain, non-nested module")
        if type(module) is nn.Linear:
            if module.bias is None:
                raise ValueError(f"{label}: bias required")
            if layers and layers[-1].module.out_features != module.in_features:
                raise ValueError(f"{label}: incompatible input width")
            for p in (module.weight, module.bias):
                first = layers[0].module.weight if layers else module.weight
                if (
                    p.dtype not in (torch.float32, torch.float64)
                    or p.dtype != first.dtype
                    or p.device != first.device
                ):
                    raise ValueError(f"{label}: use one device and float32 or float64")
                address = p.untyped_storage().data_ptr()
                if address in storage:
                    raise ValueError(f"{label}: shared parameter storage")
                storage.add(address)
            layers.append(_Layer(module))
        elif type(module) in (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.Softmax):
            if not layers or layers[-1].activation != "linear":
                raise ValueError(f"{label}: activation must directly follow Linear")
            if isinstance(module, nn.Softmax) and (
                i != len(model) - 1 or module.dim not in (1, -1)
            ):
                raise ValueError(f"{label}: only final Softmax over units is supported")
            layers[-1].activation = type(module).__name__.lower()
        else:
            raise ValueError(f"{label}: unsupported module")
    if not layers:
        raise ValueError("Expected at least one Linear layer")
    return layers


def _array(t: Tensor) -> FloatArray:
    return np.array(t.detach().cpu().numpy(), dtype=np.float64, copy=True)


def _index(i: int, size: int) -> int:
    if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < size:
        raise IndexError(f"Unknown layer or neuron index {i}")
    return int(i)


def _targets(
    loss: Callable[[Tensor, Tensor], Tensor], y: FloatArray, output: Tensor
) -> Tensor:
    if isinstance(loss, nn.CrossEntropyLoss):
        if loss.weight is not None or y.shape not in ((len(output),), (len(output), 1)):
            raise ValueError("Expected unweighted CrossEntropyLoss and class numbers")
        if not np.all(
            np.isfinite(y)
            & (y == np.floor(y))
            & (y >= 0)
            & (y < output.size(1))
            & (y != loss.ignore_index)
        ):
            raise ValueError("Expected valid, non-ignored class numbers")
        return torch.tensor(y.reshape(-1), dtype=torch.long, device=output.device)
    if y.ndim == 1:
        y = y[:, None]
    if y.shape != output.shape:
        raise ValueError("Targets must match output shape")
    return torch.tensor(y.copy(), dtype=output.dtype, device=output.device)


class PyTorchAdapter:
    """Inspect a live Sequential with a scalar mean of independent sample losses."""

    def __init__(
        self, model: nn.Sequential, loss: Callable[[Tensor, Tensor], Tensor]
    ) -> None:
        """Validate the architecture and retain the live model and loss."""
        _layers(model)
        if getattr(loss, "reduction", "mean") != "mean":
            raise ValueError("Use a loss with mean reduction")
        self.model = model
        self.loss = loss

    def layer_info(self) -> tuple[LayerInfo, ...]:
        """Describe trainable layers, counting only Linear modules."""
        layers = _layers(self.model)
        return tuple(
            LayerInfo(
                i,
                "output" if i == len(layers) - 1 else f"hidden_{i + 1}",
                layer.module.in_features,
                layer.module.out_features,
                layer.activation,
                i == len(layers) - 1,
            )
            for i, layer in enumerate(layers)
        )

    def _forward(
        self, X: FloatArray, grad: bool, disabled: AblationMask | None = None
    ) -> tuple[list[Tensor], list[Tensor]]:
        layers = _layers(self.model)
        mask: dict[int, list[int]] = {}
        for i, neurons in (disabled or {}).items():
            j = _index(i, len(layers))
            mask[j] = [_index(k, layers[j].module.out_features) for k in neurons]
        ref = layers[0].module.weight
        if X.ndim != 2 or not len(X) or X.shape[1] != ref.size(1):
            raise ValueError(f"Expected nonempty X with {ref.size(1)} columns")
        x = torch.tensor(X.copy(), dtype=ref.dtype, device=ref.device)
        outputs: list[Tensor] = []
        params: list[Tensor] = []
        for i, layer in enumerate(layers):
            w = layer.module.weight.detach().clone().requires_grad_(grad)
            b = layer.module.bias.detach().clone().requires_grad_(grad)
            params.extend((w, b))
            x = nn.functional.linear(x, w, b)
            match layer.activation:
                case "relu":
                    x = x.relu()
                case "tanh":
                    x = x.tanh()
                case "sigmoid":
                    x = x.sigmoid()
                case "softmax":
                    x = x.softmax(dim=1)
            if i in mask:
                x[:, mask[i]] = 0
            outputs.append(x)
        return outputs, params

    def predict(
        self, X: FloatArray, *, disabled: AblationMask | None = None
    ) -> FloatArray:
        """Predict with selected post-activation columns zeroed for this call."""
        with torch.no_grad():
            outputs, _ = self._forward(X, False, disabled)
            return _array(outputs[-1])

    def inspect(self, X: FloatArray, y: FloatArray | None = None) -> NetworkObservation:
        """Snapshot all layers and optionally differentiate on private tensors."""
        info = self.layer_info()
        value = None
        gradients: tuple[Tensor, ...] = ()
        # Leaving inference mode is needed for gradients, and lasts for this call.
        with torch.inference_mode(False), torch.set_grad_enabled(y is not None):
            outputs, params = self._forward(X, y is not None)
            if y is not None:
                output = outputs[-1]
                target = _targets(self.loss, y, output)
                device = output.device
                devices = [] if device.type == "cpu" else [device.index]
                with torch.random.fork_rng(
                    devices=devices,
                    device_type="cuda" if device.type == "cpu" else device.type,
                ):
                    loss = self.loss(output, target)
                    if loss.ndim:
                        raise ValueError("Expected a scalar mean loss")
                    gradients = torch.autograd.grad(loss, params + outputs)
                    value = loss.item()
        return NetworkObservation(
            tuple(
                LayerObservation(
                    info=layer,
                    activations=_array(outputs[i]),
                    weights=_array(params[2 * i].T),
                    biases=_array(params[2 * i + 1]),
                    outgoing_weights=None
                    if layer.is_output
                    else _array(params[2 * i + 2].T),
                    # Undo only the batch average for per-example derivatives.
                    activation_gradients=_array(gradients[len(params) + i]) * len(X)
                    if gradients
                    else None,
                    weight_gradients=_array(gradients[2 * i].T) if gradients else None,
                    bias_gradients=_array(gradients[2 * i + 1]) if gradients else None,
                )
                for i, layer in enumerate(info)
            ),
            value,
        )
