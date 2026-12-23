# NeuroScope Monitor

Statistics for every neuron during training, and detection of dead, saturated,
redundant, and unstable neurons, with evidence and suggestions. It never changes the
network. Works with NeuroScope Core, and with dense PyTorch models through the
`pytorch` extra.

```python
from neuroscope.monitor import Monitor

monitor = Monitor()
model.fit(X, y, epochs=100, callbacks=[monitor])
print(monitor.report().flagged_neurons())
```

One of four packages, with `neuroscope-contracts`, `neuroscope-core`, `neuroscope-studio`. Version 0.1 is an early release, so
interfaces may change.

Apache 2.0 license.
