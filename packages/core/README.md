# NeuroScope Core

Dense neural networks implemented directly in NumPy, without automatic
differentiation. Made for learning how training works, and for inspecting every value.

```python
from neuroscope.core import Dense, Network

model = Network(2, seed=42).add(Dense(8, "relu")).add(Dense(1, "sigmoid"))
model.compile("adam", "binary_crossentropy", learning_rate=0.01)
model.fit(X, y, epochs=100)
```

One of four packages, with `neuroscope-contracts`, `neuroscope-monitor`, `neuroscope-studio`. Version 0.1 is an early release, so
interfaces may change.

Apache 2.0 license.
