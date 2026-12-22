"""Train on Two Moons while Monitor watches for problems."""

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
    batch_size=32,
    validation_data=(data.X_val, data.y_val),
    callbacks=[monitor],
)
print(f"Validation accuracy: {history['val_accuracy'][-1]:.1%}")
print(monitor.report().summary())
