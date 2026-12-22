"""Create dead ReLU neurons on purpose, find them, and measure their effect."""

from neuroscope.core import Dense, Network
from neuroscope.core.datasets import load_dataset
from neuroscope.monitor import Monitor
from neuroscope.monitor.ablation import AblationStudy

data = load_dataset("two_moons", samples=500, noise=0.2, seed=42)
model = Network(input_size=2, seed=42)
# A starting bias of -3 keeps many weighted sums below zero for all data.
model.add(Dense(16, activation="relu", bias_init=-3))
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
report = monitor.report()
print(f"Validation accuracy: {history['val_accuracy'][-1]:.1%}")
print(f"Flagged: {[tuple(ref) for ref in report.flagged_neurons()]}")
print(f"\n{report.active[0].explanation}\n")

study = AblationStudy(
    model, data.X_val, data.y_val, loss=model.loss.value, task="binary"
)
result = study.ablate(report.flagged_neurons())
print(f"Loss change when all flagged neurons are disabled: {result.loss_delta:+.6f}")
