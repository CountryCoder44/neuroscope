"""Train a three-class Iris classifier while Monitor observes training."""

from neuroscope.core import Dense, Network
from neuroscope.core.datasets import load_dataset
from neuroscope.monitor import Monitor

data = load_dataset("iris", seed=42)
model = Network(input_size=len(data.feature_names), seed=42)
model.add(Dense(16, activation="tanh"))
model.add(Dense(len(data.class_names), activation="softmax"))
model.compile(optimizer="adam", loss="categorical_crossentropy", learning_rate=0.01)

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
