"""Learn XOR, which no single straight line can separate."""

from neuroscope.core import Dense, Network
from neuroscope.core.datasets import load_dataset

data = load_dataset("xor")
model = Network(input_size=2, seed=42)
model.add(Dense(8, activation="tanh"))
model.add(Dense(1, activation="sigmoid"))
model.compile(optimizer="adam", loss="binary_crossentropy", learning_rate=0.05)
model.fit(data.X_train, data.y_train, epochs=300, batch_size=4)

print(model.summary())
for x, target, p in zip(
    data.X_train, data.y_train, model.predict(data.X_train), strict=True
):
    print(f"{x[0]:.0f} XOR {x[1]:.0f} = {target.item():.0f}   P(1) = {p.item():.4f}")
print(model.evaluate(data.X_train, data.y_train))
