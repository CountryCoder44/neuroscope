# Architecture

```
            Contracts   shared data types and interfaces, no logic
            /       \
         Core      Monitor     never import each other
            \       /
             Studio    may import everything
```

An automated test checks these import rules.

## How the parts communicate

`Network.fit` creates a `Trainer`, which sends events to callbacks. `Monitor` is
one such callback:

1. **Training begins.** Monitor picks a fixed random sample of the training data.
2. **After each batch.** Monitor checks for NaN and infinite values.
3. **After each epoch.** Monitor calls `model.inspect(X, y)` on its sample and
   receives a `NetworkObservation`: activations, weights, and gradients.
4. Statistics are calculated and passed to each detector, which returns
   *findings*: conditions that hold right now.
5. The tracker turns findings that persist into *anomalies*, and records when
   they recover.

Monitor relies only on `inspect`, so any framework can be supported by an
adapter that implements `InspectableModel`. Ablation needs `AblatableModel`,
whose `predict` accepts neurons to disable.

## Where to find things

| Area | Files |
| --- | --- |
| Interfaces | `contracts/`: `layers`, `models`, `events`, `diagnostics` |
| Mathematics | `core/`: `activations`, `losses`, `backprop`, `optimizers`, `dense` |
| Training loop | `core/`: `network`, `trainer` |
| Detection | `monitor/`: `statistics`, `detectors/`, `tracker`, `report` |
| Ablation | `monitor/ablation/` |
| Studio logic | `studio/`: `config`, `session`, `recording`, `replay` (no Streamlit code) |
| Studio interface | `studio/`: `views/`, `charts/`, `components`, `theme`, `state` |

## Training inside Studio

Streamlit reruns the page script on every interaction. `TrainingSession` lives
in session state and trains for about 0.2 seconds per refresh. Pausing means not
asking for the next slice, so there are no background threads to coordinate, and
a paused run gives exactly the same result as an uninterrupted one.

`Recording` is a training callback that copies the parameters after each epoch. When
its limit is reached, it drops every second frame and records half as often. `Replay`
rebuilds a network from a frame, so playback never trains, and keeps scales fixed
across the run, so a color means the same at every epoch.
