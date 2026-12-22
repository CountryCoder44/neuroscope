# Design decisions

Add an entry when a choice would be hard to reverse or surprising to a newcomer.

## 1. Four packages that share one namespace

Each package installs separately, but imports look alike: `neuroscope.core`,
`neuroscope.monitor`. This requires that no package contains
`src/neuroscope/__init__.py`.

## 2. Monitor asks the model for one complete observation

`inspect(X, y)` returns everything about every layer at once. The alternative was
for Core to push activations during training, but those come from shuffled batches
and changing weights. One observation of a fixed sample makes epochs comparable
and gives framework adapters a single method to implement. The cost is one extra
forward and backward pass per diagnostic epoch.

## 3. Ablation masks a prediction instead of editing weights

The specification asked for the model to be restored even after an error.
`predict(X, disabled=...)` never changes the model, so nothing can be left
unrestored.

## 4. Detectors keep no state

A detector answers "does this hold now?" and the tracker handles persistence and
recovery. Every detector gets the same behaviour, and tests need only one epoch.

## 5. Activation gradients are per sample

Row *i* is the gradient of sample *i*'s own loss, so statistics do not shrink as
the diagnostic sample grows. Weight gradients are for the mean loss, matching what
the optimizer uses.

## 6. Non-finite updates are not applied

Training stops at the first batch with a NaN or infinite loss or gradient. This
keeps the parameters from just before the failure available for inspection.

## 7. Additions to the target API

`Dense(bias_init=...)` makes dead neurons reproducible on demand.
`Network.trainer(...)` returns a trainer that advances one epoch at a time, which
Studio needs for pausing.

## 8. Some features arrived ahead of the roadmap

Adam, momentum, and the extra activations are small and appear in the target API.
Exports, recovery tracking, and ablation were cheap to include or were built in
parallel.

## 9. Informational findings do not flag a neuron

Measured on healthy networks, redundant neurons are common. Counting them as flagged would
hide the neurons that need attention, so only *Review* severity and above does that.
Informational notes stay visible in reports and in blue in Studio.

## 10. Studio trusts the network, not the settings saved beside it

A model file opened in Studio takes its architecture and optimizer from the network itself.
Only the dataset, batch size, and epochs come from saved settings, and they must fit the
limits of Studio's own controls. The two cannot disagree, and a hostile file cannot ask for
a billion samples.
