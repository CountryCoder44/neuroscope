# What changes when a neuron is switched off?

A neuron contributes its activation times an outgoing weight to each
downstream preactivation. Setting its post-activation output to zero removes
each of those contributions for one forward pass. Downstream biases and
all learned weights stay fixed. The question is how much the **current
model** relies on that signal on these samples.

```python
from neuroscope.contracts import NeuronRef
from neuroscope.monitor.ablation import AblationStudy, export_csv, export_json

study = AblationStudy(model, X, y, loss=mse, task="binary")
single = study.ablate(NeuronRef(0, 0))
individual = study.ablate_each()
joint = study.ablate_layer(0, [0, 1])
export_json(individual, "individual.json")
export_csv([single, joint], "comparison.csv")
```

Use zero-based trainable layer and unit indices. Omit the subset to silence
a whole hidden layer. Pass several references to `ablate` to intervene across
layers. `ablate_flagged(anomalies)` tests the union of active neuron flags
together, ignoring recovered and layer-wide reports. Empty selections raise
an error. Compare with `ablate_each(refs)` to isolate individual effects.

Use deterministic inference and rebuild the study after training. The study
copies the samples and caches one baseline. A changing model would confound
the comparison. The loss receives the original target shape and predictions
of shape (samples, outputs). For elementwise losses match those shapes to
avoid accidental broadcasting.

## Reading the numbers

Let P and Q be the baseline and ablated predictions for n samples and d outputs.
For loss, accuracy and mean confidence, the signed delta is the ablated
value minus the baseline value. A positive loss delta means performance
worsened under a loss where smaller is better.

* Loss is the supplied function evaluated on (y, P) or (y, Q).
* Mean absolute prediction change is sum(|Q - P|) / (n d). Absolute values
  prevent opposite movements cancelling. Its units follow the predictions.
* For binary probabilities p, predict class 1 at p >= 0.5 and use
  max(p, 1 - p) as confidence. For multiclass probability rows take the
  first maximum's index as the class and its value as confidence.
  Supply probabilities directly. Logits need conversion upstream.
* Accuracy counts correct classes divided by n. Targets can be class
  indices or, for multiclass, one-hot rows. Mean confidence averages the
  winning probabilities, including those for incorrect predictions.
* Class change fraction counts rows whose predicted class changed divided
  by n. Two flips can cancel in accuracy if one corrects an error and the
  other creates one. Both change measures are zero for a finite baseline
  compared with itself.
* Regression omits accuracy, class changes and confidence (`None`).

## Worked binary example

Two hidden units feed a sum with no bias. On these two samples the sum
lies in [0, 1] and serves as a probability.

| Target | Unit 0 | Unit 1 | Baseline | Unit 0 off |
| --- | --- | --- | --- | --- |
| 1 | 0.6 | 0.2 | 0.8 | 0.2 |
| 0 | 0.1 | 0.3 | 0.4 | 0.3 |

Mean squared error goes from (0.2^2 + 0.4^2)/2 = 0.10 to
(0.8^2 + 0.3^2)/2 = 0.365, a rise of 0.265. Mean absolute movement is
(0.6 + 0.1)/2 = 0.35. Only the first decision flips, so the flip fraction
is 0.5 and accuracy falls from 1 to 0.5. Mean confidence rises from
(0.8 + 0.6)/2 = 0.70 to (0.8 + 0.7)/2 = 0.75. The first prediction
is now confidently wrong.

## Limits

Warnings flag fewer than 30 samples and mean absolute movement at most
1e-8. These are heuristics. Check the output scale and inspect rare cases
that an average can obscure. Redundant units can cover for each other.
A small effect cannot establish that a neuron is useless. Joint effects
can include interactions, so adding individual deltas can be misleading.
Ablation cannot predict how retraining after pruning would change performance.

Non-finite predictions make class comparisons undefined (NaN). Arithmetic
retains non-finite results. JSON and CSV spell them as `nan`, `inf` and
`-inf` strings to keep JSON valid. Missing metrics are JSON null or empty
CSV fields. CSV stores neuron pairs and warnings as JSON arrays.

## In Studio

The Experiments page measures the validation data and exports the same two formats.
One pair of buttons covers the neurons you chose, disabled together. The other covers
every hidden neuron, one at a time. File names include the epoch. The table of every
neuron clears when the network trains further, because it no longer describes it.
