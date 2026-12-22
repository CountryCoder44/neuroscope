# How detection works

## From measurement to flag

Every epoch, Monitor passes the **same** sample of training data through the
network: up to 256 rows, chosen once. If a statistic changes, the network changed,
not the data.

A detector's finding is not a flag yet. It must persist first:

| State | Meaning |
| --- | --- |
| Insufficient data | Too few samples (under 20) or epochs to judge |
| Monitoring | A condition is present but has not lasted long enough |
| Flagged | It lasted long enough |
| Recovered | It was flagged, then clear for 2 diagnostic epochs in a row |
| Healthy | Nothing found, or only informational notes |

A neuron is not called healthy until every detector's patience has passed. The unstable
neuron detector also needs 10 snapshots before it starts.

## Dead neurons

A ReLU neuron is flagged when it outputs exactly zero for at least 99% of samples
for 5 diagnostic epochs. ReLU passes no gradient where its output is zero, so such
a neuron cannot learn its way back from those samples.

- **100% zero** is a *Warning*.
- **99% or more, but not all** is a *Review*. The neuron still responds to something
  and may be a specialist.

Other activations are skipped, because a zero output does not stop them learning.

**Real networks do this.** On Two Moons, across 48 ReLU runs (4 configurations with
12 seeds each), only 12 finished with no flags, although every run reached at least
96% validation accuracy. A common cause is a second-layer neuron whose weights all
start negative: its inputs are never negative, so its sum can never be positive.
Small networks often work well despite dead neurons. Use ablation to see whether
one matters.

## Weight outliers

"Unusually large" needs a baseline that the outlier itself does not distort. A
single huge value drags the mean and standard deviation toward itself. The median
barely moves, so Monitor uses:

$$\text{score} = \frac{0.6745\,(x - \text{median})}{\text{MAD}} \qquad \text{MAD} = \text{median}\,|x - \text{median}|$$

For the values 1, 2, 3, 4, 100, the median is 3 and the distances from it are 2, 1,
0, 1, 97, so MAD is 1. The value 100 scores 65. An ordinary z-score gives it just
2.0, low enough to miss. The factor 0.6745 puts scores on the same scale as z-scores
for normal data.

A neuron is flagged when its score is above 3.5 **and** its norm is over twice the
median, for 3 diagnostic epochs. The second rule matters when weights are nearly
identical and a 1% difference would score highly. If MAD is zero, the mean absolute
deviation is used instead. Layers with fewer than 6 neurons are skipped.

Only large weights are flagged. In the 48 runs above, this detector raised 16 flags.
Large weights often mean a neuron learned something important, so the severity is
*Review*.

## Saturated neurons

Near the limits of sigmoid and tanh the curve is flat, so the gradient is tiny. A hidden
neuron is flagged when at least 95% of its outputs are within 5% of a limit. Always the
same limit is a *Warning*. Using both limits is a *Review*, because it may be a useful
switch. Output neurons are skipped: a confident classifier should output values near 0
and 1.

## Inactive and redundant neurons

An **inactive** neuron's output varies by less than 1% of its size, so it acts like an
extra bias.

A **redundant** neuron has a correlation of at least 0.98, or at most -0.98, with another
in its layer. Dead and nearly constant neurons are left out, since their correlation would
be meaningless. In 16 ReLU runs that all reached at least 96% accuracy, there were about 5
redundant neurons per network. Because this is normal, it is reported as
*Informational* and does not flag the neuron.

## Dominant and unstable neurons

A neuron's **contribution** is its mean absolute output times the sum of its absolute
outgoing weights. It is *dominant* when it supplies over half of its layer's total. That
may be a useful feature, or a sign that the rest of the layer has died. Ablation shows how
much the network depends on it.

A neuron is *unstable* when its **median** change between snapshots, over the last 10, is
above any of these limits. Using the median means that a single jump does not count.

| Measure | Limit | In units of |
| --- | --- | --- |
| Mean output | 0.25 | The output's own standard deviation |
| Weights | 0.2 | The size of the weights |
| Gradient | 1 | Factors of ten |

The limits were chosen from measurements. Each sits above the 99th percentile seen in 30
ordinary training runs:

| | Dominant events | Unstable events |
| --- | --- | --- |
| 30 ordinary runs | 1 | 4 |
| 18 runs with a learning rate about 10 to 30 times higher | 20 | 456 |

The same runs were used to choose the limits and to count events, so expect somewhat more
false alarms on other problems.

## Vanishing and exploding gradients

These describe whole layers, using the root mean square gradient per parameter so that
layers of different sizes compare fairly.

- **Vanishing:** under 1/1000 of the largest layer's gradient. The comparison is with
  other layers because every gradient becomes small once a network has converged, and that
  is not a problem.
- **Exploding:** more than 10 times the layer's recent median, and above where that window
  started. Or, more than 10 times the layer's typical weight.

In 40 ordinary runs (ReLU, Leaky ReLU, tanh, and shallow sigmoid), neither fired. In ten
sigmoid networks with six hidden layers, vanishing gradients were flagged in 8, always in
the layers furthest from the loss.

## Numerical failures

NaN and infinite values are flagged as *Critical* at once. Bad values spread forward
through a network, so look at the earliest affected layer first.

## Limits

- The diagnostic sample can miss rare inputs that a neuron responds to.
- If every layer stops learning together, no layer stands out, so vanishing gradients are
  not flagged. Check the loss as well.
- Thresholds are conventions, not laws. All of them can be changed.
- Suggested causes are general possibilities, not a diagnosis of your network.
