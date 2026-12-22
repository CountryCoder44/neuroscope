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
| Healthy | Nothing found |

A neuron is not called healthy until every detector has had time to act.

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

## Numerical failures

NaN and infinite values are flagged as *Critical* at once. Bad values spread forward
through a network, so look at the earliest affected layer first.

## Limits

- The diagnostic sample can miss rare inputs that a neuron responds to.
- Thresholds are conventions, not laws. All of them can be changed.
- Suggested causes are general possibilities, not a diagnosis of your network.
