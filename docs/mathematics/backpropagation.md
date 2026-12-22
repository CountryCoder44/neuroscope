# Loss and backpropagation

## Loss

A **loss function** turns "how wrong is the network?" into one number. Averages
are over samples and outputs.

**Mean squared error**, for predicting numbers:

$$L = \text{mean}\left((a-y)^2\right) \qquad \frac{\partial L}{\partial a} = 2(a-y)$$

**Binary cross-entropy**, for predicting probabilities:

$$L = -\text{mean}\left(y\ln a + (1-y)\ln(1-a)\right) \qquad \frac{\partial L}{\partial a} = \frac{a-y}{a(1-a)}$$

It punishes confident mistakes severely. If the answer is 1, predicting 0.5 costs
0.69, while predicting 0.01 costs 4.6.

Code: [losses.py](../../packages/core/src/neuroscope/core/losses.py)

## Backpropagation

Training needs the **gradient**: how the loss changes when each weight changes.
Backpropagation is the chain rule applied from the last layer to the first, so
that each layer reuses the work of the one after it.

Let $\delta = \partial L/\partial z$ for a layer:

| Quantity | Formula | Meaning |
| --- | --- | --- |
| Output layer | $\delta = \frac{\partial L}{\partial a} \cdot f'(z)$ | Start from the loss |
| Weights | $X^T\delta / n$ | Input × error |
| Bias | mean of $\delta$ | Same, with an input of 1 |
| Previous activation | $\delta W^T$ | Send the error back |
| Previous layer | $(\delta W^T) \cdot f'(z_{prev})$ | Repeat |

Code: `backward` in [backprop.py](../../packages/core/src/neuroscope/core/backprop.py)

## A useful cancellation

With a sigmoid output and cross-entropy, the sigmoid's derivative $a(1-a)$ cancels
the loss's denominator:

$$\delta = \frac{a-y}{a(1-a)} \cdot a(1-a) = a - y$$

This is simpler and safer. When the output saturates, $a(1-a)$ rounds to zero and
the long form fails, but $a-y$ stays accurate. That also means a confident mistake
still produces a strong gradient.

## Worked example

Continuing with output 2.5 and target 2:

| Step | Calculation | Result |
| --- | --- | --- |
| Loss | (2.5 − 2)² | 0.25 |
| Output δ | 2 × (2.5 − 2) × 1 | 1 |
| Output weight gradient | 7 × 1 | 7 |
| Output bias gradient | | 1 |
| Hidden activation gradient | 1 × 0.5 | 0.5 |
| Hidden δ | 0.5 × 1, since 7 > 0 | 0.5 |
| Hidden weight gradient | 2 × 0.5 | 1 |
| Hidden bias gradient | | 0.5 |

If the hidden sum had been negative, ReLU's derivative would be 0, and so would
both hidden gradients. That is a dead neuron: no gradient, no learning.

## How we know it is right

A gradient can be estimated without calculus by nudging a weight both ways:

$$\frac{\partial L}{\partial w} \approx \frac{L(w+h) - L(w-h)}{2h}$$

This is far too slow for training, because it needs two forward passes per weight,
but it is independent of the backpropagation code. The tests compare the two for
every parameter across ten combinations of activations and losses.

## Check yourself

- *Why go backwards?* Each layer's gradient needs the one after it. Going backwards
  calculates each once.
- *Why do gradients vanish in deep sigmoid networks?* Each layer multiplies by at
  most 0.25, so ten layers can shrink a gradient by a factor of a million.
- *Why use central differences?* Their error shrinks with $h^2$, compared with $h$
  for a one-sided nudge.

Next: [Training](training.md)
