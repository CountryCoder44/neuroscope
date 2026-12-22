# Training: gradient descent and initialization

## Gradient descent

The gradient points in the direction that increases the loss fastest, so step the
other way:

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}$$

The **learning rate** $\eta$ sets the step size. Too small, and training crawls.
Too large, and it overshoots, which can kill ReLU neurons or overflow.

In the worked example with $\eta = 0.01$, the output weight becomes
0.5 − 0.01 × 7 = **0.43**.

**Mini-batches.** Each step uses a few samples, 32 by default. The gradient is
noisier than with all the data, but far cheaper, so the network takes many more
steps in the same time. One pass over all the data is an **epoch**. Samples are
reshuffled every epoch.

## Better steps

**Momentum** accumulates past gradients, which smooths out zigzags:

$$v \leftarrow \beta v - \eta g \qquad w \leftarrow w + v$$

**Adam** gives every weight its own step size. It tracks the average gradient $m$
and the average squared gradient $v$, then divides:

$$w \leftarrow w - \eta \frac{\hat m}{\sqrt{\hat v} + \epsilon}$$

Both averages start at zero and are therefore too small at first. $\hat m$ and
$\hat v$ correct this by dividing by $1-\beta^t$. As a result, Adam's first step has
size $\eta$ whatever the gradient's scale, which one of the tests checks.

**Gradient clipping** shrinks all gradients together when their combined length
exceeds a limit. The direction stays the same.

Code: [optimizers.py](../../packages/core/src/neuroscope/core/optimizers.py)

## Initialization

If all weights started at zero, every neuron in a layer would calculate the same
thing, receive the same gradient, and stay identical forever. Random values break
that symmetry.

Their scale matters too. A weighted sum of $m$ inputs has variance of about
$m \cdot \text{Var}(w)$. To stop signals growing or shrinking at every layer:

| Method | Variance of weights | Used for |
| --- | --- | --- |
| Xavier | $2/(inputs + units)$ | Sigmoid, tanh, linear |
| He | $2/inputs$ | ReLU, Leaky ReLU |

He uses a larger value because ReLU zeroes about half of its inputs.

Code: `Dense.initialize` in [dense.py](../../packages/core/src/neuroscope/core/dense.py)

## Check yourself

- *Why not start with all zeros?* The neurons could never become different.
- *What does Adam add to SGD?* Momentum, and a step size for each weight.
- *What is the difference between a gradient and an update?* The gradient is a slope.
  The update is how far the weight actually moved, after the learning rate and the
  optimizer. Monitor records both.
