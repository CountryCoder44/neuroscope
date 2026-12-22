# Neurons and forward propagation

## One neuron

A neuron multiplies each input by a **weight**, adds the results and a **bias**,
and passes the sum through an **activation function**:

$$z = w_1x_1 + \dots + w_mx_m + b \qquad a = f(z)$$

- A **weight** says how strongly, and in which direction, an input matters.
- The **bias** shifts the point at which the neuron starts to respond. Without
  it, every neuron's boundary would have to pass through the origin.
- $z$ is the **weighted sum**, or pre-activation. $a$ is the **activation**.

## Why the activation function matters

Without one, layers add nothing. Two linear layers collapse into a single one:

$$(XW_1)W_2 = X(W_1W_2)$$

XOR shows the problem: no straight line separates its classes, so a purely
linear network cannot learn it at any depth.

| Function | $f(z)$ | $f'(z)$ | Watch for |
| --- | --- | --- | --- |
| ReLU | $\max(0, z)$ | 1 if $z>0$, else 0 | Dies if $z \le 0$ for all data |
| Leaky ReLU | $z$ if $z>0$, else $0.01z$ | 1 or 0.01 | |
| Sigmoid | $1/(1+e^{-z})$ | $a(1-a)$, at most 0.25 | Saturates near 0 and 1 |
| Tanh | $\tanh z$ | $1-a^2$, at most 1 | Saturates near -1 and 1 |
| Linear | $z$ | 1 | |

Code: [activations.py](../../packages/core/src/neuroscope/core/activations.py)

**Numerical stability.** For $z=-1000$, the usual sigmoid formula needs
$e^{1000}$, which overflows. The code uses the equal form $e^z/(1+e^z)$ for
negative $z$, so the exponent is never positive.

## A whole layer

Matrix multiplication calculates every neuron for every sample at once:

$$Z = XW + b \qquad A = f(Z)$$

Each layer's $A$ is the next layer's $X$. Repeating this to the last layer is
**forward propagation**.

Code: `forward` in [backprop.py](../../packages/core/src/neuroscope/core/backprop.py)

## Worked example

| Step | Calculation | Result |
| --- | --- | --- |
| Hidden sum | 3 × 2 + 1 | 7 |
| Hidden activation | max(0, 7) | 7 |
| Output sum | 0.5 × 7 − 1 | 2.5 |
| Output activation | linear | **2.5** |

## Check yourself

- *Why does a network need nonlinear activations?* Without them, any stack of
  layers equals one linear layer.
- *What does the bias do geometrically?* It moves the neuron's boundary away from
  the origin.
- *Why is sigmoid common for binary outputs?* It maps any number to between 0 and
  1, which can be read as a probability.

Next: [Loss and backpropagation](backpropagation.md)
