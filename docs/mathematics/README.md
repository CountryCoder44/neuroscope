# The mathematics

Read these in order. The first three use the same small network. The fourth
extends the calculation to multiple classes.

1. [Neurons and forward propagation](forward.md)
2. [Loss and backpropagation](backpropagation.md)
3. [Training: gradient descent and initialization](training.md)
4. [Softmax and categorical cross-entropy](softmax.md)

Then read [how anomalies are detected](../diagnostics/methodology.md).

## The example network

One input, one hidden ReLU neuron, and one linear output:

| | Weight | Bias |
| --- | --- | --- |
| Hidden | 3 | 1 |
| Output | 0.5 | -1 |

The input is 2 and the target is 2. The test
`test_forward_and_backward_match_hand_calculation` in
[test_backprop.py](../../packages/core/tests/test_backprop.py) checks this exact
example.

## Shapes

For a layer with `m` inputs and `k` neurons, and a batch of `n` samples:

| Symbol | Meaning | Shape |
| --- | --- | --- |
| X | inputs, one row per sample | (n, m) |
| W | weights, one column per neuron | (m, k) |
| b | biases | (k,) |
| Z | weighted sums | (n, k) |
| A | activations | (n, k) |
