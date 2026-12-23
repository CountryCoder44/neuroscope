# Softmax and categorical cross-entropy

Suppose each flower belongs to exactly one of three species. A dense layer
gives three scores, called logits. We want one probability distribution per
flower. Raising the score of one species should reduce the share of the others.

For one sample with $K$ classes, softmax gives

$$a_i = \frac{e^{z_i}}{\sum_{k=1}^K e^{z_k}}.$$

Every term is positive in exact arithmetic. The numerators add up to the
denominator, so the probabilities sum to one. Core normalizes across columns
independently for each row. Adding another flower cannot change the first
flower's prediction.

## Why subtract the largest score?

Adding a constant $c$ to all logits multiplies both numerator and denominator
by $e^c$, which cancels. Choose $c=-\max_k z_k$ and call the shifted scores
$s$. Now the largest exponential is 1. Even when a logit is 1000 the
calculation in `activations.softmax` avoids overflow.

For a one-hot target $y$ with a 1 at the true class $t$, the sample loss is

$$L=-\sum_i y_i\log a_i=-\log a_t
=\log\left(\sum_i e^{s_i}\right)-s_t.$$

The last form matters. With scores $(1000,0,-1000)$ and true class 2,
the computer rounds $e^{-2000}$ to zero. Taking its logarithm would lose
the answer. `Loss.from_output` uses the shifted scores directly and gives
a loss of 2000. When only probabilities are available, `Loss.value`
floors them at the smallest positive normal float64 before taking logs.
That fallback cannot recover a logit gap after underflow.

## Why the gradient is so simple

Each output depends on every score through the denominator. The quotient
rule gives a matrix of partial derivatives, the Jacobian

$$J_{ij}=\frac{\partial a_i}{\partial z_j}
=a_i(\delta_{ij}-a_j),$$

where $\delta_{ij}$ is 1 when $i=j$ and 0 otherwise. The diagonal is
$a_i(1-a_i)$ and the off-diagonal entries are $-a_i a_j$. Keeping only
the diagonal would discard how classes compete.

The gradient with respect to the probabilities is $-y_i/a_i$. Apply the
chain rule down column $j$ of the Jacobian

$$\frac{\partial L}{\partial z_j}
=\sum_i \frac{-y_i}{a_i}a_i(\delta_{ij}-a_j)
=-y_j+a_j\sum_i y_i=a_j-y_j.$$

The final step uses the fact that the target sums to one. Core computes
this difference directly, avoiding division by tiny probabilities. The
activation gradients exposed by inspection still describe each sample's
own loss. The parameter gradients average across samples exactly once.
There is no extra division by the number of classes.

## Work it out by hand

Use a single input, three output weights $(\log 2,0,0)$ and zero biases.
Class numbers start at zero.

| Input | True class | Probabilities | Loss | Logit gradient |
| --- | --- | --- | --- | --- |
| 1 | 1 | (1/2, 1/4, 1/4) | log 4 | (1/2, -3/4, 1/4) |
| 0 | 0 | (1/3, 1/3, 1/3) | log 3 | (-2/3, 1/3, 1/3) |

The first row has exponentials $(2,1,1)$. The second row ties, so the
first maximum wins. Accuracy is 1/2 and mean loss is $\log(12)/2$.
Average the logit gradients to get the bias gradient
$(-1/12,-5/24,7/24)$. Multiply each row by its input before averaging
to get the weight gradient $(1/4,-3/8,1/8)$. The second input is zero,
so it contributes only to the bias update.

[test_worked_example](../../packages/core/tests/test_softmax.py) checks
these values and the per-sample probability gradients.

## Check yourself

- *Why does the logit gradient sum to zero?* Both probabilities and targets
  sum to one. A common shift cannot improve the loss.
- *Why can a very wrong prediction still learn?* When the true class has
  probability near zero, its logit gradient is close to -1.
- *What happens if all scores are equal?* Each class gets $1/K$ and the
  loss is $\log K$ regardless of the true class.
