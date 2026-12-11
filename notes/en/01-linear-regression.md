# Linear Regression and LMS

**CS229 Spring 2026 · Part I (Supervised Learning · first technical lesson)** · [中文版](../zh/01-linear-regression.md)  
[Recording: Lecture 2](https://www.youtube.com/watch?v=cmNIMjPYdgM) · [Stanford notes: Chapter 1, §§1.1–1.2](https://cs229.stanford.edu/main_notes.pdf#page=10)

Review first: [Calculus and linear algebra prerequisites](00-math-prerequisites.md).

## Model and objective

Predict a continuous target $y$ from features $x$. Training data: $m$ labeled pairs $(x^{(i)},y^{(i)})$. Add $x_0=1$ for the intercept.

$$
\hat y=h_\theta(x)=\theta^T x=\theta_0+\sum_{j=1}^{d}\theta_jx_j
$$

Fit the weights by minimizing squared prediction errors:

$$
J(\theta)=\frac{1}{2m}\sum_{i=1}^{m}\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)^2
$$

The $1/2$ cancels when differentiating. Averaging by $m$ changes the gradient scale, not the minimizer; Stanford's notes use a sum.

![Left: fitted line with vertical prediction errors. Right: full-batch gradient steps toward the minimum of the same squared-error objective.](../figures/linear-regression-lms.png)

*Synthetic data; original illustration.*

## LMS update

**LMS = least mean squares.** For one example, apply the chain rule:

$$
\frac{\partial}{\partial\theta_j}\frac12(h_\theta(x)-y)^2=(h_\theta(x)-y)x_j
$$

Gradient descent subtracts this derivative, giving:

$$
\boxed{\theta_j\leftarrow\theta_j+\alpha\bigl(y-h_\theta(x)\bigr)x_j}
$$

$\alpha>0$ is the learning rate. Larger errors produce larger corrections, scaled by each feature.

## Batch, stochastic, and mini-batch descent

For a batch $B$ of $b$ examples, use the **mean gradient**:

$$
\boxed{\theta\leftarrow\theta-\frac{\alpha}{b}\sum_{i\in B}\bigl(\theta^Tx^{(i)}-y^{(i)}\bigr)x^{(i)}}
$$

| Method        | Examples per update | Tradeoff                                      |
| ------------- | ------------------- | --------------------------------------------- |
| Batch GD      | $b=m$               | Exact training gradient; costly per step      |
| SGD           | $b=1$               | Cheap steps; noisy gradient                   |
| Mini-batch GD | $1<b<m$             | Parallel computation; averages gradient noise |

> **Textbook vs. PyTorch naming:** strictly, **SGD means $b=1$**; in PyTorch (`torch.optim.SGD`) and modern DL papers, "SGD" is routinely shorthand for **Mini-batch SGD** (any random subset $b<m$ yields an unbiased stochastic gradient while saturating GPU matrix-multiply throughput).

**Loop:** initialize weights → shuffle → take a batch → predict → average gradients → update → repeat. One **epoch** is one pass through the training set.

- Compute every coordinate from the **same old weights**.
- Small $\alpha$: slow progress. Large $\alpha$ (above the Hessian ceiling $2/\lambda_{\max}$): oscillation or divergence.
- Squared-error linear regression is **globally convex** ($H=\frac1m X^TX\succeq 0$); there are no spurious local minima, though individual SGD steps can temporarily increase full training loss.

## Matrix form and direct solution

Let $X$ contain examples as rows, including a column of ones.

$$
\nabla J(\theta)=\frac1mX^T(X\theta-y),\qquad X^TX\theta^*=X^Ty
$$

If $X$ has full column rank, $\theta^*=(X^TX)^{-1}X^Ty$. In code, use a QR/SVD least-squares solver rather than forming $(X^TX)^{-1}$ explicitly.

## Core insights

- **Iterative vs. closed-form scaling:** normal equations need no learning rate, but cost $O(d^3)$; once $d$ is large or the model is nonlinear, mini-batch GD is the only scalable path.
- **Geometry meets statistics:** $X^T(y-X\theta^*)=0$ is orthogonal projection onto $\mathcal C(X)$, and the next lecture proves MSE is simultaneously MLE under Gaussian noise (adding a zero-mean Gaussian prior $\theta\sim\mathcal N(0,\tau^2I)$ turns MLE into MAP and yields $\ell_2$ regularization / weight decay).

*Based on the retrieved recording transcript and public course notes. Spring 2026 slides require Stanford access.*
