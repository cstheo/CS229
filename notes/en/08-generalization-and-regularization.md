# Generalization, Double Descent, and Regularization

**CS229 Spring 2026 · Part III (Generalization & Regularization)** · [中文版](../zh/08-generalization-and-regularization.md)  
[Recording: Lecture 6](https://www.youtube.com/watch?v=llnEgyyuYkQ) · [Stanford notes: Chapters 8–9](https://cs229.stanford.edu/main_notes.pdf#page=116)

Review first: [Linear regression and LMS](01-linear-regression.md), [Backpropagation and optimization](07-backpropagation-and-optimization.md).

> **Main idea:** Low training error never guarantees low test error—classical learning theory frames generalization via bias-variance and VC dimension, while modern overparameterized models reveal double descent and implicit regularization from optimization itself.

## Bias–variance decomposition

Suppose data follow $y=h^*(x)+\xi$ with $\xi\sim\mathcal N(0,\sigma^2)$, and training on a random dataset $S$ yields $h_S$. Define the hypothetical average predictor $h_{\mathrm{avg}}(x)=\mathbb E_S[h_S(x)]$. Expected test MSE decomposes orthogonally into three terms:

$$
\boxed{
\mathbb E_{S,\xi}\bigl[(y-h_S(x))^2\bigr]
=\underbrace{\sigma^2}_{\text{irreducible noise}}
+\underbrace{\bigl(h^*(x)-h_{\mathrm{avg}}(x)\bigr)^2}_{\text{bias}^2}
+\underbrace{\operatorname{Var}_S\bigl(h_S(x)\bigr)}_{\text{variance}}
}
$$

- **High bias (underfitting):** the model family cannot represent $h^*$ even with infinite data (both train and dev errors stay high). Fix: richer architecture/features, less regularization.
- **High variance (overfitting):** the model memorizes dataset-specific noise $\xi^{(i)}$ (train error is low, dev error is high). Fix: more data, stronger regularization, simpler/better-structured model.

![Left: classical U-shaped test error from bias-variance tradeoff. Right: modern model-wise double descent showing the interpolation peak at p≈n followed by a second descent.](../figures/generalization-double-descent.png)

*Original illustration.*

## Double descent and sample complexity

### Modern double descent
Classical U-shaped curves assume capacity grows with parameter count $p$ alone. In practice (linear models with random features and deep networks), test error often rises to a sharp peak near the **interpolation threshold** ($p\approx n$, where the model barely interpolates noisy training data with huge weights), and then **descends a second time** for $p\gg n$ because gradient descent selects smoother, minimum-norm interpolating solutions. *(Sample-wise double descent can similarly cause a temporary error bump when increasing $n$ crosses the interpolation threshold.)*

### Uniform convergence and VC dimension
For a finite hypothesis class $|\mathcal H|=k$, combining Hoeffding's inequality with the union bound gives a **uniform convergence** guarantee: with probability at least $1-\delta$, empirical risk minimization $\hat h$ satisfies:

$$
\varepsilon(\hat h)\le \min_{h\in\mathcal H}\varepsilon(h)+2\sqrt{\frac{1}{2n}\log\frac{2k}{\delta}}
\quad\Longrightarrow\quad
n=O\!\left(\frac{1}{\gamma^2}\log\frac{k}{\delta}\right)
$$

For infinite classes, replace $\log k$ with the **VC dimension** $D=\operatorname{VC}(\mathcal H)$—the largest set of points $\mathcal H$ can **shatter** (realize all $2^D$ binary labelings; e.g., linear classifiers in $\mathbb R^d$ have $D=d+1$). Sample complexity scales linearly in $D$: $n=O_{\gamma,\delta}(D)$.

## Explicit, implicit, and Bayesian regularization

Add a complexity penalty $R(\theta)$ to the empirical loss: $J_\lambda(\theta)=J(\theta)+\lambda R(\theta)$.

| Technique | Form / Mechanism | Effect |
| --- | --- | --- |
| **$\ell_2$ (Ridge / Weight Decay)** | $R(\theta)=\frac12\|\theta\|_2^2$ | Shrinks weights $\theta\leftarrow(1-\eta\lambda)\theta-\eta\nabla J(\theta)$; equivalent to **MAP with Gaussian prior** $\theta\sim\mathcal N(0,\tau^2 I)$ |
| **$\ell_1$ (LASSO)** | $R(\theta)=\|\theta\|_1$ | Convex surrogate for $\|\theta\|_0$; induces **exact sparsity** (feature selection); equivalent to **MAP with Laplace prior** |
| **Implicit regularization** | GD/SGD starting from $\theta=0$ | Among all zero-loss interpolators in overparameterized linear models, GD converges to the **minimum $\ell_2$-norm solution** without an explicit penalty |
| **Model selection (CV)** | Hold-out / $k$-fold cross-validation | Tunes hyperparameters ($\lambda$, depth, features) on a **validation split**, keeping the **test split** untouched for final evaluation |

## Core insights

- **Parameter count $\ne$ true complexity:** norms, margin, smoothness, and optimization trajectory govern generalization in deep learning—explaining why billion-parameter models generalize despite $p\gg n$.
- **Regularization = Bayesian prior:** MLE ignores prior beliefs ($\arg\max_\theta p(S\mid\theta)$), whereas MAP ($\arg\max_\theta p(S\mid\theta)p(\theta)$) naturally adds $-\log p(\theta)$ as a regularizer.
- **Practical ML discipline (Lecture 6):** always separate train / dev / test splits cleanly, diagnose bias vs. variance via learning curves before guessing fixes, and never tune hyperparameters on the test set.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 8–9) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
