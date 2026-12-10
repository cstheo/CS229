# Generalized Linear Models (GLMs)

**CS229 Spring 2026 · Part I (Supervised Learning)** · [中文版](../zh/03-generalized-linear-models.md)  
[Recording: Lecture 4](https://www.youtube.com/watch?v=8gVi4Rk21Eg) · [Stanford notes: Chapter 3](https://cs229.stanford.edu/main_notes.pdf#page=31)

Review first: [Classification and logistic regression](02-classification-and-logistic-regression.md).

> **Main idea:** Linear, logistic, softmax, and Poisson regression are not separate hacks—they are all instances of one template built by pairing an exponential-family output distribution with a linear predictor $\eta=\theta^Tx$.

## The exponential family

A distribution belongs to the **exponential family** if its density or mass function can be written as:

$$
p(y;\eta)=b(y)\exp\bigl(\eta^T T(y)-a(\eta)\bigr)
$$

- $\eta$: **natural (canonical) parameter**.
- $T(y)$: **sufficient statistic** (for most GLMs, $T(y)=y$).
- $b(y)$: base measure; $a(\eta)$: **log-partition function**, ensuring $\int p(y;\eta)\,dy=1$.

A crucial identity of the log-partition function is that its derivatives generate the moments of $T(y)$:

$$
\nabla_\eta a(\eta)=\mathbb E[T(y);\eta],\qquad \nabla_\eta^2 a(\eta)=\operatorname{Cov}(T(y);\eta)\succeq 0
$$

Because $\nabla_\eta^2 a(\eta)$ is a covariance matrix, $a(\eta)$ is always convex—which directly implies that **negative log-likelihood for any canonical GLM is convex in $\theta$**.

![Left: canonical response functions mapping the linear score to the predicted mean. Right: unified GLM pipeline showing why all GLMs share the same update rule.](../figures/glm-exponential-family.png)

*Original illustration.*

## Three design assumptions of a GLM

Given an input $x$ and target $y$, construct a GLM via three choices:

1. **Distribution:** $y\mid x;\theta \sim \operatorname{ExponentialFamily}(\eta)$.
2. **Prediction goal:** output the expected sufficient statistic $h_\theta(x)=\mathbb E[T(y)\mid x;\theta]$.
3. **Linear natural parameter:** tie $\eta$ linearly to features via $\eta=\theta^T x$ (or $\eta_k=\theta_k^Tx$ when $\eta$ is vector-valued).

The mapping $g(\eta)=\mathbb E[T(y);\eta]$ is the **canonical response function**, and its inverse $g^{-1}$ is the **canonical link function**.

| Target type $y$ | Exponential family | Natural param $\eta$ | Response $h_\theta(x)=g(\eta)$ | Model |
| --- | --- | --- | --- | --- |
| Continuous $\mathbb R$ | Gaussian $\mathcal N(\mu,1)$ | $\eta=\mu$ | $g(\eta)=\eta=\theta^Tx$ | Ordinary least squares |
| Binary $\{0,1\}$ | Bernoulli($\phi$) | $\eta=\log\frac{\phi}{1-\phi}$ | $g(\eta)=\frac{1}{1+e^{-\eta}}$ | Logistic regression |
| Counts $\{0,1,2,\dots\}$ | Poisson($\lambda$) | $\eta=\log\lambda$ | $g(\eta)=e^{\eta}=e^{\theta^Tx}$ | Poisson regression |
| Multi-class $\{1,\dots,K\}$ | Categorical($\phi_1,\dots,\phi_K$) | $\eta_k=\log(\phi_k/\phi_K)$ | $g(\eta)_k=\frac{e^{\eta_k}}{\sum_j e^{\eta_j}}$ | Softmax regression |

## Unified MLE gradient

For a single example $(x,y)$ with $T(y)=y$ and $\eta=\theta^Tx$:

$$
\ell(\theta)=\log b(y)+\theta^Tx\,y-a(\theta^Tx)
$$

Differentiating via the chain rule and substituting $a'(\eta)=\mathbb E[y\mid x;\theta]=h_\theta(x)$ gives:

$$
\boxed{\nabla_\theta \ell(\theta)=\bigl(y-h_\theta(x)\bigr)x}
$$

## Core insights

- **Why sigmoid and softmax are canonical, not ad hoc:** choosing a Bernoulli or Categorical noise model and setting $\eta=\theta^Tx$ mathematically forces the response function to be the sigmoid or softmax.
- **Convexity for free:** since $\nabla^2 a(\eta)=\operatorname{Cov}(T(y))\succeq 0$, maximizing the log-likelihood of any canonical GLM is a concave optimization problem—no local traps.
- **How to design a loss for new data types:** whenever you face a non-standard target (counts, positive wait times, skewed rates), match $y$'s support to an exponential family distribution and read off its NLL and response function.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 3) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
