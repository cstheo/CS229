# Generalized Linear Models (GLMs)

**CS229 Spring 2026 · Part I (Supervised Learning)** · [中文版](../zh/03-generalized-linear-models.md)  
[Recording: Lecture 4](https://www.youtube.com/watch?v=8gVi4Rk21Eg) · [Stanford notes: Chapter 3](https://cs229.stanford.edu/main_notes.pdf#page=31)

Review first: [Classification and logistic regression](02-classification-and-logistic-regression.md).

> **Main idea:** Linear, logistic, softmax, and Poisson regression are not separate hacks—they are all instances of one template built by pairing an exponential-family output distribution with a linear predictor $\eta=\theta^Tx$.

## The exponential family

> **What distribution is assumed?** A GLM places an exponential-family assumption strictly on the **conditional output $p(y\mid x;\theta)$**—never on the input distribution $p(x)$ (which belongs to generative models in Chapter 4).

A distribution belongs to the **exponential family** if its density or mass function can be written as:

$$
p(y;\eta)=b(y)\exp\bigl(\eta^T T(y)-a(\eta)\bigr)=\frac{b(y)e^{\eta^T T(y)}}{e^{a(\eta)}}
$$

- **$b(y)$ (base measure):** the default "baseline shape" at $\eta=0$, fixing the support of $y$ and intrinsic combinatorics; independent of $\eta$, so it drops out during optimization.
- **$T(y)$ (sufficient statistic):** the controllable degrees of freedom (e.g., fixed-variance Gaussian has $T(y)=y$ for shifting mean only, whereas full $\mathcal N(\mu,\sigma^2)$ has $T(y)=(y,y^2)^T$ controlling both mean and spread; Categorical uses one-hot $e_y$).
- **$\eta$ (natural parameter):** the unbounded **exponential-tilting knob** (matching $\eta=\theta^Tx$); increasing $\eta$ monotonically pushes probability mass toward larger $T(y)$.
- **$a(\eta)$ (log-partition function):** equals $\log Z(\eta)$ to renormalize total probability to $1$, while acting as a cumulant generator for moments (an optional dispersion parameter $\phi$ like Gaussian $\sigma^2$ scales variance without affecting the mean or MLE $\theta^*$):

$$
\nabla_\eta a(\eta)=\mathbb E[T(y);\eta],\qquad \nabla_\eta^2 a(\eta)=\operatorname{Cov}(T(y);\eta)\succeq 0
$$

- **Notable non-exponential-family distributions:** (1) parameter-dependent support such as $\operatorname{Uniform}(a,b)$; (2) heavy-tailed distributions like Cauchy, Student-$t$, or Laplace with unknown location; (3) mixture models like GMMs (which lose convexity and require EM). *(By Pitman–Koopman–Darmois, under regularity conditions only exponential families admit fixed-dimensional sufficient statistics.)*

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

## Unified MLE loss, gradient, and global convexity proof

Over a training set $\{(x^{(i)},y^{(i)})\}_{i=1}^m$ with $\eta_i=\theta^Tx^{(i)}$, dropping $\log b(y^{(i)})$ and negating yields the **master NLL loss** for the entire GLM family (plugging in each $a(\eta)$ recovers MSE, BCE, Softmax CE, and Poisson NLL):

$$
J_{\text{GLM}}(\theta)=\sum_{i=1}^m\Bigl[a(\theta^Tx^{(i)})-(\theta^Tx^{(i)})^TT(y^{(i)})\Bigr]
$$

Differentiating twice with respect to the **parameter vector $\theta$** (for $T(y)=y$):

$$
\boxed{\nabla_\theta J_{\text{GLM}}(\theta)=\sum_{i=1}^m\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)x^{(i)},\qquad
H(\theta)=\nabla_\theta^2 J_{\text{GLM}}(\theta)=\sum_{i=1}^m a''(\eta_i)\,x^{(i)}x^{(i)T}}
$$

For any nonzero $v\in\mathbb R^d$, $v^TH(\theta)v=\sum_{i=1}^m\underbrace{a''(\eta_i)}_{\text{variance}\ge 0}(x^{(i)T}v)^2\ge 0$, so **$H(\theta)\succeq 0$ everywhere**—proving global convexity (a single upward bowl with no spurious local minima).

## Core insights

- **Why sigmoid and softmax are canonical, not ad hoc:** choosing a Bernoulli or Categorical noise model and setting $\eta=\theta^Tx$ mathematically forces the response function to be the sigmoid or softmax.
- **How distribution choice ripples through the model:** swapping the exponential family (changing $a(\eta)$) simultaneously fixes both the output activation $h_\theta=\nabla_\eta a$ and loss $J_{\text{GLM}}$, while preserving global convexity and the unified error-times-input gradient for free.
- **Modern DL / LLM view:** deep neural networks are simply "learned nonlinear feature extractors $\phi_\theta(x)$ topped with a **final GLM head**" (MSE for regression, Sigmoid+BCE for multi-label/DPO, Softmax+CE for LLM vocabulary prediction).

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 3) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
