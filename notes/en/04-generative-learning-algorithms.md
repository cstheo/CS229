# Generative Learning Algorithms: GDA and Naive Bayes

**CS229 Spring 2026 · Part I (Supervised Learning)** · [中文版](../zh/04-generative-learning-algorithms.md)  
[Recording: Lecture 5](https://www.youtube.com/watch?v=zRdE8A4UZes) · [Stanford notes: Chapter 4](https://cs229.stanford.edu/main_notes.pdf#page=36)

Review first: [Generalized linear models](03-generalized-linear-models.md).

> **Main idea:** Instead of learning the decision boundary $p(y\mid x)$ directly, generative models learn how each class generates its inputs $p(x\mid y)$ and class prior $p(y)$, then invert via Bayes' rule—trading stronger distributional assumptions for higher sample efficiency.

## Discriminative vs. generative models

- **Discriminative algorithms** (GLMs, logistic regression, neural nets) model the $x\to y$ conditional $p(y\mid x)$ directly without assuming a distribution over $x$.
- **Generative algorithms** follow the causal direction $y\to x$—modeling the class prior $p(y)$ and class-conditional input blueprint $p(x\mid y)$—then invert via **Bayes' rule** (from the two factorizations $p(x,y)=p(x\mid y)p(y)=p(y\mid x)p(x)$):

$$
p(y\mid x)=\frac{p(x\mid y)p(y)}{p(x)},\qquad \hat y=\arg\max_y\; p(x\mid y)p(y)
$$

For a fixed test point $x$, $p(x)$ is the same positive constant across all candidate classes $y$ and drops out of $\arg\max_y$. In code, compute $\hat y=\arg\max_y[\log p(x\mid y)+\log p(y)]$ to prevent floating-point underflow.

![Left: GDA models each class as a multivariate Gaussian with shared covariance, yielding a linear Bayes boundary. Right: conceptual comparison of discriminative and generative paradigms.](../figures/generative-gda.png)

*Synthetic data; original illustration.*

## Gaussian Discriminant Analysis (GDA)

For continuous inputs $x\in\mathbb R^d$ and binary labels $y\in\{0,1\}$, GDA imposes **three strong assumptions**:

$$
y\sim\operatorname{Bernoulli}(\phi),\qquad
x\mid y=0\sim\mathcal N(\mu_0,\Sigma),\qquad
x\mid y=1\sim\mathcal N(\mu_1,\Sigma)
$$

Taking the log of the i.i.d. joint likelihood gives $\ell(\phi,\mu_0,\mu_1,\Sigma)=\sum_{i=1}^n \log\bigl[p(x^{(i)}\mid y^{(i)};\mu_0,\mu_1,\Sigma)\,p(y^{(i)};\phi)\bigr]$, whose parameters decouple into single-pass closed-form MLEs:

$$
\boxed{
\phi=\frac1n\sum_{i=1}^n\mathbb 1\{y^{(i)}=1\},\quad
\mu_k=\frac{\sum_i\mathbb 1\{y^{(i)}=k\}x^{(i)}}{\sum_i\mathbb 1\{y^{(i)}=k\}},\quad
\Sigma=\frac1n\sum_{i=1}^n\bigl(x^{(i)}-\mu_{y^{(i)}}\bigr)\bigl(x^{(i)}-\mu_{y^{(i)}}\bigr)^T
}
$$

- **Intuition for pooled covariance $\Sigma$:** subtracting each sample's *own* class center $\mu_{y^{(i)}}$ shifts both Gaussian clouds to the origin to measure pure **within-class spread** (subtracting the global mean $\bar\mu$ would erroneously mix in between-class separation). Pooling across both classes doubles the effective sample size for estimating $\Sigma$, and the induced boundary weight $\theta=\Sigma^{-1}(\mu_1-\mu_0)$ automatically whitens noisy directions (LDA).

### Why GDA induces Sigmoid, and joint vs. conditional likelihood

- **Three ingredients behind GDA $\Rightarrow$ Sigmoid:** (1) any binary Bayes ratio $\frac{A}{A+B}=\frac{1}{1+e^{-z}}$ ($z=\log\frac{A}{B}$) supplies the sigmoid shell; (2) Gaussian belongs to the exponential family so $\log$ strips $\exp$; (3) **shared $\Sigma$** cancels the normalization constants and exact quadratic terms $-\frac12 x^T\Sigma^{-1}x+\frac12 x^T\Sigma^{-1}x=0$, leaving a purely linear $z=(\mu_1-\mu_0)^T\Sigma^{-1}x+\theta_0$.
- **Strict subset hierarchy (GDA $\subset$ Logistic):** logistic regression makes only **one weak assumption** (linear log-odds). GDA's three strong assumptions imply logistic regression, but not vice versa—Poisson, Exponential, and other non-Gaussian class conditionals also induce a sigmoid posterior.
- **Joint vs. conditional log-likelihood (one-line root cause):**
  $$\underbrace{\sum_{i=1}^n\log p(x^{(i)},y^{(i)})}_{\text{GDA: joint log-likelihood}} = \underbrace{\sum_{i=1}^n\log p(y^{(i)}\mid x^{(i)})}_{\text{Logistic: conditional log-likelihood}} + \underbrace{\sum_{i=1}^n\log p(x^{(i)})}_{\text{extra term: fits input shape}}.$$
  When Gaussianity holds and data is scarce, the extra $\sum\log p(x^{(i)})$ term extracts geometric signal from $x$ to boost efficiency; when $x$ is skewed, multimodal, or contains outliers, forcing $p(x)$ to look Gaussian drags $\mu,\Sigma$ and hurts the classification boundary.

| Aspect | GDA (Generative) | Logistic Regression (Discriminative GLM) |
| --- | --- | --- |
| Modeling assumption | 3 strong assumptions (Bernoulli + Gaussian + shared $\Sigma$) | 1 weak assumption (linear log-odds only) |
| If Gaussian holds & small $n$ | Higher asymptotic efficiency; needs **fewer samples** | Slightly slower statistical efficiency |
| If non-Gaussian / skewed | Fitting $p(x)$ biases the boundary | **More robust** across non-Gaussian inputs |

*(If each class has its own covariance $\Sigma_0\ne\Sigma_1$, quadratic terms remain and the boundary becomes quadratic—Quadratic Discriminant Analysis, QDA.)*

## Naive Bayes and Laplace smoothing

For high-dimensional discrete features (e.g., text with vocabulary size $V$), modeling the full joint $p(x_1,\dots,x_d\mid y)$ requires $O(2^d)$ parameters. **Naive Bayes** imposes **conditional independence given the class label $y$** (distinct from unconditional independence):

$$
p(x_1,\dots,x_d\mid y)=\prod_{j=1}^d p(x_j\mid y)
$$

- **What conditional independence buys (and costs):** (1) collapses parameters from $O(2^d)$ to $O(d)$; (2) decouples the joint log-likelihood into single-pass closed-form counting with trivial streaming updates; (3) still produces a **linear decision boundary** in log-count space ($w_k=\log\frac{\phi_{k\mid 1}}{\phi_{k\mid 0}}$); (4) double-counts correlated features (e.g., synonyms), producing overconfident probabilities while still preserving strong $\arg\max_y$ accuracy.
- **Bernoulli vs. Multinomial event model:** for text classification, the multinomial model represents a document as a sequence of word indices from vocabulary $\{1,\dots,V\}$ rather than a binary presence vector, capturing word frequency.
- **Laplace smoothing (zero-probability problem):** if a word never appeared in class $y$ during training, its MLE probability is $0$, zeroing the entire product $p(x\mid y)$ (or causing $0/0$). Add pseudo-counts ($+1$ numerator, $+V$ denominator for $V$-way categorical features—equivalent to MAP with a uniform Dirichlet prior):

$$
\boxed{\phi_{k\mid y=1}=\frac{\sum_{i=1}^n\sum_{j=1}^{d_i}\mathbb 1\{x_j^{(i)}=k \land y^{(i)}=1\}+1}{\sum_{i=1}^n \mathbb 1\{y^{(i)}=1\}d_i+V}}
$$

## Core insights

- **Statistical vs. robustness tradeoff:** stronger modeling assumptions (GDA, Naive Bayes) buy sample efficiency when true and pay bias when misspecified; discriminative models win in large-data regimes.
- **Why Naive Bayes still works despite false independence:** accurate classification only needs the **argmax** of $p(y\mid x)$ to preserve ordering, not exact calibrated joint probabilities.
- **Closed-form counting:** both GDA and Naive Bayes train in a single linear pass over the dataset (sufficient statistics), making them fast, strong baselines.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 4) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
