# Generative Learning Algorithms: GDA and Naive Bayes

**CS229 Spring 2026 · Part I (Supervised Learning)** · [中文版](../zh/04-generative-learning-algorithms.md)  
[Recording: Lecture 5](https://www.youtube.com/watch?v=zRdE8A4UZes) · [Stanford notes: Chapter 4](https://cs229.stanford.edu/main_notes.pdf#page=36)

Review first: [Generalized linear models](03-generalized-linear-models.md).

> **Main idea:** Instead of learning the decision boundary $p(y\mid x)$ directly, generative models learn how each class generates its inputs $p(x\mid y)$ and class prior $p(y)$, then invert via Bayes' rule—trading stronger distributional assumptions for higher sample efficiency.

## Discriminative vs. generative models

- **Discriminative algorithms** (logistic regression, neural nets) model $p(y\mid x)$ or a direct mapping $x\mapsto y$.
- **Generative algorithms** model the class-conditional density $p(x\mid y)$ and prior $p(y)$, predicting via Bayes' rule:

$$
p(y\mid x)=\frac{p(x\mid y)p(y)}{p(x)},\qquad \hat y=\arg\max_y\; p(x\mid y)p(y)
$$

The denominator $p(x)=\sum_{y'} p(x\mid y')p(y')$ does not depend on $y$ and can be dropped when picking $\arg\max_y$.

![Left: GDA models each class as a multivariate Gaussian with shared covariance, yielding a linear Bayes boundary. Right: conceptual comparison of discriminative and generative paradigms.](../figures/generative-gda.png)

*Synthetic data; original illustration.*

## Gaussian Discriminant Analysis (GDA)

For continuous inputs $x\in\mathbb R^d$ and binary labels $y\in\{0,1\}$, GDA assumes:

$$
y\sim\operatorname{Bernoulli}(\phi),\qquad
x\mid y=0\sim\mathcal N(\mu_0,\Sigma),\qquad
x\mid y=1\sim\mathcal N(\mu_1,\Sigma)
$$

Maximizing the **joint** log-likelihood $\ell(\phi,\mu_0,\mu_1,\Sigma)=\sum_{i=1}^n \log p(x^{(i)}\mid y^{(i)})\,p(y^{(i)})$ yields closed-form MLEs (no iterative gradient descent needed):

$$
\boxed{
\phi=\frac1n\sum_{i=1}^n\mathbb 1\{y^{(i)}=1\},\quad
\mu_k=\frac{\sum_i\mathbb 1\{y^{(i)}=k\}x^{(i)}}{\sum_i\mathbb 1\{y^{(i)}=k\}},\quad
\Sigma=\frac1n\sum_{i=1}^n\bigl(x^{(i)}-\mu_{y^{(i)}}\bigr)\bigl(x^{(i)}-\mu_{y^{(i)}}\bigr)^T
}
$$

### GDA vs. logistic regression

When both classes share the same covariance $\Sigma$, the quadratic $x^T\Sigma^{-1}x$ terms cancel in $\log\frac{p(y=1\mid x)}{p(y=0\mid x)}$, so $p(y=1\mid x)$ is **strictly a logistic function** $\sigma(\theta^T x+\theta_0)$! However, the converse is false: many non-Gaussian exponential-family class conditionals (e.g., Poisson) also induce a logistic posterior.

| Aspect | GDA | Logistic Regression |
| --- | --- | --- |
| Modeling assumption | Strong ($x\mid y$ is Gaussian with shared $\Sigma$) | Weak (only assumes log-odds are linear) |
| If Gaussian holds | Asymptotically efficient; needs **fewer samples** | Slightly slower statistical efficiency |
| If non-Gaussian / skewed | Can be biased / poorly calibrated | **More robust** to distributional mismatch |

*(If each class has its own covariance $\Sigma_0\ne\Sigma_1$, the boundary becomes quadratic—Quadratic Discriminant Analysis, QDA.)*

## Naive Bayes and Laplace smoothing

For high-dimensional discrete features (e.g., text with vocabulary size $V$), modeling the full joint $p(x_1,\dots,x_d\mid y)$ requires $O(2^d)$ parameters. **Naive Bayes** imposes the conditional independence assumption given the class label:

$$
p(x_1,\dots,x_d\mid y)=\prod_{j=1}^d p(x_j\mid y)
$$

- **Bernoulli vs. Multinomial event model:** for text classification, the multinomial model represents a document as a sequence of word indices from vocabulary $\{1,\dots,V\}$ rather than a binary presence vector, capturing word frequency.
- **Laplace smoothing (zero-probability problem):** if a word never appeared in class $y$ during training, its MLE probability is $0$, making the entire product $p(x\mid y)=0$. Add pseudo-counts ($+1$ numerator, $+V$ denominator for $V$-way categorical features):

$$
\boxed{\phi_{k\mid y=1}=\frac{\sum_{i=1}^n\sum_{j=1}^{d_i}\mathbb 1\{x_j^{(i)}=k \land y^{(i)}=1\}+1}{\sum_{i=1}^n \mathbb 1\{y^{(i)}=1\}d_i+V}}
$$

## Core insights

- **Statistical vs. robustness tradeoff:** stronger modeling assumptions (GDA, Naive Bayes) buy sample efficiency when true and pay bias when misspecified; discriminative models win in large-data regimes.
- **Why Naive Bayes still works despite false independence:** accurate classification only needs the **argmax** of $p(y\mid x)$ to preserve ordering, not exact calibrated joint probabilities.
- **Closed-form counting:** both GDA and Naive Bayes train in a single linear pass over the dataset (sufficient statistics), making them fast, strong baselines.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 4) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
