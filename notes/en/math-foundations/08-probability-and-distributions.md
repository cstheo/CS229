# Probability, Random Variables, and Multivariate Gaussians

[Learning path](README.md) · Previous: [Decompositions and conditioning](07-decompositions-and-conditioning.md) · Next: [Information theory and bounds](09-information-theory-and-bounds.md) · [中文版](../../zh/math-foundations/08-probability-and-distributions.md)

**Prerequisites:** integrals, matrices, and positive definiteness (Chapters 4–5). **Goal:** master conditioning, Bayes' rule, covariance matrices, and multivariate Gaussian identities that power nearly every chapter of CS229 from logistic regression to diffusion models and Kalman filtering.

## Conditional probability and Bayes' rule

For events $A,B$ with $P(B)>0$, the **conditional probability** of $A$ given $B$ is $P(A\mid B)=\frac{P(A\cap B)}{P(B)}$. Rearranging yields the **chain rule of probability**:

$$
P(x_1,\dots,x_T)=P(x_1)\,P(x_2\mid x_1)\cdots P(x_T\mid x_1,\dots,x_{T-1}),
$$

which is the exact factorization behind autoregressive language models. Combining $P(A,B)=P(A\mid B)P(B)=P(B\mid A)P(A)$ gives **Bayes' rule**:

$$
\boxed{P(y\mid x)=\frac{P(x\mid y)\,P(y)}{P(x)},\qquad P(x)=\sum_{y'}P(x\mid y')P(y').}
$$

- **Independence:** $P(A,B)=P(A)P(B)$, equivalently $P(A\mid B)=P(A)$.
- **Conditional independence given $Y$:** $P(X_1,X_2\mid Y)=P(X_1\mid Y)P(X_2\mid Y)$. Unconditional independence neither implies nor follows from conditional independence (e.g., Naive Bayes assumes features are conditionally independent given the class label $y$, even though features correlate overall).

## Expectation, variance, and covariance

For a random variable $X$ with probability mass function (PMF) $p(x)$ or density (PDF) $p(x)$:

$$
\mathbb E[g(X)]=\sum_x g(x)p(x)\quad\text{or}\quad \int g(x)p(x)\,dx.
$$

Two identities are used constantly:

1. **Linearity of expectation:** $\mathbb E[aX+bY]=a\mathbb E[X]+b\mathbb E[Y]$ — holds **even when $X$ and $Y$ are dependent**.
2. **Law of total expectation (tower property):** $\mathbb E[X]=\mathbb E_Y\!\bigl[\mathbb E[X\mid Y]\bigr]$. *(Used in CS229 Chapter 21 to prove that subtracting a state baseline $B(s_t)$ keeps REINFORCE strictly unbiased.)*

For a random vector $X\in\mathbb R^d$ with mean $\mu=\mathbb E[X]$, its **covariance matrix** is:

$$
\Sigma=\operatorname{Cov}(X)=\mathbb E\bigl[(X-\mu)(X-\mu)^T\bigr]=\mathbb E[XX^T]-\mu\mu^T.
$$

For every $v\in\mathbb R^d$, $v^T\Sigma v=\mathbb E\bigl[(v^T(X-\mu))^2\bigr]=\operatorname{Var}(v^TX)\ge 0$, so **every covariance matrix is symmetric and positive semidefinite** ($\Sigma\succeq 0$). Under an affine transformation $Y=AX+b$, $\mathbb E[Y]=A\mu+b$ and $\operatorname{Cov}(Y)=A\Sigma A^T$.

## Core distributions in CS229

| Distribution | Support | Mean / Variance | Where it appears in CS229 |
| --- | --- | --- | --- |
| **Bernoulli($\phi$)** | $\{0,1\}$ | $\phi$, $\phi(1-\phi)$ | Binary logistic regression, GDA class prior |
| **Categorical($\phi_1,\dots,\phi_K$)** | $\{1,\dots,K\}$ | $\phi_k$ per class | Softmax, GMM latent cluster, LLM next-token distribution |
| **Poisson($\lambda$)** | $\{0,1,2,\dots\}$ | $\lambda$, $\lambda$ | GLM for count data (Ch. 3) |
| **Gaussian $\mathcal N(\mu,\sigma^2)$** | $\mathbb R$ | $\mu$, $\sigma^2$ | Least squares noise, L2 prior, VAE, Diffusion |

## The multivariate Gaussian and CS229 Appendix A identities

For $\mu\in\mathbb R^d$ and symmetric positive definite $\Sigma\succ 0$, the multivariate Gaussian density is:

$$
\mathcal N(x;\mu,\Sigma)=\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\!\left(-\frac12(x-\mu)^T\Sigma^{-1}(x-\mu)\right).
$$

Three Gaussian closure properties carry the heavy derivations in CS229:

1. **Linear combinations stay Gaussian (CS229 Lemma A.1.1):** if $\varepsilon_1,\dots,\varepsilon_t\overset{\text{i.i.d.}}{\sim}\mathcal N(0,I)$, then $\sum_{s=1}^t a_s\varepsilon_s\sim\mathcal N\!\bigl(0,(\sum_{s=1}^t a_s^2)I\bigr)$. *(This directly yields the closed-form forward diffusion jump $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\hat\varepsilon_t$.)*
2. **Conditioning a joint Gaussian (CS229 Lemma A.1.2):** if
$$
\begin{bmatrix}A\\B\end{bmatrix}\sim\mathcal N\!\left(\begin{bmatrix}\mu_A\\\mu_B\end{bmatrix},\begin{bmatrix}\Sigma_{AA}&\Sigma_{AB}\\\Sigma_{BA}&\Sigma_{BB}\end{bmatrix}\right),
$$
then conditioning on $B=b$ shifts the mean linearly and **reduces the covariance** by the Schur complement:
$$
\boxed{A\mid B=b\;\sim\;\mathcal N\!\Bigl(\mu_A+\Sigma_{AB}\Sigma_{BB}^{-1}(b-\mu_B),\;\Sigma_{AA}-\Sigma_{AB}\Sigma_{BB}^{-1}\Sigma_{BA}\Bigr).}
$$
3. **Zero covariance $\iff$ independence (jointly Gaussian only):** for arbitrary random variables, zero covariance does *not* imply independence (e.g., $X\sim\mathcal N(0,1)$ and $Y=X^2$ have $\operatorname{Cov}(X,Y)=0$ yet are deterministically dependent). For **jointly Gaussian** variables, $\Sigma_{AB}=0$ is strictly equivalent to independence.

![Left: slicing a correlated 2D Gaussian at x1=1.4 yields a conditional Gaussian with shifted mean and smaller variance. Right: Bayes' rule multiplies prior and likelihood to shrink the MLE estimate toward the prior (MAP).](../../figures/math-probability-gaussian.png)

*Original illustration.*

## Going deeper: MLE vs. MAP estimation

Given i.i.d. data $D=\{x^{(1)},\dots,x^{(n)}\}$:

- **Maximum Likelihood (MLE):** $\hat\theta_{\mathrm{MLE}}=\arg\max_\theta \sum_{i=1}^n \log p(x^{(i)};\theta)$ treats $\theta$ as an unknown constant.
- **Maximum A Posteriori (MAP):** puts a prior $p(\theta)$ on parameters and maximizes the log posterior:
$$
\hat\theta_{\mathrm{MAP}}=\arg\max_\theta\left(\sum_{i=1}^n \log p(x^{(i)}\mid\theta)+\log p(\theta)\right).
$$
With a Gaussian prior $\theta\sim\mathcal N(0,\tau^2 I)$, $-\log p(\theta)=\frac{1}{2\tau^2}\|\theta\|_2^2+\text{const}$, recovering **$\ell_2$ regularization (weight decay)** exactly.

**CS229 connection:** Bayes' rule drives GDA and Naive Bayes ([Lesson 04](../04-generative-learning-algorithms.md)); Gaussian conditioning drives exact reverse posteriors in [Diffusion Models](../11-diffusion-models.md) and the Kalman filter in [Control](../15-mdps-value-iteration-and-control.md); MAP explains [Regularization](../08-generalization-and-regularization.md).

## Practice

1. Let $X\sim\mathcal N(0,1)$ and $Y=2X+3$. Find $\mathbb E[Y]$ and $\operatorname{Var}(Y)$.
2. If $\varepsilon_1,\varepsilon_2\overset{\text{i.i.d.}}{\sim}\mathcal N(0,1)$, what is the distribution of $0.6\varepsilon_1+0.8\varepsilon_2$?
3. Suppose $(A,B)^T\sim\mathcal N\bigl(0,\begin{bmatrix}1&0.5\\0.5&1\end{bmatrix}\bigr)$. Find the conditional mean and variance of $A\mid B=2$.
4. Why does $\operatorname{Cov}(X,Y)=0$ not imply $X$ and $Y$ are independent in general? Give a one-line counterexample.

### Answers

1. $\mathbb E[Y]=3$; $\operatorname{Var}(Y)=2^2\operatorname{Var}(X)=4$.
2. $\mathcal N(0, 0.6^2+0.8^2)=\mathcal N(0,1)$ — a standard normal!
3. Mean $0+0.5(1)^{-1}(2-0)=1$; variance $1-0.5^2/1=0.75$ (strictly smaller than marginal variance $1$).
4. Let $X\sim\mathcal N(0,1)$ and $Y=X^2$. Then $\operatorname{Cov}(X,Y)=\mathbb E[X^3]-\mathbb E[X]\mathbb E[X^2]=0$, yet $Y$ is completely determined by $X$.

**Further study:** [CS229 Probability Review](https://cs229.stanford.edu/section/cs229-prob.pdf), [CS229 Appendix A (`notes.pdf`, p. 266)](https://cs229.stanford.edu/main_notes.pdf#page=267).
