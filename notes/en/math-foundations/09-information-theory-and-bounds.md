# Information Theory, Jensen's Inequality, and Concentration Bounds

[Learning path](README.md) · Previous: [Probability and distributions](08-probability-and-distributions.md) · Next: [Convex and constrained optimization](10-convex-and-constrained-optimization.md) · [中文版](../../zh/math-foundations/09-information-theory-and-bounds.md)

**Prerequisites:** probability, expectation, logarithms, and convexity (Chapters 5, 6, 8). **Goal:** understand entropy, cross-entropy, KL divergence, Jensen's inequality (ELBO), and Hoeffding's inequality—the analytical engine behind LLM loss functions, EM/VAEs, Diffusion, RLVR, and generalization theory.

## Entropy, cross-entropy, and KL divergence

Information theory quantifies uncertainty and the cost of approximating one probability distribution $P$ by another distribution $Q$ (using natural logs in nats, or $\log_2$ in bits):

- **Entropy** (intrinsic uncertainty of $P$):
$$
H(P)=\mathbb E_{x\sim P}[-\log P(x)]=-\sum_x P(x)\log P(x)\ge 0.
$$
- **Cross-entropy** (average code length when data come from $P$ but probabilities come from $Q$):
$$
H(P,Q)=\mathbb E_{x\sim P}[-\log Q(x)]=-\sum_x P(x)\log Q(x).
$$
- **Kullback–Leibler (KL) divergence** (excess surprise of using $Q$ instead of true $P$):
$$
\boxed{D_{\mathrm{KL}}(P\,\|\,Q)=\mathbb E_{x\sim P}\!\left[\log\frac{P(x)}{Q(x)}\right]=H(P,Q)-H(P).}
$$

### Three essential properties of KL divergence

1. **Gibbs' inequality (non-negativity):** $D_{\mathrm{KL}}(P\|Q)\ge 0$, with equality **if and only if** $P=Q$ almost everywhere.
2. **Asymmetry:** $D_{\mathrm{KL}}(P\|Q)\ne D_{\mathrm{KL}}(Q\|P)$ in general!
   - Minimizing **forward KL** $D_{\mathrm{KL}}(p_{\mathrm{data}}\|p_\theta)$ is **mean-seeking / mass-covering** (penalizes $p_\theta(x)=0$ anywhere $p_{\mathrm{data}}(x)>0$) and is **identical to MLE / cross-entropy minimization** because $H(p_{\mathrm{data}})$ is constant in $\theta$.
   - Minimizing **reverse KL** $D_{\mathrm{KL}}(q_\phi\|p)$ (used in variational inference and RLVR's KL penalty $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})$) is **mode-seeking** (forces $q_\phi$ to put zero mass wherever $p$ has zero mass).
3. **Equal-covariance Gaussian KL (CS229 Lemma A.1.3):** for $P=\mathcal N(m_1,\Sigma)$ and $Q=\mathcal N(m_2,\Sigma)$,
$$
D_{\mathrm{KL}}(P\,\|\,Q)=\frac12(m_1-m_2)^T\Sigma^{-1}(m_1-m_2).
$$
*(This single line turns the diffusion ELBO KL terms directly into squared noise-prediction loss!)*

## Jensen's inequality and the ELBO

A function $f$ is **convex** if every chord lies above the graph ($f''\ge 0$), and **concave** if every chord lies below ($f''\le 0$, such as $\log x$). **Jensen's inequality** extends chords to expectations:

$$
\boxed{
\text{Convex } f:\; f(\mathbb E[X])\le \mathbb E[f(X)],\qquad
\text{Concave } \log:\; \log(\mathbb E[X])\ge \mathbb E[\log X].
}
$$

When $f$ is strictly convex/concave, equality holds iff $X$ is constant almost surely.

**Proof of Gibbs' inequality in two lines:** apply Jensen to concave $\log$:
$$
-D_{\mathrm{KL}}(P\|Q)=\mathbb E_{x\sim P}\!\left[\log\frac{Q(x)}{P(x)}\right]\le\log\mathbb E_{x\sim P}\!\left[\frac{Q(x)}{P(x)}\right]=\log\sum_x Q(x)=\log 1=0.
$$

**Deriving the ELBO in two lines:** for any latent distribution $Q(z)$,
$$
\log p(x;\theta)=\log\mathbb E_{z\sim Q}\!\left[\frac{p(x,z;\theta)}{Q(z)}\right]\ge \mathbb E_{z\sim Q}\!\left[\log\frac{p(x,z;\theta)}{Q(z)}\right]=\operatorname{ELBO}(x;Q,\theta),
$$
with exact slack $\log p(x;\theta)-\operatorname{ELBO}(x;Q,\theta)=D_{\mathrm{KL}}(Q(z)\|p(z\mid x;\theta))$.

![Left: concave log lies above its chord, creating the Jensen gap (which equals the KL gap in the ELBO). Right: Hoeffding's inequality shows empirical averages concentrate exponentially fast with sample size n.](../../figures/math-jensen-kl.png)

*Original illustration.*

## Concentration inequalities and the union bound

How close is an empirical training average $\hat\mu_n=\frac1n\sum_{i=1}^n Z_i$ to its true expectation $\mu$?

- **Markov's inequality** (nonnegative $X\ge 0$, $a>0$): $P(X\ge a)\le\frac{\mathbb E[X]}{a}$.
- **Chebyshev's inequality** (uses variance): $P(|X-\mu|\ge\gamma)\le\frac{\operatorname{Var}(X)}{\gamma^2}$ — decays only as $O(1/n)$ for an average of $n$ i.i.d. samples.
- **Hoeffding's inequality** (bounded i.i.d. $Z_i\in[0,1]$, e.g., Bernoulli $0$–$1$ error indicators):
$$
\boxed{P\bigl(|\hat\mu_n-\mu|>\gamma\bigr)\le 2\exp(-2\gamma^2 n).}
$$
Tail risk drops **exponentially** in $n$, not polynomially!
- **Union bound:** for any events $A_1,\dots,A_k$ (even heavily dependent ones), $P(\bigcup_{i=1}^k A_i)\le\sum_{i=1}^k P(A_i)$.

Combining Hoeffding + the union bound over $k=|\mathcal H|$ hypotheses yields $P(\exists h\in\mathcal H:|\hat\varepsilon(h)-\varepsilon(h)|>\gamma)\le 2k e^{-2\gamma^2 n}$, giving sample complexity $n=O\!\bigl(\frac{1}{\gamma^2}\log\frac{k}{\delta}\bigr)$—only **logarithmic** in hypothesis class size!

**CS229 connection:** Cross-entropy trains logistic regression, Softmax, and [LLMs](../13-large-language-models-and-transformers.md); Jensen + KL build [EM, VAE](../09-clustering-em-and-vae.md), and [Diffusion](../11-diffusion-models.md); Hoeffding + union bound prove [Generalization](../08-generalization-and-regularization.md) bounds; reverse KL regularizes [RLVR/PPO](../14-reasoning-in-llms.md).

## Practice

1. Compute the entropy (in bits) of a fair coin $P=(0.5,0.5)$ versus a biased coin $Q=(0.9,0.1)$.
2. Compute $D_{\mathrm{KL}}(P\|Q)$ and $D_{\mathrm{KL}}(Q\|P)$ for $P=(0.5,0.5)$ and $Q=(0.9,0.1)$ (in nats). Notice they differ.
3. Let $X$ take values $1$ and $9$ with equal probability $0.5$. Check Jensen's inequality for $\log X$ and for $X^2$.
4. Using Hoeffding's inequality, how many i.i.d. Bernoulli samples $n$ suffice so $P(|\hat\mu_n-\mu|>0.1)\le 0.05$?

### Answers

1. $H(P)=1.0$ bit; $H(Q)=-0.9\log_2 0.9 - 0.1\log_2 0.1\approx 0.469$ bits (lower uncertainty).
2. $D_{\mathrm{KL}}(P\|Q)=0.5\ln(0.5/0.9)+0.5\ln(0.5/0.1)\approx 0.511$ nats; $D_{\mathrm{KL}}(Q\|P)=0.9\ln(0.9/0.5)+0.1\ln(0.1/0.5)\approx 0.368$ nats.
3. $\log(\mathbb E[X])=\log 5\approx 1.609 > \mathbb E[\log X]=\frac12(\log 1+\log 9)=\log 3\approx 1.099$; $(\mathbb E[X])^2=25 < \mathbb E[X^2]=\frac12(1+81)=41$.
4. Set $2e^{-2(0.01)n}\le 0.05 \implies n\ge \frac{1}{0.02}\ln(40)\approx 185$ samples.

**Further study:** [Cover & Thomas, Elements of Information Theory (Ch. 2)](https://web.stanford.edu/class/ee376a/), [CS229 Generalization Notes (Ch. 8)](https://cs229.stanford.edu/main_notes.pdf#page=129).
