# Unsupervised Learning: k-Means, EM, and Variational Autoencoders

**CS229 Spring 2026 · Part IV (Unsupervised Learning)** · [中文版](../zh/09-clustering-em-and-vae.md)  
[Recordings: Lecture 9](https://www.youtube.com/watch?v=bSmIGBCoffA) · [Lecture 10](https://www.youtube.com/watch?v=sUS-eTa0l6s) · [Stanford notes: Chapters 10–11](https://cs229.stanford.edu/main_notes.pdf#page=148)

Review first: [Generative learning algorithms](04-generative-learning-algorithms.md).

> **Main idea:** When latent variables $z$ are unobserved, log-likelihood $\log\sum_z p(x,z;\theta)$ couples parameters inside the log; EM and VAEs break this coupling by constructing and maximizing the Evidence Lower Bound (ELBO) via Jensen's inequality.

## k-Means clustering

Given unlabeled points $\{x^{(1)},\dots,x^{(n)}\}$, partition them into $k$ clusters with centroids $\mu_1,\dots,\mu_k$ by minimizing the **distortion function** $J(c,\mu)=\sum_{i=1}^n\|x^{(i)}-\mu_{c^{(i)}}\|_2^2$ via alternating coordinate descent:

1. **Assign:** $c^{(i)}\leftarrow\arg\min_j \|x^{(i)}-\mu_j\|_2^2$ (hard assignment).
2. **Update:** $\mu_j\leftarrow$ mean of all points assigned to cluster $j$.

Since $J$ is non-negative and strictly decreases (or stays flat) at every step, $k$-means always converges—but $J$ is non-convex, so run multiple random initializations (e.g., $k$-means++).

## Mixture of Gaussians and the General EM algorithm

A **Gaussian Mixture Model (GMM)** assumes each point comes from a latent cluster $z^{(i)}\sim\operatorname{Categorical}(\phi)$ and $x^{(i)}\mid z^{(i)}=j\sim\mathcal N(\mu_j,\Sigma_j)$. If $z^{(i)}$ were observed, MLE would reduce to GDA; because $z^{(i)}$ is hidden, we must maximize the marginal log-likelihood $\ell(\theta)=\sum_{i=1}^n\log\sum_{z^{(i)}}p(x^{(i)},z^{(i)};\theta)$.

### Deriving the ELBO via Jensen's inequality
For any auxiliary distribution $Q_i(z^{(i)})$ over the latent variable, concavity of $\log$ gives the **Evidence Lower Bound (ELBO)**:

$$
\boxed{
\log p(x^{(i)};\theta)
=\log\sum_{z^{(i)}} Q_i(z^{(i)})\frac{p(x^{(i)},z^{(i)};\theta)}{Q_i(z^{(i)})}
\;\ge\;
\underbrace{\sum_{z^{(i)}} Q_i(z^{(i)})\log\frac{p(x^{(i)},z^{(i)};\theta)}{Q_i(z^{(i)})}}_{\operatorname{ELBO}(x^{(i)};Q_i,\theta)}
}
$$

Equivalently, the gap between the true log-likelihood and the ELBO is exact:

$$
\log p(x;\theta)-\operatorname{ELBO}(x;Q,\theta)=D_{\mathrm{KL}}\bigl(Q(z)\,\|\,p(z\mid x;\theta)\bigr)\ge 0
$$

Equality holds **if and only if** $Q_i(z^{(i)})=p(z^{(i)}\mid x^{(i)};\theta)$ (the true posterior).

### EM as coordinate ascent on the ELBO
- **E-step (tighten the lower bound):** set $Q_i(z^{(i)}):=p(z^{(i)}\mid x^{(i)};\theta^{(t)})$ (for GMM, the soft responsibility $w_j^{(i)}=p(z^{(i)}=j\mid x^{(i)};\theta)$), making $\operatorname{ELBO}=\ell(\theta^{(t)})$.
- **M-step (maximize the lower bound):** $\theta^{(t+1)}:=\arg\max_\theta \sum_i \operatorname{ELBO}(x^{(i)};Q_i,\theta)$ (for GMM, weighted means, covariances, and mixing weights using $w_j^{(i)}$).

Because $\ell(\theta^{(t+1)})\ge \operatorname{ELBO}(Q^{(t)},\theta^{(t+1)})\ge \operatorname{ELBO}(Q^{(t)},\theta^{(t)})=\ell(\theta^{(t)})$, **EM monotonically increases the log-likelihood** at every iteration.

![Left: GMM replaces hard k-means assignments with soft Gaussian responsibilities. Right: EM alternates tightening the ELBO lower bound (E-step) and maximizing it (M-step).](../figures/clustering-em-elbo.png)

*Synthetic data; original illustration.*

## Variational inference and Variational Autoencoders (VAE)

When the true posterior $p_\theta(z\mid x)$ is intractable (e.g., $x\mid z\sim\mathcal N(g_\theta(z),\sigma^2 I)$ where $g_\theta$ is a deep decoder neural net), we cannot execute the exact E-step. Instead, **amortized variational inference** trains an **encoder** neural network $q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x)))$ to approximate the posterior and jointly maximizes the ELBO over $(\theta,\phi)$:

$$
\boxed{
\operatorname{ELBO}(x;\theta,\phi)=
\underbrace{\mathbb E_{z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{reconstruction quality}}
-\underbrace{D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\,\|\,p(z)\bigr)}_{\text{prior regularization}}
}
$$

- **Reparameterization trick:** we cannot backpropagate through random sampling $z\sim\mathcal N(\mu_\phi,\sigma_\phi^2)$ directly. Rewrite $z=\mu_\phi(x)+\sigma_\phi(x)\odot\varepsilon$ with $\varepsilon\sim\mathcal N(0,I)$ so randomness is externalized and gradients flow cleanly into $\phi$.

## Core insights

- **k-Means is hard-assignment spherical GMM:** taking $\Sigma_j=\varepsilon I$ with $\varepsilon\to 0$ turns GMM soft responsibilities $w_j^{(i)}$ into one-hot $k$-means assignments.
- **ELBO is the backbone of modern generative modeling:** the exact same $\log p(x)\ge\text{ELBO}$ identity powers EM, VAEs, and [Diffusion models](11-diffusion-models.md).
- **Reparameterization vs. score function:** VAEs differentiate *through* the sample ($z=\mu+\sigma\varepsilon$) because the decoder loss is differentiable; when the reward is a black box, RL must instead use the log-derivative trick in [REINFORCE](16-policy-gradient-and-ppo.md).

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 10–11) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
