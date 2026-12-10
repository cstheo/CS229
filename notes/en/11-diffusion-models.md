# Diffusion Models

**CS229 Spring 2026 · Part V (Generative & Foundation Models)** · [中文版](../zh/11-diffusion-models.md)  
[Recording: Lecture 11](https://www.youtube.com/watch?v=dqUMCzWjZSI) · [Stanford notes: Chapter 14](https://cs229.stanford.edu/main_notes.pdf#page=181)

Review first: [Clustering, EM, and VAE](09-clustering-em-and-vae.md).

> **Main idea:** Instead of mapping noise to complex data in one hard jump, diffusion models define a fixed forward Markov chain that slowly destroys data into Gaussian noise, and train a neural network to invert tiny denoising steps—which turns maximizing a deep variational ELBO into simple noise prediction.

## The forward noising process

Starting from clean data $x_0\sim p_{\mathrm{data}}$, a fixed Markov chain $q$ adds small Gaussian noise over $t=1,\dots,T$ using variance schedule $\beta_t\in(0,1)$ and $\alpha_t=1-\beta_t$:

$$
q(x_t\mid x_{t-1})=\mathcal N\bigl(x_t;\,\sqrt{1-\beta_t}\,x_{t-1},\,\beta_t I\bigr)
\quad\Longleftrightarrow\quad
x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{\beta_t}\,\varepsilon_t,\;\varepsilon_t\sim\mathcal N(0,I)
$$

Because linear combinations of independent Gaussians stay Gaussian, we can jump **directly from $x_0$ to any timestep $t$ in closed form** using $\bar\alpha_t=\prod_{s=1}^t\alpha_s$:

$$
\boxed{x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\hat\varepsilon_t,\qquad \hat\varepsilon_t\sim\mathcal N(0,I)}
$$

- The forward process has **no learnable parameters**.
- As $t\to T$, $\bar\alpha_T\to 0$, so $q(x_T\mid x_0)\to\mathcal N(0,I)$ (pure isotropic Gaussian noise) while $\operatorname{Cov}(x_t)$ stays normalized throughout.

![Left: forward signal decay and noise growth schedules across diffusion timesteps. Right: bimodal data density smoothing into a standard Gaussian, with reverse generation following the score.](../figures/diffusion-process.png)

*Original illustration.*

## Reverse denoising and ELBO derivation

To generate a new sample, start from $x_T\sim\mathcal N(0,I)$ and run a learned reverse Markov chain $p_\theta(x_{0:T})=p_\theta(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t)$ where each step is Gaussian:

$$
p_\theta(x_{t-1}\mid x_t)=\mathcal N\bigl(x_{t-1};\,\mu_\theta(x_t,t),\,\sigma_t^2 I\bigr)
$$

Maximizing $\log p_\theta(x_0)$ via the **ELBO** (with latent path $z=x_{1:T}$ and $Q=q(x_{1:T}\mid x_0)$) decomposes by the chain rule of KL divergence into per-step denoising terms:

$$
\log p_\theta(x_0)\ge -L_0-\sum_{t=2}^T \underbrace{\mathbb E_q\!\left[D_{\mathrm{KL}}\bigl(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\bigr)\right]}_{L_{t-1}}
$$

Conditioned on $x_0$, the true reverse posterior $q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t(x_t,x_0),\tilde\beta_t I)$ is tractable and Gaussian! Setting $\sigma_t^2=\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$, the KL between equal-covariance Gaussians reduces to squared distance between means $\frac{1}{2\tilde\beta_t}\|\tilde\mu_t-\mu_\theta\|_2^2$.

### Noise-prediction simplification (DDPM)
Expressing $x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\hat\varepsilon_t)/\sqrt{\bar\alpha_t}$ rewrites the posterior mean solely in terms of $x_t$ and the added noise $\hat\varepsilon_t$:

$$
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\!\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\right)
$$

Dropping the timestep weighting factors produces the remarkably simple **DDPM training objective**:

$$
\boxed{L_t(\theta)=\bigl\|\varepsilon-\varepsilon_\theta\bigl(\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,\,t\bigr)\bigr\|_2^2}
$$

- **Train:** pick random $x_0$, random $t\in\{1,\dots,T\}$, random $\varepsilon\sim\mathcal N(0,I)$, form $x_t$, take a gradient step on $\|\varepsilon-\varepsilon_\theta(x_t,t)\|_2^2$.
- **Sample:** draw $x_T\sim\mathcal N(0,I)$; for $t=T,\dots,1$, predict $\varepsilon_\theta(x_t,t)$, compute $\mu_\theta$, and sample $x_{t-1}=\mu_\theta+\sigma_t\xi$ ($\xi=0$ at $t=1$).

## Continuous-time SDE and score view

In continuous time, the forward process is a stochastic differential equation $dX_t=f(X_t,t)\,dt+g(t)\,dW_t$. By **Anderson's reverse-time diffusion theorem (1982)**, the reverse process $Y_\tau=X_{T-\tau}$ is also a diffusion process:

$$
dY_\tau=\bigl[-f(Y_\tau,T-\tau)+g(T-\tau)^2\nabla_x\log p_{T-\tau}(Y_\tau)\bigr]d\tau+g(T-\tau)\,d\bar W_\tau
$$

This reveals **why Gaussian reverse kernels work** for small steps $h$: locally, Bayes' rule + first-order Taylor expansion of $\log p_t$ is Gaussian, and predicting the noise $\varepsilon_\theta(x_t,t)$ is proportional to estimating the **score function** $\nabla_x\log p_t(x_t)$ (the uphill direction toward higher data density).

## Core insights

- **Generation = iterative denoising:** decomposing an intractable global density into $T$ tiny local Gaussian transitions yields far more stable training than adversarial (GAN) objectives.
- **Train-fast, sample-slow tradeoff:** closed-form $q(x_t\mid x_0)$ lets training sample any timestep $t$ in parallel, whereas inference requires sequential denoising passes ($T$ neural-net evaluations, mitigated in practice by ODE solvers/distillation).
- **Beyond images:** the same diffusion backbone powers video generation (DiT), robotic vision-language-action (VLA) policies, and emerging discrete/masked diffusion language models.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 14) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
