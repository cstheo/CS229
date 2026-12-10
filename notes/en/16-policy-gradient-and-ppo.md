# Policy Gradient Methods: REINFORCE and PPO

**CS229 Spring 2026 · Part VI (Reinforcement Learning & Control)** · [中文版](../zh/16-policy-gradient-and-ppo.md)  
[Recording: Lecture 16](https://www.youtube.com/watch?v=hHC-SF3utxg) · [Stanford notes: Chapter 21](https://cs229.stanford.edu/main_notes.pdf#page=259)

Review first: [MDPs, value iteration, and control](15-mdps-value-iteration-and-control.md), [Clustering, EM, and VAE](09-clustering-em-and-vae.md).

> **Main idea:** Policy gradient methods optimize a stochastic policy $\pi_\theta(a\mid s)$ directly by gradient ascent without needing a dynamics model—using the log-derivative trick to differentiate through unknown environments, baselines to tame variance, and PPO's clipped importance ratio to safely reuse rollouts.

## REINFORCE and the log-derivative trick

Consider a finite-horizon trajectory $\tau=(s_0,a_0,\dots,s_{T-1},a_{T-1},s_T)$ sampled under randomized policy $\pi_\theta(a\mid s)$, with total discounted payoff $f(\tau)=\sum_{t=0}^{T-1}\gamma^t R(s_t,a_t)$. We maximize $\eta(\theta)=\mathbb E_{\tau\sim P_\theta}[f(\tau)]$.

Unlike VAEs (where we could differentiate through the decoder via reparameterization), here $R$ and environment transitions $P_{sa}$ are **black boxes**. Using the identity $\nabla_\theta P_\theta(\tau)=P_\theta(\tau)\nabla_\theta\log P_\theta(\tau)$:

$$
\nabla_\theta\eta(\theta)
=\mathbb E_{\tau\sim P_\theta}\bigl[\nabla_\theta\log P_\theta(\tau)\cdot f(\tau)\bigr]
$$

Because $P_\theta(\tau)=\mu(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)P_{s_t a_t}(s_{t+1})$, the unknown initial distribution $\mu(s_0)$ and transitions $P_{s_t a_t}$ **do not depend on $\theta$ and vanish upon differentiation**:

$$
\nabla_\theta\log P_\theta(\tau)=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)
$$

## Causality (reward-to-go) and baselines

A fundamental score-function identity states that $\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}[\nabla_\theta\log\pi_\theta(a_t\mid s_t)]=0$. This yields two huge variance-reduction upgrades **without adding any bias**:

1. **Reward-to-go ($R_{\ge t}$):** action $a_t$ cannot influence past rewards ($j<t$), whose cross-terms have zero expectation—so weight $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ only by future discounted rewards $R_{\ge t}=\sum_{j=t}^{T-1}\gamma^{j-t}R(s_j,a_j)$.
2. **State-dependent baseline $B(s_t)$:** subtracting any function of $s_t$ alone keeps the expected gradient identical while dramatically shrinking variance (e.g., if rewards are $1000\pm 2$, subtracting $1000$ cuts gradient variance by ~500×!):

$$
\boxed{\nabla_\theta\eta(\theta)=\sum_{t=0}^{T-1}\mathbb E_{\tau\sim P_\theta}\!\Bigl[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\cdot\gamma^t\bigl(R_{\ge t}-B(s_t)\bigr)\Bigr]}
$$

A near-optimal baseline is the value function $V^{\pi_\theta}(s_t)$, fitted by least squares $\min_B\sum_{\tau,t}(R_{\ge t}-B(s_t))^2$. The quantity $\hat A_t=R_{\ge t}-B(s_t)$ is the **advantage estimate** (often smoothed in practice via GAE).

## Proximal Policy Optimization (PPO)

Vanilla REINFORCE is strictly **on-policy**: every gradient step invalidates the sampled trajectories, wasting expensive rollouts. To reuse trajectories gathered under an older policy $\pi_{\theta_{\mathrm{old}}}$ for multiple gradient steps, apply **importance sampling** with likelihood ratio $r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}$.

However, an unclipped surrogate $r_t(\theta)\hat A_t$ can push $\pi_\theta$ recklessly far from $\pi_{\theta_{\mathrm{old}}}$ where the local state-distribution approximation breaks down. **PPO** caps the incentive via a **clipped surrogate objective** (typically paired with a KL penalty):

$$
\boxed{
C_t(\theta)=\min\!\Bigl(r_t(\theta)\hat A_t,\;\operatorname{clip}_{[1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}}]}\bigl(r_t(\theta)\bigr)\hat A_t\Bigr),\qquad
J_{\mathrm{PPO}}(\theta)=-\sum_{t=0}^{T-1}\mathbb E_{s_t,a_t\sim\pi_{\theta_{\mathrm{old}}}}[C_t(\theta)]
}
$$

- **When $\hat A_t>0$ (better-than-baseline action):** once $r_t(\theta)>1+\varepsilon_{\mathrm{clip}}$, the gain is capped—stopping the optimizer from over-boosting the action.
- **When $\hat A_t<0$ (worse-than-baseline action):** once $r_t(\theta)<1-\varepsilon_{\mathrm{clip}}$, further suppression gives zero extra reward—preventing policy collapse.

![Left: PPO clipped surrogate for positive advantage caps upward probability ratio at 1+epsilon. Right: for negative advantage, clipping at 1-epsilon prevents excessive probability collapse.](../figures/policy-gradient-ppo.png)

*Original illustration.*

## Core insights

- **Score-function gradient = reward-weighted MLE:** REINFORCE literally runs weighted maximum likelihood on sampled trajectories—boosting actions with positive advantage and suppressing actions with negative advantage.
- **Variance is the enemy of policy gradients:** reward-to-go, value baselines (or group baselines in [GRPO](14-reasoning-in-llms.md)), and advantage normalization exist solely to stabilize noisy Monte Carlo gradients.
- **Why PPO underpins modern LLM post-training:** generating long rollouts is the dominant cost in RLHF and [RLVR](14-reasoning-in-llms.md); PPO's clipped importance ratio lets systems run multiple safe mini-batch gradient updates per rollout batch without unstable trust-region Hessians (TRPO).

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 21) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
