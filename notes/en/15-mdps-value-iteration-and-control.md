# Reinforcement Learning: MDPs, Value Iteration, and Control

**CS229 Spring 2026 · Part VI (Reinforcement Learning & Control)** · [中文版](../zh/15-mdps-value-iteration-and-control.md)  
[Recording: Lecture 16](https://www.youtube.com/watch?v=hHC-SF3utxg) · [Stanford notes: Chapters 19–20](https://cs229.stanford.edu/main_notes.pdf#page=228)

Review first: [Linear regression and LMS](01-linear-regression.md), [Calculus and linear algebra prerequisites](00-math-prerequisites.md).

> **Main idea:** Sequential decision making under uncertainty is formalized by Markov Decision Processes (MDPs), where Bellman's equations turn long-horizon credit assignment into recursive one-step lookahead—and in linear-quadratic continuous control (LQR/LQG), this recursion admits exact closed-form Riccati solutions and Kalman filtering.

## Markov Decision Processes (MDPs) and Bellman equations

An MDP is a 5-tuple $(S, A, \{P_{sa}\}, \gamma, R)$: state space $S$, action space $A$, transition probabilities $P_{sa}(s')$, discount factor $\gamma\in[0,1)$, and reward $R(s)$ (or $R(s,a)$). The goal is a policy $\pi:S\to A$ maximizing expected discounted return $\mathbb E[\sum_{t=0}^\infty \gamma^t R(s_t)]$.

- **Value function $V^\pi(s)$:** expected return starting from $s$ under $\pi$. It satisfies **Bellman's consistency equation**:

$$
V^\pi(s)=R(s)+\gamma\sum_{s'\in S} P_{s\pi(s)}(s')\,V^\pi(s')
$$

- **Optimal value $V^*(s)=\max_\pi V^\pi(s)$:** satisfies **Bellman's optimality equation**, and yields the greedy optimal policy $\pi^*(s)$:

$$
\boxed{V^*(s)=R(s)+\max_{a\in A}\,\gamma\sum_{s'\in S} P_{sa}(s')\,V^*(s'),\qquad
\pi^*(s)=\arg\max_{a\in A}\sum_{s'\in S} P_{sa}(s')\,V^*(s')}
$$

![Left: MDP agent-environment loop and Bellman optimality equation alongside the continuous LQR special case. Right: geometric contraction of value iteration error at rate gamma^k.](../figures/rl-mdp-bellman.png)

*Original illustration.*

## Value iteration, policy iteration, and continuous states

| Algorithm | Core update | Properties |
| --- | --- | --- |
| **Value Iteration** | Repeatedly apply $V(s)\leftarrow R(s)+\max_a\gamma\sum_{s'}P_{sa}(s')V(s')$ | Each sweep is cheap; converges geometrically at rate $\gamma^k$ to $V^*$ |
| **Policy Iteration** | Alternate: (1) solve linear system for $V^\pi$, (2) set $\pi(s)\leftarrow\arg\max_a\sum_{s'}P_{sa}(s')V^\pi(s')$ | Fewer outer iterations, but policy evaluation solves an $|S|\times|S|$ linear system |
| **Model-based RL** | Estimate $\hat P_{sa}(s')$ from empirical transition counts, then run value/policy iteration | Sample-efficient when dynamics are easy to estimate; suffers if model is biased |
| **Fitted Value Iteration (continuous $S$)** | Approximate $V(s)\approx\theta^T\phi(s)$ by regressing onto Bellman targets $y^{(i)}=R(s^{(i)})+\gamma\max_a\mathbb E[V(s')]$ | Avoids exponential **curse of dimensionality** $O(k^d)$ of grid discretization |

## Continuous control: LQR, DDP, and LQG

When state $s_t\in\mathbb R^d$ and action $a_t\in\mathbb R^p$ are continuous over a finite horizon $t=0,\dots,T$:

### 1. Linear Quadratic Regulation (LQR)
Assume linear dynamics $s_{t+1}=A_t s_t+B_t a_t+w_t$ ($w_t\sim\mathcal N(0,\Sigma_t)$) and quadratic reward $R_t(s_t,a_t)=-s_t^T U_t s_t-a_t^T W_t a_t$ ($U_t,W_t\succ 0$). Dynamic programming backward from $t=T$ shows $V_t^*(s_t)=s_t^T\Phi_t s_t+\Psi_t$ stays **quadratic**, and the optimal action is **linear in state**:

$$
\boxed{a_t^*=L_t s_t,\qquad L_t=-(B_t^T\Phi_{t+1}B_t-W_t)^{-1}B_t^T\Phi_{t+1}A_t}
$$

*(Certainty equivalence: $\Phi_t$ and $L_t$ depend only on $(A,B,U,W)$, NOT on the noise covariance $\Sigma_t$!)*

### 2. Nonlinear dynamics: Differential Dynamic Programming (DDP)
For nonlinear dynamics $s_{t+1}=f(s_t,a_t)$, iteratively: (1) roll out a nominal trajectory $(\bar s_t,\bar a_t)$, (2) first-order Taylor-linearize $f$ around that trajectory to obtain local $(A_t,B_t)$, (3) solve the resulting LQR problem backward to get an improved control sequence, and repeat until convergence.

### 3. Partial observability: LQG and the Kalman Filter
When only noisy observations $y_t=Cs_t+v_t$ are available, **Linear Quadratic Gaussian (LQG)** separates estimation from control (**separation principle**):

1. **Forward pass (Kalman filter):** recursively maintain Gaussian belief $s_t\mid y_{1:t}\sim\mathcal N(s_{t|t},\Sigma_{t|t})$ in $O(1)$ per step via **Predict** ($s_{t+1|t}=As_{t|t}$) and **Update** ($s_{t+1|t+1}=s_{t+1|t}+K_t(y_{t+1}-Cs_{t+1|t})$ with Kalman gain $K_t$).
2. **Backward pass (LQR):** compute gains $L_t$ exactly as if the state were fully observed, then apply $a_t^*=L_t s_{t|t}$.

## Core insights

- **Bellman equations unify planning across discrete and continuous worlds:** tabular value iteration and continuous Riccati recursions (LQR) are the exact same backward dynamic-programming principle.
- **Discretization fails exponentially in dimension $d$:** function approximation ($V_\theta(s)$) or direct policy optimization (next lesson) is essential in high-dimensional control and language-model MDPs.
- **Separation principle in LQG:** optimal state estimation (Kalman filter) and optimal control (LQR) decouple cleanly—a rare analytical miracle that guides intuition for POMDPs.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 19–20) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
