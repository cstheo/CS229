# Reasoning in LLMs: Chain-of-Thought and RLVR

**CS229 Spring 2026 · Part V (Generative & Foundation Models)** · [中文版](../zh/14-reasoning-in-llms.md)  
[Course playlist](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw) · [Stanford notes: Chapter 18](https://cs229.stanford.edu/main_notes.pdf#page=221)

Review first: [Large language models and Transformers](13-large-language-models-and-transformers.md), [Policy gradient and PPO](16-policy-gradient-and-ppo.md).

> **Main idea:** Generating intermediate reasoning tokens (Chain-of-Thought) turns one hard prediction into a sequence of easier ones backed by extra test-time compute and working memory—and Reinforcement Learning with Verifiable Rewards (RLVR) scales this capability automatically using outcome checkers instead of expensive step-by-step labels.

## Chain-of-Thought (CoT) as test-time compute

A standard prompt asks for a direct answer $a$ from query $x$, forcing the Transformer to complete multi-step logic within a fixed number of forward layers. **Chain-of-Thought** inserts an explicit reasoning trace $z$ before the final answer $a$:

- **Why extra tokens help:** each emitted token grants another full Transformer forward pass (**more compute**) and appends partial results into the KV cache (**more scratchpad memory**) that later tokens can attend to.
- **Few-shot CoT:** demonstrate triples $(x^{(i)}, z^{(i)}, a^{(i)})$ in the prompt so the model imitates step-by-step derivation.
- **Zero-shot CoT:** append a generic trigger such as *"Let's think step by step"* when hand-writing rationales is impractical.

## Reinforcement Learning with Verifiable Rewards (RLVR)

Writing gold step-by-step traces $z$ for SFT is costly, yet in math, coding, formal proofs, and structured tasks, an **automatic verifier** (exact answer match, unit tests, proof checker) can cheaply score the final outcome $R(x,y)\in[0,1]$.

### Autoregressive generation as a finite-horizon MDP
For prompt $x\sim\mathcal D$ and completion $y=(y_1,\dots,y_T)$ (containing CoT + final answer):

- **State:** prefix $s_t=(x,y_{<t})$.
- **Action & policy:** next token $a_t=y_t\sim\pi_\theta(a_t\mid s_t)=p_\theta(y_t\mid x,y_{<t})$.
- **Deterministic transition:** $s_{t+1}=(x,y_{\le t})$; nonzero reward $R(x,y)$ arrives only at the end.

The KL-regularized RLVR objective prevents the policy from drifting too far from the base/SFT reference policy $\pi_{\mathrm{ref}}$:

$$
\boxed{J_\beta(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]-\beta\,\mathbb E_{x\sim\mathcal D}\bigl[D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x))\bigr]}
$$

Empirically (OpenAI o1, DeepSeek-R1-Zero), optimizing $J_\beta(\theta)$ creates **two new scaling axes** beyond pretraining: accuracy rises systematically with both **RL train-time compute** and **test-time thinking length**.

![Left: schematic RLVR scaling showing accuracy and average chain-of-thought length rising together over RL steps. Right: critic-free GRPO loop normalizing verifier rewards within a group of G rollouts.](../figures/reasoning-rlvr.png)

*Schematic illustration based on trends discussed in CS229 Chapter 18 (OpenAI o1 & DeepSeek-R1-Zero).*

## Token-level policy optimization: PPO, GRPO, and CISPO

Let $r_t^{(i)}(\theta)=\frac{\pi_\theta(y_t^{(i)}\mid x,y_{<t}^{(i)})}{\pi_{\theta_{\mathrm{old}}}(y_t^{(i)}\mid x,y_{<t}^{(i)})}$ be the token likelihood ratio over a group of $G$ rollouts sampled from $\pi_{\theta_{\mathrm{old}}}$.

| Algorithm | Advantage $\hat A_t^{(i)}$ | Token surrogate / key idea | Tradeoff |
| --- | --- | --- | --- |
| **Token PPO** | Learned critic $V_\phi(s_t)$ / GAE | $\min\!\bigl(r_t\hat A_t,\,\operatorname{clip}_{[1-\varepsilon,1+\varepsilon]}(r_t)\hat A_t\bigr)$ | Fine-grained credit assignment, but requires training & storing a separate value network |
| **GRPO** (DeepSeek-R1) | Group-normalized outcome: $\hat A_i=\frac{R_i-\bar R}{s_R+\varepsilon}$ | Same PPO clipping with $\hat A_t^{(i)}=\hat A_i$ across all tokens in rollout $i$ | **Critic-free** (saves massive GPU memory); compares $G$ rollouts per prompt directly |
| **CISPO** (MiniMax-M1) | Same group advantage $\hat A_i$ | $-\mathbb E_{i,t}\bigl[\operatorname{stopgrad}(\min\{r_t,\varepsilon_{\mathrm{high}}\})\,\hat A_i\log\pi_\theta(y_t^{(i)}\mid x,y_{<t}^{(i)})\bigr]$ | Clips importance weight while keeping non-zero log-prob gradient on rare/long-CoT tokens |

## Core insights

- **Outcome verification breaks the human-labeling bottleneck:** RLVR lets models self-discover longer reasoning behaviors (backtracking, verification, decomposition) without humans writing every intermediate step.
- **Why GRPO is a systems win as well as an algorithm win:** eliminating a 70B+ critic network halves RL post-training parameter & optimizer memory, shifting the bottleneck to **long-sequence rollout generation** (thousands to tens of thousands of tokens per prompt!).
- **Storage & serving implication:** long-CoT RLVR and test-time scaling dramatically amplify KV-cache length and prefix-sharing across $G$ sibling rollouts of the same prompt $x$ (shared prompt KV cache across all $G$ branches).

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 18). Spring 2026 slides require Stanford access.*
