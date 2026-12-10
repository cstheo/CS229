# Large Language Models and the Transformer Architecture

**CS229 Spring 2026 · Part V (Generative & Foundation Models)** · [中文版](../zh/13-large-language-models-and-transformers.md)  
[Recordings: Lecture 13](https://www.youtube.com/watch?v=lNTajqxxOn4) · [Lecture 14](https://www.youtube.com/watch?v=pwQ0l4hFCVI) · [Stanford notes: Chapter 17](https://cs229.stanford.edu/main_notes.pdf#page=203)

Review first: [Foundation models and representation learning](12-foundation-models-and-representation-learning.md), [Backpropagation and optimization](07-backpropagation-and-optimization.md).

> **Main idea:** An LLM models the astronomical joint distribution over text sequences via autoregressive next-token cross-entropy; the Transformer makes training parallelizable with causal self-attention, while KV caching, GQA, FlashAttention, and MoE govern its compute and memory limits at scale.

## Tokenization and autoregressive language modeling

Raw text is segmented into discrete token IDs $x=(x_1,\dots,x_T)\in V^T$ via subword tokenizers such as **Byte-Pair Encoding (BPE)** (iteratively merging frequent adjacent byte/character pairs; e.g., $|V|\sim 10^5$, Qwen3.5 uses $248{,}320$). Subwords balance short sequences (like words) with zero out-of-vocabulary failures (like bytes).

Applying the chain rule of probability decomposes $p(x_1,\dots,x_T)=\prod_{t=1}^T p(x_t\mid x_0,\dots,x_{t-1})$ (with start token $x_0=\bot$). Pretraining is exact **maximum likelihood / next-token cross-entropy** over sequence logits $u_t=f_\theta(x_0,\dots,x_{t-1})\in\mathbb R^{|V|}$:

$$
\boxed{\operatorname{loss}(x_{1:T};\theta)=\frac1T\sum_{t=1}^T -\log\operatorname{softmax}\bigl(f_\theta(x_0,\dots,x_{t-1})\bigr)_{x_t}}
$$

- **Decoding (inference-time choices):** temperature $\tau$ rescales logits $u_t/\tau$ ($\tau\to 0$ is greedy); **top-$k$** keeps the $k$ highest-probability tokens; **top-$p$ (nucleus)** keeps the smallest token set whose cumulative probability $\ge p$.

## Self-attention, causal masking, and Transformer blocks

Given row-stacked hidden states $H^{\mathrm{in}}\in\mathbb R^{T\times d}$ and projections $Q=H^{\mathrm{in}}W^Q,\;K=H^{\mathrm{in}}W^K,\;V=H^{\mathrm{in}}W^V\in\mathbb R^{T\times d_h}$, single-head masked attention computes:

$$
\boxed{H^{\mathrm{out}}=\operatorname{softmax}_{\mathrm{row}}\!\left(\frac{QK^T}{\sqrt{d_h}}+M\right)V}
$$

- **Why divide by $\sqrt{d_h}$:** if $q,k$ coordinates have $O(1)$ variance, $q\cdot k$ has variance $O(d_h)$; scaling prevents huge logits from saturating softmax gradients.
- **Causal mask $M$:** $M_{t,j}=0$ for $j\le t$ and $-\infty$ for $j>t$, letting training/prefill evaluate all $T$ positions in parallel while strictly blocking future leakage.
- **Multi-Head Attention (MHA):** run $n_h$ heads in parallel ($n_h d_h=d$), concatenate, and project via $W^O\in\mathbb R^{(n_h d_h)\times d}$.
- **Pre-Norm Transformer block (modern default with RMSNorm & SwiGLU):**

$$
r_t = h_t^\ell + \bigl[\operatorname{att}(\operatorname{LN}(h_1^\ell),\dots,\operatorname{LN}(h_T^\ell))\bigr]_t,\qquad
h_t^{\ell+1} = r_t + \operatorname{MLP}(\operatorname{LN}(r_t))
$$

*(Self-attention is permutation-equivariant, so practical models inject order via positional encodings such as RoPE.)*

![Left: causal attention mask enabling parallel prefill/training without future leakage. Right: KV-cache sharing across MHA, GQA, and MQA.](../figures/llm-transformer-kvcache.png)

*Original illustration.*

## KV cache, compute/memory walls, and modern variants

| Mechanism | What changes mathematically | Compute / Memory impact |
| --- | --- | --- |
| **KV Cache** | Cache past $K_{1:t},V_{1:t}$; decode step $t$ computes $\operatorname{softmax}(q_t K_{1:t}^T/\sqrt{d_h})V_{1:t}$ | Avoids recomputing prefix; GPU memory grows linearly $O(T d_h)$ per head/layer |
| **FlashAttention** | Streams/tiles $Q,K,V$ in fast on-chip SRAM without materializing $T\times T$ score matrix | Cuts attention training/prefill memory from $O(T^2)$ to $O(T)$ while remaining exact |
| **GQA / MQA** | $n_h$ query heads share $n_g$ key/value heads ($n_g=1$ is MQA, $n_g=n_h$ is MHA) | Cuts KV-cache capacity & decode HBM bandwidth by $n_h/n_g\times$ |
| **Sliding Window** | Mask $M_{t,j}=0$ only for $t-w+1\le j\le t$ | Bounds active KV cache to fixed window $w$ |
| **QK-Norm** | Normalize $q_t,k_j$ with RMSNorm before dot product (Qwen3, OLMo2) | Stabilizes logit scale and prevents softmax explosion |
| **MoE Layers** | Router selects top-$k$ of $m$ MLP experts: $\sum_{s\in S_t}\alpha_{t,s}E_s(h_t)$ (+ shared expert) | Decouples total parameter capacity from per-token FLOPs (e.g., DeepSeek-V3: 256 routed, top-8 active) |

## In-context learning, prompting, and SFT

- **In-Context Learning (ICL) & Zero-Shot Prompting:** adapt the model with zero gradient updates by placing instructions or $(x_{\mathrm{task}}, y_{\mathrm{task}})$ demonstrations in the prompt; ICL specifies task, label space, and output format directly in context.
- **Supervised Finetuning (SFT) & Instruction Tuning:** concatenate prompt $x^{(i)}$ and target completion $y^{(i)}$, keep the causal attention mask, and apply a **loss mask** ($m_r=0$ on prompt tokens, $m_r=1$ on answer tokens) so gradients only train the assistant response. Mixing diverse natural-language instructions teaches the model general instruction-following behavior.

## Core insights

- **Prefill vs. decode asymmetry (core AI Infra contract):** prefill/training processes all $T$ tokens via large GEMMs (**compute-bound**, $O(T^2 d)$ FLOPs); autoregressive decoding emits 1 token per step while streaming all model weights + KV cache from HBM (**memory-bandwidth-bound**).
- **Architecture co-designs with memory hierarchy:** FlashAttention targets on-chip SRAM vs. HBM; GQA/MQA/Sliding Window target HBM capacity and bandwidth; MoE trades high parameter memory footprint for sparse per-token FLOPs.
- **SFT loss mask $\ne$ attention mask:** answer tokens attend to prompt tokens via the causal mask, while the loss mask simply zeros out cross-entropy on the prompt.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 17) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
