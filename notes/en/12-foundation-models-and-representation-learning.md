# Foundation Models, LoRA, Representation Learning, and RAG

**CS229 Spring 2026 · Part V (Generative & Foundation Models)** · [中文版](../zh/12-foundation-models-and-representation-learning.md)  
[Recording: Lecture 12](https://www.youtube.com/watch?v=_kREM2UAiJ8) · [Stanford notes: Chapters 15–16](https://cs229.stanford.edu/main_notes.pdf#page=192)

Review first: [Neural networks: architecture](06-neural-networks-architecture.md).

> **Main idea:** Foundation models split ML into massive self-supervised **pretraining** and lightweight **adaptation**—letting one pretrained backbone power downstream tasks via linear probes, low-rank adapters (LoRA), contrastive embeddings, and retrieval-augmented generation (RAG).

## Pretraining and adaptation spectrum

Pretraining optimizes a self-supervised loss $L_{\mathrm{pre}}(\theta)=\frac1n\sum_{i=1}^n \ell_{\mathrm{pre}}(x^{(i)},\theta)$ over massive (mostly unlabeled) corpora to produce $\hat\theta$. Adaptation transfers $\hat\theta$ to a small downstream task dataset ($n_{\mathrm{task}}\ll n$):

| Method | What is trained | Strengths & tradeoffs |
| --- | --- | --- |
| **Linear Probing (LP)** | Freeze $\phi_{\hat\theta}$; train linear head $w$ only | Fast, preserves pretrained features; limited when task needs new features |
| **Full Finetuning (FT)** | Update both $w$ and $\theta$ (init $\theta\leftarrow\hat\theta$) | Maximum expressivity; risks **feature distortion** under OOD shift and high optimizer memory |
| **LP-FT** | Stage 1: linear probe $w$; Stage 2: full finetune | Prevents random head gradients from corrupting pretrained features early; stronger OOD generalization |
| **LoRA** | Freeze $W_0$; train low-rank $\Delta W=\frac{\alpha}{r}BA$ | Tiny adapter checkpoints ($r(d_{\mathrm{in}}+d_{\mathrm{out}})\ll d_{\mathrm{in}}d_{\mathrm{out}}$); enables multi-tenant serving |

### Low-Rank Adaptation (LoRA)
For a pretrained linear layer $h=W_0 x$ ($W_0\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$), LoRA freezes $W_0$ and learns two low-rank factors $B\in\mathbb R^{d_{\mathrm{out}}\times r}, A\in\mathbb R^{r\times d_{\mathrm{in}}}$ ($r\ll\min(d_{\mathrm{in}},d_{\mathrm{out}})$), typically initializing $B=0$ so $\Delta W=0$ at step 0:

$$
\boxed{h = W_0 x + \frac{\alpha}{r}BAx}
$$

- **Systems nuance (CS229 §15.2):** LoRA slashes gradient and optimizer-state memory for trainable weights, **not** base weight storage, activation memory, or FLOPs (forward/backward still pass through frozen $W_0$). Its biggest production win is **multi-tenant inference and training**—sharing one base model in GPU memory while hot-swapping tiny per-user adapters from CPU/GPU RAM.

![Left: LoRA freezes the base weight matrix and learns a compact rank-r branch. Right: contrastive learning aligns positive pairs on the embedding sphere, enabling geometric cosine retrieval.](../figures/foundation-lora-retrieval.png)

*Original illustration.*

## Contrastive representation learning (SimCLR)

Without labels, **contrastive learning** trains an encoder $\phi_\theta$ so two random augmentations $(\hat x^{(i)},\tilde x^{(i)})$ of the same example (**positive pair**) have large inner product, while augmentations from different examples $(\hat x^{(i)},\tilde x^{(j)})$ (**negative / random pairs**) are pushed apart. Over a mini-batch of $B$ examples:

$$
\boxed{L_{\mathrm{pre}}(\theta)=-\sum_{i=1}^B \log\frac{\exp\!\bigl(\phi_\theta(\hat x^{(i)})^T\phi_\theta(\tilde x^{(i)})\bigr)}{\exp\!\bigl(\phi_\theta(\hat x^{(i)})^T\phi_\theta(\tilde x^{(i)})\bigr)+\sum_{j\ne i}\exp\!\bigl(\phi_\theta(\hat x^{(i)})^T\phi_\theta(\tilde x^{(j)})\bigr)}}
$$

This is simply a $B$-way cross-entropy loss asking the model to identify the matching augmentation among $B-1$ distractors.

## Semantic retrieval and RAG

Normalized embeddings turn search into **geometric nearest-neighbor retrieval** via cosine similarity $s(q,d)=\phi_\theta(q)^T\phi_\theta(d)$, matching semantic intent even without exact keyword overlap.

- **Approximate Nearest Neighbor (ANN) & storage layout:** brute-force $O(Nm)$ search is too slow at scale. Systems use **HNSW** graphs, quantization, IVF, or **centroid-based ANN**—especially important when embeddings live on **object storage/NVMe**, because probing centroids first and fetching top clusters in a few large sequential reads avoids random graph-traversal round trips.
- **Evaluation metrics:**
  - $\operatorname{Recall}@k(q)=|R(q)\cap\hat R_k(q)|/|R(q)|$ (ignores rank order).
  - **NDCG@k** rewards placing higher-grade documents $s^*(q,d)$ earlier via $\operatorname{DCG}@k=\sum_{j=1}^k\frac{s^*(q,d_{i_j})}{\log_2(j+1)}$ normalized by ideal $\operatorname{IDCG}@k$.
- **Retrieval-Augmented Generation (RAG):** retrieve top-$k$ passages $\hat R(q)$ from an external corpus and condition the LLM: $y\sim p_\psi(y\mid q,\hat R(q))$. Knowledge updates become **corpus/index updates** instead of expensive model retraining.

## Core insights

- **LoRA does not mean the adapted weight is low-rank:** $W_0$ stays full rank; only the *delta* $\Delta W=BA$ is low-rank.
- **Storage systems directly shape retrieval algorithms:** graph traversal (HNSW) thrives in DRAM, whereas disk/object-storage ANN favors coarse centroid clustering + large batched reads to amortize I/O latency.
- **RAG separates parametric reasoning from non-parametric memory:** an architectural bridge between LLM inference and external vector/document storage tiers.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 15–16) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
