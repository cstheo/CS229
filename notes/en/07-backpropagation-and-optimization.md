# Backpropagation, Vectorization, and Optimization

**CS229 Spring 2026 · Part II (Deep Learning)** · [中文版](../zh/07-backpropagation-and-optimization.md)  
[Recording: Lecture 8](https://www.youtube.com/watch?v=ne2ngVAoMG8) · [Stanford notes: Chapter 7, §§7.4–7.5](https://cs229.stanford.edu/main_notes.pdf#page=100)

Review first: [Neural networks: architecture](06-neural-networks-architecture.md), [Calculus and linear algebra prerequisites](00-math-prerequisites.md).

> **Main idea:** Backpropagation is reverse-mode automatic differentiation—caching intermediate activations on the forward pass so every parameter gradient in an arbitrarily deep network is computed in a single backward sweep at roughly the same compute cost as the forward pass.

## Reverse-mode automatic differentiation

Consider a scalar loss $L$ computed through a DAG of differentiable modules. Computing $\nabla_\theta L$ by finite differences or forward-mode differentiation requires one pass per parameter ($O(P)$ passes for $P$ parameters). **Backpropagation** reverses the chain rule from the single scalar output $L$ back to all inputs and parameters in **one backward pass**.

For any intermediate tensor $u$, denote its **upstream gradient** (adjoint) by $\bar u = \frac{\partial L}{\partial u}$ (same shape as $u$). Each module defines two functions:

- **Forward:** compute output $v = f(u;\theta)$ and **cache** the intermediates needed for derivatives.
- **Backward (VJP):** given $\bar v$, apply the local Jacobian transpose to emit $\bar u$ and $\frac{\partial L}{\partial \theta}$.

### Backward rules for fundamental modules

| Module | Forward | Backward input grad $\bar u$ | Backward parameter grad |
| --- | --- | --- | --- |
| **Linear (`MM`)** | $z=Wa+b$ | $\bar a = W^T \bar z$ | $\frac{\partial L}{\partial W}=\bar z a^T,\;\frac{\partial L}{\partial b}=\bar z$ |
| **Elementwise $\sigma$** | $a=\sigma(z)$ | $\bar z = \bar a \odot \sigma'(z)$ | none |
| **Residual add** | $v=z+F(z)$ | $\bar z = \bar v + \overline{F(z)}$ | via $F$'s backward |
| **Softmax + CE** | $p=\operatorname{softmax}(z),\;L=-\log p_y$ | $\bar z = p - e_y$ | none |

For an $r$-layer MLP ($z^{[k]}=W^{[k]}a^{[k-1]}+b^{[k]}$, $a^{[k]}=\sigma(z^{[k]})$), the backward recursion is simply:

$$
\boxed{
\bar z^{[k]}=\bar a^{[k]}\odot\sigma'(z^{[k]}),\qquad
\frac{\partial L}{\partial W^{[k]}}=\bar z^{[k]}(a^{[k-1]})^T,\qquad
\bar a^{[k-1]}=(W^{[k]})^T\bar z^{[k]}
}
$$

![Left: forward activation caching and reverse-mode gradient propagation through a linear + activation layer. Right: vanilla GD zig-zagging vs. Momentum and Adam on an ill-conditioned quadratic bowl.](../figures/backprop-optimization.png)

*Original illustration.*

## Vectorization over mini-batches

Looping over individual training examples wastes SIMD and GPU tensor-core parallelism. Stacking $B$ examples as columns $A^{[k-1]}\in\mathbb R^{m_{k-1}\times B}$ (or rows in PyTorch) converts matrix-vector products into **matrix-matrix multiplications (GEMMs)**:

$$
Z^{[k]}=W^{[k]}A^{[k-1]}+b^{[k]}\mathbf 1_B^T,\qquad
\frac{\partial L}{\partial W^{[k]}}=\frac1B \bar Z^{[k]}(A^{[k-1]})^T
$$

Higher arithmetic intensity (FLOPs per byte loaded from memory) lets GPUs amortize weight reads across all $B$ examples in the batch.

## Optimizers: SGD, Momentum, and AdamW

Because deep loss landscapes are non-convex and ill-conditioned (steep along some directions, flat along others), plain mini-batch SGD oscillates across valleys.

- **SGD with Momentum:** accumulates an exponentially weighted moving average of past gradients $v_t=\beta v_{t-1}+g_t$, damping zig-zagging and accelerating along flat directions.
- **Adam / AdamW:** tracks both the first moment $m_t$ (mean gradient) and second moment $s_t$ (uncentered variance $g_t^2$) per parameter, rescaling each coordinate adaptively. **AdamW** decouples weight decay from the adaptive denominator:

$$
\boxed{
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\quad
s_t=\beta_2 s_{t-1}+(1-\beta_2)g_t^2,\quad
\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat s_t}+\varepsilon}
}
$$

## Core insights

- **The compute vs. memory asymmetry of backprop:** backward costs ~2× the FLOPs of forward (one matmul for $\bar a$, one for $\nabla W$), AND requires storing all forward activations $a^{[k]}, z^{[k]}$ in GPU memory until their layer's backward runs—which is why **activation memory** dominates large-batch/long-context training (mitigated by activation checkpointing/recomputation).
- **Optimizer state memory tax:** for $P$ parameters in FP32, AdamW stores weights ($4P$ bytes), gradients ($4P$), $m_t$ ($4P$), and $s_t$ ($4P$)—**16 bytes per parameter** in standard mixed-precision training (motivating ZeRO / FSDP sharding).
- **Why Softmax + Cross-Entropy stays numerically clean:** fusing them gives $\bar z = p - e_y$ directly, avoiding overflow/underflow and vanishing $1/p_y$ cancellations.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 7 §§7.4–7.5) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
