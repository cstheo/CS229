# Neural Networks: Architectures and Modern Building Blocks

**CS229 Spring 2026 · Part II (Deep Learning)** · [中文版](../zh/06-neural-networks-architecture.md)  
[Recording: Lecture 7](https://www.youtube.com/watch?v=fRM41w9jzQo) · [Stanford notes: Chapter 7, §§7.1–7.3](https://cs229.stanford.edu/main_notes.pdf#page=81)

Review first: [Kernel methods and SVM](05-kernels-and-svm.md).

> **Main idea:** Deep learning replaces hand-crafted feature maps $\phi(x)$ with a trainable composition of linear maps and nonlinearities $\phi_\beta(x)$, stabilized at depth by residual highways and scale-invariant normalization layers.

## From linear models to MLPs

A multi-layer perceptron (MLP) of $r$ layers recursively applies an affine transformation $\mathrm{MM}_{W,b}(z)=Wz+b$ followed by an elementwise nonlinearity $\sigma$:

$$
a^{[0]}=x,\qquad
a^{[k]}=\sigma\bigl(W^{[k]}a^{[k-1]}+b^{[k]}\bigr)\quad(k=1,\dots,r-1),\qquad
\bar h_\theta(x)=W^{[r]}a^{[r-1]}+b^{[r]}
$$

- **Why nonlinearity is essential:** if $\sigma(z)=z$, stacking layers collapses into a single linear map $W^{[r]}\cdots W^{[1]}x=\tilde Wx$, losing all extra expressivity.
- **Connection to kernel methods:** viewing all layers before the last as a learned feature map $a^{[r-1]}=\phi_\beta(x)$, the final layer $\bar h_\theta(x)=W^{[r]}\phi_\beta(x)+b^{[r]}$ is simply a linear predictor over **jointly learned** representations.
- **Parameter count:** for layer widths $m_0=d,m_1,\dots,m_r$, total parameters are $\sum_{k=1}^r(m_{k-1}+1)m_k$.

## Activation functions

| Activation | Formula | Where & why it is used |
| --- | --- | --- |
| **Sigmoid / tanh** | $\frac{1}{1+e^{-z}}$, $\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | Bounded both sides $\Rightarrow$ vanishing gradients; now mostly used as gates (e.g., MoE/attention gates) |
| **ReLU / $\text{ReLU}^2$** | $\max(0,z)$, $\max(0,z)^2$ | Non-saturating for $z>0$; $\text{ReLU}^2$ encourages activation sparsity in LLMs |
| **GELU / SiLU (Swish)** | $\frac{z}{2}(1+\operatorname{erf}(z/\sqrt2))$, $z\sigma(\beta z)$ | Smooth non-monotonic transition around $0$; standard in Transformers and DiTs |
| **GLU / SwiGLU** | $(W_1h+b_1)\odot g(W_2h+b_2)$ | Multiplicative gating module combining two projections; default FFN in LLaMA/Qwen |

![Left: classical saturating activations vs. modern non-saturating activations. Right: plain MLP vs. residual Pre-Norm block preserving an identity gradient highway.](../figures/nn-architectures.png)

*Original illustration.*

## Modern structural modules

Deep plain MLPs suffer from optimization instability and vanishing/exploding gradients. Modern architectures rely on three core building blocks:

### 1. Residual connections
Instead of learning a direct mapping, a residual block learns an additive perturbation around the identity:

$$
\boxed{\operatorname{Res}(z)=z+F(z)}
$$

During backpropagation, $\frac{\partial \operatorname{Res}(z)}{\partial z}=I+\frac{\partial F(z)}{\partial z}$, creating a direct **identity gradient highway** across dozens or hundreds of layers.

### 2. Normalization: LayerNorm, BatchNorm, and RMSNorm
Layer normalization stabilizes intermediate activation scales per example across features $z\in\mathbb R^m$:

$$
\operatorname{LN}(z)=\beta+\gamma\odot\frac{z-\hat\mu}{\hat\sigma},\qquad
\boxed{\operatorname{RMSNorm}(z)=\gamma\odot\frac{z}{\sqrt{\frac1m\sum_{i=1}^m z_i^2}}}
$$

- **Scale invariance:** $\operatorname{LN}(\mathrm{MM}_{\alpha W,\alpha b}(z))=\operatorname{LN}(\mathrm{MM}_{W,b}(z))$ for all $\alpha>0$, decoupling effective step size from weight magnitude.
- **BatchNorm vs. LayerNorm vs. RMSNorm:** BatchNorm normalizes across the mini-batch (vision/CNNs, batch-dependent); LayerNorm normalizes per token/example (independent of batch size); **RMSNorm** drops mean-centering, cutting memory-bandwidth passes and becoming the default in LLaMA and Qwen.

### 3. Convolutional layers (weight sharing + locality)
A 1D convolution $\operatorname{Conv1D\text{-}S}(z)_i=\sum_{j=1}^{2\ell+1} w_j z_{i-\ell+j-1}$ is a **structured matrix multiplication** $Qz$ whose matrix $Q$ is banded and Toeplitz (shared filter weights $w$ shifted across positions). Convolutions encode translation equivariance and drastically reduce parameter count compared to dense MLPs on images or signals.

## Core insights

- **Deep learning = differentiable representation learning:** the penultimate activation $a^{[r-1]}=\phi_\beta(x)$ replaces manual feature engineering and transfers across downstream tasks.
- **Architecture = inductive bias + optimization geometry:** Convolutions inject spatial locality; Residual connections and Pre-Norm/RMSNorm shape the loss landscape so first-order SGD/Adam can train 100+ layer networks reliably.
- **Systems lens:** Dense matrix multiplications (`MM` / SwiGLU) are compute-bound on GPUs, while elementwise activations and normalizations (`LN`/`RMSNorm`) are **memory-bandwidth-bound**—which motivates RMSNorm's simpler reduction and kernel fusion in DL systems.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 7 §§7.1–7.3) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
