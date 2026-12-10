# Kernel Methods and Support Vector Machines (SVM)

**CS229 Spring 2026 · Part I (Supervised Learning)** · [中文版](../zh/05-kernels-and-svm.md)  
[Course playlist](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw) · [Stanford notes: Chapters 5–6](https://cs229.stanford.edu/main_notes.pdf#page=50)

Review first: [Linear regression and LMS](01-linear-regression.md), [Calculus and linear algebra prerequisites](00-math-prerequisites.md).

> **Main idea:** The kernel trick computes inner products in huge (even infinite-dimensional) feature spaces at $O(d)$ cost, while SVMs pair that geometry with maximum-margin separation so the solution depends only on a sparse subset of boundary examples—the support vectors.

## Feature maps and the kernel trick

To model nonlinear functions with linear machinery, map raw attributes $x\in\mathbb R^d$ into features $\phi(x)\in\mathbb R^p$ ($p\gg d$). Explicitly forming $\phi(x)$ can be intractable, e.g. degree-$k$ polynomials have $O(d^k)$ coordinates.

**Representer observation (LMS with features):** if $\theta$ starts at $0$ and is updated by gradient steps $\theta\leftarrow\theta+\alpha(y^{(i)}-\theta^T\phi(x^{(i)}))\phi(x^{(i)})$, then $\theta$ always remains in the span of the training features:

$$
\theta=\sum_{i=1}^n \beta_i\phi(x^{(i)}),\qquad
\theta^T\phi(x)=\sum_{i=1}^n \beta_i\,\underbrace{\langle\phi(x^{(i)}),\phi(x)\rangle}_{K(x^{(i)},x)}
$$

Everything—training updates and test predictions—depends only on inner products $K(x,z)=\phi(x)^T\phi(z)$.

| Kernel | Formula $K(x,z)$ | Implicit feature space |
| --- | --- | --- |
| Linear | $x^Tz$ | Raw input $\mathbb R^d$ |
| Polynomial (degree $k$) | $(x^Tz+c)^k$ | All monomials up to degree $k$ ($\binom{d+k}{k}$ dims) |
| Gaussian / RBF | $\exp\!\bigl(-\|x-z\|_2^2/(2\sigma^2)\bigr)$ | **Infinite-dimensional** smooth basis |

**Mercer's theorem (valid kernels):** a symmetric function $K:\mathcal X\times\mathcal X\to\mathbb R$ corresponds to an inner product $\langle\phi(x),\phi(z)\rangle$ in some feature space iff for every finite set $\{x^{(1)},\dots,x^{(n)}\}$, the **Gram matrix** $K_{ij}=K(x^{(i)},x^{(j)})$ is **positive semidefinite** ($K\succeq 0$).

![Left: a feature map lifts concentric rings into a space where a linear separator suffices. Right: optimal margin hyperplane determined solely by support vectors.](../figures/kernels-svm.png)

*Synthetic data; original illustration.*

## Margins and the optimal margin classifier

Switch label notation to $y\in\{-1,+1\}$ with classifier $h_{w,b}(x)=\operatorname{sign}(w^Tx+b)$.

- **Functional margin:** $\hat\gamma^{(i)}=y^{(i)}(w^Tx^{(i)}+b)$ — scales arbitrarily if $(w,b)$ are multiplied by a constant.
- **Geometric margin:** $\gamma^{(i)}=y^{(i)}\!\left(\frac{w^T}{\|w\|_2}x^{(i)}+\frac{b}{\|w\|_2}\right)=\frac{\hat\gamma^{(i)}}{\|w\|_2}$ — the true Euclidean distance to the hyperplane.

Fixing the minimum functional margin to $1$ turns maximizing the geometric margin $1/\|w\|_2$ into a convex quadratic program (**primal hard-margin SVM**):

$$
\boxed{\min_{w,b}\;\frac12\|w\|_2^2\qquad\text{s.t.}\quad y^{(i)}(w^Tx^{(i)}+b)\ge 1,\quad i=1,\dots,n}
$$

## Lagrange duality, soft margins, and SMO

Forming the Lagrangian with multipliers $\alpha_i\ge 0$, setting $\nabla_w\mathcal L=0$ and $\frac{\partial\mathcal L}{\partial b}=0$ yields $w=\sum_{i=1}^n\alpha_i y^{(i)}x^{(i)}$ and $\sum_{i=1}^n\alpha_i y^{(i)}=0$. Substituting back gives the **dual SVM**:

$$
\max_{\alpha}\;\sum_{i=1}^n\alpha_i-\frac12\sum_{i,j=1}^n y^{(i)}y^{(j)}\alpha_i\alpha_j\,K(x^{(i)},x^{(j)})\qquad
\text{s.t.}\quad 0\le\alpha_i\le C,\;\sum_{i=1}^n\alpha_i y^{(i)}=0
$$

- **Soft margin ($\ell_1$-regularization for non-separable data):** introduce slack variables $\xi_i\ge 0$ with penalty $C\sum_i\xi_i$ (equivalently minimizing $\frac12\|w\|_2^2+C\sum_i\max(0,1-y^{(i)}(w^Tx^{(i)}+b))$, the **hinge loss**). In the dual, this simply caps $0\le\alpha_i\le C$.
- **KKT complementarity & sparsity:** $\alpha_i=0$ for every point strictly outside the margin ($y^{(i)}(w^Tx^{(i)}+b)>1$). Only **support vectors** ($\alpha_i>0$) on or inside the margin enter $w$ and test predictions $\sum_i\alpha_i y^{(i)}K(x^{(i)},x)+b$.
- **SMO (Sequential Minimal Optimization):** coordinate ascent on the dual cannot update one $\alpha_i$ alone due to $\sum_i\alpha_i y^{(i)}=0$, so SMO analytically optimizes **two** multipliers $(\alpha_i,\alpha_j)$ per step.

## Core insights

- **Duality unlocks kernels:** the primal optimizes $p$ feature weights; the dual optimizes $n$ example weights using only pairwise Gram entries $K(x^{(i)},x^{(j)})$—enabling infinite-dimensional RBF features.
- **Sparsity vs. scale tradeoff:** kernel SVMs depend only on support vectors, yet forming/evaluating the $n\times n$ Gram matrix scales as $O(n^2\text{–}n^3)$, which is why deep learning replaced kernel methods once $n$ reached millions.
- **Bridge to deep learning:** kernels use a **fixed**, hand-chosen feature map $\phi(x)$; neural networks learn $\phi_\beta(x)$ directly from data.

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 5–6). Spring 2026 slides require Stanford access.*
