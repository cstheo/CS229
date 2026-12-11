# Kernel Methods and Support Vector Machines (SVM)

**CS229 Spring 2026 · Part I (Supervised Learning)** · [中文版](../zh/05-kernels-and-svm.md)  
[Course playlist](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw) · [Stanford notes: Chapters 5–6](https://cs229.stanford.edu/main_notes.pdf#page=50)

Review first: [Linear regression and LMS](01-linear-regression.md), [Calculus and linear algebra prerequisites](00-math-prerequisites.md).

> **Main idea:** The kernel trick computes inner products in huge (even infinite-dimensional) feature spaces at $O(d)$ cost, while SVMs pair that geometry with maximum-margin separation so the solution depends only on a sparse subset of boundary examples—the support vectors.

## Feature maps and the kernel trick

All linear models in Chapters 1–4 (GLMs, GDA, Naive Bayes) carve **linear decision boundaries** ($w^Tx+b=0$), which fail on nonlinear structures such as concentric rings. Lifting raw inputs $x\in\mathbb R^d$ into a higher-dimensional feature space $\phi(x)\in\mathbb R^p$ (e.g., lifting 2D rings to $(x_1,x_2,x_1^2+x_2^2)^T$ so a flat plane slices them cleanly) restores linear separability, but explicitly forming $\phi(x)$ explodes in dimension (degree-$k$ polynomials have $\binom{d+k}{k}$ coordinates).

### How the kernel trick actually takes effect (4-step Kernel Ridge derivation)
For $\ell_2$-regularized regression $J(w)=\frac12\|\Phi w-y\|_2^2+\frac\lambda2\|w\|_2^2$ (rows of $\Phi\in\mathbb R^{n\times p}$ are $\phi(x^{(i)})^T$), setting $\nabla_w J=\Phi^T(\Phi w-y)+\lambda w=0$ and simply **rearranging** with $\alpha\triangleq(y-\Phi w)/\lambda$ yields:

$$
w=\Phi^T\alpha=\sum_{i=1}^n\alpha_i\phi(x^{(i)})
\;\Longrightarrow\;
\bigl(\underbrace{\Phi\Phi^T}_{K}+\lambda I\bigr)\alpha=y,\qquad
f(x)=w^T\phi(x)=\sum_{i=1}^n\alpha_i\underbrace{\langle\phi(x^{(i)}),\phi(x)\rangle}_{K(x^{(i)},x)}.
$$

**Two places where the kernel takes effect:** (1) during training, it fills the $n\times n$ Gram matrix $K_{ij}=K(x^{(i)},x^{(j)})$ to solve for $\alpha$ (never touching the $p\times p$ matrix $\Phi^T\Phi$); (2) at test time, each $K(x^{(i)},x)$ acts as a **basis function** whose weighted sum builds the final nonlinear curve.

- **Concrete 3-point check ($x\in\{-1,0,+1\}$, $y=\{+1,-1,+1\}$, solving $K\alpha=y$):**
  - Linear $K=xz$: rank-$1$ singular $K$, fails completely;
  - Polynomial $K=(xz+1)^2$: yields $\alpha=(1,-3,1)^T$ and exact parabola $f(x)=\mathbf{2x^2-1}$ (extrapolating to $+49$ at $x=5$);
  - Gaussian RBF $K=e^{-(x-z)^2}$: yields $\alpha\approx(1.83,-2.35,1.83)^T$, summing 3 local Gaussian hills (exact fit on all 3 points, smoothly decaying to $0$ at $x=5$).

| Kernel | $O(d)$ shortcut $K(x,z)$ | Implicit feature space $\phi(x)$ | Extracted information (inductive bias) |
| --- | --- | --- | --- |
| Linear | $x^Tz$ | Raw input $\mathbb R^d$ | Independent linear weights; global extrapolation |
| Polynomial (degree $k$) | $(x^Tz+c)^k$ | All monomials up to degree $k$ ($\binom{d+k}{k}$ dims) | Global high-order feature interactions (AND combinations) |
| Gaussian / RBF | $\exp\!\bigl(-\|x-z\|_2^2/(2\sigma^2)\bigr)$ | **Infinite-dimensional** smooth basis (via Taylor series of $e^{xz}$) | Local neighborhood hills (arbitrary closed boundaries; weak extrapolation) |
| String / Graph | Shared substring / subgraph count | High-dim discrete motif vector | Non-Euclidean discrete structures (DNA, molecules, ASTs) |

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

## Core insights and the four supervised learning paradigms

- **Why SVM on top of Kernel Ridge?** Kernel Ridge yields **dense** $\alpha$ (every training point enters predictions); SVM pairs maximum margin with KKT complementary slackness $\alpha_i(y^{(i)}f(x^{(i)})-1)=0$ to produce **sparse** solutions where safe points vanish ($\alpha_i=0$) and only boundary support vectors remain.
- **Computational tradeoff (AI Infra view):** a single polynomial/RBF evaluation costs only $O(d)$—eliminating feature-dimension $p$ explosion—but shifts the bottleneck to **sample size $n$**: $O(n^2)$ Gram matrix memory (hundreds of TB at $n=10^7$), $O(n^2\text{–}n^3)$ training, and $O(n_{\text{SV}}d)$ inference. While Random Fourier Features and Nyström approximations mitigate this, fixed-parameter deep nets replaced kernel methods at web scale.

| Paradigm | Target & loss | Nonlinearity | Boundary driver | Scaling & sweet spot |
| --- | --- | --- | --- | --- |
| **Generative (04)** | Joint $p(x,y)$, closed-form joint MLE | Distributional (e.g., QDA) | Class means & covariances | $O(d^2)/O(d)$; small $n$, accurate priors |
| **Discriminative GLM (01–03)** | Conditional $p(y\mid x)$, convex NLL | Hand-crafted features | All samples via conditional likelihood | $O(d)$; robust baselines, calibrated probs |
| **Kernels & SVM (05)** | Max margin + Hinge / Kernel Ridge | Fixed hand-chosen kernel $K(x,z)$ | Sparse **support vectors** | $O(n^2)$ Gram matrix; small/medium $n$ nonlinear |
| **Deep Learning (06+)** | Conditional + end-to-end features | Learned $\phi_\theta(x)$ + final GLM head | Mini-batch SGD across parameters | $O(|\theta|)$ inference independent of $n$; LLM era |

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 5–6). Note: omitted from Spring 2026 live lectures, where Lecture 6 covered Dataset Splits and Practical ML Advice.*
