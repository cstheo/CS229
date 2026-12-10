# Convexity, Lagrange Duality, and Iterative Optimization

[Learning path](README.md) · Previous: [Information theory and bounds](09-information-theory-and-bounds.md) · [中文版](../../zh/math-foundations/10-convex-and-constrained-optimization.md)

**Prerequisites:** gradients, Hessians, eigenvalues, and conditioning (Chapters 4, 6, 7). **Goal:** understand why convexity guarantees global optima, how Lagrange multipliers and KKT duality solve constrained ML problems (PCA, SVM), and what governs gradient-descent convergence speed.

## Convex sets and convex functions

A set $C\subseteq\mathbb R^n$ is **convex** if for any $x,y\in C$ and $t\in[0,1]$, the line segment $(1-t)x+ty$ stays in $C$. A function $f:C\to\mathbb R$ on a convex domain is **convex** under three equivalent criteria (for smooth $C^2$ functions on an open convex set):

1. **Zero-order (chord):** $f\bigl((1-t)x+ty\bigr)\le(1-t)f(x)+tf(y)$.
2. **First-order (global tangent lower bound):**
$$
\boxed{f(y)\ge f(x)+\nabla f(x)^T(y-x)\qquad\forall x,y\in C.}
$$
This immediately proves why convexity is magical: if $\nabla f(x^*)=0$, then $f(y)\ge f(x^*)$ for **every** $y$—every stationary point is a **global minimum**!
3. **Second-order (curvature):** $\nabla^2 f(x)\succeq 0$ everywhere.

**Operations preserving convexity:** non-negative weighted sums $\sum w_i f_i$, composition with an affine map $f(Ax+b)$, and pointwise maxima $\max_i f_i(x)$ (which is why hinge loss $\max(0,1-y(w^Tx+b))$ and $\ell_1/\ell_2$ norms are convex).

![Left: a convex function always lies above every tangent line, guaranteeing any zero-gradient point is globally optimal. Right: at a constrained optimum, objective and constraint contours are tangent so their gradients are parallel.](../../figures/math-lagrange-convexity.png)

*Original illustration.*

## Equality constraints: Lagrange multipliers

Suppose we want to solve $\min_x f(x)$ subject to $h_i(x)=0$ ($i=1,\dots,m$). At a constrained optimum $x^*$, moving infinitesimally along the constraint surface cannot decrease $f$, meaning $\nabla f(x^*)$ has no component tangent to the surface—so $\nabla f(x^*)$ must be a linear combination of the constraint normals $\nabla h_i(x^*)$.

Define the **Lagrangian** $\mathcal L(x,\nu)=f(x)+\sum_{i=1}^m\nu_i h_i(x)$ and solve:

$$
\nabla_x\mathcal L(x,\nu)=0,\qquad \nabla_\nu\mathcal L(x,\nu)=0.
$$

**Worked example (PCA derivation):** maximize $u^T\Sigma u$ subject to $u^Tu-1=0$. Forming $\mathcal L(u,\lambda)=u^T\Sigma u-\lambda(u^Tu-1)$ and setting $\nabla_u\mathcal L=2\Sigma u-2\lambda u=0$ immediately yields the eigenvalue equation $\Sigma u=\lambda u$!

## Inequality constraints, duality, and KKT conditions

For general problems $\min_x f(x)$ s.t. $g_i(x)\le 0$ and $h_j(x)=0$, form the **generalized Lagrangian** with $\alpha_i\ge 0$:

$$
\mathcal L(x,\alpha,\beta)=f(x)+\sum_i \alpha_i g_i(x)+\sum_j \beta_j h_j(x).
$$

- **Primal problem:** $p^*=\min_x\max_{\alpha\ge 0,\beta}\mathcal L(x,\alpha,\beta)$ (maximizing over $\alpha\ge 0,\beta$ enforces constraints with $+\infty$ penalty if violated).
- **Dual problem:** $d^*=\max_{\alpha\ge 0,\beta}\min_x\mathcal L(x,\alpha,\beta)$ (swaps $\min$ and $\max$).
- **Weak duality:** $d^*\le p^*$ **always** holds (min-max $\ge$ max-min).
- **Strong duality ($d^*=p^*$):** holds for convex problems under mild regularity (e.g., **Slater's condition**: a strictly feasible point exists).

When strong duality holds, primal-dual optima $(x^*,\alpha^*,\beta^*)$ satisfy the **Karush–Kuhn–Tucker (KKT) conditions**:

1. **Stationarity:** $\nabla_x\mathcal L(x^*,\alpha^*,\beta^*)=0$.
2. **Primal & dual feasibility:** $g_i(x^*)\le 0$, $h_j(x^*)=0$, $\alpha_i^*\ge 0$.
3. **Complementary slackness:** $\alpha_i^* g_i(x^*)=0$ for all $i$. *(Either the constraint is active $g_i(x^*)=0$, or its multiplier vanishes $\alpha_i^*=0$—this is precisely why only support vectors have $\alpha_i>0$ in SVM!)*

## Smoothness, strong convexity, and convergence rates

For unconstrained optimization of a smooth convex function whose Hessian satisfies $\mu I\preceq \nabla^2 f(x)\preceq L I$ everywhere ($\mu>0$ is **strong convexity**, $L$ is **$L$-smoothness**, and $\kappa=L/\mu$ is the **condition number**):

| Method | Cost per step | Convergence to $\varepsilon$-error | Behavior on ill-conditioned bowls ($\kappa\gg 1$) |
| --- | --- | --- | --- |
| **Gradient Descent** ($\alpha=1/L$) | $O(d)$ | $O(\kappa\log(1/\varepsilon))$ steps | Slow zig-zagging when $\kappa$ is large |
| **Momentum / Nesterov** | $O(d)$ | $O(\sqrt{\kappa}\log(1/\varepsilon))$ steps | Accelerates flat directions, damps oscillations |
| **Adam / AdamW** | $O(d)$ + $2\times$ state | Adaptive per-coordinate scaling | Effective preconditioner in deep non-convex nets |
| **Newton's Method** | $O(d^3)$ (Hessian solve) | $O(\log\log(1/\varepsilon))$ (local quadratic) | Scale-invariant, but infeasible for large $d$ |

## Going deeper: why non-convex deep learning still works

Modern neural networks are strongly non-convex, yet first-order methods (SGD/AdamW) find high-performing solutions because: (1) high-dimensional stationary points are overwhelmingly **saddle points** rather than bad local minima, and stochastic gradient noise escapes saddles easily; (2) residual connections and normalization keep local conditioning $\kappa$ manageable; and (3) overparameterization creates connected low-loss valleys where gradient descent exhibits implicit regularization.

**CS229 connection:** Convexity proves unique global optima in [Linear](../01-linear-regression.md), [Logistic](../02-classification-and-logistic-regression.md), and [GLM](../03-generalized-linear-models.md) models; Lagrange duality and KKT unlock [SVM](../05-kernels-and-svm.md) and [PCA](../10-dimensionality-reduction-pca-and-ica.md); conditioning governs [Backprop & Optimization](../07-backpropagation-and-optimization.md).

## Practice

1. Show that $f(x)=\log(1+e^{-x})$ (the logistic loss) is convex on $\mathbb R$ by computing $f''(x)$.
2. Minimize $f(x_1,x_2)=x_1^2+x_2^2$ subject to $x_1+2x_2=5$ using a Lagrange multiplier.
3. In $\min_x (x-3)^2$ subject to $x\le 5$, is the constraint active at the optimum? What must its KKT multiplier $\alpha^*$ equal?
4. If a quadratic objective has eigenvalues $\lambda_{\min}=1$ and $\lambda_{\max}=100$, what is $\kappa$, and roughly how much faster (in iteration scaling) is accelerated momentum than plain GD?

### Answers

1. $f'(x)=-\frac{e^{-x}}{1+e^{-x}}=-\sigma(-x)$ and $f''(x)=\sigma(-x)(1-\sigma(-x))>0$ for all $x\in\mathbb R$, so $f$ is strictly convex.
2. $\mathcal L=x_1^2+x_2^2+\nu(x_1+2x_2-5)\implies 2x_1+\nu=0,\;2x_2+2\nu=0\implies x_2=2x_1$. Substituting into $x_1+4x_1=5$ gives $x^*=(1,2)^T$.
3. Unconstrained minimum is $x^*=3<5$, so the constraint $x-5\le 0$ is strictly inactive ($g(3)=-2<0$). By complementary slackness $\alpha^* g(x^*)=0$, we must have $\alpha^*=0$.
4. $\kappa=100/1=100$; GD scales as $O(\kappa)=O(100)$ while accelerated momentum scales as $O(\sqrt\kappa)=O(10)$—roughly $10\times$ fewer iterations.

**Further study:** [Boyd & Vandenberghe, Convex Optimization (Ch. 3 & 5)](https://web.stanford.edu/~boyd/cvxbook/), [CS229 Convex Optimization Review](https://cs229.stanford.edu/section/cs229-cvxopt.pdf).
