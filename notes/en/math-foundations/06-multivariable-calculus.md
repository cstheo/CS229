# Multivariable Calculus

[Learning path](README.md) · Previous: [Single-variable calculus](05-single-variable-calculus.md) · Next: [Decompositions and conditioning](07-decompositions-and-conditioning.md) · [中文版](../../zh/math-foundations/06-multivariable-calculus.md)

**Prerequisites:** derivatives, dot products, and the definiteness tests in Chapter 4. **Goal:** build gradients and Hessians from local change, then connect their shapes and signs to optimization.

## Partial derivatives hold other coordinates fixed

A scalar function $f:\mathbb R^n\to\mathbb R$ has several input coordinates but one output. Its partial derivative with respect to coordinate $j$ is:

$$
\frac{\partial f}{\partial x_j}(x)
=\lim_{h\to0}\frac{f(x+he_j)-f(x)}h.
$$

Only coordinate $j$ changes. For $f(x,y)=x^2+xy+2y^2$:

$$
f_x=2x+y,\qquad f_y=x+4y.
$$

When differentiating with respect to $x$, treat $y$ as a constant. That is why the derivative of $xy$ is $y$.

## The gradient represents the whole first-order change

Collect the partial derivatives into a column vector:

$$
\nabla f(x)=\begin{bmatrix}f_{x_1}(x)\\\vdots\\f_{x_n}(x)\end{bmatrix}\in\mathbb R^n.
$$

For a differentiable function and a small displacement $\Delta$:

$$
f(x+\Delta)=f(x)+\nabla f(x)^T\Delta+o(\|\Delta\|_2).
$$

The gradient is useful because one vector describes local change in every direction. For $f(x,y)=x^2+3y^2$ at $(1,1)$, $\nabla f=(2,6)^T$. Changing only $y$ by $0.01$ changes the value by approximately $0.06$.

## Directional derivatives and steepest change

For a unit direction $u$, follow the one-dimensional path $x+tu$:

$$
D_uf(x)=\frac{d}{dt}f(x+tu)\bigg|_{t=0}=\nabla f(x)^Tu.
$$

Cauchy–Schwarz gives $|\nabla f^Tu|\le\|\nabla f\|_2$. When the gradient is nonzero, the largest increase occurs along $u=\nabla f/\|\nabla f\|_2$; the largest decrease occurs along its negative.

![The gradient is perpendicular to a smooth level curve at a point with nonzero gradient, and its negative points downhill.](../../figures/prerequisite-geometry.png)

At a regular point of a level curve $f(x(t))=c$, differentiation gives $\nabla f^Tx'(t)=0$. The gradient is therefore perpendicular to the curve's tangent.

## Jacobians and the multivariable chain rule

A vector function $g:\mathbb R^n\to\mathbb R^q$ has multiple outputs. Its **Jacobian** is the $q\times n$ matrix:

$$
(J_g)_{ij}=\frac{\partial g_i}{\partial x_j},\qquad
g(x+\Delta)\approx g(x)+J_g(x)\Delta.
$$

Each row differentiates one output; each column tracks one input. For scalar $f$ applied to $g(x)$:

$$
\boxed{\nabla_x(f\circ g)=J_g(x)^T\nabla f(g(x)).}
$$

**Worked example:** let $g(s,t)=(s^2+t,st)^T$ and $f(u,v)=u^2+v^2$. At $(s,t)=(1,2)$:

$$
g=\begin{bmatrix}3\\2\end{bmatrix},\quad
J_g=\begin{bmatrix}2&1\\2&1\end{bmatrix},\quad
\nabla f=\begin{bmatrix}6\\4\end{bmatrix}.
$$

Thus $\nabla_{s,t}(f\circ g)=J_g^T\nabla f=(20,10)^T$. Check this independently by differentiating $(s^2+t)^2+s^2t^2$.

## Hessians, curvature, and the spectral theorem

**Derivative-order ladder:** differentiating a **scalar** function $f(\theta):\mathbb R^d\to\mathbb R$ once with respect to the parameter vector $\theta$ gives a $d$-vector (the gradient $\nabla_\theta f$); differentiating a second time produces a $d\times d$ **Hessian matrix** $H_{ij}=\frac{\partial^2f}{\partial \theta_i\partial \theta_j}$ (the Jacobian of the gradient, satisfying $d(\nabla f)=H\,d\theta$). For $C^2$ functions, mixed partials agree, so **$H$ is automatically real symmetric** and governs the second-order local approximation:

$$
f(x+\Delta)=f(x)+\nabla f(x)^T\Delta+\frac12\Delta^TH(x)\Delta+o(\|\Delta\|_2^2).
$$

- **Entry meaning and off-diagonal twist:** diagonal entries $H_{ii}$ measure curvature along each coordinate axis, while off-diagonal entries $H_{ij}$ measure **coupling between parameters**. For $f(\theta_1,\theta_2)=\theta_1^2+3\theta_1\theta_2+2\theta_2^2$, $H=\begin{bmatrix}2&3\\3&4\end{bmatrix}$ has positive diagonal entries yet $\det H=-1<0$: the off-diagonal twist turns the origin into a **saddle point** ($f(3,-2)=-1<0$).
- **Spectral theorem $\leftrightarrow$ Hessian:** because $H=H^T$, Chapter 4 guarantees an orthogonal eigendecomposition $H=Q\Lambda Q^T$. Rotating coordinates via $z=Q^T\Delta$ eliminates all cross terms, decoupling the curvature into $n$ independent 1D parabolas $\frac12\Delta^TH\Delta=\frac12\sum_i\lambda_i z_i^2$. In quadratic optimization this immediately yields: (1) GD decouples as $z_{i,t+1}=(1-\eta\lambda_i)z_{i,t}$, proving the stability ceiling **$\eta<2/\lambda_{\max}$**; (2) Newton's step $H^{-1}=Q\Lambda^{-1}Q^T$ divides each eigen-axis by its own curvature $\lambda_i$, reaching the minimum in one step.
- **Hessian in ML vs. DL/LLMs:** in low-dimensional classical ML, $H^{-1}$ powers Newton's method / IRLS, convexity proofs, and Laplace posterior covariance $\mathcal N(w_{\mathrm{MAP}}, H^{-1})$. In $10^{10}$-parameter deep nets where $H$ cannot fit in memory, curvature still drives Adam (diagonal approximation), Shampoo/K-FAC/Muon (Kronecker factors), **GPTQ/SparseGPT 4-bit LLM quantization & pruning** (using tractable layerwise $H_{\mathrm{layer}}=2X^TX$ to minimize $\Delta L\approx\frac12\Delta w^TH\Delta w$), SAM (flat minima), Edge of Stability diagnostics ($\lambda_{\max}\approx 2/\eta$), and influence functions—computed in $O(d)$ memory via the **Hessian–vector product (HVP)** trick $Hv=\nabla_w(\nabla_w L^Tv)$.

## Stationary points versus minima

At an interior stationary point $x^*$, $\nabla f(x^*)=0$. For $C^2$ functions:

| Hessian at $x^*$ | Conclusion |
| --- | --- |
| Positive definite | Strict local minimum |
| Negative definite | Strict local maximum |
| Indefinite | Saddle point |
| Semidefinite with zero eigenvalues | Second-order test is inconclusive |

For example, $x^4+y^4$ and $-x^4-y^4$ both have zero Hessian at the origin, but the first has a minimum and the second a maximum. Higher-order terms decide.

A Hessian test at one point gives local information. A **convex** function satisfies:

$$
f((1-t)x+ty)\le(1-t)f(x)+tf(y),\qquad 0\le t\le1.
$$

Geometrically, its graph lies below chords joining points on the graph. For a $C^2$ function on an open convex domain, convexity is equivalent to a PSD Hessian **everywhere**. A stationary point of a differentiable convex function is a global minimum.

Strict convexity permits at most one minimizer; it does not guarantee one exists. For example, $e^x$ is strictly convex on $\mathbb R$ but never attains its infimum zero.

## Going deeper with matrix derivatives

### 1. Terminology and numerator vs. denominator layout

In "the derivative of $A$ with respect to $B$" ($\frac{\partial A}{\partial B}$ or $\nabla_B A$), the numerator $A$ is the **dependent output** and the denominator $B$ is the **independent input**. Note that a **scalar-valued function** refers to the *output* being a single real number—even when its input is a million-parameter matrix $W$, such as a neural-network loss $L(W)$.

When numerator or denominator is a vector or matrix, two mutually transposed layout conventions govern the shape of the result:
- **Numerator layout:** **keep numerator shape, transpose denominator shape**;
- **Denominator layout:** **keep denominator shape, transpose numerator shape**.

Assuming default column vectors $x\in\mathbb R^n,\; y\in\mathbb R^m$, scalars $f,t\in\mathbb R$, and matrices $W,Y\in\mathbb R^{p\times q}$ (explicitly passing row vectors $x^T,y^T$ transposes the corresponding output shape):

| Derivative type | Notation | Numerator layout (keep num., transpose den.) | Denominator layout (keep den., transpose num.) |
| :--- | :---: | :---: | :---: |
| Scalar by vector | $\frac{\partial f}{\partial x}$ | $1\times n$ row vector | $n\times 1$ column vector ($\nabla_x f$) |
| Vector by scalar | $\frac{\partial y}{\partial t}$ | $m\times 1$ column vector | $1\times m$ row vector |
| Vector by vector | $\frac{\partial y}{\partial x}$ | $m\times n$ Jacobian $J$ | $n\times m$ matrix $J^T$ |
| Scalar by matrix | $\frac{\partial f}{\partial W}$ | $q\times p$ (shape of $W^T$) | $p\times q$ (shape of $W$, $\nabla_W f$) |
| Matrix by scalar | $\frac{\partial Y}{\partial t}$ | $p\times q$ (shape of $Y$) | $q\times p$ (shape of $Y^T$) |
| Matrix by matrix | $\frac{\partial Y}{\partial X}$ | 4D tensor / vectorized $(mn)\times(pq)$ | 4D tensor / vectorized $(pq)\times(mn)$ |

**Practical ML hybrid convention:** CS229 and PyTorch use **denominator layout** for scalar-by-vector/matrix gradients (so $\nabla_x f,\nabla_W f$ match parameter shapes and updates $W\leftarrow W-\eta\nabla_W L$ conform) and **numerator layout** for vector-by-vector Jacobians ($J_g\in\mathbb R^{q\times n}$, so $dg=J_g\,dx$). Combining the two is exactly why the multivariable chain rule $\nabla_x(f\circ g)=J_g^T\nabla f$ carries a transpose. For matrix-by-matrix layers, deep learning never forms the 4D Jacobian tensor; it propagates scalar-loss differentials directly (vector–Jacobian products, VJPs).

### 2. The universal differential + trace method

For any matrix $W\in\mathbb R^{m\times n}$, its perturbation $dW$ **always has the exact shape of $W$** (no layout choice involved). The total differential of a scalar function $f(W)$ is:

$$
df=\sum_{i=1}^m\sum_{j=1}^n\frac{\partial f}{\partial W_{ij}}\,dW_{ij}=\langle \nabla_W f,\,dW\rangle_F=\operatorname{tr}\!\bigl((\nabla_W f)^T dW\bigr).
$$

Here the **trace** of a square matrix $\operatorname{tr}(M)=\sum_i M_{ii}$ sums its main diagonal, making $\operatorname{tr}(G^T dW)$ the matrix analogue of the dot product (elementwise multiply and sum). Because the entries $dW_{ij}$ can be varied independently, reducing $df$ to canonical trace form immediately identifies the gradient:

$$
\boxed{df=\operatorname{tr}(M\,dW)\quad\Longrightarrow\quad \nabla_W f=M^T\text{ (denominator layout)},\qquad \frac{\partial f}{\partial W}=M\text{ (numerator layout)}.}
$$

> **Key insight:** All differential and trace algebra is completely **layout-independent**; layout only enters at the very last step to decide whether the factor $M$ to the left of $dW$ is transposed.

**Essential differential and trace rules:**
- **Differentials:** $d(XY)=(dX)Y+X(dY)$ (preserve order); $d(X^T)=(dX)^T$; $d(\operatorname{tr}(X))=\operatorname{tr}(dX)$; $d\sigma(Z)=\sigma'(Z)\odot dZ$; advanced: $d(X^{-1})=-X^{-1}(dX)X^{-1}$ and $d(\log|X|)=\operatorname{tr}(X^{-1}dX)$.
- **Four trace properties:**
  1. **Scalar equals its trace:** a scalar is a $1\times 1$ matrix, so $c=\operatorname{tr}(c)$ (lets you wrap any scalar $df$ in $\operatorname{tr}$);
  2. **Linearity:** $\operatorname{tr}(A+B)=\operatorname{tr}(A)+\operatorname{tr}(B)$;
  3. **Transpose invariance:** $\operatorname{tr}(A^T)=\operatorname{tr}(A)$ (diagonal is unchanged; eliminates $(dW)^T$);
  4. **Cyclic invariance:** $\operatorname{tr}(AB)=\operatorname{tr}(BA)$ and $\operatorname{tr}(ABC)=\operatorname{tr}(CAB)$ (**note:** for $A\in\mathbb R^{m\times n},B\in\mathbb R^{n\times m}$, $AB$ is $m\times m$ while $BA$ is $n\times n$—the matrix dimensions inside $\operatorname{tr}$ change, yet the scalar trace is identical; only cyclic shifts are valid, not arbitrary swaps). For elementwise products, $\operatorname{tr}\!\bigl(A^T(B\odot C)\bigr)=\operatorname{tr}\!\bigl((A\odot B)^T C\bigr)$.

**5-step workflow + shape check:** (1) Rewrite norms via traces ($\|M\|_F^2=\operatorname{tr}(M^TM)$); (2) take $df$; (3) wrap scalar $df$ in $\operatorname{tr}$ and split sums; (4) eliminate $(dW)^T$ via transpose and cyclically move $dW$ to the far right to get $\operatorname{tr}(M\,dW)$; (5) read out $\nabla_W f=M^T$ and verify its shape matches $W$.

### 3. Worked matrix calculus and deep-learning examples

**Core vector identities (fixed matrices $A,B$ and column vector $x$):**

$$
\nabla_x(c^Tx)=c,\qquad
\nabla_x(x^TBx)=(B+B^T)x,\qquad
\nabla_x\frac12\|Ax-b\|_2^2=A^T(Ax-b),\quad H=A^TA.
$$

The quadratic gradient reduces to $2Bx$ only when $B$ is symmetric. Chapter 4 proves $H=A^TA$ is PSD.

**Example 1 (numerical check on bilinear form):** for $f(W)=a^TWb$, $df=a^T(dW)b=\operatorname{tr}(a^T(dW)b)=\operatorname{tr}(ba^TdW)\Rightarrow \nabla_W f=(ba^T)^T=ab^T$. With $a=(1,2)^T,b=(3,4)^T$, expanding gives $f=3w_{11}+4w_{12}+6w_{21}+8w_{22}$, whose entrywise gradient is $\begin{bmatrix}3&4\\6&8\end{bmatrix}=ab^T$ (whereas the untransposed $M=ba^T=\begin{bmatrix}3&6\\4&8\end{bmatrix}$ is numerator layout).

**Example 2 (quadratic trace with $W$ and $W^T$):** for $f(W)=\operatorname{tr}(AWBW^T)$ with $W\in\mathbb R^{m\times n},A\in\mathbb R^{m\times m},B\in\mathbb R^{n\times n}$:

$$
\begin{aligned}
df &= \operatorname{tr}\!\bigl(A(dW)BW^T\bigr)+\operatorname{tr}\!\bigl(AWB(dW)^T\bigr) \\
   &= \operatorname{tr}\!\bigl(BW^TA\,dW\bigr)+\operatorname{tr}\!\bigl((dW)B^TW^TA^T\bigr) \\
   &= \operatorname{tr}\!\bigl((BW^TA+B^TW^TA^T)\,dW\bigr)
\quad\Longrightarrow\quad
\nabla_W f=A^TWB^T+AWB.
\end{aligned}
$$

**Example 3 (multi-output least squares):** let $L(W)=\frac12\|XW-Y\|_F^2=\frac12\operatorname{tr}(R^TR)$ with $R=XW-Y$. Since $\operatorname{tr}((dR)^TR)=\operatorname{tr}(R^TdR)$, $dL=\operatorname{tr}(R^TdR)=\operatorname{tr}(R^TX\,dW)\Rightarrow \nabla_W L=X^T(XW-Y)$.

**Example 4 (deep-learning backprop relay and softmax):**
For a batched linear layer $Y=XW+\mathbf 1_B b^T$ ($X\in\mathbb R^{B\times d_{\text{in}}},\;W\in\mathbb R^{d_{\text{in}}\times d_{\text{out}}}$) receiving upstream gradient $\bar Y=\nabla_Y L$ (so $dL=\operatorname{tr}(\bar Y^TdY)$), substituting $dY=(dX)W+X(dW)+\mathbf 1_B(db)^T$ yields:

$$
\nabla_W L=X^T\bar Y,\qquad \nabla_X L=\bar Y W^T,\qquad \nabla_b L=\bar Y^T\mathbf 1_B=\sum_{i=1}^B \bar Y_{i,:}^T.
$$

(Forward broadcast $\iff$ backward sum-reduction; the single-example form $z=Wa+b$ is $\nabla_W L=\bar za^T,\;\nabla_a L=W^T\bar z$.)
Through an elementwise activation $A=\sigma(Z)$, $dA=\sigma'(Z)\odot dZ$ gives $\bar Z=\bar A\odot\sigma'(Z)$; multi-layer MLPs simply relay $\bar Y\to\bar A\to\bar Z\to\nabla_{W_1}L$ layer by layer.

For classification and attention, the **log-sum-exp** function $\operatorname{LSE}(z)=\log\sum_{j=1}^K e^{z_j}$ is smooth and convex, and its gradient is softmax:

$$
\nabla_z \log\!\left(\sum_{j=1}^K e^{z_j}\right)=\operatorname{softmax}(z),
\qquad
\nabla_z\bigl(-\log\operatorname{softmax}(z)_y\bigr)=\operatorname{softmax}(z)-e_y,
$$

while a general upstream gradient $\bar p=\nabla_p L$ propagates through $p=\operatorname{softmax}(z)$ via the VJP $\bar z=p\odot\bigl(\bar p-(\bar p^Tp)\mathbf 1\bigr)$ (avoiding the $K\times K$ Jacobian).

> **Verification in practice:** differentiating the gradient again via $d(\nabla f(x))=H(x)\,dx$ reads off the Hessian directly; when implementing custom backward passes, central finite differences $\frac{L(W+\epsilon E_{ij})-L(W-\epsilon E_{ij})}{2\epsilon}$ (e.g., `torch.autograd.gradcheck`) reduce truncation error to $O(\epsilon^2)$.

**CS229 connection:** gradients supply local update directions, chain rules compose across model layers, and Hessians distinguish curvature from merely stationary behavior.


**Further study:** [MIT on chain rules, gradients, and directional derivatives](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/pages/2.-partial-derivatives/part-b-chain-rule-gradient-and-directional-derivatives/), [Stanford review, §4](https://cs229.stanford.edu/section/cs229-linalg.pdf).
