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

## Hessians and curvature

The Hessian contains second partial derivatives:

$$
H_{ij}=\frac{\partial^2f}{\partial x_i\partial x_j}.
$$

For twice continuously differentiable functions, mixed partials agree, so $H$ is symmetric. For $f=x^2+xy+2y^2$:

$$
H=\begin{bmatrix}2&1\\1&4\end{bmatrix}.
$$

The second-order local approximation is:

$$
f(x+\Delta)=f(x)+\nabla f(x)^T\Delta+\frac12\Delta^TH(x)\Delta+o(\|\Delta\|_2^2).
$$

This is why quadratic forms and definiteness appear in calculus: they classify the curvature term.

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

Let $A,b$ be fixed and $x$ a column vector. Expand before differentiating:

$$
\frac12\|Ax-b\|_2^2
=\frac12x^TA^TAx-b^TAx+\frac12b^Tb.
$$

The useful identities are:

$$
\nabla_x(c^Tx)=c,\qquad
\nabla_x(x^TBx)=(B+B^T)x.
$$

The second expression becomes $2Bx$ only if $B$ is symmetric. Since $A^TA$ is symmetric:

$$
\nabla_x\frac12\|Ax-b\|_2^2=A^T(Ax-b),\qquad H=A^TA.
$$

Chapter 4 proves this Hessian is PSD. No special machine-learning rule is needed: the gradient follows from ordinary calculus and linear algebra.

### Deep-learning and trace derivative shortcuts

When differentiating scalar losses with respect to weight matrices $W\in\mathbb R^{m\times n}$, use the **inner-product (trace) trick** $\langle A,B\rangle=\operatorname{tr}(A^TB)$ and match dimensions:

$$
\nabla_W \operatorname{tr}(A^TW)=A,\qquad
\text{if } z=Wa+b \text{ and } \bar z=\nabla_z L,\text{ then }
\nabla_W L=\bar z a^T,\quad \nabla_a L=W^T\bar z.
$$

For classification and language models, the **log-sum-exp** function $\operatorname{LSE}(z)=\log\sum_{j=1}^K e^{z_j}$ is smooth and convex, and its gradient is the softmax vector:

$$
\nabla_z \log\!\left(\sum_{j=1}^K e^{z_j}\right)=\operatorname{softmax}(z),
\qquad
\nabla_z\bigl(-\log\operatorname{softmax}(z)_y\bigr)=\operatorname{softmax}(z)-e_y.
$$

## Going deeper with differentiability

Having partial derivatives at a point does not by itself guarantee a valid linear approximation there. Continuous first partial derivatives in a neighborhood are sufficient.

For a counterexample, define $h(x,y)=xy/\sqrt{x^2+y^2}$ away from the origin and $h(0,0)=0$. Both partial derivatives at zero are zero because the function vanishes along the coordinate axes. But along $(t,t)$:

$$
\frac{|h(t,t)|}{\|(t,t)\|_2}=\frac12\quad(t\ne0).
$$

The error is not smaller than the displacement, so the candidate zero-gradient linear approximation fails. This explains why differentiability assumptions matter.

**CS229 connection:** gradients supply local update directions, chain rules compose across model layers, and Hessians distinguish curvature from merely stationary behavior.

## Practice

1. For $f=x^2+xy+2y^2$, calculate the gradient at $(1,-1)$ and the Hessian.
2. For $f=x^2+3y^2$ at $(1,1)$, calculate the directional derivative along $u=(1,-1)^T/\sqrt2$.
3. Verify the worked chain-rule result $(20,10)^T$ by direct differentiation.
4. If a stationary point has PSD Hessian, must it be a minimum? If the Hessian is PSD everywhere on an open convex domain, what changes?

### Answers

1. Gradient $(1,-3)^T$; Hessian $\begin{bmatrix}2&1\\1&4\end{bmatrix}$.
2. $(2,6)^Tu=(2-6)/\sqrt2=-2\sqrt2$. The negative value means the function initially decreases along $u$.
3. Partial derivatives are $4s(s^2+t)+2st^2$ and $2(s^2+t)+2s^2t$, giving $20$ and $10$.
4. Not from the pointwise condition: $-x^4-y^4$ has PSD zero Hessian at its maximum. For a $C^2$ function with PSD Hessian everywhere on that domain, convexity holds, so every stationary point is a global minimum.

**Further study:** [MIT on chain rules, gradients, and directional derivatives](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/pages/2.-partial-derivatives/part-b-chain-rule-gradient-and-directional-derivatives/), [Stanford review, §4](https://cs229.stanford.edu/section/cs229-linalg.pdf).
