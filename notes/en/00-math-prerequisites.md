# Calculus and Linear Algebra Prerequisites

**Quick reference** · [中文版](../zh/00-math-prerequisites.md)  
For explanations starting from basic concepts, begin with the separate [Mathematics Foundations guide](math-foundations/README.md), especially its chapters on rank and positive definiteness. Use this page afterward to revise the formulas needed for [Linear Regression and LMS](01-linear-regression.md).

## Vectors and matrix shapes

Vectors are **columns**. Let $m$ be the number of examples, $d$ the number of features, and $p=d+1$ after adding the intercept $x_0=1$.

| Quantity | Shape | Meaning |
| --- | --- | --- |
| $x,\theta$ | $p\times1$ | One input; weights |
| $\theta^Tx$ | $1\times1$ | One prediction |
| $X$ | $m\times p$ | Inputs stacked as rows |
| $y,X\theta$ | $m\times1$ | Targets; all predictions |
| $X^T(X\theta-y)$ | $p\times1$ | Unscaled loss gradient |

For $A\in\mathbb R^{r\times s}$ and $B\in\mathbb R^{s\times t}$, $AB\in\mathbb R^{r\times t}$: **inner dimensions must match**.

$$
(AB)_{ij}=\sum_k A_{ik}B_{kj},\qquad (AB)^T=B^TA^T
$$

$$
u^Tv=\sum_j u_jv_j\quad\text{(scalar)},\qquad
uv^T\quad\text{(matrix)}
$$

Matrix multiplication generally does not commute: $AB\ne BA$.

## Length, angle, and projection

$$
\|v\|_2=\sqrt{v^Tv},\qquad
\|v\|_1=\sum_j|v_j|,\qquad
u^Tv=\|u\|_2\|v\|_2\cos\phi
$$

**Orthogonal** means $u^Tv=0$. For $u\ne0$, the projection of $v$ onto the line along $u$ is:

$$
\operatorname{proj}_u(v)=\frac{u^Tv}{u^Tu}u
$$

![Vector projection leaves a perpendicular residual; a gradient points uphill and its negative points downhill.](../figures/prerequisite-geometry.png)

*Original geometric illustrations.*

## Linear systems and rank

If $a_j$ are the columns of $A$, then $Az=\sum_j z_ja_j$: a **linear combination**. Their span is the column space. $Az=b$ has a solution exactly when $b$ lies in that space.

**Rank** counts independent columns. A square matrix is invertible exactly when it has full rank. More rows alone do not make dependent columns independent.

Least squares finds the closest representable target:

$$
\theta^*=\arg\min_\theta\|X\theta-y\|_2^2,
\qquad X^T(y-X\theta^*)=0
$$

The residual is perpendicular to every column of $X$. If $\operatorname{rank}(X)=p$, $X^TX$ is invertible and the weights are unique. Use a least-squares solver in code.

*Reference: [Stanford linear algebra review, §§1–3](https://cs229.stanford.edu/section/cs229-linalg.pdf).*

## Derivatives and the chain rule

A derivative measures local change: $f(z+\Delta z)\approx f(z)+f'(z)\Delta z$.

| Function or rule | Derivative |
| --- | --- |
| $z^k$ | $kz^{k-1}$, where defined |
| $e^z$ | $e^z$ |
| $\log z$ | $1/z$, for $z>0$; natural logarithm |
| $f(z)g(z)$ | $f'(z)g(z)+f(z)g'(z)$ |
| $f(g(z))$ | $f'(g(z))g'(z)$ |

Differentiate sums term by term; constants have derivative zero.

For later logistic regression:

$$
\sigma(z)=\frac1{1+e^{-z}},\qquad
\sigma'(z)=\sigma(z)(1-\sigma(z))
$$

An integral accumulates change: $\int_a^b f(z)\,dz=F(b)-F(a)$ when $F'=f$. Example: $\int_0^1z\,dz=1/2$. Integrals return when working with continuous probability distributions.

## Partial derivatives and gradients

A **partial derivative** changes one coordinate while holding the others fixed. For scalar $f:\mathbb R^p\to\mathbb R$:

$$
\nabla f=
\begin{bmatrix}\partial f/\partial\theta_0\\\vdots\\\partial f/\partial\theta_d\end{bmatrix},
\qquad
\frac{d}{dt}f(\theta+tu)\bigg|_{t=0}=\nabla f(\theta)^Tu
$$

Among unit directions, $\nabla f/\|\nabla f\|_2$ gives the steepest increase when the gradient is nonzero; its negative gives the steepest decrease.

For vector $g(\theta)\in\mathbb R^q$, the **Jacobian** has entries $(J_g)_{ij}=\partial g_i/\partial\theta_j$. The multivariable chain rule is:

$$
\nabla_\theta f(g(\theta))=J_g(\theta)^T\nabla_g f
$$

This is the mathematics behind backpropagation.

## Matrix derivatives and the LMS connection

Treat $a,A,b$ as fixed:

$$
\nabla_\theta(a^T\theta)=a,\qquad
\nabla_\theta(\theta^TA\theta)=(A+A^T)\theta
$$

$$
\nabla_\theta\frac12\|A\theta-b\|_2^2=A^T(A\theta-b)
$$

For one training example, the chain rule gives:

$$
\ell(\theta)=\frac12(\theta^Tx-y)^2
\quad\Longrightarrow\quad
\nabla\ell=(\theta^Tx-y)x
$$

Average over examples, then step downhill:

$$
J=\frac1{2m}\|X\theta-y\|_2^2,
\qquad \nabla J=\frac1mX^T(X\theta-y),
\qquad \theta\leftarrow\theta-\alpha\nabla J
$$

For a mini-batch, replace $X,y,m$ with $X_B,y_B,|B|$. Compute all updates from the same old weights.

*Reference: [CS229 course notes, Chapter 1, §§1.1–1.2](https://cs229.stanford.edu/main_notes.pdf#page=10).*

## Curvature, eigenvalues, and convexity

The **Hessian** collects second derivatives: $H_{ij}=\partial^2f/(\partial\theta_i\partial\theta_j)$.

$$
f(\theta+\Delta)\approx f(\theta)+\nabla f^T\Delta+\frac12\Delta^TH\Delta
$$

An eigenvector satisfies $Av=\lambda v$ with $v\ne0$: $A$ scales that direction by $\lambda$. A real symmetric matrix has an orthonormal eigenbasis, $A=Q\Lambda Q^T$.

For symmetric $H$, **positive semidefinite** means $v^THv\ge0$ for every $v$, equivalently all eigenvalues are nonnegative. **Positive definite** means $v^THv>0$ for every nonzero $v$. A twice continuously differentiable function on an open convex domain is convex exactly when its Hessian is positive semidefinite everywhere.

For linear regression:

$$
H=\frac1mX^TX,\qquad v^THv=\frac1m\|Xv\|_2^2\ge0
$$

Thus every stationary point is a global minimum. Full column rank makes $H$ positive definite and the minimum unique.

**For later PCA and numerical methods:** SVD factors $X=U\Sigma V^T$, with orthogonal $U,V$ and nonnegative singular values in $\Sigma$. The number of nonzero singular values is the rank.

*References: [Stanford review, §§3.11–3.13 and 4](https://cs229.stanford.edu/section/cs229-linalg.pdf), [algebra and calculus refresher](https://stanford.edu/~shervine/teaching/cs-229/refresher-algebra-calculus/).*

## Practice without looking

1. If $X$ is $100\times4$, what are the shapes of $X\theta$ and $\nabla J$?
2. For $f(a,b)=a^2+ab+2b^2$, find the gradient at $(1,-1)$ and the Hessian.
3. Project $v=(1,2.5)^T$ onto $u=(2,1)^T$. Check the residual is orthogonal to $u$.
4. With $X=\begin{bmatrix}1&1\\1&2\end{bmatrix}$, $y=(2,3)^T$, $\theta=0$, and $\alpha=0.1$, compute one batch-GD update.
5. For $X=\begin{bmatrix}1&1\\2&2\end{bmatrix}$ and $y=(3,6)^T$, are the least-squares weights unique?

### Answers

1. $100\times1$ and $4\times1$.
2. $\nabla f=(2a+b,a+4b)^T=(1,-3)^T$; $H=\begin{bmatrix}2&1\\1&4\end{bmatrix}$.
3. Projection $(1.8,0.9)^T$; residual $(-0.8,1.6)^T$; $u^T\text{residual}=2(-0.8)+1(1.6)=0$.
4. $\nabla J=(-2.5,-4)^T$; new weights $(0.25,0.4)^T$.
5. No: rank is $1$. Every $\theta$ satisfying $\theta_0+\theta_1=3$ gives zero error.

**Ready to continue:** explain each shape, derive the LMS update, and justify why $X^TX$ is positive semidefinite without consulting the answers.

*Independent study review. The examples, exercises, and illustrations are original; references are public Stanford materials.*
