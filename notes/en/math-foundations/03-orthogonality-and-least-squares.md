# Orthogonality and Least Squares

[Learning path](README.md) · Previous: [Rank](02-linear-systems-and-rank.md) · Next: [Positive definiteness](04-eigenvalues-and-positive-definiteness.md) · [中文版](../../zh/math-foundations/03-orthogonality-and-least-squares.md)

**Prerequisites:** vectors, column spaces, and rank. **Goal:** understand distance, perpendicularity, and how a closest approximation can exist when exact equations have no solution.

## Measuring length and angle

The dot product combines two equal-length real vectors into a scalar:

$$
u^Tv=\sum_i u_iv_i,\qquad \|v\|_2=\sqrt{v^Tv}.
$$

For nonzero vectors, $u^Tv=\|u\|_2\|v\|_2\cos\phi$. A positive dot product indicates an acute angle, a negative one an obtuse angle, and zero means perpendicular. The distance between vectors is $\|u-v\|_2$.

The Cauchy–Schwarz inequality, $|u^Tv|\le\|u\|_2\|v\|_2$, says their alignment cannot exceed the product of their lengths. Equality holds when they are dependent.

## Deriving projection onto a line

We want the closest point to $v$ on the line $\{tu:t\in\mathbb R\}$, with $u\ne0$. Write the point as $p=tu$ and the residual as $r=v-p$.

At the closest point, $r$ must be perpendicular to $u$. Otherwise, moving slightly along the line could reduce the distance. Solve:

$$
u^T(v-tu)=0
\quad\Longrightarrow\quad
t=\frac{u^Tv}{u^Tu},\qquad
p=\frac{u^Tv}{u^Tu}u.
$$

For $u=(2,1)^T$ and $v=(1,2.5)^T$, $u^Tv=4.5$ and $u^Tu=5$, so $p=(1.8,0.9)^T$. The residual is $(-0.8,1.6)^T$ and $u^Tr=0$.

![Projection decomposes a vector into a component along a line and a perpendicular residual. The second panel will be revisited in multivariable calculus.](../../figures/prerequisite-geometry.png)

The perpendicularity also proves this is the closest point. For any other point $p+su$ on the line:

$$
\|v-(p+su)\|_2^2=\|r-su\|_2^2=\|r\|_2^2+s^2\|u\|_2^2.
$$

The cross term vanishes, so every nonzero $s$ increases the squared distance.

## Extending projection to a subspace

Suppose the columns of $Q$ are an **orthonormal basis**: unit length and mutually perpendicular. Then $Q^TQ=I$.

$$
p=QQ^Tv,\qquad r=v-p,\qquad Q^Tr=0.
$$

Each entry of $Q^Tv$ measures the component along one basis direction. Multiplying by $Q$ reconstructs their sum. For a rectangular $Q$, $Q^TQ=I$ does not imply $QQ^T=I$: the latter is a projection onto its column space.

## Least squares is projection

If $b$ is outside $\mathcal C(A)$, $Ax=b$ cannot be solved exactly. Instead, minimize $\|Ax-b\|_2^2$. The fitted vector $p=Ax^*$ is the projection of $b$ onto $\mathcal C(A)$.

The residual must be perpendicular to every column:

$$
A^T(b-Ax^*)=0
\quad\Longrightarrow\quad
A^TAx^*=A^Tb.
$$

These are the normal equations. If $A$ has full column rank, the coefficients $x^*$ are unique. If not, the projected vector is still unique, but different coefficients can describe it.

**Worked example:** fit one common value $c$ to targets $1$ and $3$. Here $A=(1,1)^T$ and $b=(1,3)^T$. The normal equation is $2c=4$, giving $c=2$. The residual $(-1,1)^T$ is perpendicular to $(1,1)^T$.

## Going deeper with orthogonal complements

The orthogonal complement $S^\perp$ contains vectors perpendicular to every vector in $S$. Every vector decomposes uniquely into a part in $S$ and a part in $S^\perp$.

In particular:

$$
\mathcal C(A)^\perp=\mathcal N(A^T),\qquad
\mathcal C(A^T)^\perp=\mathcal N(A).
$$

The first equality follows directly: $A^Tr=0$ says that $r$ has zero dot product with every column. This connects the four subspaces from Chapter 2 to projection geometry.

A projection matrix $P=QQ^T$ satisfies $P^T=P$ and $P^2=P$. Projecting twice changes nothing after the first projection.

**CS229 connection:** squared-error regression chooses a fitted target vector in the feature column space. Its residual is orthogonal to that space.

## Practice

1. Find the length of $v=(3,4)^T$ and the distance from $v$ to zero.
2. Project $v=(2,3)^T$ onto $u=(1,0)^T$. Find the residual.
3. Fit one common value to $b=(1,2,6)^T$ by least squares.
4. Can least squares have unique fitted predictions but nonunique coefficients? Give an example.

### Answers

1. Both are $\sqrt{3^2+4^2}=5$.
2. Projection $(2,0)^T$; residual $(0,3)^T$, perpendicular to the line.
3. $c=(1+2+6)/3=3$. The residual entries $(-2,-1,3)$ sum to zero.
4. Yes. For $A=\begin{bmatrix}1&1\\1&1\end{bmatrix}$ and $b=(2,2)^T$, every $x$ with $x_1+x_2=2$ fits the same vector $b$ exactly.

**Further study:** [MIT on projection matrices and least squares](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/least-squares-determinants-and-eigenvalues/projection-matrices-and-least-squares/).
