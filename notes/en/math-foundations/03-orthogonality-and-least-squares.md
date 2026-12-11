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

- **Right-triangle picture (do not confuse norm with height):** When projecting $v$ onto a unit direction $\hat u$, the vector's **norm $\|v\|_2$ is the hypotenuse**, the **inner product $\hat u^Tv=\|v\|_2\cos\phi$ is the signed base** (scaled by $\|u\|_2$ if $u$ is not unit length), and the **residual norm $\|r\|_2=\|v-p\|_2=\|v\|_2\sin\phi$ is the height**. By Pythagoras $\|v\|_2^2=\|p\|_2^2+\|r\|_2^2$, least squares minimizes the height while PCA maximizes the base.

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

## Extending projection to a subspace and orthogonal matrices

Suppose the columns of $Q$ are an **orthonormal basis**: unit length and mutually perpendicular. Then $Q^TQ=I$, coordinates decouple completely, and projection needs no matrix inversion:

$$
p=QQ^Tv,\qquad r=v-p,\qquad Q^Tr=0.
$$

Each entry of $Q^Tv$ measures the component along one basis direction. Keep three matrix classes strictly distinct:
1. **Orthogonal matrix ($n\times n$ square):** orthonormal columns (and rows), satisfying **$Q^TQ=QQ^T=I \iff Q^{-1}=Q^T$**. Geometrically, orthogonal matrices are **exact rigid motions** (rotations when $\det=+1$, rotations + reflections when $\det=-1$) that preserve all lengths and angles ($\|Qx\|_2=\|x\|_2$, $\kappa_2(Q)=1$).
2. **Matrix with orthonormal columns ($m>k$ rectangular):** satisfies $Q^TQ=I_k$, while $QQ^T$ is a rank-$k$ projection matrix, not $I_m$.
3. **Merely orthogonal columns (not unit length, e.g., $\operatorname{diag}(2,5)$):** *not* an orthogonal matrix until normalized.

**Concrete rotation example (and RoPE):** Take $Q=\begin{bmatrix}0.6&-0.8\\0.8&0.6\end{bmatrix}$ ($\approx 53.1^\circ$ rotation, $Q^TQ=I,\det=+1$). It rotates $v=(5,0)^T$ to $Qv=(3,4)^T$ with identical norm $5$, reverses via transpose $Q^T(3,4)^T=(5,0)^T$, and maps $w=(7,1)^T$ to decoupled coordinates $c=Q^Tw=(5,-5)^T$ preserving energy $7^2+1^2=50=5^2+(-5)^2$. Transformer **RoPE** applies pairwise $2\times2$ orthogonal rotations $R(t\theta_i)$ to $q,k$ so norms stay fixed while dot products depend purely on relative distance $j-t$.

## Least squares is projection (deriving the normal equations on a 2D plane)

If $b$ is outside $\mathcal C(A)$, $Ax=b$ cannot be solved exactly. Instead, minimize $\|Ax-b\|_2^2$. Writing $b=p+r$ with $p\in\mathcal C(A)$ and $r\in\mathcal C(A)^\perp=\mathcal N(A^T)$, Pythagoras gives $\|b-Ax\|_2^2=\|r\|_2^2+\|p-Ax\|_2^2$, uniquely minimized at the perpendicular foot $p=Ax^*$.

**"Normal" means perpendicular.** For a 2D plane $A=[a_1,a_2]\in\mathbb R^{3\times2}$ with candidate point $p=x_1a_1+x_2a_2$, the residual $r=b-x_1^*a_1-x_2^*a_2$ must be perpendicular to *both* spanning columns $a_1$ and $a_2$ (otherwise moving slightly along one column shrinks the distance):

$$
\begin{cases}a_1^T(b-x_1^*a_1-x_2^*a_2)=0\\a_2^T(b-x_1^*a_1-x_2^*a_2)=0\end{cases}
\;\Longrightarrow\;
\underbrace{\begin{bmatrix}a_1^Ta_1&a_1^Ta_2\\a_2^Ta_1&a_2^Ta_2\end{bmatrix}}_{A^TA}\begin{bmatrix}x_1^*\\x_2^*\end{bmatrix}
=\underbrace{\begin{bmatrix}a_1^Tb\\a_2^Tb\end{bmatrix}}_{A^Tb}
\;\Longleftrightarrow\;
\boxed{A^TAx^*=A^Tb.}
$$

- **Roles:** $x^*$ is the optimal weight vector, $Ax^*$ is the best prediction (perpendicular foot $p$), and $b-Ax^*$ is the orthogonal residual $r$.
- **Why normal equations matter:** they convert an unsolvable tall system $Ax=b$ into an always-consistent $n\times n$ symmetric system $A^TAx^*=A^Tb$. If $A$ has full column rank, $x^*$ is unique; if rank-deficient, the foot $Ax^*$ is still unique while infinitely many $x^*$ produce it. Upgrading $\mathcal C(A)$ to an orthonormal basis $Q$ ($A=QR$) and completing an orthogonal rotation $\tilde Q=[Q\;\;Q_\perp]$ splits $\|Ax-b\|_2^2=\|Rx-Q^Tb\|_2^2+\|Q_\perp^Tb\|_2^2$ without ever inverting $A^TA$.

**Worked example 1 (1D line):** fit one common value $c$ to targets $1$ and $3$. Here $A=(1,1)^T$ and $b=(1,3)^T$. The normal equation is $2c^*=4\Rightarrow c^*=2$, giving foot $Ac^*=(2,2)^T$ and residual $(-1,1)^T\perp(1,1)^T$.

**Worked example 2 (2D plane):** let $A=\begin{bmatrix}1&1\\0&1\\0&0\end{bmatrix}$ (two oblique columns spanning the $xy$-plane) and $b=(3,1,4)^T$. Then $A^TA=\begin{bmatrix}1&1\\1&2\end{bmatrix}$ and $A^Tb=\begin{bmatrix}3\\4\end{bmatrix}\Rightarrow x^*=(2,1)^T$, foot $p=Ax^*=(3,1,0)^T$, vertical residual $r=(0,0,4)^T\perp a_1,a_2$, and $\|b\|_2^2=26=10+16=\|p\|_2^2+\|r\|_2^2$.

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


**Further study:** [MIT on projection matrices and least squares](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/least-squares-determinants-and-eigenvalues/projection-matrices-and-least-squares/).
