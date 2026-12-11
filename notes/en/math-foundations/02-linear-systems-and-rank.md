# Linear Systems and Rank

[Learning path](README.md) · Previous: [Vectors and spaces](01-vectors-spaces-and-matrices.md) · Next: [Orthogonality](03-orthogonality-and-least-squares.md) · [中文版](../../zh/math-foundations/02-linear-systems-and-rank.md)

**Prerequisites:** linear combinations, span, and independence. **Goal:** understand rank as a dimension, calculate it using elimination, and connect it to existence and uniqueness of solutions.

## What a linear system asks

The equation $Ax=b$ asks whether the columns of $A$ can combine to produce $b$:

$$
Ax=x_1a_1+\cdots+x_na_n=b.
$$

The **column space**, $\mathcal C(A)$, is their span. Therefore $Ax=b$ is solvable exactly when $b\in\mathcal C(A)$.

The **nullspace**, $\mathcal N(A)=\{x:Ax=0\}$, contains input directions that disappear. A nonzero nullspace vector means distinct inputs can have the same output: $A(x+z)=Ax$ when $Az=0$.

## What rank actually counts

For $A\in\mathbb R^{m\times n}$:

$$
\boxed{\operatorname{rank}(A)=\dim\mathcal C(A)}.
$$

Rank counts independent output directions. It is also the maximum number of independent columns, the number of independent rows, and the number of pivots after elimination. These are equal, although a matrix's rows and columns usually live in different spaces.

$$
0\le\operatorname{rank}(A)\le\min(m,n).
$$

A $2\times3$ matrix can have at most rank two. A matrix filled with nonzero numbers can still have rank one if all columns are multiples of one vector.

![A matrix can preserve a plane, collapse it to a line, or collapse everything to zero, depending on its rank.](../../figures/rank-transformations.png)

## Calculating rank with elimination (and why only row operations?)

Elementary row operations swap equations, multiply an equation by a nonzero number, or add a multiple of one equation to another. Why act on **rows** and never **columns** when solving $Ax=b$?

- **Row operations** left-multiply by an invertible matrix $E$ ($Ax=b\iff EAx=Eb$): they transform equivalent equations without touching the unknowns $x$, preserving rank, the solution set, the nullspace, and column dependencies (though they alter the column space itself).
- **Column operations** right-multiply by $C$ ($Ax=(AC)(C^{-1}x)$): they preserve the column space, yet scramble the variable definitions $x'=C^{-1}x$ and corrupt the solution set.

*(In numerical libraries, forward elimination is $PA=LU$ factorization with partial pivoting to prevent floating-point amplification.)*

Consider $A=\begin{bmatrix}1&2&3\\2&4&6\\1&1&2\end{bmatrix}$ augmented with $b=(1,2,0)^T$:

1. **Forward elimination (REF):** Use $R_2\leftarrow R_2-2R_1$, $R_3\leftarrow R_3-R_1$, then swap $R_2\leftrightarrow R_3$:
$$
\left[\begin{array}{ccc|c}1&2&3&1\\2&4&6&2\\1&1&2&0\end{array}\right]
\;\longrightarrow\;
\left[\begin{array}{ccc|c}\mathbf{1}&2&3&1\\0&0&0&0\\0&-1&-1&-1\end{array}\right]
\;\xrightarrow{R_2\leftrightarrow R_3}\;
\left[\begin{array}{ccc|c}\mathbf{1}&2&3&1\\0&\mathbf{-1}&-1&-1\\0&0&0&0\end{array}\right].
$$
2. **Back-substitution (RREF):** Negate row two ($R_2\leftarrow -R_2$), then eliminate above the second pivot ($R_1\leftarrow R_1-2R_2$):
$$
\operatorname{rref}[A\mid b]=\left[\begin{array}{ccc|c}\mathbf{1}&0&1&-1\\0&\mathbf{1}&1&1\\0&0&0&0\end{array}\right].
$$

There are two pivots, so the rank is two. The last row $0=0$ confirms consistency (a row `[0 0 0 | nonzero]` immediately signals no solution). Take the first two **original** columns of $A$ for a basis of $\mathcal C(A)$, set the free variable $x_3=0$ to read off the particular solution $x_p=(-1,1,0)^T$, and read off the nullspace from $x_1+x_3=0,\;x_2+x_3=0$.

## Rank and free variables

From the reduced system $Ax=0$:

$$
x_1+x_3=0,\qquad x_2+x_3=0.
$$

Set the free variable $x_3=t$:

$$
x=t\begin{bmatrix}-1\\-1\\1\end{bmatrix}.
$$

The nullspace has dimension one. This illustrates the **rank–nullity theorem**:

$$
\boxed{\operatorname{rank}(A)+\dim\mathcal N(A)=n}.
$$

There are $n$ input coordinates. Of these, rank measures directions visible in the output; nullity measures directions lost. Each free variable supplies one independent nullspace direction.

## Existence and uniqueness are different

| Question | Exact condition |
| --- | --- |
| Does this particular $b$ have a solution? | $b\in\mathcal C(A)$, or $\operatorname{rank}[A\mid b]=\operatorname{rank}(A)$ |
| Is a consistent system's solution unique? | $\mathcal N(A)=\{0\}$, or $\operatorname{rank}(A)=n$ |
| Does every $b\in\mathbb R^m$ have a solution? | $\operatorname{rank}(A)=m$ |
| Is a square matrix invertible? | Full rank, equivalent to $\det A\ne0$ |

When a solution $x_p$ exists, every solution has the form:

$$
x=x_p+z,\qquad z\in\mathcal N(A).
$$

For the example above and $b=(1,2,0)^T$, one solution is $x_p=(-1,1,0)^T$. Add any multiple of $z=(-1,-1,1)^T$ to obtain another solution. Geometrically, $x_p+\mathcal N(A)$ is an **affine subspace** (a line translated away from the origin when $b\ne0$):
- **Column / map view:** $x_p$ uses only the column-space basis $\{a_1,a_2\}$ to build $b$, while $z$ encodes the redundancy $a_3=a_1+a_2$. The matrix slices $\mathbb R^3$ into parallel lines ("fibers") along $\mathcal N(A)$, collapsing every point on $x_p+\mathcal N(A)$ onto the single point $b\in\mathcal C(A)$.
- **Row / plane view:** equations 1 and 2 define the same plane intersecting plane 3 in a line; setting $b=0$ shifts that intersection to pass through the origin ($\mathcal N(A)$), and restoring $b\ne0$ translates the line rigidly to $x_p+\mathcal N(A)$.

For $b=(1,3,0)^T$, no solution exists: equation two would have to be twice equation one, including its right-hand side.

## Going deeper with the four subspaces

For rank $r$, a matrix splits both its input space $\mathbb R^n$ and output space $\mathbb R^m$ into orthogonal pairs:

| Ambient space | Space | Dimension | Role and orthogonality |
| --- | --- | --- | --- |
| Input $\mathbb R^n$ | **Row space** $\mathcal C(A^T)$ | $r$ | Rows written as columns ($\{A^Ty\}$): active input subspace; backprop $\bar a=W^T\bar z$ always lands here |
| Input $\mathbb R^n$ | **Nullspace** $\mathcal N(A)$ | $n-r$ | Collapsed / redundant directions; $Ax=0$ means $x\perp$ every row, so **$\mathcal C(A^T)\perp\mathcal N(A)$** |
| Output $\mathbb R^m$ | **Column space** $\mathcal C(A)$ | $r$ | Reachable outputs $\{Ax\}$; **$A$ is a bijection (invertible 1-to-1 map) between $\mathcal C(A^T)$ and $\mathcal C(A)$** |
| Output $\mathbb R^m$ | **Left nullspace** $\mathcal N(A^T)$ | $m-r$ | Consistency constraints & least-squares residuals ($A^Te=0$); **$\mathcal C(A)\perp\mathcal N(A^T)$** |

- **Common pitfall:** **Row space and column space are NOT orthogonal** (they generally live in different spaces $\mathbb R^n$ and $\mathbb R^m$); orthogonality holds strictly *within* each ambient space: $\mathcal C(A^T)\perp\mathcal N(A)$ and $\mathcal C(A)\perp\mathcal N(A^T)$.
- **Why row rank equals column rank ($A=CR$ bottleneck proof):** Stack $r$ basis columns of $\mathcal C(A)$ into $C\in\mathbb R^{m\times r}$. Every column of $A$ is a combination of $C$'s columns, so $A=CR$ ($R\in\mathbb R^{r\times n}$). Reading $A=CR$ by rows shows every row of $A$ is a combination of $R$'s $r$ rows, hence $\dim\mathcal C(A^T)\le r$. Applying the same argument to $A^T$ yields the reverse inequality, proving equality! Both spaces share the exact same information-bottleneck width $r$.

**CS229 connection:** duplicate or redundant feature columns create nullspace directions. They can prevent unique fitted weights even when there are many training examples.


**Further study:** [MIT's unit on systems and the four subspaces](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/ax-b-and-the-four-subspaces/), [Stanford review, §§3.6–3.9](https://cs229.stanford.edu/section/cs229-linalg.pdf).
