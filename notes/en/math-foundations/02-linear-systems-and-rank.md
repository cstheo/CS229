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

## Calculating rank with elimination

Elementary row operations swap equations, multiply an equation by a nonzero number, or add a multiple of one equation to another. They are reversible, so they preserve rank and, when applied to the augmented matrix $[A\mid b]$, preserve the solution set.

Consider:

$$
A=\begin{bmatrix}1&2&3\\2&4&6\\1&1&2\end{bmatrix}.
$$

First use $R_2\leftarrow R_2-2R_1$ and $R_3\leftarrow R_3-R_1$:

$$
\begin{bmatrix}1&2&3\\0&0&0\\0&-1&-1\end{bmatrix}.
$$

Swap the last two rows, negate row two, then subtract twice row two from row one:

$$
\operatorname{rref}(A)=\begin{bmatrix}1&0&1\\0&1&1\\0&0&0\end{bmatrix}.
$$

There are two pivots, so the rank is two. The first two **original** columns form a basis for $\mathcal C(A)$. Indeed, $a_3=a_1+a_2$.

Row operations generally change the column space itself. Use the reduced matrix to identify pivot positions; take the corresponding columns from the original matrix for a column-space basis.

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

For the example above and $b=(1,2,0)^T$, one solution is $x_p=(-1,1,0)^T$. Add any multiple of $(-1,-1,1)^T$ to obtain another solution. For $b=(1,3,0)^T$, no solution exists: equation two would have to be twice equation one, including its right-hand side.

## Going deeper with the four subspaces

For rank $r$, a matrix organizes four spaces:

| Space | Ambient space | Dimension |
| --- | --- | --- |
| Column space $\mathcal C(A)$ | $\mathbb R^m$ | $r$ |
| Row space $\mathcal C(A^T)$ | $\mathbb R^n$ | $r$ |
| Nullspace $\mathcal N(A)$ | $\mathbb R^n$ | $n-r$ |
| Left nullspace $\mathcal N(A^T)$ | $\mathbb R^m$ | $m-r$ |

Why does row rank equal column rank? Elimination multiplies $A$ by an invertible matrix $E$. This preserves column dependencies because $Ac=0$ exactly when $EAc=0$. In echelon form, the pivot columns and nonzero rows each have one independent direction per pivot. Thus both ranks equal the pivot count.

**CS229 connection:** duplicate or redundant feature columns create nullspace directions. They can prevent unique fitted weights even when there are many training examples.

## Practice

1. Find the rank and a nullspace basis of $B=\begin{bmatrix}1&2\\2&4\end{bmatrix}$.
2. A $4\times6$ matrix has rank three. What is its nullity? If a system is consistent, how many free parameters describe its solutions?
3. Does $C=\begin{bmatrix}1&2\\2&4\\0&1\end{bmatrix}$ have full column rank? Is $Cx=b$ solvable for every $b\in\mathbb R^3$?
4. Can a real linear system have exactly two distinct solutions? Explain.

### Answers

1. Rank one; $x_1+2x_2=0$, so a nullspace basis is $\{(-2,1)^T\}$.
2. Nullity $6-3=3$; three free parameters.
3. Yes: the columns are independent, so rank is two. No: its column space has dimension two inside $\mathbb R^3$. In particular, a solution requires $b_2=2b_1$.
4. No. If $x_1\ne x_2$ are solutions, $x_1+t(x_2-x_1)$ is a solution for every real $t$, giving infinitely many.

**Further study:** [MIT's unit on systems and the four subspaces](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/ax-b-and-the-four-subspaces/), [Stanford review, §§3.6–3.9](https://cs229.stanford.edu/section/cs229-linalg.pdf).
