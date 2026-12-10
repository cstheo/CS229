# Eigenvalues and Positive Definiteness

[Learning path](README.md) · Previous: [Orthogonality](03-orthogonality-and-least-squares.md) · Next: [Single-variable calculus](05-single-variable-calculus.md) · [中文版](../../zh/math-foundations/04-eigenvalues-and-positive-definiteness.md)

**Prerequisites:** matrix products, rank, dot products, and orthogonality. **Goal:** understand exactly what positive definite means, why it is stronger than invertibility, and how to test it.

## Symmetry comes first

A real square matrix is **symmetric** when $A=A^T$. For example:

$$
A=\begin{bmatrix}2&1\\1&2\end{bmatrix}.
$$

Throughout this chapter, positive-definite and positive-semidefinite matrices are real and symmetric. This convention matters: positivity of entries is a different property, and eigenvalue tests below use symmetry.

## What a quadratic form measures

A **quadratic form** turns a vector into a scalar:

$$
q(x)=x^TAx.
$$

For $x=(s,t)^T$ and symmetric $A=\begin{bmatrix}a&b\\b&c\end{bmatrix}$:

$$
q(s,t)=as^2+2bst+ct^2.
$$

The off-diagonal entry contributes twice because both products $bst$ and $bts$ appear. Think of $q(x)$ as an energy assigned to a displacement $x$.

**Positive definite**, abbreviated PD or SPD, means:

$$
\boxed{x^TAx>0\quad\text{for every }x\ne0.}
$$

**Positive semidefinite**, abbreviated PSD, replaces $>$ with $\ge$:

$$
\boxed{x^TAx\ge0\quad\text{for every }x.}
$$

The word **every** is essential. Checking several selected vectors does not prove either property. Also, $q(0)=0$ for every matrix; the zero vector is excluded only in the strict PD condition.

## Three concrete examples

For the matrix $A$ above:

$$
q(s,t)=2s^2+2st+2t^2=(s+t)^2+s^2+t^2.
$$

Every term is nonnegative, and the sum is zero only when $s=t=0$. Thus $A$ is PD.

For $B=\begin{bmatrix}1&1\\1&1\end{bmatrix}$, $q(s,t)=(s+t)^2$. It is PSD, but not PD: the nonzero vector $(1,-1)^T$ has zero energy. This is a **flat direction**.

For $C=\begin{bmatrix}1&2\\2&1\end{bmatrix}$, every entry is positive, yet:

$$
q(1,1)=6,\qquad q(1,-1)=-2.
$$

It is **indefinite** because some directions give positive values and others negative values. It is also invertible: $\det C=-3$. Invertibility alone therefore does not imply positive definiteness.

![Positive-definite quadratic forms make bowls; singular positive-semidefinite forms have flat valleys; indefinite forms make saddles.](../../figures/quadratic-forms.png)

## Eigenvalues reveal special directions

An eigenvector is a nonzero vector satisfying:

$$
Av=\lambda v.
$$

The matrix scales this direction by the eigenvalue $\lambda$. Along it, $v^TAv=\lambda\|v\|_2^2$.

For $A=\begin{bmatrix}2&1\\1&2\end{bmatrix}$:

$$
A\begin{bmatrix}1\\1\end{bmatrix}=3\begin{bmatrix}1\\1\end{bmatrix},\qquad
A\begin{bmatrix}1\\-1\end{bmatrix}=1\begin{bmatrix}1\\-1\end{bmatrix}.
$$

The eigenvalues are $3$ and $1$. Divide these perpendicular eigenvectors by $\sqrt2$ to obtain an orthonormal basis.

The **spectral theorem** says every real symmetric matrix has such a basis:

$$
A=Q\Lambda Q^T,\qquad Q^TQ=I.
$$

Set $z=Q^Tx$, expressing $x$ in the eigenvector basis. Then:

$$
x^TAx=z^T\Lambda z=\sum_i\lambda_i z_i^2.
$$

This proves the eigenvalue tests, rather than merely stating them:

| Property | Eigenvalues | Quadratic form |
| --- | --- | --- |
| Positive definite | All $\lambda_i>0$ | Positive in every nonzero direction |
| Positive semidefinite | All $\lambda_i\ge0$ | Never negative; zero directions may exist |
| Negative definite | All $\lambda_i<0$ | Negative in every nonzero direction |
| Negative semidefinite | All $\lambda_i\le0$ | Never positive |
| Indefinite | At least one positive and one negative | Takes both signs |

PD is a special case of PSD. A singular PSD matrix has at least one zero eigenvalue. Zero eigenvalues alone do not imply PSD; all the other eigenvalues must also be nonnegative.

## A complete test for symmetric two by two matrices

For $A=\begin{bmatrix}a&b\\b&c\end{bmatrix}$, positive definiteness is equivalent to:

$$
\boxed{a>0\quad\text{and}\quad ac-b^2>0.}
$$

To see why, first note that the direction $(1,0)^T$ requires $a>0$. Complete the square:

$$
as^2+2bst+ct^2
=a\left(s+\frac ba t\right)^2+\left(c-\frac{b^2}{a}\right)t^2.
$$

Both coefficients must be positive; the second condition is exactly $(ac-b^2)/a>0$. This establishes necessity and sufficiency.

For PSD in two dimensions, the test is $a\ge0$, $c\ge0$, and $ac-b^2\ge0$.

**Going deeper:** Sylvester's criterion extends the PD test to higher dimensions: every **leading principal minor** must be positive. For PSD, testing only leading principal minors is insufficient; every principal minor must be nonnegative. For example, $\operatorname{diag}(0,-1)$ has leading principal minors zero but is not PSD.

## Why Gram matrices are always positive semidefinite

For any real rectangular matrix $M$:

$$
x^TM^TMx=(Mx)^T(Mx)=\|Mx\|_2^2\ge0.
$$

Therefore $M^TM$ is PSD. It is PD exactly when $Mx\ne0$ for every $x\ne0$, which is exactly when $M$ has full column rank.

This is the key bridge between rank and definiteness:

$$
\boxed{M^TM\text{ is PD}\iff\mathcal N(M)=\{0\}\iff\operatorname{rank}(M)=n}
$$

when $M$ has $n$ columns. Rank counts surviving directions; definiteness here tells us that every surviving displacement has strictly positive squared length.

## Going deeper with factorization and regularization

Every SPD matrix has a **Cholesky factorization** $A=LL^T$, where $L$ is lower triangular with positive diagonal. Consequently:

$$
x^TAx=\|L^Tx\|_2^2.
$$

For our example:

$$
L=\begin{bmatrix}\sqrt2&0\\1/\sqrt2&\sqrt{3/2}\end{bmatrix},\qquad LL^T=A.
$$

If $A$ is merely PSD, adding $\lambda I$ for $\lambda>0$ makes it PD:

$$
x^T(A+\lambda I)x=x^TAx+\lambda\|x\|_2^2>0\quad(x\ne0).
$$

Each eigenvalue increases by $\lambda$, removing zero curvature directions. Chapter 7 connects this to regularization and conditioning.

**CS229 connection:** least-squares curvature contains a Gram matrix. Full column rank gives positive curvature in every parameter direction; redundant columns leave flat directions. Chapter 6 will distinguish these quadratic facts from general nonlinear optimization.

## Practice

1. Classify $\operatorname{diag}(2,0)$, $\operatorname{diag}(2,-1)$, and $-I$.
2. For which real $t$ is $\begin{bmatrix}1&t\\t&1\end{bmatrix}$ PD? When is it PSD?
3. Is $\begin{bmatrix}2&0\\0&-3\end{bmatrix}$ invertible? Is it PD? Why do the answers differ?
4. Let $M=\begin{bmatrix}1&1\\2&2\end{bmatrix}$. Is $M^TM$ PD or only PSD? Exhibit a zero-energy direction.

### Answers

1. PSD but not PD; indefinite; negative definite, respectively.
2. PD for $|t|<1$; PSD for $|t|\le1$. The eigenvalues are $1+t$ and $1-t$; equality gives a zero eigenvalue.
3. Invertible because its determinant is $-6$. Not PD because $(0,1)^TA(0,1)=-3$. An inverse concerns information loss; definiteness concerns signs of energy.
4. $M^TM=\begin{bmatrix}5&5\\5&5\end{bmatrix}$ is PSD, not PD. The direction $(1,-1)^T$ lies in $\mathcal N(M)$ and has zero energy.

**Further study:** [MIT on symmetric matrices and positive definiteness](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/symmetric-matrices-and-positive-definiteness/), [MIT on definite matrices and minima](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/positive-definite-matrices-and-minima/), [Stanford review, §§3.11–3.13](https://cs229.stanford.edu/section/cs229-linalg.pdf).
