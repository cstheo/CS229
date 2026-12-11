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

The **spectral theorem** says every real symmetric matrix has an orthonormal eigenbasis $Q=[q_1,\dots,q_n]$ whose columns align with matching eigenvalues $\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_n)$ ($AQ=Q\Lambda$). Using $Q^{-1}=Q^T$ gives two equivalent views:

$$
\boxed{A=Q\Lambda Q^T=\sum_{i=1}^n \lambda_i\,q_iq_i^T \qquad\Longleftrightarrow\qquad Q^TAQ=\Lambda.}
$$

- **Five roles of $(\lambda_i, q_i)$:** (1) invariant scaling axes; (2) stability/divergence of matrix powers $A^kx$ ($|\lambda|<1$ vs. $>1$); (3) principal variance axes of covariance $\Sigma$ (PCA); (4) principal curvatures of Hessian $H$ ($\alpha<2/\lambda_{\max}$); (5) quick checks $\sum\lambda_i=\operatorname{tr}(A)$ and $\prod\lambda_i=\det(A)$.
- **Column space & rigid rotation:** eigenvectors dictate *the exact rotation angle* ($Q$) while eigenvalues dictate *per-axis scaling* ($\Lambda$). Right-multiplying $AQ$ leaves $\mathcal C(A)$ unchanged; left-multiplying $QA$ rigidly rotates $\mathcal C(A)$; $Q^TAQ=\Lambda$ rotates the column space (spanned by $\{q_i:\lambda_i\ne0\}$, so $\operatorname{rank}(A)=$ number of nonzero eigenvalues) onto $e_1,\dots,e_r$ and the nullspace ($\{q_j:\lambda_j=0\}$) onto the remaining axes.
- **Why orthogonal $Q$ is essential for quadratic forms (and ordinary $P\Lambda P^{-1}$ fails):** substituting a non-orthogonal $A=P\Lambda P^{-1}$ gives $(P^Tx)^T\Lambda(P^{-1}x)$—a mismatch since $P^T\ne P^{-1}$! Only an orthogonal matrix satisfies $Q^{-1}=Q^T$ *and* preserves length ($\|z\|_2=\|Q^Tx\|_2=\|x\|_2$), cleanly decoupling $q(x)$ and locking in the **Rayleigh quotient bounds**:

$$
x^TAx=z^T\Lambda z=\sum_i\lambda_i z_i^2,
\qquad
\lambda_{\min}\|x\|_2^2\le x^TAx\le \lambda_{\max}\|x\|_2^2.
$$

- **Why real orthogonal diagonalization $\iff$ real symmetric:** if $A=Q\Lambda Q^T$, transposing gives $A^T=Q\Lambda Q^T=A$. Conversely, for $A=A^T$ with $\lambda_1\ne\lambda_2$, evaluating $v_1^TAv_2$ two ways gives $\lambda_2(v_1^Tv_2)=\lambda_1(v_1^Tv_2)\implies v_1^Tv_2=0$. Non-symmetric matrices can fail in three ways: $\begin{bmatrix}1&1\\0&2\end{bmatrix}$ has non-orthogonal eigenvectors; $\begin{bmatrix}0&-1\\1&0\end{bmatrix}$ has complex eigenvalues $\pm i$; $\begin{bmatrix}1&1\\0&1\end{bmatrix}$ lacks a full eigenbasis.

### Determinants, singularity, and computing orthogonal eigenpairs

- **Why $\det(A-\lambda I)=0$? (Determinant vs. invertibility):** geometrically, $|\det(A)|$ is the volume scaling factor of $x\mapsto Ax$. When $\det(A)=0$, space collapses to a lower dimension and information is irrecoverably lost. For any $n\times n$ matrix, six conditions are strictly equivalent:
  $$A\text{ singular (non-invertible)}\iff \det(A)=0 \iff \operatorname{rank}(A)<n \iff \mathcal N(A)\ne\{0\} \iff \text{some }\lambda=0 \iff \text{zero pivot in elimination}.$$
  For $(A-\lambda I)v=0$ to admit a **nonzero** eigenvector $v\ne 0$, $(A-\lambda I)$ must be singular, forcing $\det(A-\lambda I)=0$ (otherwise multiplying by $(A-\lambda I)^{-1}$ forces $v=0$).
- **Hand calculation (3 steps, e.g. $H=\begin{bmatrix}2&4\\4&2\end{bmatrix}$):** (1) solve $\det(H-\lambda I)=(2-\lambda)^2-16=0\Rightarrow\lambda_1=6,\;\lambda_2=-2$ (2×2 shortcut: $\lambda_1+\lambda_2=\operatorname{tr}(H)=4$, $\lambda_1\lambda_2=\det(H)=-12$); (2) solve each nullspace $(H-\lambda I)v=0$ to get $v^{(1)}=(1,1)^T,\;v^{(2)}=(1,-1)^T$ (distinct eigenvalues of real symmetric matrices are automatically orthogonal; for repeated eigenvalues, run Gram–Schmidt inside that eigenspace); (3) normalize each vector to form $Q=\frac{1}{\sqrt 2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}$.
- **How computers solve large matrices (never polynomial roots!):** degree-$\ge 5$ polynomials lack closed-form roots and are numerically ill-conditioned. Libraries (`eigh`) reduce symmetric matrices to tridiagonal form via orthogonal reflections and run the **symmetric QR algorithm** ($A_k=Q_kR_k\to A_{k+1}=R_kQ_k$); when only $\lambda_{\max}$ is needed (e.g., LLM Hessian sharpness), **power iteration** $v_{k+1}=Av_k/\|Av_k\|_2$ costs only matrix–vector products.

This proves the eigenvalue tests, rather than merely stating them:

| Property | Eigenvalues | Quadratic form |
| --- | --- | --- |
| Positive definite | All $\lambda_i>0$ | Positive in every nonzero direction |
| Positive semidefinite | All $\lambda_i\ge0$ | Never negative; zero directions may exist |
| Negative definite | All $\lambda_i<0$ | Negative in every nonzero direction |
| Negative semidefinite | All $\lambda_i\le0$ | Never positive |
| Indefinite | At least one positive and one negative | Takes both signs |

PD is a special case of PSD. A singular PSD matrix has at least one zero eigenvalue. Zero eigenvalues alone do not imply PSD; all the other eigenvalues must also be nonnegative.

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


**Further study:** [MIT on symmetric matrices and positive definiteness](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/symmetric-matrices-and-positive-definiteness/), [MIT on definite matrices and minima](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/positive-definite-matrices-and-minima/), [Stanford review, §§3.11–3.13](https://cs229.stanford.edu/section/cs229-linalg.pdf).
