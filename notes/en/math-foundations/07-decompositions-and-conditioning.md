# Decompositions and Conditioning

[Learning path](README.md) · Previous: [Multivariable calculus](06-multivariable-calculus.md) · Next: [Probability and distributions](08-probability-and-distributions.md) · [中文版](../../zh/math-foundations/07-decompositions-and-conditioning.md)

**Prerequisites:** rank, orthogonality, eigenvalues, and gradients. **Goal:** distinguish an exact mathematical solution from a numerically stable calculation, and understand what happens near rank deficiency.

## QR separates geometry from solving equations

For a full-column-rank $m\times n$ matrix with $m\ge n$, the thin QR factorization is:

$$
A=QR,\qquad Q\in\mathbb R^{m\times n},\quad Q^TQ=I,\quad R\in\mathbb R^{n\times n}.
$$

$Q$ supplies an orthonormal basis for the column space; $R$ is invertible and upper triangular. Projecting $b$ gives coordinates $Q^Tb$, and least squares becomes the triangular system $Rx=Q^Tb$.

To justify this reduction, split $b$ into its projection and perpendicular residual:

$$
\|Ax-b\|_2^2=\|Rx-Q^Tb\|_2^2+\|(I-QQ^T)b\|_2^2.
$$

The second term is fixed. Minimization therefore sets the first term to zero. This avoids explicitly forming an inverse or squaring the condition number by forming $A^TA$.

## SVD separates input directions and their scales

Every real $m\times n$ matrix has a singular value decomposition:

$$
A=U\Sigma V^T.
$$

In the full decomposition, $U$ is $m\times m$ and $V$ is $n\times n$, both orthogonal. $\Sigma$ is $m\times n$, with nonnegative singular values $\sigma_1\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ on its diagonal.

The columns $v_i$ of $V$ identify special input directions; the columns $u_i$ of $U$ identify output directions. For each positive singular value:

$$
Av_i=\sigma_i u_i.
$$

Thus $V^T$ changes input coordinates, $\Sigma$ stretches or removes directions, and $U$ expresses the result in output coordinates. Unlike eigenvectors, input and output directions may be different, and $A$ need not be square.

Rank equals the number of nonzero singular values. If rank is $r$, the remaining right singular vectors $v_{r+1},\ldots,v_n$ span the nullspace.

**Example:** $A=\operatorname{diag}(2,0)$ has rank one and nullspace along $(0,1)^T$. Replacing zero by any $\varepsilon>0$ gives exact rank two, however tiny $\varepsilon$ is.

Singular values do not test positive definiteness. The symmetric matrix $\operatorname{diag}(1,-1)$ has singular values $1,1$ but is indefinite. They measure stretching magnitudes, not the signs of quadratic energy.

## The pseudoinverse and minimum-norm solutions

An inverse cannot exist when directions disappear. The **pseudoinverse** instead reverses the nonzero singular directions:

$$
A^\dagger=V\Sigma^\dagger U^T.
$$

$\Sigma^\dagger$ is $n\times m$: replace each nonzero $\sigma_i$ by $1/\sigma_i$, leave zeros at zero, and transpose the rectangular shape.

The vector $x^*=A^\dagger b$ minimizes $\|Ax-b\|_2$; among all minimizers, it has the smallest Euclidean norm.

**Why?** Write $z=V^Tx$ and $c=U^Tb$. Orthogonal transformations preserve lengths, so the problem becomes minimizing $\|\Sigma z-c\|_2$. For $i\le r$, choose $z_i=c_i/\sigma_i$. Coordinates in the nullspace cannot improve the fit, so choose them as zero to minimize $\|z\|_2=\|x\|_2$.

For $A=\begin{bmatrix}1&1\\2&2\end{bmatrix}$ and $b=(3,6)^T$, every solution obeys $x_1+x_2=3$. Write $x_1=t$ and $x_2=3-t$:

$$
\|x\|_2^2=t^2+(3-t)^2=2(t-1.5)^2+4.5.
$$

The minimum-norm solution is $(1.5,1.5)^T$, which the pseudoinverse selects.

## Conditioning describes sensitivity

For a full-column-rank matrix, the Euclidean condition number is:

$$
\kappa_2(A)=\frac{\sigma_{\max}}{\sigma_{\min}}.
$$

A small positive singular value gives full rank but a sensitive inverse problem. For $A=\operatorname{diag}(1,10^{-3})$, solving $Ax=b$ requires $x_2=1000b_2$. An absolute error $0.001$ in the second coordinate of $b$ creates an error $1$ in the second coordinate of $x$.

This matrix is invertible but has condition number $1000$. Exact rank is a yes-or-no property; conditioning measures how close surviving directions are to disappearing.

For full column rank:

$$
\kappa_2(A^TA)=\kappa_2(A)^2.
$$

This explains why QR or SVD is often preferable to solving normal equations directly. No numerical method can recover information that the data do not reliably contain.

**Numerical rank** uses a tolerance on singular values. A singular value treated as zero by a program may be mathematically nonzero; the choice depends on precision, scale, and the intended application.

## Going deeper with regularization

Minimize $\|Ax-b\|_2^2+\lambda\|x\|_2^2$ with $\lambda>0$. Differentiation gives:

$$
(A^TA+\lambda I)x=A^Tb.
$$

Chapter 4 shows this coefficient matrix is PD, even if $A$ is rank deficient. In singular-vector coordinates, regularization replaces the pseudoinverse multiplier $1/\sigma_i$ by:

$$
\frac{\sigma_i}{\sigma_i^2+\lambda}.
$$

This limits amplification along small-singular-value directions. The tradeoff is a changed objective: stable, smaller coefficients may fit the observations less closely.

## Going deeper with curvature and step size

For an SPD quadratic $f(x)=\frac12x^THx-c^Tx$, the minimizer satisfies $Hx^*=c$. Gradient descent with fixed step size $\alpha$ changes the error $e_k=x_k-x^*$ by:

$$
e_{k+1}=(I-\alpha H)e_k.
$$

In an eigenvector direction, the error is multiplied by $1-\alpha\lambda_i$. All directions contract exactly when $|1-\alpha\lambda_i|<1$, giving:

$$
\boxed{0<\alpha<\frac2{\lambda_{\max}(H)}}.
$$

A very large eigenvalue limits the step size, while a very small one makes progress slow in its direction. Their ratio is the condition number of $H$. This connects rank, curvature, and optimization behavior.

## Going deeper: low-rank approximation (Eckart–Young)

Writing SVD as a sum of rank-$1$ outer products, $A=\sum_{i=1}^r \sigma_i u_i v_i^T$, keeping only the top $k<r$ singular values gives $A_k=\sum_{i=1}^k \sigma_i u_i v_i^T$. The **Eckart–Young–Mirsky theorem** states that $A_k$ is the **best rank-$k$ approximation** to $A$ in both Frobenius norm ($\|A-A_k\|_F^2=\sum_{i>k}\sigma_i^2$) and spectral norm ($\|A-A_k\|_2=\sigma_{k+1}$).

**CS229 & AI Infra connections (why every tool here matters):**
- **SVD & low-rank approximation:** powers [PCA](../10-dimensionality-reduction-pca-and-ica.md), explains why [LoRA](../12-foundation-models-and-representation-learning.md) captures dominant weight updates with $r(d_{\mathrm{in}}+d_{\mathrm{out}})\ll d_{\mathrm{in}}d_{\mathrm{out}}$ parameters, and underpins DeepSeek MLA low-rank KV-cache compression, SVDQuant outlier separation, and spectral normalization (bounding $\sigma_1$ against gradient explosion).
- **Conditioning $\kappa$:** explains why feature scaling and BatchNorm/LayerNorm speed up training; in **FP16/BF16/FP8 mixed-precision systems**, FP16 holds only ~3 decimal digits of mantissa, so $\kappa>10^3$ wipes out precision—the numerical reason Softmax, LayerNorm, and master weights stay in FP32.
- **Pseudoinverse $A^\dagger$:** in overparameterized linear models ($d\gg n$), zero-initialized gradient descent implicitly converges to the minimum-norm pseudoinverse solution $X^\dagger y$ (the foundational example of implicit bias in [double descent](../08-generalization-and-regularization.md)).
- **QR factorization:** beyond powering numerically stable `lstsq` solvers without squaring $\kappa$, QR underlies orthogonal weight initialization (`nn.init.orthogonal_`) and randomized SVD for massive matrices.


**Further study:** [MIT on singular value decomposition](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/singular-value-decomposition/), [MIT linear algebra](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/).
