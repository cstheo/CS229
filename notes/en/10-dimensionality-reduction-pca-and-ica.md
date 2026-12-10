# Dimensionality Reduction: PCA and ICA

**CS229 Spring 2026 · Part IV (Unsupervised Learning)** · [中文版](../zh/10-dimensionality-reduction-pca-and-ica.md)  
[Recording: Lecture 10](https://www.youtube.com/watch?v=sUS-eTa0l6s) · [Stanford notes: Chapters 12–13](https://cs229.stanford.edu/main_notes.pdf#page=168)

Review first: [Calculus and linear algebra prerequisites](00-math-prerequisites.md).

> **Main idea:** PCA finds the orthogonal low-dimensional subspace that preserves maximum variance (equivalently, minimizes squared reconstruction error) via the top eigenvectors of the covariance matrix, whereas ICA recovers non-Gaussian, statistically independent latent sources.

## Principal Components Analysis (PCA)

High-dimensional inputs often lie near a lower-dimensional linear subspace due to correlated or redundant features.

### Preprocessing
1. **Zero-mean (required):** subtract $\mu=\frac1n\sum_{i=1}^n x^{(i)}$ from every $x^{(i)}$.
2. **Unit-variance scaling (when features have different units):** divide each coordinate $j$ by its empirical standard deviation $\sigma_j$.

### Maximum variance = minimum reconstruction error
To project centered data onto a unit direction $u$ ($\|u\|_2=1$), the projected variance is:

$$
\frac1n\sum_{i=1}^n (x^{(i)T}u)^2 = u^T\left(\frac1n\sum_{i=1}^n x^{(i)}x^{(i)T}\right)u = u^T\Sigma u
$$

Maximizing $u^T\Sigma u$ subject to $u^Tu=1$ via Lagrange multipliers gives the eigenvalue equation $\Sigma u=\lambda u$. For a $k$-dimensional subspace ($k<d$), the optimal basis $U_k=[u_1,\dots,u_k]\in\mathbb R^{d\times k}$ consists of the **top $k$ orthonormal eigenvectors** of the empirical covariance matrix $\Sigma=\frac1n X^TX$ (equivalently, the top $k$ right singular vectors from the SVD $X=U\Sigma_s V^T$):

$$
\boxed{z^{(i)}=U_k^T x^{(i)}\in\mathbb R^k,\qquad \hat x^{(i)}=U_k z^{(i)}\in\mathbb R^d}
$$

By the Pythagorean theorem, $\|x^{(i)}\|_2^2=\|U_k^Tx^{(i)}\|_2^2+\|x^{(i)}-\hat x^{(i)}\|_2^2$, so **maximizing retained variance is mathematically identical to minimizing mean squared reconstruction error**.

![Left: PCA projects 2D correlated data onto the top eigenvector u1, simultaneously maximizing projected spread and minimizing orthogonal residuals. Right: eigenvalue scree plot used to pick truncation rank k.](../figures/pca-projection.png)

*Synthetic data; original illustration.*

## Independent Components Analysis (ICA)

PCA finds **uncorrelated** orthogonal directions (second-order statistics only). **ICA** solves the **cocktail party problem**: recover $d$ independent non-Gaussian source signals $s\in\mathbb R^d$ from linear mixtures $x=As$ (with unmixing matrix $W=A^{-1}$, so $s=Wx$).

### Why Gaussian sources fail & inherent ambiguities
- **Non-Gaussianity is mandatory:** a spherical Gaussian $\mathcal N(0,I)$ is rotationally symmetric, so $Rs$ has the exact same distribution as $s$ for any orthogonal rotation $R$—the true axes cannot be identified.
- **Ambiguities:** ICA can only recover $s$ up to **permutation** of components and **scaling/sign** of each component.

### Change-of-variables MLE (Bell–Sejnowski ICA)
If each independent source has heavy-tailed density $p_s(s_j)$ (e.g., $p_s(s)=g'(s)$ where $g$ is the sigmoid CDF), the density of $x=W^{-1}s$ acquires the Jacobian determinant $|W|$:

$$
p_x(x)=\left(\prod_{j=1}^d p_s(w_j^T x)\right)|\det W|
$$

Maximizing the log-likelihood $\ell(W)=\sum_{i=1}^n\bigl(\sum_{j=1}^d\log g'(w_j^Tx^{(i)})+\log|\det W|\bigr)$ via stochastic gradient ascent yields:

$$
\boxed{W\leftarrow W+\alpha\left(\begin{bmatrix}1-2g(w_1^Tx^{(i)})\\\vdots\\1-2g(w_d^Tx^{(i)})\end{bmatrix}(x^{(i)})^T+(W^T)^{-1}\right)}
$$

## PCA vs. ICA at a glance

| Property | PCA | ICA |
| --- | --- | --- |
| Statistical goal | Uncorrelated ($\operatorname{Cov}(z_i,z_j)=0$) | Statistically independent ($p(s)=\prod_j p(s_j)$) |
| Basis vectors | Strictly orthogonal ($U^TU=I$) | Generally non-orthogonal ($W$ invertible) |
| Works on Gaussians? | Yes (uses covariance only) | No (requires non-Gaussian sources) |
| Primary uses | Compression, denoising, visualization, SVD | Blind source separation (audio, EEG/fMRI) |

## Core insights

- **SVD is how you compute PCA in practice:** never explicitly form $X^TX$ when $d$ is huge—SVD is numerically better conditioned and directly yields the singular values $\sigma_j=\sqrt{n\lambda_j}$.
- **Variance $\ne$ discriminative signal:** PCA is unsupervised; the direction of largest input variance is not guaranteed to be the direction that separates class labels.
- **Modern bridge:** low-rank linear compression (SVD/PCA) directly motivates KV-cache compression ideas like MLA (Multi-head Latent Attention) and low-rank weight adapters like [LoRA](12-foundation-models-and-representation-learning.md).

*Based on CS229 Spring 2026 lecture notes (`sources/notes.pdf`, Ch. 12–13) and public Stanford Online recordings. Spring 2026 slides require Stanford access.*
