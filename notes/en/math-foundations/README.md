# Mathematics Foundations for CS229

[中文版](../../zh/math-foundations/README.md) · [CS229 Course Notes Index](../README.md)

Learn the mathematics underneath the entire CS229 Spring 2026 curriculum, beginning with definitions and building toward proofs, probability, information theory, and optimization. These chapters explain the concepts independently of CS229's lecture sequence.

## Learning path

| Step | Chapter | Track | What you should be able to explain |
| --- | --- | --- | --- |
| 1 | [Vectors, spaces, and matrices](01-vectors-spaces-and-matrices.md) | Linear Algebra | Vectors, span, basis, dimension, outer/Hadamard products, batched tensors |
| 2 | [Linear systems and rank](02-linear-systems-and-rank.md) | Linear Algebra | How pivots reveal rank; existence vs. uniqueness of solutions |
| 3 | [Orthogonality and least squares](03-orthogonality-and-least-squares.md) | Linear Algebra | Why projection leaves a perpendicular residual and gives normal equations |
| 4 | [Eigenvalues and positive definiteness](04-eigenvalues-and-positive-definiteness.md) | Linear Algebra | How quadratic forms detect bowls, flat directions, and saddles |
| 5 | [Single-variable calculus](05-single-variable-calculus.md) | Calculus | Limits, derivatives, integrals, and Taylor approximation |
| 6 | [Multivariable calculus](06-multivariable-calculus.md) | Calculus | Gradients, Jacobians, Hessians, matrix/softmax derivative shortcuts |
| 7 | [Decompositions and conditioning](07-decompositions-and-conditioning.md) | Linear Algebra | QR, SVD, pseudoinverse, conditioning, and Eckart–Young low-rank approximation |
| 8 | [Probability, random variables, and Gaussians](08-probability-and-distributions.md) | Probability | Bayes' rule, covariance PSD, multivariate Gaussian conditioning, MLE vs. MAP |
| 9 | [Information theory, Jensen, and concentration](09-information-theory-and-bounds.md) | Info & Theory | Entropy, cross-entropy, KL asymmetry, Jensen/ELBO, Hoeffding + union bound |
| 10 | [Convexity, Lagrange duality, and optimization](10-convex-and-constrained-optimization.md) | Optimization | Convexity criteria, Lagrange multipliers, KKT duality, GD/Momentum/Newton rates |

- **Linear algebra route:** **1 → 2 → 3 → 4 → 7**
- **Calculus & optimization route:** **5 → 6 → 10** (using Chapter 4 positive definiteness and Chapter 7 conditioning)
- **Probability & information route:** **8 → 9** (using Chapter 4 PSD and Chapter 5 integrals; directly unlocks Logistic/GLM, GDA, EM/VAE, Diffusion, LLMs, RLVR, and Generalization)

## How to study

Read each definition, work through the concrete example by hand, then reproduce the reasoning without looking. Every chapter ends with four exercises and explained answers. Finish the core sections before attempting sections labeled **Going deeper**.

## Readiness checkpoints

- Prove $A^TA$ is positive semidefinite and state exactly when it is positive definite.
- Derive the linear-layer backward gradients ($\nabla_W L = \bar z a^T$) and softmax cross-entropy gradient ($\operatorname{softmax}(z)-e_y$).
- Apply multivariate Gaussian conditioning (Schur complement) and explain why MAP with a Gaussian prior equals $\ell_2$ weight decay.
- Derive the ELBO and Gibbs' inequality ($D_{\mathrm{KL}}\ge 0$) directly from Jensen's inequality.
- State the KKT complementary slackness condition and explain why conditioning $\kappa=L/\mu$ limits gradient-descent step sizes.

Afterward, use the [quick prerequisite reference](../00-math-prerequisites.md) for revision and continue to the [CS229 course notes](../README.md).

## Further study

These are original teaching notes with original examples, exercises, and diagrams. Independent reference treatments:

- [Stanford CS229 Linear Algebra Review](https://cs229.stanford.edu/section/cs229-linalg.pdf)
- [Stanford CS229 Probability Review](https://cs229.stanford.edu/section/cs229-prob.pdf)
- [Stanford CS229 Convex Optimization Review](https://cs229.stanford.edu/section/cs229-cvxopt.pdf)
- [MIT 18.06SC Linear Algebra](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) · [MIT 18.02SC Multivariable Calculus](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/)
