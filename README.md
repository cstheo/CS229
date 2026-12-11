# CS229: Machine Learning

Course materials, bilingual study notes, mathematical foundations, and problem sets for **Stanford CS229 (Spring 2026)**, taught by Tengyu Ma and Chris Ré.

- **Course Website:** [cs229.stanford.edu/index.html-spr26](https://cs229.stanford.edu/index.html-spr26)
- **Official Lecture Notes:** [notes.pdf](notes.pdf) ([Stanford online](https://cs229.stanford.edu/main_notes.pdf))
- **YouTube Playlist:** [Stanford CS229 Machine Learning | Spring 2026](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw)

## Repository Layout

- `notes.pdf` — Official CS229 Spring 2026 lecture notes (Tengyu Ma & Andrew Ng, Chapters 1–21 + Appendix A).
- `notes/` — Symmetric bilingual study notes ([portal](notes/README.md)):
  - `notes/en/` — English course notes (`00`–`16`) and 10-chapter [Mathematics Foundations](notes/en/math-foundations/README.md).
  - `notes/zh/` — Chinese mirror notes (`00`–`16`) and 10-chapter [数学基础指南](notes/zh/math-foundations/README.md).
  - `notes/figures/` — 24 shared diagrams referenced by both English and Chinese notes.
- `ps1/` — Problem Set 1: Gradient descent convergence, locally weighted regression, feature maps, double descent, and implicit regularization.
- `ps2/` — Problem Set 2: Logistic regression stability, GLM convexity, Poisson regression, imbalanced classification, simple neural nets, and MNIST.
- `ps3/` — Problem Set 3: Semi-supervised EM, $k$-means clustering, PCA, and decision trees.
- `environment.yml` / `requirements.txt` — Python dependencies (`conda` or `pip`).
- `Dockerfile` / `Makefile` — Offline TeX Live build environment for compiling problem set PDFs.

## Problem Sets

| # | Topics | Handout | LaTeX Source | Starter Code |
| --- | --- | --- | --- | --- |
| 1 | GD convergence, LWR, feature maps, double descent, implicit regularization | [ps1.pdf](ps1/questions/ps1.pdf) | [ps1.tex](ps1/questions/ps1.tex) | [ps1/src/](ps1/src/) |
| 2 | Logistic stability, GLM convexity, Poisson GLM, imbalanced data, simple NN, MNIST | [ps2.pdf](ps2/questions/ps2.pdf) | [ps2.tex](ps2/questions/ps2.tex) | [ps2/src/](ps2/src/) |
| 3 | Semi-supervised EM, $k$-means, PCA, decision trees | [ps3.pdf](ps3/questions/ps3.pdf) | [ps3.tex](ps3/questions/ps3.tex) | [ps3/src/](ps3/src/) |

## Mathematics Foundations (`notes/{en,zh}/math-foundations/`)

| # | Track | Topic | EN | 中文 |
| --- | --- | --- | --- | --- |
| 01 | Linear Algebra | Vectors, spaces, matrices, outer/Hadamard products & tensors | [EN](notes/en/math-foundations/01-vectors-spaces-and-matrices.md) | [中文](notes/zh/math-foundations/01-vectors-spaces-and-matrices.md) |
| 02 | Linear Algebra | Linear systems, Gaussian elimination, and rank | [EN](notes/en/math-foundations/02-linear-systems-and-rank.md) | [中文](notes/zh/math-foundations/02-linear-systems-and-rank.md) |
| 03 | Linear Algebra | Orthogonality, projections, and least squares | [EN](notes/en/math-foundations/03-orthogonality-and-least-squares.md) | [中文](notes/zh/math-foundations/03-orthogonality-and-least-squares.md) |
| 04 | Linear Algebra | Eigenvalues, spectral theorem, and positive definiteness | [EN](notes/en/math-foundations/04-eigenvalues-and-positive-definiteness.md) | [中文](notes/zh/math-foundations/04-eigenvalues-and-positive-definiteness.md) |
| 05 | Calculus | Single-variable derivatives, integrals, and Taylor expansion | [EN](notes/en/math-foundations/05-single-variable-calculus.md) | [中文](notes/zh/math-foundations/05-single-variable-calculus.md) |
| 06 | Calculus | Multivariable gradients, Jacobians, Hessians, and matrix/softmax derivatives | [EN](notes/en/math-foundations/06-multivariable-calculus.md) | [中文](notes/zh/math-foundations/06-multivariable-calculus.md) |
| 07 | Linear Algebra | QR, SVD, pseudoinverse, conditioning, and Eckart–Young low-rank approximation | [EN](notes/en/math-foundations/07-decompositions-and-conditioning.md) | [中文](notes/zh/math-foundations/07-decompositions-and-conditioning.md) |
| 08 | Probability | Bayes' rule, covariance PSD, multivariate Gaussian conditioning, MLE vs. MAP | [EN](notes/en/math-foundations/08-probability-and-distributions.md) | [中文](notes/zh/math-foundations/08-probability-and-distributions.md) |
| 09 | Info & Theory | Entropy, cross-entropy, KL divergence, Jensen/ELBO, Hoeffding & union bound | [EN](notes/en/math-foundations/09-information-theory-and-bounds.md) | [中文](notes/zh/math-foundations/09-information-theory-and-bounds.md) |
| 10 | Optimization | Convexity, Lagrange multipliers, KKT duality, and GD/Momentum/Newton rates | [EN](notes/en/math-foundations/10-convex-and-constrained-optimization.md) | [中文](notes/zh/math-foundations/10-convex-and-constrained-optimization.md) |

## Lectures & Study Notes (Spring 2026)

Quick math refresher: [00 · Calculus & Linear Algebra Prerequisites](notes/en/00-math-prerequisites.md) · [中文](notes/zh/00-math-prerequisites.md)

| # | Part | Topic | Notes Ch. | Notes (EN / 中文) | Recording |
| --- | --- | --- | --- | --- | --- |
| 01 | I · Supervised | Linear regression and LMS | Ch. 1 §§1.1–1.2 | [EN](notes/en/01-linear-regression.md) · [中文](notes/zh/01-linear-regression.md) | [L1](https://www.youtube.com/watch?v=DATnpGoGhM8) · [L2](https://www.youtube.com/watch?v=cmNIMjPYdgM) |
| 02 | I · Supervised | Classification, probabilistic regression, and logistic regression | Ch. 1 §§1.3–1.4, Ch. 2 | [EN](notes/en/02-classification-and-logistic-regression.md) · [中文](notes/zh/02-classification-and-logistic-regression.md) | [L3](https://www.youtube.com/watch?v=uJF_gL3jhxI) |
| 03 | I · Supervised | Exponential family and generalized linear models (GLMs) | Ch. 3 | [EN](notes/en/03-generalized-linear-models.md) · [中文](notes/zh/03-generalized-linear-models.md) | [L4](https://www.youtube.com/watch?v=8gVi4Rk21Eg) |
| 04 | I · Supervised | Generative learning: GDA and Naive Bayes | Ch. 4 | [EN](notes/en/04-generative-learning-algorithms.md) · [中文](notes/zh/04-generative-learning-algorithms.md) | [L5](https://www.youtube.com/watch?v=zRdE8A4UZes) |
| 05 | I · Supervised | Kernel methods and support vector machines (SVM) | Ch. 5–6 | [EN](notes/en/05-kernels-and-svm.md) · [中文](notes/zh/05-kernels-and-svm.md) | *(Omitted in Spring 2026)* |
| 05b | I · Supervised | Dataset splits, cross-validation, and practical ML advice | Ch. 9 §9.3 & ML Advice | [EN](notes/en/05b-dataset-splits-and-ml-advice.md) · [中文](notes/zh/05b-dataset-splits-and-ml-advice.md) | [L6](https://www.youtube.com/watch?v=llnEgyyuYkQ&list=PLaqpC4kq8Gpw&index=6) |
| 06 | II · Deep Learning | Neural networks: architectures and modern modules | Ch. 7 §§7.1–7.3 | [EN](notes/en/06-neural-networks-architecture.md) · [中文](notes/zh/06-neural-networks-architecture.md) | [L7](https://www.youtube.com/watch?v=fRM41w9jzQo) |
| 07 | II · Deep Learning | Backpropagation, vectorization, and optimization (SGD/AdamW) | Ch. 7 §§7.4–7.5 | [EN](notes/en/07-backpropagation-and-optimization.md) · [中文](notes/zh/07-backpropagation-and-optimization.md) | [L8](https://www.youtube.com/watch?v=ne2ngVAoMG8) |
| 08 | III · Generalization | Generalization, bias–variance, double descent, and regularization | Ch. 8–9 | [EN](notes/en/08-generalization-and-regularization.md) · [中文](notes/zh/08-generalization-and-regularization.md) | [L6](https://www.youtube.com/watch?v=llnEgyyuYkQ&list=PLaqpC4kq8Gpw&index=6) |
| 09 | IV · Unsupervised | $k$-means clustering, EM algorithms, and VAEs | Ch. 10–11 | [EN](notes/en/09-clustering-em-and-vae.md) · [中文](notes/zh/09-clustering-em-and-vae.md) | [L9](https://www.youtube.com/watch?v=bSmIGBCoffA) · [L10](https://www.youtube.com/watch?v=sUS-eTa0l6s) |
| 10 | IV · Unsupervised | Dimensionality reduction: PCA and ICA | Ch. 12–13 | [EN](notes/en/10-dimensionality-reduction-pca-and-ica.md) · [中文](notes/zh/10-dimensionality-reduction-pca-and-ica.md) | [L10](https://www.youtube.com/watch?v=sUS-eTa0l6s) |
| 11 | V · Gen & Foundation | Diffusion models (DDPM and reverse-time SDE) | Ch. 14 | [EN](notes/en/11-diffusion-models.md) · [中文](notes/zh/11-diffusion-models.md) | [L11](https://www.youtube.com/watch?v=dqUMCzWjZSI) |
| 12 | V · Gen & Foundation | Foundation models, LoRA, contrastive representation learning, and RAG | Ch. 15–16 | [EN](notes/en/12-foundation-models-and-representation-learning.md) · [中文](notes/zh/12-foundation-models-and-representation-learning.md) | [L12](https://www.youtube.com/watch?v=_kREM2UAiJ8) |
| 13 | V · Gen & Foundation | Large language models, Transformers, KV cache, GQA, and MoE | Ch. 17 | [EN](notes/en/13-large-language-models-and-transformers.md) · [中文](notes/zh/13-large-language-models-and-transformers.md) | [L13](https://www.youtube.com/watch?v=lNTajqxxOn4) · [L14](https://www.youtube.com/watch?v=pwQ0l4hFCVI) |
| 14 | V · Gen & Foundation | Reasoning in LLMs: Chain-of-Thought, RLVR, GRPO, and CISPO | Ch. 18 | [EN](notes/en/14-reasoning-in-llms.md) · [中文](notes/zh/14-reasoning-in-llms.md) | [Playlist](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw) |
| 15 | VI · RL & Control | MDPs, value/policy iteration, and continuous control (LQR/DDP/LQG) | Ch. 19–20 | [EN](notes/en/15-mdps-value-iteration-and-control.md) · [中文](notes/zh/15-mdps-value-iteration-and-control.md) | [L16](https://www.youtube.com/watch?v=hHC-SF3utxg) |
| 16 | VI · RL & Control | Policy gradient methods: REINFORCE, baselines, and PPO | Ch. 21 | [EN](notes/en/16-policy-gradient-and-ppo.md) · [中文](notes/zh/16-policy-gradient-and-ppo.md) | [L16](https://www.youtube.com/watch?v=hHC-SF3utxg) |

## Environment & Building PDFs

**Python environment** (choose either `pip` with Python 3.12 or upstream `conda` with Python 3.9):

```bash
# pip (Python 3.12)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# conda (upstream environment)
conda env create -f environment.yml && conda activate cs229
```

**Compiling problem set LaTeX PDFs** via the bundled offline TeX Live Docker image:

```bash
make image    # Build the cs229-tex:2026 image
make pdf      # Compile ps1, ps2, and ps3 (or run make ps1 / make ps2 / make ps3)
make clean    # Remove LaTeX auxiliary files
```
