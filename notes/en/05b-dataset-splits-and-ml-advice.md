# Dataset Splits and Practical ML Advice

**CS229 Spring 2026 · Part I (Supervised Learning · Applied Methodology)** · [中文版](../zh/05b-dataset-splits-and-ml-advice.md)  
[Lecture Recording: Lecture 6](https://www.youtube.com/watch?v=llnEgyyuYkQ&list=PLaqpC4kq8Gpw&index=6) · [Stanford Notes: Chapter 9 §9.3](https://cs229.stanford.edu/main_notes.pdf#page=141)

Prerequisites: [Linear Regression and LMS](01-linear-regression.md), [Generative Learning: GDA & Naive Bayes](04-generative-learning-algorithms.md); Theory companion: [Generalization, Double Descent & Regularization](08-generalization-and-regularization.md).

> **Main idea:** Successful machine learning projects are rarely won by blindly swapping algorithms; they are won through disciplined **data splitting** and an **evidence-driven diagnostic loop**—build a simple baseline fast, then use learning curves, error analysis, and ablations to target the real bottleneck instead of guessing.

## Dataset Splits, Cross-Validation, and Data Leakage

Selecting a model (such as polynomial degree or regularization strength $\lambda$) using **training error** always fails: higher-capacity models achieve lower training error while overfitting badly. Partition data strictly into three disjoint sets:

| Split | Primary Role | Typical Ratio (Classical Small Data vs. Modern Big Data) | Golden Rule |
| --- | --- | --- | --- |
| **Train** | Fit model parameters $\theta$ | 60%–70% vs. 98%–99% | The only split allowed for parameter updates and preprocessing statistics |
| **Dev (Validation)** | Tune hyperparameters ($\lambda$, architecture, features), early stopping, error analysis | 15%–20% vs. 0.5%–1% (enough absolute examples for low variance, e.g., ImageNet 50K) | Must match the **target deployment / test distribution** |
| **Test** | One-time **unbiased generalization estimate** after all decisions are frozen | 15%–20% vs. 0.5%–1% | **Never** use for hyperparameter tuning, feature selection, or early stopping |

- **Cross-Validation (when data is scarce):**
  - **Hold-out CV:** Fast and simple, but sets aside 20%–30% of data during model selection (often followed by retraining the chosen model on Train+Dev).
  - **$k$-fold CV ($k=5$ or $10$):** Partition training data into $k$ folds, train $k$ times holding out one fold each time, and average validation errors; extreme scarce-data case ($k=n$) is **Leave-One-Out CV (LOOCV)**.
- **Common Data Leakage Traps:**
  1. **Preprocessing leakage:** Computing normalization mean/variance, PCA, or imputation on the full dataset before splitting leaks Dev/Test statistics into training (always **`fit` on Train only**, then `transform` Dev/Test).
  2. **Group / temporal leakage:** Randomly splitting multiple records from the same user/patient or future timestamps across Train and Test (split by group ID or chronologically instead).
  3. **Test-set overfitting (adaptive overfitting):** Repeatedly iterating on the model against Test turns Test into a contaminated Dev set (in LLMs, this mirrors **benchmark contamination**).

![Left: Learning curves separating high bias (high plateau) from high variance (persistent train-dev gap). Right: Train/Dev/Test split discipline and the four-step diagnostic iteration loop.](../figures/dataset-splits-ml-advice.png)

*Original diagram.*

## Evaluation Metrics and Single-Number Targets

Lock down a clear evaluation metric before iterating so every experiment yields an unambiguous up/down decision:

- **Accuracy trap under class imbalance:** If rare faults or spam occur $0.1\%$ of the time, predicting $0$ everywhere achieves $99.9\%$ accuracy while being useless. Prefer **Precision**, **Recall**, **$F_1 = \frac{2PR}{P+R}$**, or threshold-free **ROC-AUC / PR-AUC**.
- **Optimizing vs. Satisficing metrics:** Pick **one optimizing metric** to maximize/minimize (e.g., validation $F_1$ or perplexity), and treat systems constraints as **satisficing thresholds** (e.g., P99 latency $<50\text{ ms}$, VRAM $\le 24\text{ GB}$).

## Core Diagnostics: Bias/Variance, Learning Curves, Error Analysis, and Ablations

When validation error is poor, do not guess whether to collect more data or scale the model—run **diagnostics** first:

| Observed Pattern (comparing human/Bayes level, Train, and Dev error) | Diagnosis | Targeted Fixes | Ineffective Actions |
| --- | --- | --- | --- |
| High Train error, Dev $\approx$ Train (curves plateau high) | **High Bias (Underfitting)** | Increase model capacity, add richer features, reduce regularization $\lambda$, train longer | **Collecting more training data** (curves already plateaued) |
| Low Train error, Dev $\gg$ Train (large gap) | **High Variance (Overfitting)** | **Collect more training data**, data augmentation, increase $\lambda$ / dropout, prune features | Adding more parameters or complex features |
| Low Train & Train-Dev error, high target Dev error | **Data Distribution Mismatch** | Collect target-domain data, synthesize target-like data, domain adaptation | Collecting more mismatched source-domain data |
| Higher training loss than a simpler model | **Optimization / Bug** | Check gradients, learning-rate schedule, preprocessing, and numerical stability; overfit a tiny batch first | Assuming insufficient capacity |

### 1. Learning Curves
Plot both Train error and Dev error against training set size $m$:
- **High bias signature:** Both curves quickly converge and **plateau at a high error rate** $\implies$ more data will not fix the bottleneck; improve model expressivity.
- **High variance signature:** Train error stays low while Dev error remains much higher **with a visible downward trend** $\implies$ more training data is directly worth collecting.

### 2. Error Analysis
Manually inspect roughly **100 misclassified Dev examples**, categorize failure modes, and tabulate their percentages (e.g., label noise $8\%$, blurry inputs $12\%$, one long-tail class $55\%$). This quantifies the **ceiling gain** of each fix before writing code and frequently uncovers labeling bugs or metric flaws.

### 3. Ablation (Ablative) Analysis
After a complex pipeline (preprocessing, engineered features, regularizers, architectural modules, heuristics) improves performance, **remove one component at a time** and re-evaluate on Dev:
- Sharp performance drop $\implies$ essential contributor;
- Negligible change $\implies$ strip it out to simplify code, cut latency, and reduce maintenance cost.

## Recommended Iterative Workflow

1. **Build a quick-and-dirty baseline fast:** Stand up the full data-to-metric pipeline early, verify zero leakage, and sanity-check by overfitting a tiny subset to near-zero loss.
2. **Run diagnostics:** Compare Train/Dev errors and learning curves to separate bias, variance, mismatch, and optimization bugs.
3. **Prioritize via error analysis & ablations:** Let failure-mode percentages guide the next change, modify one variable at a time, and prune components that do not earn their keep.
4. **Evaluate on Test once:** Keep Test locked until the model is finalized.

## Key Insights

- **Diagnose before optimizing:** Spending one hour on learning curves and 100 Dev errors routinely saves weeks of misguided data collection or architecture churn.
- **Split hygiene is non-negotiable:** Preprocessing leakage, group leakage, or tuning on Test invalidates every reported number.
- **Bridge to modern LLMs and systems research:** LLM **scaling laws** generalize learning curves, **benchmark contamination** is test-set leakage at web scale, and the **ablation table** in every top ML/systems paper is CS229 ablative analysis in action.

*Synthesized from CS229 Spring 2026 Lecture 6 (`llnEgyyuYkQ`), official lecture notes (`sources/notes.pdf`, Ch. 9 §9.3), and the CS229 *Advice for Applying Machine Learning* handout.*
