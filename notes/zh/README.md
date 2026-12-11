# CS229 Spring 2026 课程学习笔记（中文版）

**授课教师：** Tengyu Ma & Chris Ré · [English Index](../en/README.md)  
**官方资料：** [CS229 Spring 2026 官网](https://cs229.stanford.edu/index.html-spr26) · [官方讲义 PDF](../../notes.pdf)（[在线版](https://cs229.stanford.edu/main_notes.pdf)）· [YouTube 官方播放列表（Stanford Online）](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw)

> **结合 `PLAN.md` W1 的 AI Infra 速通建议：** 若正按 2.5 天极简抽骨节奏向 CS224N 与 CS336 推进，优先精读标注 **`★ 核心`** 的 9 篇（`01`、`02`、`06`、`07`、`08`、`12`、`13`、`14`、`16`），其余经典统计与控制专题（`03`–`05`、`09`–`11`、`15`）速览核心主旨与洞察建立全局视野即可。

## 数学前置

- [CS229 数学基础指南（10 章全覆盖：线代、微积分、概率、信息论与凸优化）](math-foundations/README.md) ·（[English](../en/math-foundations/README.md)）
- [00 · 微积分与线性代数前置速查](00-math-prerequisites.md) ·（[English](../en/00-math-prerequisites.md)）

## 全课程章节笔记目录（覆盖 Chapters 1–21）

| 编号 | 模块 | 专题（中文版） | English | 讲义章节 | Spring 2026 录像 | 优先级 |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | Part I · 监督学习 | [线性回归与最小均方（LMS）](01-linear-regression.md) | [EN](../en/01-linear-regression.md) | Ch. 1 §§1.1–1.2 | [L1](https://www.youtube.com/watch?v=DATnpGoGhM8) · [L2](https://www.youtube.com/watch?v=cmNIMjPYdgM) | ★ 核心 |
| 02 | Part I · 监督学习 | [分类问题、概率解释与逻辑回归](02-classification-and-logistic-regression.md) | [EN](../en/02-classification-and-logistic-regression.md) | Ch. 1 §§1.3–1.4, Ch. 2 | [L3](https://www.youtube.com/watch?v=uJF_gL3jhxI) | ★ 核心 |
| 03 | Part I · 监督学习 | [广义线性模型（GLM）](03-generalized-linear-models.md) | [EN](../en/03-generalized-linear-models.md) | Ch. 3 | [L4](https://www.youtube.com/watch?v=8gVi4Rk21Eg) | 视野 |
| 04 | Part I · 监督学习 | [生成式学习：GDA 与朴素贝叶斯](04-generative-learning-algorithms.md) | [EN](../en/04-generative-learning-algorithms.md) | Ch. 4 | [L5](https://www.youtube.com/watch?v=zRdE8A4UZes) | 视野 |
| 05 | Part I · 监督学习 | [核方法与支持向量机（SVM）](05-kernels-and-svm.md) | [EN](../en/05-kernels-and-svm.md) | Ch. 5–6 | *（2026 春季课表未讲授）* | 视野 |
| 05b | Part I · 监督学习 | [数据集划分与机器学习实战建议](05b-dataset-splits-and-ml-advice.md) | [EN](../en/05b-dataset-splits-and-ml-advice.md) | Ch. 9 §9.3 & ML Advice | [L6](https://www.youtube.com/watch?v=llnEgyyuYkQ&list=PLaqpC4kq8Gpw&index=6) | ★ 核心 |
| 06 | Part II · 深度学习 | [神经网络：架构与现代核心模块](06-neural-networks-architecture.md) | [EN](../en/06-neural-networks-architecture.md) | Ch. 7 §§7.1–7.3 | [L7](https://www.youtube.com/watch?v=fRM41w9jzQo) | ★ 核心 |
| 07 | Part II · 深度学习 | [反向传播、向量化与优化器](07-backpropagation-and-optimization.md) | [EN](../en/07-backpropagation-and-optimization.md) | Ch. 7 §§7.4–7.5 | [L8](https://www.youtube.com/watch?v=ne2ngVAoMG8) | ★ 核心 |
| 08 | Part III · 泛化理论 | [泛化理论、双下降现象与正则化](08-generalization-and-regularization.md) | [EN](../en/08-generalization-and-regularization.md) | Ch. 8–9 | [L6](https://www.youtube.com/watch?v=llnEgyyuYkQ&list=PLaqpC4kq8Gpw&index=6) | ★ 核心 |
| 09 | Part IV · 无监督学习 | [k-Means、EM 算法与 VAE](09-clustering-em-and-vae.md) | [EN](../en/09-clustering-em-and-vae.md) | Ch. 10–11 | [L9](https://www.youtube.com/watch?v=bSmIGBCoffA) · [L10](https://www.youtube.com/watch?v=sUS-eTa0l6s) | 视野 |
| 10 | Part IV · 无监督学习 | [降维方法：PCA 与 ICA](10-dimensionality-reduction-pca-and-ica.md) | [EN](../en/10-dimensionality-reduction-pca-and-ica.md) | Ch. 12–13 | [L10](https://www.youtube.com/watch?v=sUS-eTa0l6s) | 视野 |
| 11 | Part V · 生成与基础模型 | [扩散模型（Diffusion Models）](11-diffusion-models.md) | [EN](../en/11-diffusion-models.md) | Ch. 14 | [L11](https://www.youtube.com/watch?v=dqUMCzWjZSI) | 视野 |
| 12 | Part V · 生成与基础模型 | [基础模型、LoRA、表征学习与 RAG](12-foundation-models-and-representation-learning.md) | [EN](../en/12-foundation-models-and-representation-learning.md) | Ch. 15–16 | [L12](https://www.youtube.com/watch?v=_kREM2UAiJ8) | ★ 核心 |
| 13 | Part V · 生成与基础模型 | [大语言模型与 Transformer 架构](13-large-language-models-and-transformers.md) | [EN](../en/13-large-language-models-and-transformers.md) | Ch. 17 | [L13](https://www.youtube.com/watch?v=lNTajqxxOn4) · [L14](https://www.youtube.com/watch?v=pwQ0l4hFCVI) | ★ 核心 |
| 14 | Part V · 生成与基础模型 | [大语言模型推理：CoT 与 RLVR](14-reasoning-in-llms.md) | [EN](../en/14-reasoning-in-llms.md) | Ch. 18 | [播放列表](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw) | ★ 核心 |
| 15 | Part VI · 强化学习与控制 | [MDP、值迭代与连续控制（LQR/DDP/LQG）](15-mdps-value-iteration-and-control.md) | [EN](../en/15-mdps-value-iteration-and-control.md) | Ch. 19–20 | [L16](https://www.youtube.com/watch?v=hHC-SF3utxg) | 视野 |
| 16 | Part VI · 强化学习与控制 | [策略梯度方法：REINFORCE 与 PPO](16-policy-gradient-and-ppo.md) | [EN](../en/16-policy-gradient-and-ppo.md) | Ch. 21 | [L16](https://www.youtube.com/watch?v=hHC-SF3utxg) | ★ 核心 |

*说明：Spring 2026 课堂幻灯片与 Google Sheets 课表需 Stanford 校内账号访问；本套中英双语笔记严格基于公开的 CS229 Spring 2026 官方讲义（`sources/notes.pdf`）与 Stanford Online 公开课程录像整理，并配有 `../figures/` 原创示意图。*
