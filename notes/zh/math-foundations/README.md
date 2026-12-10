# CS229 数学基础指南（中文版）

[English](../../en/math-foundations/README.md) · [CS229 课程笔记总目录](../README.md)

从定义出发系统建立贯穿 **CS229 Spring 2026** 全课程的数学根基：线性代数、微积分、数值分解、概率与多元高斯、信息论与集中不等式、以及凸优化与拉格朗日对偶。本系列独立于课程讲次编排，只需高中代数与解析几何即可上手。

## 学习路径

| 阶段 | 章节 | 主题轨道 | 学完后你应能独立讲清 |
| --- | --- | --- | --- |
| 1 | [向量、空间与矩阵](01-vectors-spaces-and-matrices.md) | 线性代数 | 向量、张成、基与维数、外积 / Hadamard 积与批处理张量 |
| 2 | [线性方程组与秩](02-linear-systems-and-rank.md) | 线性代数 | 主元如何揭示秩；解的“存在性”与“唯一性”的本质区别 |
| 3 | [正交性与最小二乘](03-orthogonality-and-least-squares.md) | 线性代数 | 为何正交投影留下垂直残差并自然导出正规方程 |
| 4 | [特征值与正定性](04-eigenvalues-and-positive-definiteness.md) | 线性代数 | 二次型如何识别碗形极小、平坦峡谷与鞍点 |
| 5 | [单变量微积分](05-single-variable-calculus.md) | 微积分 | 极限、导数、定积分与泰勒局部逼近 |
| 6 | [多变量微积分](06-multivariable-calculus.md) | 微积分 | 梯度、雅可比、Hessian，以及矩阵与 Softmax 快捷求导 |
| 7 | [矩阵分解与条件数](07-decompositions-and-conditioning.md) | 线性代数 | QR、SVD、伪逆、数值条件数与 Eckart–Young 低秩逼近 |
| 8 | [概率论、随机变量与多元高斯](08-probability-and-distributions.md) | 概率统计 | 贝叶斯定理、协方差半正定、多元高斯条件分布、MLE 与 MAP |
| 9 | [信息论、Jensen 不等式与集中界](09-information-theory-and-bounds.md) | 信息与理论 | 熵、交叉熵、KL 非对称性、Jensen/ELBO、Hoeffding 与并集界 |
| 10 | [凸性、拉格朗日对偶与迭代优化](10-convex-and-constrained-optimization.md) | 优化理论 | 凸性判据、拉格朗日乘子、KKT 对偶、GD/Momentum/牛顿法速率 |

- **线性代数主线：** **1 → 2 → 3 → 4 → 7**
- **微积分与优化主线：** **5 → 6 → 10**（衔接第 4 章正定性与第 7 章条件数）
- **概率与信息论主线：** **8 → 9**（衔接第 4 章半正定与第 5 章积分，直接解锁逻辑回归/GLM、GDA、EM/VAE、扩散模型、LLM、RLVR 与泛化理论）

## 学习建议

先读定义、手算示例，再合上笔记独立复现推导。每章末尾均附 4 道自测题与详尽解析；建议先吃透核心小节，再研读标有**进阶拓展（Going deeper）**的部分。

## 掌握度自检清单

- 证明 $A^TA$ 恒半正定，并准确说出它何时严格正定。
- 独立推导线性层反向传播梯度（$\nabla_W L=\bar z a^T$）与 Softmax 交叉熵梯度（$\operatorname{softmax}(z)-e_y$）。
- 应用多元高斯条件分布公式（Schur 补），并解释为何高斯先验下的 MAP 等价于 $\ell_2$ 权重衰减。
- 由 Jensen 不等式两行推出 ELBO 与 Gibbs 不等式（$D_{\mathrm{KL}}\ge 0$）。
- 说出 KKT 互补松弛条件，并解释为何条件数 $\kappa=L/\mu$ 制约梯度下降步长。

学完后可用 [前置数学速查](../00-math-prerequisites.md) 快速回顾，并进入 [CS229 课程笔记](../README.md)。

## 延伸参考资料

- [Stanford CS229 线性代数讲义](https://cs229.stanford.edu/section/cs229-linalg.pdf)
- [Stanford CS229 概率论讲义](https://cs229.stanford.edu/section/cs229-prob.pdf)
- [Stanford CS229 凸优化讲义](https://cs229.stanford.edu/section/cs229-cvxopt.pdf)
- [MIT 18.06SC 线性代数](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) · [MIT 18.02SC 多变量微积分](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/)
