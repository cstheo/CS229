# 线性回归与最小均方（LMS）

**CS229 Spring 2026 · Part I（监督学习·首节技术课）** · [English](../en/01-linear-regression.md)  
[课程录像：Lecture 2](https://www.youtube.com/watch?v=cmNIMjPYdgM) · [Stanford 讲义：Chapter 1, §§1.1–1.2](https://cs229.stanford.edu/main_notes.pdf#page=10)

前置复习：[微积分与线性代数前置速查](00-math-prerequisites.md)。

> **核心主旨：** 线性回归用特征的线性组合预测连续目标，并通过最小化平方误差建立凸优化问题——既可用迭代式梯度下降（Batch / SGD / Mini-batch）扩展到大规模数据，也可通过正规方程直接求解几何正交投影。

## 模型与目标函数

给定 $m$ 组带标注训练样本 $(x^{(i)},y^{(i)})$，通过增广常数项 $x_0=1$ 吸收截距，线性假设函数写为：

$$
\hat y=h_\theta(x)=\theta^T x=\theta_0+\sum_{j=1}^{d}\theta_jx_j
$$

通过最小化均方误差（MSE）拟合权重参数：

$$
J(\theta)=\frac{1}{2m}\sum_{i=1}^{m}\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)^2
$$

因子 $1/2$ 用于求导时抵消平方系数；除以 $m$ 仅缩放梯度幅值而不改变最优解位置（Stanford 原讲义采用求和形式）。

![左：线性拟合直线与竖直预测残差。右：全批量梯度下降在平方误差等高线上逐步逼近全局极小值。](../figures/linear-regression-lms.png)

*合成数据；原创示意图。*

## LMS 更新规则

**LMS（Least Mean Squares，最小均方）**：对单个样本应用链式法则：

$$
\frac{\partial}{\partial\theta_j}\frac12(h_\theta(x)-y)^2=(h_\theta(x)-y)x_j
$$

沿负梯度方向更新参数，得到 Widrow-Hoff 学习规则：

$$
\boxed{\theta_j\leftarrow\theta_j+\alpha\bigl(y-h_\theta(x)\bigr)x_j}
$$

其中 $\alpha>0$ 为学习率：预测误差越大，参数修正幅度越大，且按对应特征 $x_j$ 比例分配更新量。

## 批量、随机与小批量梯度下降

对包含 $b$ 个样本的批次 $B$，采用**平均梯度**更新：

$$
\boxed{\theta\leftarrow\theta-\frac{\alpha}{b}\sum_{i\in B}\bigl(\theta^Tx^{(i)}-y^{(i)}\bigr)x^{(i)}}
$$

| 方法 | 单步样本数 | 核心权衡 |
| --- | --- | --- |
| **Batch GD（批量）** | $b=m$ | 梯度精确，但每步需遍历全量数据、开销大 |
| **SGD（随机）** | $b=1$ | 单步极快，但梯度噪声大、损失会上下震荡 |
| **Mini-batch GD（小批量）** | $1<b<m$ | 兼顾 GPU 矩阵并行算力与梯度方差平滑（深度学习默认范式） |

> **术语避坑（教材 vs. PyTorch 工程）：** 教科书严格定义 **SGD 为单样本更新（$b=1$）**；但 PyTorch（`torch.optim.SGD`）与现代深度学习论文中，“SGD”通常作为 **Mini-batch SGD** 的简称（因 $b<m$ 的随机采样都是无偏随机梯度估计，实际靠 `batch_size` 吃满 GPU 矩阵乘法）。

**训练循环：** 初始化权重 → 打乱数据 → 取一个批次 → 前向预测 → 平均梯度 → 同步更新所有坐标 → 重复；完整遍历训练集一遍称为一个 **epoch**。

- 所有坐标必须基于**同一份旧权重**同步计算。
- $\alpha$ 过小收敛慢，过大（超过 Hessian 步长红线 $2/\lambda_{\max}$）会跨谷底震荡发散。
- 平方误差线性回归是**全局凸函数**（$H=\frac1m X^TX\succeq 0$），无局部极小陷阱；但 SGD 单步仍可能使全量训练损失暂时上升。

## 矩阵形式与正规方程

将样本按行堆叠为设计矩阵 $X$（含全 1 截距列），直接令梯度为零可得**正规方程（Normal Equations）**：

$$
\nabla J(\theta)=\frac1m X^T(X\theta-y),\qquad X^TX\theta^*=X^Ty
$$

当 $X$ 列满秩时，$\theta^*=(X^TX)^{-1}X^Ty$ 唯一存在。实际代码中应使用数值更稳定的最小二乘求解器（如 QR/SVD），避免直接计算逆矩阵。

## 核心洞察

- **迭代优化 vs. 闭式解的规模拐点：** 正规方程免调学习率，但求逆代价为 $O(d^3)$；一旦特征维数 $d$ 很大或模型非线性，迭代式 Mini-batch 梯度下降是唯一可扩展路径。
- **几何视角即正交投影：** $X^T(y-X\theta^*)=0$ 说明最优残差垂直于特征列空间，与 [前置数学](00-math-prerequisites.md) 的投影定理完全统一。
- **统计视角伏笔：** 为什么选平方误差而非绝对值误差？下一节将证明它等价于高斯噪声假设下的最大似然估计。

*基于 CS229 Spring 2026 公开录像与官方讲义（`sources/notes.pdf`，Ch. 1 §§1.1–1.2）整理。Spring 2026 课堂幻灯片需 Stanford 校内权限访问。*
