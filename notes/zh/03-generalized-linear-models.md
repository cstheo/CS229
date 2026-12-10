# 广义线性模型（GLM）

**CS229 Spring 2026 · Part I（监督学习）** · [English](../en/03-generalized-linear-models.md)  
[课程录像：Lecture 4](https://www.youtube.com/watch?v=8gVi4Rk21Eg) · [Stanford 讲义：Chapter 3](https://cs229.stanford.edu/main_notes.pdf#page=31)

前置复习：[分类问题与逻辑回归](02-classification-and-logistic-regression.md)。

> **核心主旨：** 线性回归、逻辑回归、Softmax 与泊松回归并非零散技巧，而是同一个统一框架的特例——将**指数分布族**的条件输出分布与**线性自然参数** $\eta=\theta^Tx$ 绑定，即可自动导出规范响应函数、凸损失与统一的梯度更新规则。

## 指数分布族（Exponential Family）

若某概率分布可写成如下标准形式，则称其属于指数分布族：

$$
p(y;\eta)=b(y)\exp\bigl(\eta^T T(y)-a(\eta)\bigr)
$$

- $\eta$：**自然参数（Natural / Canonical Parameter）**。
- $T(y)$：**充分统计量**（多数 GLM 中 $T(y)=y$）。
- $b(y)$：基础测度；$a(\eta)$：**对数配分函数（Log-partition Function）**，用于归一化使积分/求和等于 $1$。

对数配分函数满足极其优美的矩生成恒等式：

$$
\nabla_\eta a(\eta)=\mathbb E[T(y);\eta],\qquad \nabla_\eta^2 a(\eta)=\operatorname{Cov}(T(y);\eta)\succeq 0
$$

由于协方差矩阵恒半正定，$a(\eta)$ 必为凸函数——这直接保证了**所有规范 GLM 的负对数似然关于 $\theta$ 均是凸函数**。

![左：常见指数族的规范响应函数，将线性打分映射为条件期望。右：GLM 统一构建管线及其共享的梯度更新律。](../figures/glm-exponential-family.png)

*原创示意图。*

## 构建 GLM 的三条设计公理

给定输入 $x$ 与目标 $y$，构造一个 GLM 只需确定三步：

1. **分布假设：** $y\mid x;\theta\sim\operatorname{ExponentialFamily}(\eta)$。
2. **预测目标：** 输出充分统计量的条件期望 $h_\theta(x)=\mathbb E[T(y)\mid x;\theta]$。
3. **线性参数化：** 令自然参数与特征线性关联 $\eta=\theta^Tx$（向量自然参数则 $\eta_k=\theta_k^Tx$）。

映射 $g(\eta)=\mathbb E[T(y);\eta]$ 称为**规范响应函数（Canonical Response Function）**，其逆 $g^{-1}$ 称为**规范连接函数（Canonical Link Function）**。

| 目标类型 $y$ | 指数族分布 | 自然参数 $\eta$ | 规范响应 $h_\theta(x)=g(\eta)$ | 对应模型 |
| --- | --- | --- | --- | --- |
| 实数 $\mathbb R$ | 高斯 $\mathcal N(\mu,1)$ | $\eta=\mu$ | $g(\eta)=\eta=\theta^Tx$ | 最小二乘线性回归 |
| 二值 $\{0,1\}$ | 伯努利 $\operatorname{Bernoulli}(\phi)$ | $\eta=\log\frac{\phi}{1-\phi}$ | $g(\eta)=\frac{1}{1+e^{-\eta}}$ | 逻辑回归 |
| 计数 $\{0,1,2,\dots\}$ | 泊松 $\operatorname{Poisson}(\lambda)$ | $\eta=\log\lambda$ | $g(\eta)=e^{\eta}=e^{\theta^Tx}$ | 泊松回归 |
| 多类别 $\{1,\dots,K\}$ | 类别分布 $\operatorname{Categorical}(\phi)$ | $\eta_k=\log(\phi_k/\phi_K)$ | $g(\eta)_k=\frac{e^{\eta_k}}{\sum_j e^{\eta_j}}$ | Softmax 回归 |

## 统一的 MLE 梯度公式

对单样本 $(x,y)$（设 $T(y)=y,\;\eta=\theta^Tx$），对数似然为 $\ell(\theta)=\log b(y)+\theta^Tx\,y-a(\theta^Tx)$。应用链式法则并代入 $a'(\eta)=h_\theta(x)$，立得：

$$
\boxed{\nabla_\theta \ell(\theta)=\bigl(y-h_\theta(x)\bigr)x}
$$

## 核心洞察

- **Sigmoid 与 Softmax 并非凭空拍脑袋：** 一旦为二值或多类目标选定伯努利/类别分布并令 $\eta=\theta^Tx$，数学上必然唯一导出 Sigmoid 与 Softmax。
- **免费获得的全局凸性：** $\nabla^2 a(\eta)=\operatorname{Cov}(T(y))\succeq 0$ 保证规范 GLM 的最大似然估计永无局部极小陷阱。
- **面对新业务目标的建模方法论：** 遇到计数（如到达请求数）、正实数等待延迟等非标准目标时，只需按取值域匹配相应指数族分布，即可成套写出合理输出层与交叉熵/NLL 损失。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 3）与公开录像整理。*
