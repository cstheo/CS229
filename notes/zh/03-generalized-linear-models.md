# 广义线性模型（GLM）

**CS229 Spring 2026 · Part I（监督学习）** · [English](../en/03-generalized-linear-models.md)  
[课程录像：Lecture 4](https://www.youtube.com/watch?v=8gVi4Rk21Eg) · [Stanford 讲义：Chapter 3](https://cs229.stanford.edu/main_notes.pdf#page=31)

前置复习：[分类问题与逻辑回归](02-classification-and-logistic-regression.md)。

> **核心主旨：** 线性回归、逻辑回归、Softmax 与泊松回归并非零散技巧，而是同一个统一框架的特例——将**指数分布族**的条件输出分布与**线性自然参数** $\eta=\theta^Tx$ 绑定，即可自动导出规范响应函数、凸损失与统一的梯度更新规则。

## 指数分布族（Exponential Family）

> **明确假设对象：** GLM 中的指数族分布是对**条件输出分布 $p(y\mid x;\theta)$** 做假设，**绝不对输入特征 $x$ 的分布做任何假设**（对 $p(x\mid y)$ 建模属于下一讲生成式模型）。

若某概率分布可写成如下标准形式，则称其属于指数分布族：

$$
p(y;\eta)=b(y)\exp\bigl(\eta^T T(y)-a(\eta)\bigr)=\frac{b(y)e^{\eta^T T(y)}}{e^{a(\eta)}}
$$

- **$b(y)$（基础测度）：** 旋钮归零（$\eta=0$）时的分布“默认底稿”，决定 $y$ 的合法取值范围（支撑集）与固有权重；因不含 $\eta$，优化求导时消失。
- **$T(y)$（充分统计量）：** 分布的“可控抓手 / 自由度”（如固定方差高斯 $T(y)=y$ 只能平移，均值方差均未知的高斯 $T(y)=(y,y^2)^T$ 可同时控位置与胖瘦；多分类为 one-hot 向量 $e_y$）。
- **$\eta$（自然参数）：** 施加在底稿上的**指数倾斜旋钮**，取值无界（恰好适配 $\eta=\theta^Tx$）；调大 $\eta$ 会单调把概率质量推向 $T(y)$ 更大的方向。
- **$a(\eta)$（对数配分函数）：** 等于 $\log Z(\eta)$，强行把归一化总面积拉回 $1$；同时像“DNA 编码本”一样生成分布各阶矩（可选的离散/尺度参数 $\phi$ 如高斯的 $\sigma^2$ 仅缩放方差，不改变均值与 MLE 最优 $\theta^*$）：

$$
\nabla_\eta a(\eta)=\mathbb E[T(y);\eta],\qquad \nabla_\eta^2 a(\eta)=\operatorname{Cov}(T(y);\eta)\succeq 0
$$

- **哪些常见分布不属于指数族？（看清边界）：** ① 取值边界依赖参数的分布（如 $\operatorname{Uniform}(a,b)$）；② 重尾分布（柯西、学生 $t$-分布、均值未知的拉普拉斯分布）；③ 混合分布（如高斯混合模型 GMM——混合后失去全局凸性，需用 EM 算法）。*(Pitman–Koopman–Darmois 定理表明正则条件下只有指数族拥有固定维充分统计量。)*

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

## 统一的 MLE 损失、梯度与全局凸性证明

对训练集 $\{(x^{(i)},y^{(i)})\}_{i=1}^m$（设 $\eta_i=\theta^Tx^{(i)}$），去掉与 $\theta$ 无关的 $\log b(y^{(i)})$ 并加负号，得到**全 GLM 家族统一的负对数似然损失母版**（将对应 $a(\eta)$ 代入即分别还原 MSE、BCE、Softmax CE 与泊松 NLL）：

$$
J_{\text{GLM}}(\theta)=\sum_{i=1}^m\Bigl[a(\theta^Tx^{(i)})-(\theta^Tx^{(i)})^TT(y^{(i)})\Bigr]
$$

以 $T(y)=y$ 为例求一阶梯度与二阶参数 Hessian（注意是对**参数 $\theta$** 求二阶导，而非对 $y$）：

$$
\boxed{\nabla_\theta J_{\text{GLM}}(\theta)=\sum_{i=1}^m\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)x^{(i)},\qquad
H(\theta)=\nabla_\theta^2 J_{\text{GLM}}(\theta)=\sum_{i=1}^m a''(\eta_i)\,x^{(i)}x^{(i)T}}
$$

对任意非零向量 $v\in\mathbb R^d$，有 $v^TH(\theta)v=\sum_{i=1}^m\underbrace{a''(\eta_i)}_{\text{方差}\ge 0}(x^{(i)T}v)^2\ge 0$，即 **$H(\theta)\succeq 0$ 处处半正定**——一步证明所有规范 GLM 损失关于 $\theta$ **全局凸**（开口向上的光滑大碗，任意驻点皆为全局最优）。

## 核心洞察

- **Sigmoid 与 Softmax 并非凭空拍脑袋：** 一旦为二值或多类目标选定伯努利/类别分布并令 $\eta=\theta^Tx$，数学上必然唯一导出 Sigmoid 与 Softmax。
- **分布选择如何联动整个模型：** 换一个指数族分布（换 $a(\eta)$）会同时唯一决定输出激活 $h_\theta=\nabla_\eta a$ 与损失函数 $J_{\text{GLM}}$，却始终免费保留“全局凸”与“误差 $\times$ 输入”统一梯度律。
- **直通现代深度学习与 LLM：** 深度神经网络本质上是“前面多层非线性自动学特征 $\phi_\theta(x)$ + **最后一层接一个 GLM 输出头**”（回归头 MSE、多标签/DPO 头 Sigmoid+BCE、LLM 词表预测头 Softmax+CE）。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 3）与公开录像整理。*
