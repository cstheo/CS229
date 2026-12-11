# 分类问题、概率解释与逻辑回归

**CS229 Spring 2026 · Part I（监督学习）** · [English](../en/02-classification-and-logistic-regression.md)  
[课程录像：Lecture 3](https://www.youtube.com/watch?v=uJF_gL3jhxI) · [Stanford 讲义：Chapter 1 §§1.3–1.4, Chapter 2](https://cs229.stanford.edu/main_notes.pdf#page=17)

前置复习：[线性回归与 LMS](01-linear-regression.md)。

> **核心主旨：** 最大似然估计（MLE）将关于 $p(y\mid x)$ 的概率分布假设直接翻译为损失函数——高斯噪声导出均方误差，而伯努利/类别分布导出逻辑回归、Softmax 与交叉熵损失。

## 最小二乘的概率解释与局部加权回归

假设目标由线性信号叠加独立同分布零均值高斯噪声生成：

$$
y^{(i)}=\theta^T x^{(i)}+\varepsilon^{(i)},\qquad \varepsilon^{(i)}\sim\mathcal N(0,\sigma^2)
$$

最大化对数似然 $\ell(\theta)=\sum_{i=1}^n \log p(y^{(i)}\mid x^{(i)};\theta)$，消去与 $\theta$ 无关的常数项后，严格等价于最小化 $\frac12\sum_{i=1}^n(\theta^Tx^{(i)}-y^{(i)})^2$：

- **最小二乘 = 高斯噪声假设下的 MLE：** 按“写单样本密度 $\to$ 独立连乘得似然 $L(\theta)$ $\to$ 取 $\log$ 变连加得 $\ell(\theta)$ $\to$ 去常数加负号得损失 $J(\theta)$”四步推导，$\ell(\theta)=m\log\frac{1}{\sqrt{2\pi}\sigma}-\frac{1}{2\sigma^2}\sum_{i=1}^m(y^{(i)}-\theta^Tx^{(i)})^2$，噪声方差 $\sigma^2$ 在求 $\arg\max_\theta$ 时自动消去；若再给 $\theta$ 加零均值高斯先验（MAP 估计），负对数先验 $-\log p(\theta)$ 自动长出 **$\ell_2$ 正则 / Weight Decay**（拉普拉斯先验则长出 $\ell_1$ 正则）。
- **局部加权线性回归（LWR）：** 一种非参数方法。面对查询点 $x$ 时，按高斯核权重 $w^{(i)}=\exp\!\bigl(-\|x^{(i)}-x\|_2^2/(2\tau^2)\bigr)$ 最小化 $\sum_i w^{(i)}(y^{(i)}-\theta^Tx^{(i)})^2$。带宽 $\tau$ 过小易过拟合、过大易欠拟合；与参数模型不同，推理时必须保留整个训练集。

## 二分类与逻辑回归

对二分类标签 $y\in\{0,1\}$，直接用线性回归会产生超出 $[0,1]$ 的输出且极易被远离边界的样本拉偏。逻辑回归用 **Sigmoid 函数**将线性打分 $z=\theta^Tx$ 映射到概率区间 $(0,1)$：

$$
h_\theta(x)=g(\theta^Tx)=\frac{1}{1+e^{-\theta^Tx}},\qquad g'(z)=g(z)\bigl(1-g(z)\bigr)
$$

建模 $y\mid x;\theta\sim\operatorname{Bernoulli}(h_\theta(x))$，合并写为 $p(y\mid x;\theta)=h_\theta(x)^y(1-h_\theta(x))^{1-y}$。最大化对数似然 $\ell(\theta)$ 等价于最小化**二元交叉熵（Binary Cross-Entropy, BCE）** $-\ell(\theta)$：

$$
\ell(\theta)=\sum_{i=1}^{n}\Bigl[y^{(i)}\log h_\theta(x^{(i)})+(1-y^{(i)})\log\bigl(1-h_\theta(x^{(i)})\bigr)\Bigr]
$$

- **为何必须用 BCE 而绝不用“Sigmoid + 均方误差 MSE”？** ① Sigmoid 套 MSE 会变成**非凸函数**；② 当模型极度自信地猜错（如 $z=-10,y=1$）时，Sigmoid 导数 $g'(z)=g(1-g)\approx 0$ 导致**梯度消失**；而 BCE 的 $-\log$ 求导产生 $\frac{1}{h(1-h)}$，恰好把 $g'(z)$ 完美约去，重罚自信错误且导出清爽的**梯度上升**更新规则：

$$
\boxed{\theta_j\leftarrow \theta_j+\alpha\bigl(y^{(i)}-h_\theta(x^{(i)})\bigr)x_j^{(i)}}
$$

虽然形式与 LMS 完全一致，但这里的 $h_\theta(x)$ 是非线性概率预测；且负对数似然 $-\ell(\theta)$ 依然是**全局凸函数**（Hessian $H=X^TDX\succeq 0$），决策边界 $h_\theta(x)=0.5\iff \theta^Tx=0$ 仍是**线性超平面**。

![左：Sigmoid 概率曲线及其在 z=0 处取峰值的导数。右：二维特征空间中的线性决策边界与概率等高线。](../figures/classification-logistic.png)

*合成数据；原创示意图。*

## 感知机、Softmax 多分类与牛顿法

| 方法 | 假设函数 / 映射 | 损失与更新 | 核心特性 |
| --- | --- | --- | --- |
| **感知机（Perceptron）** | $g(z)=\mathbb 1\{z\ge 0\}$（硬阈值阶跃） | $\theta\leftarrow\theta+\alpha(y-h_\theta(x))x$ | 无校准概率输出；仅在线性可分时收敛 |
| **逻辑回归（Logistic）** | $p(y=1\mid x)=\sigma(\theta^Tx)$ | 二元交叉熵（凸） | 概率校准良好；决策边界为超平面 $\theta^Tx=0$ |
| **Softmax 回归** | $p(y=c\mid x)=\frac{e^{\theta_c^Tx}}{\sum_{k=1}^K e^{\theta_k^Tx}}$ | 交叉熵 $\ell_{\mathrm{ce}}(z,y)=-\log\operatorname{softmax}(z)_y$ | 多分类与大语言模型词表输出层的标准范式 |

- **Softmax 参数冗余与数值稳定：** 给所有 $\theta_1,\dots,\theta_K$ 同时减去同一个向量不改变概率分布，故可固定其中一类为 $0$ 或借助权重衰减消除歧义；工程实现必用 **Safe Softmax** $\operatorname{softmax}(z-\max_j z_j)$ 防止 $e^z$ 浮点上溢。
- **牛顿法（二阶优化）：** 通过 $\theta\leftarrow\theta-H^{-1}\nabla\ell(\theta)$（$H$ 为 Hessian 矩阵）求解 $\nabla\ell(\theta)=0$。低维时具有二次收敛速度（数步即达极值），但 Hessian 求逆耗时 $O(d^3)$，在高维神经网络中不可行。

### Sigmoid 与 Softmax 的名称由来、联系与 LLM 时代应用
- **名称与关系：** **Sigmoid** 源于希腊字母 Sigma + `-oid`（“S 形曲线”），它正是 $K=2$ 的 Softmax（$\operatorname{softmax}(z,0)_1=\sigma(z)$）；**Softmax** 实为可微版的 **soft-argmax**（加温度参数 $\operatorname{softmax}(z/T)$ 时，$T\to 0^+$ 趋近硬 `argmax`，$T\to\infty$ 趋近均匀分布；真正光滑近似最大值本身的是 Log-Sum-Exp $\log\sum_j e^{z_j}$）。
- **深度学习与 LLM 角色分化：**
  - **Sigmoid** 因最大导数仅 $0.25$ 易梯度消失已退出隐藏层激活，但称霸**可微门控**（LSTM、现代 LLM 标配 **SiLU / SwiGLU** 的 $x\cdot\sigma(x)$）、**多标签（非互斥）分类**以及 **RLHF / DPO** 偏好损失 $\sigma(r(x,y_w)-r(x,y_l))$；
  - **Softmax** 驱动 **LLM 词表输出头（LM Head）**、**Transformer Self-Attention**（跨整行归一化正是催生 Online Softmax 与 FlashAttention 的 HBM 瓶颈）、**MoE 专家路由**与 **CLIP/InfoNCE** 对比学习。

## 核心洞察

- **损失函数即噪声模型：** 均方误差对应同方差高斯残差，交叉熵对应伯努利/多项分布标注——选损失函数本质上是在声明数据生成假设。
- **统一的“误差 × 输入”梯度形态：** LMS 与逻辑/Softmax 回归拥有完全相同的梯度更新形式，这并非巧合，而是 [广义线性模型（GLM）](03-generalized-linear-models.md) 的深层共性。
- **参数化 vs. 非参数化存储代价：** 参数模型把训练集压缩进固定大小的权重 $\theta$（$O(d)$ 内存）；LWR 等非参数模型的存储与推理延迟随样本量 $n$ 线性增长。
- **通向现代 LLM：** Softmax + 交叉熵正是大语言模型在十万级词表 $|V|\sim 10^5$ 上计算下一个 token 概率与损失的直接数学原型。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 1 §§1.3–1.4 & Ch. 2）与公开录像整理。*
