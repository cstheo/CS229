# 概率论、随机变量与多元高斯分布

[学习路径](README.md) · 上一章：[矩阵分解与条件数](07-decompositions-and-conditioning.md) · 下一章：[信息论、Jensen 不等式与集中界](09-information-theory-and-bounds.md) · [English](../../en/math-foundations/08-probability-and-distributions.md)

**前置：** 积分、矩阵与正定性（第 4–5 章）。**目标：** 扎牢条件概率、贝叶斯定理、协方差矩阵与多元高斯恒等式——它们贯穿从逻辑回归到扩散模型、卡尔曼滤波与强化学习的几乎所有 CS229 章节。

## 条件概率、链式法则与贝叶斯定理

对事件 $A,B$（$P(B)>0$），条件概率 $P(A\mid B)=\frac{P(A\cap B)}{P(B)}$ 递推展开即得**概率链式法则**：

$$
P(x_1,\dots,x_T)=P(x_1)\,P(x_2\mid x_1)\cdots P(x_T\mid x_1,\dots,x_{T-1}),
$$

这正是自回归大语言模型分解文本序列概率的数学基石。联立 $P(A,B)=P(A\mid B)P(B)=P(B\mid A)P(A)$ 得**贝叶斯定理**：

$$
\boxed{P(y\mid x)=\frac{P(x\mid y)\,P(y)}{P(x)},\qquad P(x)=\sum_{y'}P(x\mid y')P(y').}
$$

- **独立性：** $P(A,B)=P(A)P(B)$。
- **给定 $Y$ 下的条件独立性：** $P(X_1,X_2\mid Y)=P(X_1\mid Y)P(X_2\mid Y)$。无条件独立与条件独立互不推出（如朴素贝叶斯假设给定类别 $y$ 后各词条件独立，尽管词与词在全语料中明显相关）。

## 期望、方差与协方差矩阵

数学期望 $\mathbb E[g(X)]=\sum_x g(x)p(x)$（连续情形换积分）有两条核心性质：

1. **期望的线性性：** $\mathbb E[aX+bY]=a\mathbb E[X]+b\mathbb E[Y]$——**无论 $X,Y$ 是否独立均成立**。
2. **全期望公式（迭代期望定理）：** $\mathbb E[X]=\mathbb E_Y\!\bigl[\mathbb E[X\mid Y]\bigr]$。*(CS229 第 21 章靠它证明 REINFORCE 减去状态基线 $B(s_t)$ 依然严格无偏。)*

随机向量 $X\in\mathbb R^d$（均值 $\mu=\mathbb E[X]$）的**协方差矩阵**定义为：

$$
\Sigma=\operatorname{Cov}(X)=\mathbb E\bigl[(X-\mu)(X-\mu)^T\bigr]=\mathbb E[XX^T]-\mu\mu^T.
$$

对任意 $v\in\mathbb R^d$，$v^T\Sigma v=\operatorname{Var}(v^TX)\ge 0$，故**所有协方差矩阵必对称半正定**（$\Sigma\succeq 0$）。仿射变换 $Y=AX+b$ 满足 $\mathbb E[Y]=A\mu+b,\;\operatorname{Cov}(Y)=A\Sigma A^T$。

## CS229 核心概率分布速查

| 分布 | 取值域 | 均值 / 方差 | 在 CS229 中的核心位置 |
| --- | --- | --- | --- |
| **伯努利 $\operatorname{Bernoulli}(\phi)$** | $\{0,1\}$ | $\phi$，$\phi(1-\phi)$ | 二元逻辑回归、GDA 类别先验 |
| **类别分布 $\operatorname{Categorical}(\phi)$** | $\{1,\dots,K\}$ | 各类概率 $\phi_k$ | Softmax、GMM 隐类别、LLM 词表输出 |
| **泊松 $\operatorname{Poisson}(\lambda)$** | $\{0,1,2,\dots\}$ | $\lambda$，$\lambda$ | 计数数据的 GLM（Ch. 3） |
| **高斯 $\mathcal N(\mu,\sigma^2)$** | $\mathbb R$ | $\mu$，$\sigma^2$ | 最小二乘噪声、$\ell_2$ 先验、VAE、扩散模型 |

## 多元高斯分布与 CS229 附录 A 关键引理

对 $\mu\in\mathbb R^d$ 与正定协方差 $\Sigma\succ 0$，多元高斯密度为：

$$
\mathcal N(x;\mu,\Sigma)=\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\!\left(-\frac12(x-\mu)^T\Sigma^{-1}(x-\mu)\right).
$$

三条封闭性质支撑了 CS229 中最硬核的概率推导：

1. **独立高斯线性组合仍是高斯（CS229 Lemma A.1.1）：** 若 $\varepsilon_1,\dots,\varepsilon_t\overset{\text{i.i.d.}}{\sim}\mathcal N(0,I)$，则 $\sum_{s=1}^t a_s\varepsilon_s\sim\mathcal N\!\bigl(0,(\sum_{s=1}^t a_s^2)I\bigr)$。*(直接导出扩散模型的一步闭式前向采样 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\hat\varepsilon_t$。)*
2. **联合高斯的精确条件分布（CS229 Lemma A.1.2）：** 若
$$
\begin{bmatrix}A\\B\end{bmatrix}\sim\mathcal N\!\left(\begin{bmatrix}\mu_A\\\mu_B\end{bmatrix},\begin{bmatrix}\Sigma_{AA}&\Sigma_{AB}\\\Sigma_{BA}&\Sigma_{BB}\end{bmatrix}\right),
$$
则观测到 $B=b$ 后，条件分布仍为高斯——均值线性平移、协方差按 Schur 补**严格缩小**：
$$
\boxed{A\mid B=b\;\sim\;\mathcal N\!\Bigl(\mu_A+\Sigma_{AB}\Sigma_{BB}^{-1}(b-\mu_B),\;\Sigma_{AA}-\Sigma_{AB}\Sigma_{BB}^{-1}\Sigma_{BA}\Bigr).}
$$
3. **零协方差 $\iff$ 独立（仅对联合高斯成立）：** 一般随机变量零协方差推不出独立（如 $X\sim\mathcal N(0,1)$ 与 $Y=X^2$），但对**联合高斯**向量，$\Sigma_{AB}=0$ 严格等价于独立。

![左：在 x1=1.4 处对二维相关高斯做切片，得到均值平移且方差变小的条件高斯分布。右：贝叶斯定理融合先验与似然，将 MLE 估计向先验方向收缩为 MAP。](../../figures/math-probability-gaussian.png)

*原创示意图。*

## 进阶拓展：MLE 与 MAP 估计

给定独立同分布样本 $D=\{x^{(1)},\dots,x^{(n)}\}$：
- **最大似然估计（MLE）：** $\hat\theta_{\mathrm{MLE}}=\arg\max_\theta\sum_{i=1}^n\log p(x^{(i)};\theta)$，视 $\theta$ 为未知常量。
- **最大后验估计（MAP）：** 为参数赋予先验 $p(\theta)$，最大化后验对数：
$$
\hat\theta_{\mathrm{MAP}}=\arg\max_\theta\left(\sum_{i=1}^n\log p(x^{(i)}\mid\theta)+\log p(\theta)\right).
$$
取高斯先验 $\theta\sim\mathcal N(0,\tau^2 I)$ 时，$-\log p(\theta)=\frac{1}{2\tau^2}\|\theta\|_2^2+\text{const}$，精确对应 **$\ell_2$ 正则化（权重衰减）**。

**CS229 联系：** 贝叶斯定理驱动 [GDA 与朴素贝叶斯](../04-generative-learning-algorithms.md)；多元高斯条件分布驱动 [扩散模型](../11-diffusion-models.md) 逆向后验与 [LQG 卡尔曼滤波](../15-mdps-value-iteration-and-control.md)；MAP 直接解释 [正则化](../08-generalization-and-regularization.md)。

## 练习

1. 设 $X\sim\mathcal N(0,1)$ 且 $Y=2X+3$，求 $\mathbb E[Y]$ 与 $\operatorname{Var}(Y)$。
2. 若 $\varepsilon_1,\varepsilon_2\overset{\text{i.i.d.}}{\sim}\mathcal N(0,1)$，求 $0.6\varepsilon_1+0.8\varepsilon_2$ 服从什么分布？
3. 设 $(A,B)^T\sim\mathcal N\bigl(0,\begin{bmatrix}1&0.5\\0.5&1\end{bmatrix}\bigr)$，求 $A\mid B=2$ 的条件均值与条件方差。
4. 为何一般情形下 $\operatorname{Cov}(X,Y)=0$ 不能推出 $X,Y$ 独立？给出一个一行反例。

### 参考答案

1. $\mathbb E[Y]=3$；$\operatorname{Var}(Y)=2^2\operatorname{Var}(X)=4$。
2. $\mathcal N(0,0.6^2+0.8^2)=\mathcal N(0,1)$（标准正态分布）。
3. 条件均值 $0+0.5(1)^{-1}(2-0)=1$；条件方差 $1-0.5^2/1=0.75$（严格小于边际方差 $1$）。
4. 取 $X\sim\mathcal N(0,1)$ 与 $Y=X^2$，则 $\operatorname{Cov}(X,Y)=\mathbb E[X^3]-\mathbb E[X]\mathbb E[X^2]=0$，但 $Y$ 完全由 $X$ 决定。

**延伸阅读：** [Stanford CS229 概率论讲义](https://cs229.stanford.edu/section/cs229-prob.pdf)、[CS229 附录 A（`notes.pdf` p.266）](https://cs229.stanford.edu/main_notes.pdf#page=267)。
