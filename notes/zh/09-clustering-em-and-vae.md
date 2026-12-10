# 无监督学习：k-Means、EM 算法与变分自编码器（VAE）

**CS229 Spring 2026 · Part IV（无监督学习）** · [English](../en/09-clustering-em-and-vae.md)  
[课程录像：Lecture 9](https://www.youtube.com/watch?v=bSmIGBCoffA) · [Lecture 10](https://www.youtube.com/watch?v=sUS-eTa0l6s) · [Stanford 讲义：Chapters 10–11](https://cs229.stanford.edu/main_notes.pdf#page=148)

前置复习：[生成式学习算法（GDA 与朴素贝叶斯）](04-generative-learning-algorithms.md)。

> **核心主旨：** 当隐变量 $z$ 不可观测时，边际对数似然 $\log\sum_z p(x,z;\theta)$ 将求和困在对数内部导致难以直接优化；EM 与 VAE 利用 Jensen 不等式构造并最大化**证据下界（ELBO）**，一举解开耦合。

## k-Means 聚类

给定无标签点集 $\{x^{(1)},\dots,x^{(n)}\}$，通过交替坐标下降最小化**失真函数（Distortion）** $J(c,\mu)=\sum_{i=1}^n\|x^{(i)}-\mu_{c^{(i)}}\|_2^2$：

1. **分配步（硬分配）：** $c^{(i)}\leftarrow\arg\min_j \|x^{(i)}-\mu_j\|_2^2$。
2. **更新步：** $\mu_j\leftarrow$ 归属簇 $j$ 的全部样本均值。

因 $J\ge 0$ 且每步单调不增，$k$-Means 必然收敛；但目标非凸，实践中需多次随机初始化（或采用 $k$-Means++）取最优。

## 高斯混合模型（GMM）与通用 EM 算法

**GMM** 假设每个样本先抽取隐类别 $z^{(i)}\sim\operatorname{Categorical}(\phi)$，再按 $x^{(i)}\mid z^{(i)}=j\sim\mathcal N(\mu_j,\Sigma_j)$ 生成。若 $z^{(i)}$ 可见，它就是闭式求解的 GDA；由于 $z^{(i)}$ 隐蔽，我们只能最大化边际对数似然 $\ell(\theta)=\sum_{i=1}^n\log\sum_{z^{(i)}}p(x^{(i)},z^{(i)};\theta)$。

### 由 Jensen 不等式导出 ELBO
对任意辅助分布 $Q_i(z^{(i)})$，利用 $\log$ 的凹性可得**证据下界（Evidence Lower Bound, ELBO）**：

$$
\boxed{
\log p(x^{(i)};\theta)
=\log\sum_{z^{(i)}} Q_i(z^{(i)})\frac{p(x^{(i)},z^{(i)};\theta)}{Q_i(z^{(i)})}
\;\ge\;
\underbrace{\sum_{z^{(i)}} Q_i(z^{(i)})\log\frac{p(x^{(i)},z^{(i)};\theta)}{Q_i(z^{(i)})}}_{\operatorname{ELBO}(x^{(i)};Q_i,\theta)}
}
$$

真实对数似然与 ELBO 之差恰好是一个 KL 散度：

$$
\log p(x;\theta)-\operatorname{ELBO}(x;Q,\theta)=D_{\mathrm{KL}}\bigl(Q(z)\,\|\,p(z\mid x;\theta)\bigr)\ge 0
$$

等号成立**当且仅当** $Q_i(z^{(i)})=p(z^{(i)}\mid x^{(i)};\theta)$（真实后验）。

### EM = 在 ELBO 上做坐标上升
- **E 步（收紧下界）：** 令 $Q_i(z^{(i)}):=p(z^{(i)}\mid x^{(i)};\theta^{(t)})$（GMM 中即软责任权重 $w_j^{(i)}$），使下界在 $\theta^{(t)}$ 处与 $\ell(\theta^{(t)})$ 相切。
- **M 步（最大化下界）：** $\theta^{(t+1)}:=\arg\max_\theta \sum_i\operatorname{ELBO}(x^{(i)};Q_i,\theta)$（GMM 中即按 $w_j^{(i)}$ 加权更新均值、协方差与混合比例）。

由 $\ell(\theta^{(t+1)})\ge\operatorname{ELBO}(Q^{(t)},\theta^{(t+1)})\ge\operatorname{ELBO}(Q^{(t)},\theta^{(t)})=\ell(\theta^{(t)})$，**EM 严格保证对数似然单调上升**。

![左：GMM 用软高斯责任概率替代 k-Means 的硬质心划分。右：EM 交替收紧 ELBO 下界（E 步）并最大化下界（M 步）。](../figures/clustering-em-elbo.png)

*合成数据；原创示意图。*

## 变分推断与变分自编码器（VAE）

当解码器 $x\mid z\sim\mathcal N(g_\theta(z),\sigma^2 I)$ 是深度神经网络时，真实后验 $p_\theta(z\mid x)$ 不可解析求解，无法执行精确 E 步。**摊销变分推断（Amortized VI）**引入编码器网络 $q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x)))$ 逼近后验，并联合优化 $(\theta,\phi)$ 最大化 ELBO：

$$
\boxed{
\operatorname{ELBO}(x;\theta,\phi)=
\underbrace{\mathbb E_{z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{重构质量项}}
-\underbrace{D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\,\|\,p(z)\bigr)}_{\text{先验正则项}}
}
$$

- **重参数化技巧（Reparameterization Trick）：** 梯度无法直接穿过随机采样节点 $z\sim\mathcal N(\mu_\phi,\sigma_\phi^2)$；将其改写为 $z=\mu_\phi(x)+\sigma_\phi(x)\odot\varepsilon$（$\varepsilon\sim\mathcal N(0,I)$），把随机性外置为无参数输入，使反向传播畅通流入 $\phi$。

## 核心洞察

- **k-Means 是硬分配球形 GMM 的极限：** 令 $\Sigma_j=\varepsilon I$ 并取 $\varepsilon\to 0$，GMM 的软责任 $w_j^{(i)}$ 立即塌缩为 $k$-Means 的 one-hot 硬划分。
- **ELBO 贯穿现代生成模型：** 同一条 $\log p(x)\ge\text{ELBO}$ 恒等式同时驱动了 EM、VAE 以及下一章的 [扩散模型](11-diffusion-models.md)。
- **重参数化 vs. 对数导数技巧：** VAE 因为解码器损失可微而能直接穿透采样求导；当奖励函数是黑盒时，强化学习必须改用 [REINFORCE](16-policy-gradient-and-ppo.md) 的 Score-Function 梯度估计。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 10–11）与公开录像整理。*
