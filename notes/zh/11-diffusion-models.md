# 扩散模型（Diffusion Models）

**CS229 Spring 2026 · Part V（生成模型与基础模型）** · [English](../en/11-diffusion-models.md)  
[课程录像：Lecture 11](https://www.youtube.com/watch?v=dqUMCzWjZSI) · [Stanford 讲义：Chapter 14](https://cs229.stanford.edu/main_notes.pdf#page=181)

前置复习：[k-Means、EM 与 VAE](09-clustering-em-and-vae.md)。

> **核心主旨：** 扩散模型不强求神经网络一步把噪声映射成复杂图像，而是先定义一条固定、逐步加噪直至纯高斯白噪声的前向马尔可夫链，再训练网络学习微小的单步逆向去噪——将深度变分 ELBO 最大化奇迹般简化为纯粹的**噪声预测回归**。

## 前向加噪过程（Forward Process）

从真实数据 $x_0\sim p_{\mathrm{data}}$ 出发，固定马尔可夫链 $q$ 按噪声调度 $\beta_t\in(0,1)$（记 $\alpha_t=1-\beta_t$）在 $t=1,\dots,T$ 步逐步加噪：

$$
q(x_t\mid x_{t-1})=\mathcal N\bigl(x_t;\,\sqrt{1-\beta_t}\,x_{t-1},\,\beta_t I\bigr)
\quad\Longleftrightarrow\quad
x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{\beta_t}\,\varepsilon_t,\;\varepsilon_t\sim\mathcal N(0,I)
$$

由于独立高斯的线性组合仍是高斯，定义 $\bar\alpha_t=\prod_{s=1}^t\alpha_s$，即可**一步闭式跳到任意时刻 $t$**：

$$
\boxed{x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\hat\varepsilon_t,\qquad \hat\varepsilon_t\sim\mathcal N(0,I)}
$$

- 前向过程**无任何可学习参数**。
- 当 $t\to T$ 且 $\bar\alpha_T\to 0$ 时，$q(x_T\mid x_0)\to\mathcal N(0,I)$（纯各向同性高斯噪声），且全程保持协方差尺度稳定。

![左：前向扩散过程中信号缩放因子与噪声缩放因子随时间步 t 的演变。右：双峰数据密度逐步平滑为标准高斯，逆向去噪沿分数函数指引还原分布。](../figures/diffusion-process.png)

*原创示意图。*

## 逆向去噪参数化与 ELBO 推导

生成样本时从 $x_T\sim\mathcal N(0,I)$ 出发，运行参数化逆向马尔可夫链 $p_\theta(x_{0:T})=p_\theta(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t)$，每步建模为高斯核：

$$
p_\theta(x_{t-1}\mid x_t)=\mathcal N\bigl(x_{t-1};\,\mu_\theta(x_t,t),\,\sigma_t^2 I\bigr)
$$

将轨迹 $x_{1:T}$ 视作隐变量、令 $Q=q(x_{1:T}\mid x_0)$ 套用 ELBO 与 KL 链式法则，对数似然下界自然拆解为逐时间步去噪损失：

$$
\log p_\theta(x_0)\ge -L_0-\sum_{t=2}^T \underbrace{\mathbb E_q\!\left[D_{\mathrm{KL}}\bigl(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\bigr)\right]}_{L_{t-1}}
$$

在给定 $x_0$ 条件下，真实单步逆向后验 $q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t(x_t,x_0),\tilde\beta_t I)$ 竟有精确闭式高斯解！令 $\sigma_t^2=\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$，等方差高斯间 KL 散度化为均值平方差 $\frac{1}{2\tilde\beta_t}\|\tilde\mu_t-\mu_\theta\|_2^2$。

### 简化为噪声预测（DDPM）
将 $x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\hat\varepsilon_t)/\sqrt{\bar\alpha_t}$ 代入 $\tilde\mu_t$，即可改用网络 $\varepsilon_\theta(x_t,t)$ 直接预测加入的噪声 $\hat\varepsilon_t$：

$$
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\!\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\right)
$$

省去各步权重系数后，得到极其简洁的 **DDPM 训练目标**：

$$
\boxed{L_t(\theta)=\bigl\|\varepsilon-\varepsilon_\theta\bigl(\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,\,t\bigr)\bigr\|_2^2}
$$

- **训练循环：** 采样干净样本 $x_0$、随机时刻 $t\in\{1,\dots,T\}$、标准高斯噪声 $\varepsilon$，直接拼出 $x_t$ 并最小化 $\|\varepsilon-\varepsilon_\theta(x_t,t)\|_2^2$。
- **测试采样：** 采样 $x_T\sim\mathcal N(0,I)$；对 $t=T,\dots,1$ 预测 $\varepsilon_\theta(x_t,t)$，算得 $\mu_\theta$ 并采样 $x_{t-1}=\mu_\theta+\sigma_t\xi$（最后一步取 $\xi=0$）。

## 连续时间视角：逆向 SDE 与分数函数

在连续时间下，前向加噪写作随机微分方程 $dX_t=f(X_t,t)\,dt+g(t)\,dW_t$。由 **Anderson 逆向扩散定理（1982）**，逆时间过程 $Y_\tau=X_{T-\tau}$ 仍是扩散过程：

$$
dY_\tau=\bigl[-f(Y_\tau,T-\tau)+g(T-\tau)^2\nabla_x\log p_{T-\tau}(Y_\tau)\bigr]d\tau+g(T-\tau)\,d\bar W_\tau
$$

这一结论从本质上解释了**为何高斯逆向核合理**：在微小步长 $h$ 下，贝叶斯定理叠加对数密度一阶泰勒展开天然是高斯的，而预测噪声 $\varepsilon_\theta(x_t,t)$ 等价于学习指向高密度区域的**分数函数（Score Function）** $\nabla_x\log p_t(x_t)$。

## 核心洞察

- **生成 = 迭代去噪：** 把极难的全局概率建模拆成 $T$ 步微小局部高斯去噪，训练稳定性远超 GAN 等对抗范式。
- **“训练并行、采样串行”的计算不对称：** 闭式 $q(x_t\mid x_0)$ 使训练可任意并行抽样时间步 $t$；而推理必须串行迭代去噪（工程上通过 ODE 求解器与步数蒸馏大幅压低推理步数）。
- **多模态扩张：** 除图像外，扩散范式已全面延伸至视频生成（DiT）、具身智能视觉-语言-动作模型（VLA）及前沿离散扩散语言模型。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 14）与公开录像整理。*
