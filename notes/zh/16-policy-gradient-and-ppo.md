# 策略梯度方法：REINFORCE 与 PPO

**CS229 Spring 2026 · Part VI（强化学习与控制）** · [English](../en/16-policy-gradient-and-ppo.md)  
[课程录像：Lecture 16](https://www.youtube.com/watch?v=hHC-SF3utxg) · [Stanford 讲义：Chapter 21](https://cs229.stanford.edu/main_notes.pdf#page=259)

前置复习：[MDP、值迭代与连续控制](15-mdps-value-iteration-and-control.md)、[EM 与 VAE](09-clustering-em-and-vae.md)。

> **核心主旨：** 策略梯度方法无需建模环境动力学，直接对随机策略 $\pi_\theta(a\mid s)$ 做梯度上升——用对数导数技巧穿透黑盒环境求导，用 Reward-to-go 与基线（Baseline）压制方差，并借助 PPO 的裁剪重要性比率安全复用采样轨迹。

## REINFORCE 与对数导数技巧（Log-Derivative Trick）

考虑在随机策略 $\pi_\theta(a\mid s)$ 下采样的有限时域轨迹 $\tau=(s_0,a_0,\dots,s_{T-1},a_{T-1},s_T)$，总折扣回报为 $f(\tau)=\sum_{t=0}^{T-1}\gamma^t R(s_t,a_t)$，目标是最大化 $\eta(\theta)=\mathbb E_{\tau\sim P_\theta}[f(\tau)]$。

与 VAE 不同（VAE 解码器可微因而可用重参数化技巧），RL 中的奖励 $R$ 与环境转移 $P_{sa}$ 均是**不可微黑盒**。利用恒等式 $\nabla_\theta P_\theta(\tau)=P_\theta(\tau)\nabla_\theta\log P_\theta(\tau)$：

$$
\nabla_\theta\eta(\theta)
=\mathbb E_{\tau\sim P_\theta}\bigl[\nabla_\theta\log P_\theta(\tau)\cdot f(\tau)\bigr]
$$

展开轨迹联合概率 $P_\theta(\tau)=\mu(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)P_{s_t a_t}(s_{t+1})$，未知的初始分布 $\mu(s_0)$ 与环境转移 $P_{s_t a_t}$ **与 $\theta$ 无关，求导后自动消去**：

$$
\nabla_\theta\log P_\theta(\tau)=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)
$$

## 因果性（Reward-to-go）与基线减方差

利用关键恒等式 $\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}[\nabla_\theta\log\pi_\theta(a_t\mid s_t)]=0$，可获得两项**严格无偏**的方差削减升级：

1. **未来累计回报（Reward-to-go, $R_{\ge t}$）：** 动作 $a_t$ 无法影响过去（$j<t$）的奖励，过去奖励的交叉项期望恒为零；只需用未来折扣回报 $R_{\ge t}=\sum_{j=t}^{T-1}\gamma^{j-t}R(s_j,a_j)$ 加权 $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$。
2. **状态相关基线 $B(s_t)$：** 减去任意仅依赖当前状态 $s_t$ 的基线不改变梯度期望，却能数量级地压低估计方差（例如回报在 $1000\pm 2$ 波动时，减去 $1000$ 可把方差缩小数百倍）：

$$
\boxed{\nabla_\theta\eta(\theta)=\sum_{t=0}^{T-1}\mathbb E_{\tau\sim P_\theta}\!\Bigl[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\cdot\gamma^t\bigl(R_{\ge t}-B(s_t)\bigr)\Bigr]}
$$

近似最优基线即价值函数 $V^{\pi_\theta}(s_t)$（通过最小二乘 $\min_B\sum_{\tau,t}(R_{\ge t}-B(s_t))^2$ 拟合），差值 $\hat A_t=R_{\ge t}-B(s_t)$ 称为**优势估计（Advantage）**（工程中常配 GAE 平滑）。

## 近端策略优化（PPO）

朴素 REINFORCE 是严格**同策略（On-policy）**的：采样一批轨迹后只更新一步梯度，轨迹随即作废，在采样昂贵的场景下数据效率极低。为了对旧策略 $\pi_{\theta_{\mathrm{old}}}$ 采集的轨迹连续执行多轮更新，引入**重要性采样**似然比 $r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}$。

但直接最大化无约束的 $r_t(\theta)\hat A_t$ 会让新策略偏离旧策略过远，导致局部状态分布近似彻底失效。**PPO** 用**裁剪代理目标（Clipped Surrogate）**（常叠加 KL 惩罚）稳住单步更新幅度：

$$
\boxed{
C_t(\theta)=\min\!\Bigl(r_t(\theta)\hat A_t,\;\operatorname{clip}_{[1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}}]}\bigl(r_t(\theta)\bigr)\hat A_t\Bigr),\qquad
J_{\mathrm{PPO}}(\theta)=-\sum_{t=0}^{T-1}\mathbb E_{s_t,a_t\sim\pi_{\theta_{\mathrm{old}}}}[C_t(\theta)]
}
$$

- **当 $\hat A_t>0$（优于基线的好动作）：** 一旦 $r_t(\theta)>1+\varepsilon_{\mathrm{clip}}$，收益被封顶——阻止优化器过度放大该动作概率。
- **当 $\hat A_t<0$（劣于基线的坏动作）：** 一旦 $r_t(\theta)<1-\varepsilon_{\mathrm{clip}}$，继续压低概率不再带来额外收益——防止策略过冲坍塌。

![左：正优势下 PPO 代理目标在 1+ε 处封顶，防止过度推高动作概率。右：负优势下在 1-ε 处截断，防止策略崩坏。](../figures/policy-gradient-ppo.png)

*原创示意图。*

## 核心洞察

- **策略梯度本质 = 按优势加权的最大似然：** REINFORCE 直接在采样轨迹上做加权 MLE——优势为正就提高轨迹概率，优势为负就压低轨迹概率。
- **方差是策略梯度的头号天敌：** Reward-to-go、价值基线（或 [GRPO](14-reasoning-in-llms.md) 的组内均值基线）与优势标准化，全都是为了驯服蒙特卡洛梯度噪声。
- **为何 PPO 成为现代大模型后训练支柱：** 在 RLHF 与 [RLVR](14-reasoning-in-llms.md) 中，长轨迹 Rollout 采样占据绝大部分算力与延迟；PPO 用极其简单的一阶裁剪比率让系统安全地对每批采样做多步小批量更新，避开了 TRPO 高昂的二阶 Hessian 计算。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 21）与公开录像整理。*
