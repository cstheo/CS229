# 强化学习基础：MDP、值迭代与连续控制（LQR / DDP / LQG）

**CS229 Spring 2026 · Part VI（强化学习与控制）** · [English](../en/15-mdps-value-iteration-and-control.md)  
[课程录像：Lecture 16](https://www.youtube.com/watch?v=hHC-SF3utxg) · [Stanford 讲义：Chapters 19–20](https://cs229.stanford.edu/main_notes.pdf#page=228)

前置复习：[线性回归与 LMS](01-linear-regression.md)、[微积分与线性代数前置速查](00-math-prerequisites.md)。

> **核心主旨：** 马尔可夫决策过程（MDP）形式化了不确定环境下的序贯决策，Bellman 方程将长程回报归因转化为一步递归前瞻；在线性动态与二次代价的连续控制（LQR/LQG）中，这一递归直接导出精确的闭式 Riccati 解与卡尔曼滤波分离定理。

## 马尔可夫决策过程（MDP）与 Bellman 方程

一个 MDP 定义为五元组 $(S,A,\{P_{sa}\},\gamma,R)$：状态空间 $S$、动作空间 $A$、状态转移概率 $P_{sa}(s')$、折扣因子 $\gamma\in[0,1)$ 与奖励函数 $R(s)$（或 $R(s,a)$）。目标是寻找策略 $\pi:S\to A$ 以最大化期望折扣累计回报 $\mathbb E[\sum_{t=0}^\infty \gamma^t R(s_t)]$。

- **策略价值函数 $V^\pi(s)$：** 从状态 $s$ 出发遵循 $\pi$ 的期望总回报，满足 **Bellman 一致性方程**：

$$
V^\pi(s)=R(s)+\gamma\sum_{s'\in S} P_{s\pi(s)}(s')\,V^\pi(s')
$$

- **最优价值函数 $V^*(s)=\max_\pi V^\pi(s)$：** 满足 **Bellman 最优性方程**，并直接诱导贪心最优策略 $\pi^*(s)$：

$$
\boxed{V^*(s)=R(s)+\max_{a\in A}\,\gamma\sum_{s'\in S} P_{sa}(s')\,V^*(s'),\qquad
\pi^*(s)=\arg\max_{a\in A}\sum_{s'\in S} P_{sa}(s')\,V^*(s')}
$$

![左：MDP 智能体-环境交互循环、Bellman 最优性方程及连续 LQR 特例。右：值迭代误差以 γ^k 速率几何收缩。](../figures/rl-mdp-bellman.png)

*原创示意图。*

## 值迭代、策略迭代与连续状态近似

| 算法 | 核心更新机制 | 特性与瓶颈 |
| --- | --- | --- |
| **值迭代（Value Iteration）** | 反复执行 Bellman 备份 $V(s)\leftarrow R(s)+\max_a\gamma\sum_{s'}P_{sa}(s')V(s')$ | 单步开销小，按 $\gamma^k$ 几何速率收敛到唯一不动点 $V^*$ |
| **策略迭代（Policy Iteration）** | 交替：(1) 解线性方程组求 $V^\pi$；(2) 贪心改进 $\pi(s)$ | 外层迭代步数极少，但策略评估需解 $|S|\times|S|$ 线性系统 |
| **基于模型的 RL** | 用采样计数估计转移模型 $\hat P_{sa}(s')$，再运行值/策略迭代 | 环境简单时样本效率高；模型偏差会传导至策略 |
| **拟合值迭代（Fitted VI）** | 用函数逼近 $V(s)\approx\theta^T\phi(s)$ 回归 Bellman 目标 $y^{(i)}=R(s^{(i)})+\gamma\max_a\mathbb E[V(s')]$ | 打破连续高维状态网格离散化的 $O(k^d)$ **维数灾难** |

## 连续控制：LQR、DDP 与 LQG

当有限时域 $t=0,\dots,T$ 内的状态 $s_t\in\mathbb R^d$ 与动作 $a_t\in\mathbb R^p$ 连续时：

### 1. 线性二次调节器（LQR）
假设线性动力学 $s_{t+1}=A_t s_t+B_t a_t+w_t$（$w_t\sim\mathcal N(0,\Sigma_t)$）与二次奖励 $R_t(s_t,a_t)=-s_t^T U_t s_t-a_t^T W_t a_t$（$U_t,W_t\succ 0$）。从 $t=T$ 反向动态规划可证：最优值函数恒为**二次型** $V_t^*(s_t)=s_t^T\Phi_t s_t+\Psi_t$，且最优控制律为状态的**线性反馈**：

$$
\boxed{a_t^*=L_t s_t,\qquad L_t=-(B_t^T\Phi_{t+1}B_t-W_t)^{-1}B_t^T\Phi_{t+1}A_t}
$$

*(确定性等价原理：$\Phi_t$ 与反馈增益 $L_t$ 仅依赖 $(A,B,U,W)$，完全不依赖高斯过程噪声协方差 $\Sigma_t$！)*

### 2. 非线性系统：微分动态规划（DDP）
面对非线性动力学 $s_{t+1}=f(s_t,a_t)$，迭代执行：(1) 沿当前策略采样名义轨迹 $(\bar s_t,\bar a_t)$；(2) 在轨迹附近对 $f$ 做一阶泰勒线性化得到局部 $(A_t,B_t)$；(3) 反向求解对应 LQR 得到改进控制律并重复至收敛。

### 3. 部分可观测系统：LQG 与卡尔曼滤波
若只能观测含噪输出 $y_t=Cs_t+v_t$，**线性二次高斯控制（LQG）**遵循优美的**分离原理**：

1. **前向卡尔曼滤波（Kalman Filter）：** 以单步 $O(1)$ 复杂度递推维护状态的高斯信念分布 $s_t\mid y_{1:t}\sim\mathcal N(s_{t|t},\Sigma_{t|t})$，交替执行**预测步**（$s_{t+1|t}=As_{t|t}$）与**更新步**（$s_{t+1|t+1}=s_{t+1|t}+K_t(y_{t+1}-Cs_{t+1|t})$，$K_t$ 为卡尔曼增益）。
2. **反向 LQR 控制：** 如同状态完全可观测一般求出增益 $L_t$，执行 $a_t^*=L_t s_{t|t}$ 即可达到全局最优。

## 核心洞察

- **Bellman 递归统一离散与连续规划：** 表格型值迭代与连续 LQR 的 Riccati 递推本质上是同一条反向动态规划定律。
- **高维状态空间逼出函数逼近与直接策略优化：** 网格离散随维度 $d$ 指数爆炸，现代深度 RL 与大模型推理 MDP 必须借助神经网络值逼近或下一节的策略梯度方法。
- **LQG 分离原理的深刻启发：** “最优状态估计”与“最优控制律”能够解耦独立求解，在非线性 POMDP 中虽不严格成立，但仍构成了机器人与具身智能系统架构的基石直觉。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 19–20）与公开录像整理。*
