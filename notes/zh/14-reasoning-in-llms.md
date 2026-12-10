# 大语言模型推理：思维链（CoT）与可验证奖励强化学习（RLVR）

**CS229 Spring 2026 · Part V（生成模型与基础模型）** · [English](../en/14-reasoning-in-llms.md)  
[课程播放列表](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw) · [Stanford 讲义：Chapter 18](https://cs229.stanford.edu/main_notes.pdf#page=221)

前置复习：[大语言模型与 Transformer](13-large-language-models-and-transformers.md)、[策略梯度与 PPO](16-policy-gradient-and-ppo.md)。

> **核心主旨：** 思维链（CoT）将一步困难预测拆解为多步简单预测，用额外生成的中间 token 换取测试时算力与草稿纸内存；而可验证奖励强化学习（RLVR）用自动校验器替代昂贵的人工逐步标注，通过 GRPO 等无 Critic 算法规模化涌现长程推理能力。

## 思维链（Chain-of-Thought）作为测试时算力

直接要求 LLM 给出答案 $a$，相当于强迫 Transformer 在固定层数的前向传播内一步算完多步逻辑。**思维链（CoT）**在最终答案 $a$ 之前显式插入中间推理轨迹 $z$：

- **额外 token 的计算与内存本质：** 每多吐出一个推理 token，模型就多获得一次完整前向计算（**更多测试时算力**），并将中间结论写入 KV Cache（**更多工作记忆**）供后续注意力回溯。
- **Few-shot CoT：** 在 Prompt 中提供 $(x^{(i)},z^{(i)},a^{(i)})$ 三元组示例，引导模型“写出解题过程”。
- **Zero-shot CoT：** 直接附加通用提示语（如 *"Let's think step by step"*），免去手工撰写推理范例的成本。

## 可验证奖励强化学习（RLVR）

人工编写高质量逐步推理标注极为昂贵，但在数学题、代码生成（单元测试）、定理证明（形式化检查器）和结构化输出等任务中，**自动校验器（Verifier）**可以极低成本地判定最终答案对错并给出标量奖励 $R(x,y)\in[0,1]$。

### 将自回归生成建模为有限时域 MDP
对问题 $x\sim\mathcal D$ 与完整回复 $y=(y_1,\dots,y_T)$（含 CoT 与最终答案）：

- **状态：** 当前前缀 $s_t=(x,y_{<t})$。
- **动作与策略：** 下一个 token $a_t=y_t\sim\pi_\theta(a_t\mid s_t)=p_\theta(y_t\mid x,y_{<t})$。
- **确定性状态转移：** $s_{t+1}=(x,y_{\le t})$；仅在序列结束时收到终端奖励 $R(x,y)$。

引入相对参考策略 $\pi_{\mathrm{ref}}$（通常为初始 SFT 模型）的 KL 惩罚，防止模型在追逐奖励时语言能力崩坏：

$$
\boxed{J_\beta(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]-\beta\,\mathbb E_{x\sim\mathcal D}\bigl[D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x))\bigr]}
$$

经验规律（OpenAI o1、DeepSeek-R1-Zero）表明，RLVR 开辟了预训练之外的**两条新缩放轴**：准确率随 **RL 训练算力**与**测试时思考长度**同步持续攀升。

![左：RLVR 训练过程中正确率与平均思维链长度同步增长的缩放趋势示意。右：无 Critic 的 GRPO 组内相对优势优化闭环。](../figures/reasoning-rlvr.png)

*基于 CS229 Chapter 18（OpenAI o1 与 DeepSeek-R1-Zero 趋势）绘制的机制示意图。*

## Token 级策略优化：PPO、GRPO 与 CISPO

记旧策略 $\pi_{\theta_{\mathrm{old}}}$ 为同一问题采样出的 $G$ 条回复中第 $i$ 条第 $t$ 个 token 的似然比为 $r_t^{(i)}(\theta)=\frac{\pi_\theta(y_t^{(i)}\mid x,y_{<t}^{(i)})}{\pi_{\theta_{\mathrm{old}}}(y_t^{(i)}\mid x,y_{<t}^{(i)})}$：

| 算法 | 优势估计 $\hat A_t^{(i)}$ | Token 级代理目标 / 核心思路 | 权衡与特点 |
| --- | --- | --- | --- |
| **Token PPO** | 单独训练的 Critic 价值网络 $V_\phi(s_t)$ / GAE | $\min\!\bigl(r_t\hat A_t,\,\operatorname{clip}_{[1-\varepsilon,1+\varepsilon]}(r_t)\hat A_t\bigr)$ | 细粒度归因，但需额外部署并训练与策略等大的价值网络 |
| **GRPO**（DeepSeek-R1） | 组内归一化得分：$\hat A_i=\frac{R_i-\bar R}{s_R+\varepsilon}$ | 复用 PPO 裁剪，将同一回复内全部 token 设为 $\hat A_t^{(i)}=\hat A_i$ | **无需 Critic 网络**（显存立省近半），直接在同一问题的 $G$ 条轨迹间横向比优 |
| **CISPO**（MiniMax-M1） | 同 GRPO 组内优势 $\hat A_i$ | $-\mathbb E_{i,t}\bigl[\operatorname{stopgrad}(\min\{r_t,\varepsilon_{\mathrm{high}}\})\,\hat A_i\log\pi_\theta(y_t^{(i)}\mid x,y_{<t}^{(i)})\bigr]$ | 裁剪重要性权重而非零化梯度，保留长思维链中关键转折 token 的直接梯度 |

## 核心洞察

- **结果验证打破人工标注天花板：** RLVR 让模型自主涌现回溯、验算与子问题分解等长程推理模式，无需人类手写中间步骤。
- **GRPO 既是算法简化也是系统红利：** 砍掉与主模型同规模的 Critic 网络直接腰斩后训练参数与优化器显存，系统瓶颈随之转向**超长序列 Rollout 采样吞吐**（单条轨迹动辄数千至上万 token）。
- **推理存储与 Prefix Caching 契机：** GRPO 为同一 Prompt $x$ 并行展开 $G$ 条长 CoT 轨迹，这 $G$ 条分支天然共享完全相同的 Prompt KV Cache 前缀——直接催生树状/前缀共享 KV 存储与长上下文卸载需求。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 18）整理。*
