# 大语言模型与 Transformer 架构

**CS229 Spring 2026 · Part V（生成模型与基础模型）** · [English](../en/13-large-language-models-and-transformers.md)  
[课程录像：Lecture 13](https://www.youtube.com/watch?v=lNTajqxxOn4) · [Lecture 14](https://www.youtube.com/watch?v=pwQ0l4hFCVI) · [Stanford 讲义：Chapter 17](https://cs229.stanford.edu/main_notes.pdf#page=203)

前置复习：[基础模型与表征学习](12-foundation-models-and-representation-learning.md)、[反向传播与优化器](07-backpropagation-and-optimization.md)。

> **核心主旨：** 大语言模型通过自回归“下一 token 预测”交叉熵将天文数字般的序列联合分布拆解为逐位条件概率；Transformer 凭借因果自注意力实现训练全序列并行，而 KV Cache、GQA、FlashAttention 与 MoE 则直接定义了现代大模型在算力与显存墙上的系统边界。

## 分词（Tokenization）与自回归语言建模

原始文本先经子词分词器（主流为 **BPE，字节对编码**，迭代合并高频相邻字节/字符对；词表规模 $|V|\sim 10^5$，如 Qwen3.5 达 $248{,}320$）切分为离散 token 序列 $x=(x_1,\dots,x_T)\in V^T$，在序列长度短与无未登录词之间取得平衡。

由概率链式法则分解 $p(x_1,\dots,x_T)=\prod_{t=1}^T p(x_t\mid x_0,\dots,x_{t-1})$（$x_0=\bot$ 为起始符）。预训练本质上是在词表 logits $u_t=f_\theta(x_0,\dots,x_{t-1})\in\mathbb R^{|V|}$ 上执行**最大似然 / 下一 token 交叉熵**：

$$
\boxed{\operatorname{loss}(x_{1:T};\theta)=\frac1T\sum_{t=1}^T -\log\operatorname{softmax}\bigl(f_\theta(x_0,\dots,x_{t-1})\bigr)_{x_t}}
$$

- **解码策略（仅推理期生效）：** 温度 $\tau$ 缩放 $u_t/\tau$（$\tau\to 0$ 退化为贪心解码）；**Top-$k$** 仅保留概率最高的 $k$ 个词；**Top-$p$（核采样）** 保留累积概率恰达 $p$ 的最小词集，截断长尾噪声词。

## 自注意力、因果掩码与 Transformer 块

设按行堆叠的隐藏状态为 $H^{\mathrm{in}}\in\mathbb R^{T\times d}$，经线性投影得 $Q=H^{\mathrm{in}}W^Q,\;K=H^{\mathrm{in}}W^K,\;V=H^{\mathrm{in}}W^V\in\mathbb R^{T\times d_h}$，单头掩码自注意力写为：

$$
\boxed{H^{\mathrm{out}}=\operatorname{softmax}_{\mathrm{row}}\!\left(\frac{QK^T}{\sqrt{d_h}}+M\right)V}
$$

- **为何除以 $\sqrt{d_h}$：** 若 $q,k$ 各分量方差为 $O(1)$，内积方差为 $O(d_h)$；缩放可避免大维度下 logits 过大导致 Softmax 饱和、梯度消失。
- **因果掩码 $M$：** $j\le t$ 时 $M_{t,j}=0$，$j>t$ 时 $M_{t,j}=-\infty$，使训练与 Prefill 阶段可一次性并行算完所有 $T$ 个位置，同时严禁偷看未来 token。
- **多头注意力（MHA）：** 并行运行 $n_h$ 个头（$n_h d_h=d$），拼接后经输出投影 $W^O\in\mathbb R^{(n_h d_h)\times d}$ 融合不同子空间交互模式。
- **Pre-Norm Transformer 块（现代大模型标配，常配 RMSNorm 与 SwiGLU）：**

$$
r_t = h_t^\ell + \bigl[\operatorname{att}(\operatorname{LN}(h_1^\ell),\dots,\operatorname{LN}(h_T^\ell))\bigr]_t,\qquad
h_t^{\ell+1} = r_t + \operatorname{MLP}(\operatorname{LN}(r_t))
$$

*(自注意力本身具有置换等变性，实际模型需注入 RoPE 等位置编码以感知词序。)*

![左：因果注意力掩码矩阵，支持训练/预填充并行且禁止未来泄露。右：MHA、GQA 与 MQA 的 KV Cache 共享谱系。](../figures/llm-transformer-kvcache.png)

*原创示意图。*

## KV Cache、算力/显存墙与现代架构变体

| 机制 / 变体 | 数学改动 | 算力与显存影响（AI Infra 关键点） |
| --- | --- | --- |
| **KV Cache** | 缓存历史 $K_{1:t},V_{1:t}$；第 $t$ 步解码只算 $\operatorname{softmax}(q_t K_{1:t}^T/\sqrt{d_h})V_{1:t}$ | 免去前缀重算；每头每层显存随上下文线性增长 $O(Td_h)$ |
| **FlashAttention** | 在高速片上 SRAM 分块流式计算注意力，不物化 $T\times T$ 分数矩阵 | 将训练/Prefill 注意力显存从 $O(T^2)$ 降至 $O(T)$ 且数学完全精确 |
| **GQA / MQA** | $n_h$ 个查询头共享 $n_g$ 组 KV 头（$n_g=1$ 为 MQA，$n_g=n_h$ 为 MHA） | 将 KV Cache 容量与解码 HBM 访存带宽直接压缩 $n_h/n_g$ 倍 |
| **滑动窗口注意力** | 仅对最近 $w$ 个 token 设 $M_{t,j}=0$ | 将活跃 KV Cache 上限锁定在常数窗口 $w$ |
| **QK-Norm** | 点积前先对 $q_t,k_j$ 做 RMSNorm（Qwen3、OLMo2 采用） | 约束注意力 logits 尺度，提升超大规模训练稳定性 |
| **MoE（混合专家）** | 路由网络为每 token 挑选 Top-$k$ 个 MLP 专家加权输出（+ 共享专家） | 解耦总参数容量与单 token FLOPs（如 DeepSeek-V3：256 路由专家仅激活 Top-8） |

## 上下文学习（ICL）、提示与监督微调（SFT）

- **上下文学习（ICL）与零样本提示（Zero-Shot Prompting）：** 零梯度更新适配——在 Prompt 中直接描述任务或给出少量 $(x_{\mathrm{task}},y_{\mathrm{task}})$ 示例，指定任务语义、标签空间与输出格式。
- **监督微调（SFT）与指令微调：** 将 Prompt $x^{(i)}$ 与目标回复 $y^{(i)}$ 拼接成单条因果序列，保留因果注意力掩码，仅在**损失掩码**上令 Prompt 位 $m_r=0$、回答位 $m_r=1$，只对助手回复计算交叉熵。在多样化自然语言指令集上微调，可让模型学会将任意自然语言指令视作可执行任务。

## 核心洞察

- **Prefill vs. Decode 的极端系统不对称：** 训练与 Prefill 一次性吃进全部 $T$ 个 token，以大矩阵乘为主（**计算密集型**，$O(T^2 d)$ FLOPs）；而自回归 Decode 每步只生成 1 个 token 却要全量搬运模型权重 + KV Cache（**显存带宽密集型**）。
- **大模型架构与存储层级深度协同设计：** FlashAttention 面向 SRAM vs. HBM；GQA/MQA/滑动窗口直击 HBM 容量与带宽墙；MoE 用更大的参数内存换取稀疏计算量。
- **切勿混淆 SFT 损失掩码与注意力掩码：** 回答 token 仍通过因果注意力看见整个 Prompt，损失掩码只是屏蔽 Prompt 位置的交叉熵梯度。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 17）与公开录像整理。*
