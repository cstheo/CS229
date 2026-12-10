# 反向传播、向量化与优化器

**CS229 Spring 2026 · Part II（深度学习）** · [English](../en/07-backpropagation-and-optimization.md)  
[课程录像：Lecture 8](https://www.youtube.com/watch?v=ne2ngVAoMG8) · [Stanford 讲义：Chapter 7, §§7.4–7.5](https://cs229.stanford.edu/main_notes.pdf#page=100)

前置复习：[神经网络架构](06-neural-networks-architecture.md)、[微积分与线性代数前置速查](00-math-prerequisites.md)。

> **核心主旨：** 反向传播即反向模式自动微分——前向传播时缓存中间激活，反向单次扫描即可在约与前向同阶的计算开销内一次性求出任意深网络对全部参数的精确梯度。

## 反向模式自动微分（Reverse-Mode Autodiff）

考虑将参数映射到标量损失 $L$ 的计算图（DAG）。若用有限差分或前向模式求 $\nabla_\theta L$，对 $P$ 个参数需要做 $O(P)$ 次前向扫描；**反向传播**从唯一标量输出 $L$ 沿链式法则逆向回传，只需**一次反向扫描**即可求出全部梯度。

对任意中间张量 $u$，记其**上游梯度（伴随量）**为 $\bar u=\frac{\partial L}{\partial u}$（与 $u$ 同形状）。每个基础模块只需实现两个接口：

- **前向（Forward）：** 计算输出 $v=f(u;\theta)$，并**缓存**求导所需的中间激活。
- **反向（Backward / VJP）：** 接收上游 $\bar v$，利用局部雅可比转置输出 $\bar u$ 与 $\frac{\partial L}{\partial\theta}$。

### 基础模块反向传播规则

| 模块 | 前向计算 | 传回输入的梯度 $\bar u$ | 参数梯度 |
| --- | --- | --- | --- |
| **线性层（`MM`）** | $z=Wa+b$ | $\bar a = W^T \bar z$ | $\frac{\partial L}{\partial W}=\bar z a^T,\;\frac{\partial L}{\partial b}=\bar z$ |
| **逐元素激活 $\sigma$** | $a=\sigma(z)$ | $\bar z = \bar a \odot \sigma'(z)$ | 无 |
| **残差相加** | $v=z+F(z)$ | $\bar z = \bar v + \overline{F(z)}$ | 经由 $F$ 反向传递 |
| **Softmax + 交叉熵** | $p=\operatorname{softmax}(z),\;L=-\log p_y$ | $\bar z = p - e_y$ | 无 |

对 $r$ 层 MLP（$z^{[k]}=W^{[k]}a^{[k-1]}+b^{[k]}$，$a^{[k]}=\sigma(z^{[k]})$），逐层递推公式极其简洁：

$$
\boxed{
\bar z^{[k]}=\bar a^{[k]}\odot\sigma'(z^{[k]}),\qquad
\frac{\partial L}{\partial W^{[k]}}=\bar z^{[k]}(a^{[k-1]})^T,\qquad
\bar a^{[k-1]}=(W^{[k]})^T\bar z^{[k]}
}
$$

![左：前向缓存激活与反向传播梯度回流的计算图。右：病态二次峡谷上普通 GD 剧烈锯齿震荡，而 Momentum 与 Adam 快速收敛。](../figures/backprop-optimization.png)

*原创示意图。*

## 小批量向量化（Vectorization）

逐样本循环无法利用 SIMD 与 GPU Tensor Core 并行度。将 $B$ 个样本按列拼成矩阵 $A^{[k-1]}\in\mathbb R^{m_{k-1}\times B}$（PyTorch 中常按行堆叠），即可把矩阵-向量乘升级为高吞吐**矩阵-矩阵乘（GEMM）**：

$$
Z^{[k]}=W^{[k]}A^{[k-1]}+b^{[k]}\mathbf 1_B^T,\qquad
\frac{\partial L}{\partial W^{[k]}}=\frac1B \bar Z^{[k]}(A^{[k-1]})^T
$$

批处理提高了**算术强度（FLOPs / 访存字节数）**，让每次从 HBM 读入的权重矩阵 $W^{[k]}$ 在 $B$ 个样本间充分复用。

## 优化器：SGD、Momentum 与 AdamW

深度网络损失面非凸且高度病态（不同方向曲率相差悬殊），普通小批量 SGD 会在峡谷两侧剧烈震荡：

- **SGD + Momentum（动量）：** 维护历史梯度的指数滑动平均 $v_t=\beta v_{t-1}+g_t$，抵消震荡分量并在平坦方向加速。
- **Adam / AdamW：** 为每个参数同时跟踪一阶矩 $m_t$（均值）与二阶矩 $s_t$（未中心化方差 $g_t^2$）实现逐坐标自适应步长；**AdamW** 将权重衰减与自适应分母解耦（现代大模型预训练标配）：

$$
\boxed{
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\quad
s_t=\beta_2 s_{t-1}+(1-\beta_2)g_t^2,\quad
\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat s_t}+\varepsilon}
}
$$

## 核心洞察

- **反向传播的“算力 vs. 显存”不对称：** 反向计算量约是前向的 2 倍（一次 GEMM 算 $\bar a$，一次算 $\nabla W$），更关键的是必须把前向全部中间激活 $(a^{[k]},z^{[k]})$ 驻留显存直到对应层反向结束——大 Batch/长上下文训练常被**激活显存**卡死（工程上靠 Activation Checkpointing 用重算换显存）。
- **AdamW 优化器状态显存账（直连 DL Systems）：** 对 $P$ 个参数，标准混合精度训练下 FP32 主权重（$4P$）、梯度（$4P$）、一阶矩 $m_t$（$4P$）、二阶矩 $s_t$（$4P$）合计占 **16 字节/参数**（这正是 ZeRO / FSDP 状态分片的直接动机）。
- **融合 Softmax + Cross-Entropy 的数值优势：** 直接输出 $\bar z=p-e_y$，彻底规避分步求导时的指数溢出与 $1/p_y$ 数值不稳定。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 7 §§7.4–7.5）与公开录像整理。*
