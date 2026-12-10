# 神经网络：架构与现代核心模块

**CS229 Spring 2026 · Part II（深度学习）** · [English](../en/06-neural-networks-architecture.md)  
[课程录像：Lecture 7](https://www.youtube.com/watch?v=fRM41w9jzQo) · [Stanford 讲义：Chapter 7, §§7.1–7.3](https://cs229.stanford.edu/main_notes.pdf#page=81)

前置复习：[核方法与支持向量机（SVM）](05-kernels-and-svm.md)。

> **核心主旨：** 深度学习用可端到端训练的“线性变换 + 非线性激活”复合函数 $\phi_\beta(x)$ 替代人工特征映射，并借助残差连接与尺度不变归一化层让百层深网稳定可训。

## 从线性模型到多层感知机（MLP）

一个 $r$ 层全连接神经网络（MLP）递归执行矩阵仿射变换 $\mathrm{MM}_{W,b}(z)=Wz+b$ 与逐元素非线性激活 $\sigma$：

$$
a^{[0]}=x,\qquad
a^{[k]}=\sigma\bigl(W^{[k]}a^{[k-1]}+b^{[k]}\bigr)\quad(k=1,\dots,r-1),\qquad
\bar h_\theta(x)=W^{[r]}a^{[r-1]}+b^{[r]}
$$

- **为何非线性不可或缺：** 若 $\sigma(z)=z$，多层堆叠退化为单个矩阵乘法 $W^{[r]}\cdots W^{[1]}x=\tilde Wx$，表达能力完全塌缩回线性回归。
- **与核方法的本质联系：** 将前 $r-1$ 层整体抽象为可学习的特征映射 $a^{[r-1]}=\phi_\beta(x)$，则最终输出 $\bar h_\theta(x)=W^{[r]}\phi_\beta(x)+b^{[r]}$ 就是在这组**联合学出的表征**上做线性预测。
- **参数量核算：** 设各层宽度为 $m_0=d,m_1,\dots,m_r$，总参数量为 $\sum_{k=1}^r(m_{k-1}+1)m_k$。

## 激活函数演进

| 激活函数 | 数学形式 | 适用场景与特性 |
| --- | --- | --- |
| **Sigmoid / tanh** | $\frac{1}{1+e^{-z}}$，$\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | 两端饱和导致梯度消失；现代主要用作门控（如 MoE 路由 / Gated Attention） |
| **ReLU / $\text{ReLU}^2$** | $\max(0,z)$，$\max(0,z)^2$ | 正半轴不饱和；$\text{ReLU}^2$ 能提升稀疏 LLM 中的激活稀疏度 |
| **GELU / SiLU (Swish)** | $\frac{z}{2}(1+\operatorname{erf}(z/\sqrt2))$，$z\sigma(\beta z)$ | 零点附近平滑非单调；Transformer 与扩散模型（DiT）主流选择 |
| **GLU / SwiGLU** | $(W_1h+b_1)\odot g(W_2h+b_2)$ | 双分支乘性门控模块；LLaMA / Qwen 等现代大模型 FFN 标配 |

![左：经典饱和激活函数与现代非饱和激活函数对比。右：普通 MLP 与带恒等梯度高速路的残差 Pre-Norm 模块对比。](../figures/nn-architectures.png)

*原创示意图。*

## 现代深度学习三大结构基石

### 1. 残差连接（Residual Connection）
残差块不再直接拟合目标映射，而是学习相对恒等映射的增量扰动：

$$
\boxed{\operatorname{Res}(z)=z+F(z)}
$$

反向传播时雅可比矩阵为 $\frac{\partial\operatorname{Res}(z)}{\partial z}=I+\frac{\partial F(z)}{\partial z}$，为梯度提供贯穿全网的**恒等高速通道**，根治深层网络梯度消失。

### 2. 归一化层：LayerNorm、BatchNorm 与 RMSNorm
LayerNorm 对单个样本的隐藏向量 $z\in\mathbb R^m$ 按特征维度归一化，再用可学习参数 $(\gamma,\beta)$ 恢复尺度与平移；**RMSNorm** 进一步省去减均值步骤：

$$
\operatorname{LN}(z)=\beta+\gamma\odot\frac{z-\hat\mu}{\hat\sigma},\qquad
\boxed{\operatorname{RMSNorm}(z)=\gamma\odot\frac{z}{\sqrt{\frac1m\sum_{i=1}^m z_i^2}}}
$$

- **权重尺度不变性：** 对任意 $\alpha>0$ 有 $\operatorname{LN}(\mathrm{MM}_{\alpha W,\alpha b}(z))=\operatorname{LN}(\mathrm{MM}_{W,b}(z))$，防止参数范数漂移破坏有效学习率。
- **工程选型差异：** BatchNorm 沿批次维统计（视觉 CNN 常用，依赖 batch size）；LayerNorm 沿单 token 特征维统计（NLP/序列标配）；**RMSNorm** 减少访存归约次数，是 LLaMA 与 Qwen 的默认归一化层。

### 3. 卷积层（局部性与权值共享）
一维卷积 $\operatorname{Conv1D\text{-}S}(z)_i=\sum_{j=1}^{2\ell+1} w_j z_{i-\ell+j-1}$ 本质上是带特殊结构的矩阵乘法 $Qz$——其中 $Q$ 为带状 Toeplitz 矩阵，同一组滤波权重 $w$ 在所有位置滑动共享。它注入平移等变归纳偏置，大幅压缩图像/信号场景的参数量。

## 核心洞察

- **深度学习 = 可微表征学习：** 倒数第二层激活 $a^{[r-1]}=\phi_\beta(x)$ 自动替代手工特征工程，并能跨任务迁移。
- **架构设计 = 归纳偏置 + 优化几何：** 卷积塑造空间归纳偏置，残差与 Pre-Norm/RMSNorm 重塑损失地形，使一阶优化器能可靠训练百层大模型。
- **AI Infra 系统视角：** 稠密矩阵乘（`MM` / SwiGLU）属于计算密集型（Compute-Bound），而逐元素激活与归一化（`LN`/`RMSNorm`）属于**显存带宽密集型（Memory-Bandwidth-Bound）**——这也是现代推理/训练框架广泛采用 RMSNorm 与算子融合（Kernel Fusion）的根本原因。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 7 §§7.1–7.3）与公开录像整理。*
