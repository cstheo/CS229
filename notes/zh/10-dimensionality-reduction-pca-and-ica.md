# 降维方法：主成分分析（PCA）与独立成分分析（ICA）

**CS229 Spring 2026 · Part IV（无监督学习）** · [English](../en/10-dimensionality-reduction-pca-and-ica.md)  
[课程录像：Lecture 10](https://www.youtube.com/watch?v=sUS-eTa0l6s) · [Stanford 讲义：Chapters 12–13](https://cs229.stanford.edu/main_notes.pdf#page=168)

前置复习：[微积分与线性代数前置速查](00-math-prerequisites.md)。

> **核心主旨：** PCA 通过协方差矩阵的前 $k$ 个特征向量寻找“保留最大方差 = 最小化正交重构误差”的低维正交子空间；而 ICA 超越二阶相关性，利用非高斯性从线性混合观测中恢复统计独立的原始源信号。

## 主成分分析（PCA）

高维数据往往因特征高度冗余而近似落在低维线性子空间中。

### 预处理步骤
1. **零均值化（必须）：** 对每个样本减去均值 $\mu=\frac1n\sum_{i=1}^n x^{(i)}$。
2. **单位方差标准化（当各维度量纲不同时）：** 将每维除以各自标准差 $\sigma_j$。

### 最大方差等价于最小重构误差
将中心化数据投影到单位向量 $u$（$\|u\|_2=1$）上，投影后的样本方差为：

$$
\frac1n\sum_{i=1}^n (x^{(i)T}u)^2 = u^T\left(\frac1n\sum_{i=1}^n x^{(i)}x^{(i)T}\right)u = u^T\Sigma u
$$

在约束 $u^Tu=1$ 下用拉格朗日乘子法最大化 $u^T\Sigma u$，导出特征值方程 $\Sigma u=\lambda u$。投影到 $k$ 维子空间时，最优正交基 $U_k=[u_1,\dots,u_k]\in\mathbb R^{d\times k}$ 即经验协方差阵 $\Sigma=\frac1n X^TX$ 的**前 $k$ 个最大特征值对应的单位特征向量**（等价于对中心化矩阵做 SVD $X=U\Sigma_s V^T$ 取前 $k$ 个右奇异向量）：

$$
\boxed{z^{(i)}=U_k^T x^{(i)}\in\mathbb R^k,\qquad \hat x^{(i)}=U_k z^{(i)}\in\mathbb R^d}
$$

由勾股定理 $\|x^{(i)}\|_2^2=\|U_k^Tx^{(i)}\|_2^2+\|x^{(i)}-\hat x^{(i)}\|_2^2$，**最大化保留方差在数学上严格等价于最小化均方重构误差**。

![左：PCA 将二维相关数据投影到第一主成分 u1，同时实现方差最大与正交残差最小。右：特征值碎石图与累积方差占比，用于确定截断秩 k。](../figures/pca-projection.png)

*合成数据；原创示意图。*

## 独立成分分析（ICA）

PCA 只能消除二阶相关性（正交不相关）。**ICA** 旨在解决**鸡尾酒会问题**：从线性混合观测 $x=As$ 中反解出 $d$ 个彼此**统计独立**的源信号 $s=Wx$（$W=A^{-1}$）。

### 非高斯性必要性与固有歧义
- **源信号不能是高斯分布：** 球形标准高斯 $\mathcal N(0,I)$ 具有旋转不变性，对任意正交旋转 $R$ 都有 $Rs\overset{d}{=}s$，因此无法唯一辨识原始坐标轴。
- **固有歧义：** ICA 只能恢复到源信号的**排列置换**与**幅度/正负号缩放**为止。

### 变量替换与最大似然估计（Bell–Sejnowski ICA）
设各独立源具有重尾密度 $p_s(s_j)=g'(s_j)$（$g$ 为 Sigmoid CDF），由随机变量线性变换的雅可比行列式公式：

$$
p_x(x)=\left(\prod_{j=1}^d p_s(w_j^T x)\right)|\det W|
$$

对对数似然 $\ell(W)=\sum_{i=1}^n\bigl(\sum_{j=1}^d\log g'(w_j^Tx^{(i)})+\log|\det W|\bigr)$ 做随机梯度上升，得更新规则：

$$
\boxed{W\leftarrow W+\alpha\left(\begin{bmatrix}1-2g(w_1^Tx^{(i)})\\\vdots\\1-2g(w_d^Tx^{(i)})\end{bmatrix}(x^{(i)})^T+(W^T)^{-1}\right)}
$$

## PCA vs. ICA 速览对比

| 特性 | PCA | ICA |
| --- | --- | --- |
| 统计目标 | 消除相关性（$\operatorname{Cov}(z_i,z_j)=0$） | 恢复统计独立（$p(s)=\prod_j p(s_j)$） |
| 基向量约束 | 严格正交（$U^TU=I$） | 一般非正交（仅要求 $W$ 可逆） |
| 适用于高斯数据？ | 是（仅依赖二阶协方差） | 否（要求非高斯源） |
| 典型应用 | 压缩、去噪、可视化、低秩逼近 | 盲源分离（语音分轨、脑电 EEG/fMRI） |

## 核心洞察

- **工程上用 SVD 算 PCA：** 高维场景切勿显式构造 $X^TX$（既占内存又使条件数平方恶化），直接对 $X$ 做 SVD 数值更稳且直接给出奇异值 $\sigma_j=\sqrt{n\lambda_j}$。
- **方差大 $\ne$ 分类判别力强：** PCA 是无监督方法，最大方差方向未必与监督标签的分离方向一致。
- **现代大模型联系：** 低秩线性投影压缩（SVD/PCA）直接启发了现代推理系统的 KV Cache 低秩压缩（如 DeepSeek MLA）与参数低秩适配（[LoRA](12-foundation-models-and-representation-learning.md)）。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 12–13）与公开录像整理。*
