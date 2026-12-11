# 矩阵分解、条件数与低秩逼近

[学习路径](README.md) · 上一章：[多变量微积分](06-multivariable-calculus.md) · 下一章：[概率论与多元高斯](08-probability-and-distributions.md) · [English](../../en/math-foundations/07-decompositions-and-conditioning.md)

**前置：** 秩、正交性、特征值与梯度。**目标：** 区分“数学精确解”与“数值稳定计算”，掌握 QR、SVD、伪逆、条件数以及低秩逼近。

## QR 分解：将几何投影与解方程分离

对列满秩的 $m\times n$ 矩阵（$m\ge n$），瘦 QR 分解写为 $A=QR$（$Q\in\mathbb R^{m\times n}$ 列标准正交 $Q^TQ=I$，$R\in\mathbb R^{n\times n}$ 可逆上三角）。将最小二乘目标正交拆分：

$$
\|Ax-b\|_2^2=\|Rx-Q^Tb\|_2^2+\|(I-QQ^T)b\|_2^2.
$$

第二项与 $x$ 无关，因此最小二乘直接化为回代求解上三角方程组 $Rx=Q^Tb$——彻底避免构造 $A^TA$ 导致条件数平方恶化。

## 奇异值分解（SVD）

任意实 $m\times n$ 矩阵都存在 SVD 分解（无需方阵、无需对称）：

$$
A=U\Sigma V^T,
$$

其中 $U\in\mathbb R^{m\times m},V\in\mathbb R^{n\times n}$ 正交，$\Sigma$ 对角线按降序排列非负奇异值 $\sigma_1\ge\cdots\ge\sigma_{\min(m,n)}\ge 0$。右奇异向量 $v_i$ 标识输入方向，左奇异向量 $u_i$ 标识输出方向，满足 $Av_i=\sigma_i u_i$。

- **非零奇异值个数 = 矩阵秩 $r$**；其余 $v_{r+1},\ldots,v_n$ 张成零空间 $\mathcal N(A)$。
- **奇异值不能检验正定性：** 例如 $\operatorname{diag}(1,-1)$ 奇异值全为 $1$，但矩阵是不定的；奇异值只看拉伸幅度，不区分二次型符号。

## 伪逆与最小范数解

当矩阵不可逆或亏秩时，**Moore–Penrose 伪逆**仅反转非零奇异方向：

$$
A^\dagger=V\Sigma^\dagger U^T.
$$

向量 $x^*=A^\dagger b$ 在所有最小化 $\|Ax-b\|_2$ 的解中具有**最小的欧氏范数 $\|x\|_2$**（将零空间分量置零）。例如 $x_1+x_2=3$ 的无穷多解中，伪逆自动选出 $(1.5,1.5)^T$。

## 条件数（Conditioning）衡量数值敏感度

对列满秩矩阵，欧氏条件数定义为最大与最小奇异值之比：

$$
\kappa_2(A)=\frac{\sigma_{\max}}{\sigma_{\min}},\qquad \kappa_2(A^TA)=\kappa_2(A)^2.
$$

秩只是“0/1”的是非题，条件数才刻画“离亏秩有多近”。例如 $A=\operatorname{diag}(1,10^{-3})$ 虽然满秩可逆，但 $\kappa_2(A)=1000$，观测 $b_2$ 上 $0.001$ 的噪声会在解 $x_2$ 上被放大 1000 倍！且直接构造正规方程 $A^TA$ 会把条件数平方成 $10^6$，这正是工程上优先用 QR/SVD 的原因。

## 进阶拓展：正则化、梯度下降步长与低秩逼近

1. **$\ell_2$ 正则化抑制小奇异值放大：** 最小化 $\|Ax-b\|_2^2+\lambda\|x\|_2^2$ 解为 $(A^TA+\lambda I)x=A^Tb$，把伪逆中的放大因子 $1/\sigma_i$ 过滤为 $\frac{\sigma_i}{\sigma_i^2+\lambda}$，显著提升数值稳定性。
2. **曲率决定梯度下降步长上限：** 对 SPD 二次函数 $f(x)=\frac12 x^THx-c^Tx$，固定步长误差按 $e_{k+1}=(I-\alpha H)e_k$ 演化，所有特征方向同步收缩的充要条件是：
$$
\boxed{0<\alpha<\frac{2}{\lambda_{\max}(H)}.}
$$
条件数 $\kappa(H)=\lambda_{\max}/\lambda_{\min}$ 越大，最大特征值卡死步长、最小特征值拖慢收敛。
3. **Eckart–Young–Mirsky 低秩逼近定理：** 将 SVD 写成秩-1 外积之和 $A=\sum_{i=1}^r\sigma_i u_i v_i^T$，截断保留前 $k$ 项得到 $A_k=\sum_{i=1}^k\sigma_i u_i v_i^T$，它是 Frobenius 范数与谱范数下的**最优秩-$k$ 近似**。

**CS229 与 AI Infra 联系（为何本章每个概念都不可或缺）：**
- **SVD 与低秩逼近：** 直接驱动 [PCA 降维](../10-dimensionality-reduction-pca-and-ica.md)、解释 [LoRA](../12-foundation-models-and-representation-learning.md) 低秩适配的有效性，并支撑 DeepSeek MLA 低秩 KV Cache 压缩、SVDQuant 异常值剥离与谱归一化（控制最大奇异值 $\sigma_1$ 防止梯度爆炸）。
- **条件数 $\kappa$：** 指导特征标准化与 BatchNorm/LayerNorm（把狭长峡谷拉圆）；在 **FP16/BF16/FP8 低精度训练**中，FP16 仅约 3 位有效十进制数字，若算子条件数 $\kappa>10^3$ 舍入误差便会吃光精度——这正是 Softmax、LayerNorm 与主权重累加器必须留在 FP32 的数学根源。
- **伪逆 $A^\dagger$：** 在参数量远大于样本量的**过参数化模型**中，从零初始化的梯度下降会自动收敛到最小范数伪逆解 $X^\dagger y$（隐式正则化，理解 [双下降现象](../08-generalization-and-regularization.md) 的钥匙）。
- **QR 分解：** 除作为 `lstsq` 底层求解器避免 $A^TA$ 条件数平方外，也用于神经网络正交初始化（`nn.init.orthogonal_`）与超大规模矩阵的随机 SVD（Randomized SVD）。


**延伸阅读：** [MIT 奇异值分解](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/singular-value-decomposition/)。
