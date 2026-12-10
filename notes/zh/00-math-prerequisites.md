# 微积分与线性代数前置速查

**速查参考** · [English](../en/00-math-prerequisites.md)  
如需从零推导，请先阅读 [Mathematics Foundations 指南](math-foundations/README.md)（重点关注秩与正定性）；之后用本页快速复习 [线性回归与 LMS](01-linear-regression.md) 所需公式。

> **核心主旨：** 机器学习的优化与建模建立在三大数学支柱上——矩阵维度与投影（最小二乘几何）、多元链式法则与雅可比矩阵（反向传播本质）、以及 Hessian 特征值与正定性（凸性与收敛保证）。

## 向量与矩阵维度

默认所有向量均为**列向量**。设样本数为 $m$、特征数为 $d$，加入截距项 $x_0=1$ 后维数为 $p=d+1$。

| 符号 | 形状 | 含义 |
| --- | --- | --- |
| $x,\theta$ | $p\times 1$ | 单个输入样本；权重参数 |
| $\theta^Tx$ | $1\times 1$ | 单个预测值 |
| $X$ | $m\times p$ | 按行堆叠的输入矩阵 |
| $y,X\theta$ | $m\times 1$ | 目标值；全体预测值 |
| $X^T(X\theta-y)$ | $p\times 1$ | 未缩放的损失梯度 |

对于 $A\in\mathbb R^{r\times s}$ 与 $B\in\mathbb R^{s\times t}$，有 $AB\in\mathbb R^{r\times t}$：**内维必须匹配**。

$$
(AB)_{ij}=\sum_k A_{ik}B_{kj},\qquad (AB)^T=B^TA^T,\qquad
u^Tv=\sum_j u_jv_j\;\text{(标量)},\quad uv^T\;\text{(矩阵)}
$$

矩阵乘法通常不满足交换律（$AB\ne BA$）。

## 模长、夹角与正交投影

$$
\|v\|_2=\sqrt{v^Tv},\qquad
\|v\|_1=\sum_j|v_j|,\qquad
u^Tv=\|u\|_2\|v\|_2\cos\phi
$$

**正交**指 $u^Tv=0$。对 $u\ne 0$，向量 $v$ 在 $u$ 方向直线上的投影为：

$$
\operatorname{proj}_u(v)=\frac{u^Tv}{u^Tu}u
$$

![左：向量投影后残差与投影方向正交；右：梯度指向函数上升最快的方向，负梯度指向下降最快的方向。](../figures/prerequisite-geometry.png)

*原创几何示意图。*

## 线性方程组与秩

若 $a_j$ 为 $A$ 的各列，则 $Az=\sum_j z_j a_j$ 为列的**线性组合**，所有组合张成**列空间**。$Az=b$ 有解当且仅当 $b$ 位于 $A$ 的列空间中。

**秩（Rank）**衡量线性无关的列数。方阵可逆当且仅当满秩；单纯增加样本行数不能让线性相关的特征列变得无关。最小二乘寻找列空间中距离 $y$ 最近的点：

$$
\theta^*=\arg\min_\theta\|X\theta-y\|_2^2,\qquad X^T(y-X\theta^*)=0
$$

残差向量与 $X$ 的每一列正交。当 $\operatorname{rank}(X)=p$ 时，$X^TX$ 可逆且解唯一；工程代码中应调用最小二乘求解器而非显式求逆。

## 导数、梯度与多元链式法则

导数刻画局部线性近似：$f(z+\Delta z)\approx f(z)+f'(z)\Delta z$。

| 函数或法则 | 导数 |
| --- | --- |
| $z^k$ / $e^z$ / $\log z$ | $kz^{k-1}$ / $e^z$ / $1/z\;(z>0)$ |
| $f(z)g(z)$ / $f(g(z))$ | $f'(z)g(z)+f(z)g'(z)$ / $f'(g(z))g'(z)$ |
| Sigmoid $\sigma(z)=\frac{1}{1+e^{-z}}$ | $\sigma'(z)=\sigma(z)(1-\sigma(z))$ |

对标量函数 $f:\mathbb R^p\to\mathbb R$，**梯度** $\nabla f$ 指向最速上升方向，$-\nabla f$ 指向最速下降方向。对向量函数 $g(\theta)\in\mathbb R^q$，**雅可比矩阵（Jacobian）**为 $(J_g)_{ij}=\partial g_i/\partial\theta_j$，多元链式法则即为反向传播的数学核心：

$$
\nabla_\theta f\bigl(g(\theta)\bigr)=J_g(\theta)^T\nabla_g f
$$

### 矩阵求导与 LMS 联系

视 $a,A,b$ 为常量：

$$
\nabla_\theta(a^T\theta)=a,\qquad
\nabla_\theta(\theta^TA\theta)=(A+A^T)\theta,\qquad
\nabla_\theta\frac12\|A\theta-b\|_2^2=A^T(A\theta-b)
$$

对均方误差 $J(\theta)=\frac{1}{2m}\|X\theta-y\|_2^2$，立即得 $\nabla J=\frac1m X^T(X\theta-y)$ 与梯度下降更新 $\theta\leftarrow\theta-\alpha\nabla J$。

## 曲率、特征值、凸性与 SVD

**Hessian 矩阵**收集所有二阶偏导 $H_{ij}=\frac{\partial^2 f}{\partial\theta_i\partial\theta_j}$，决定二阶泰勒展开 $f(\theta+\Delta)\approx f(\theta)+\nabla f^T\Delta+\frac12\Delta^TH\Delta$。

- **特征值分解：** 实对称矩阵可正交对角化 $A=Q\Lambda Q^T$。
- **半正定 / 正定：** 对称阵 $H$ 半正定（$v^THv\ge 0$）等价于所有特征值非负；开凸域上二阶可微函数为**凸函数**当且仅当 Hessian 处处半正定。
- **线性回归凸性：** $H=\frac1m X^TX$ 满足 $v^THv=\frac1m\|Xv\|_2^2\ge 0$，故任何驻点皆为全局极小；$X$ 列满秩时 $H\succ 0$，极小值唯一。
- **奇异值分解（SVD）：** $X=U\Sigma V^T$（$U,V$ 正交，$\Sigma$ 非负对角），非零奇异值个数即矩阵秩，是后续 [PCA 与降维](10-dimensionality-reduction-pca-and-ica.md) 及数值求解的基础。

## 自测练习（不看答案）

1. 若 $X$ 形状为 $100\times 4$，$X\theta$ 与 $\nabla J$ 的形状分别是什么？
2. 求 $f(a,b)=a^2+ab+2b^2$ 在 $(1,-1)$ 处的梯度与 Hessian。
3. 将 $v=(1,2.5)^T$ 投影到 $u=(2,1)^T$，验证残差与 $u$ 正交。
4. 设 $X=\begin{bmatrix}1&1\\1&2\end{bmatrix},y=(2,3)^T,\theta=0,\alpha=0.1$，计算一次批量梯度下降更新。
5. 对 $X=\begin{bmatrix}1&1\\2&2\end{bmatrix},y=(3,6)^T$，最小二乘权重是否唯一？

**参考答案：** (1) $100\times 1$ 与 $4\times 1$；(2) $\nabla f=(1,-3)^T,\;H=\begin{bmatrix}2&1\\1&4\end{bmatrix}$；(3) 投影 $(1.8,0.9)^T$，残差 $(-0.8,1.6)^T$；(4) $\nabla J=(-2.5,-4)^T$，新权重 $(0.25,0.4)^T$；(5) 不唯一，矩阵秩为 $1$，任何满足 $\theta_0+\theta_1=3$ 的权重均为零误差解。

*基于独立前置复习整理，公式与记号对齐 Stanford CS229 公开资料。*
