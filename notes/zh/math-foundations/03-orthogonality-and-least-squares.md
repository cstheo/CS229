# 正交性与最小二乘

[学习路径](README.md) · 上一章：[线性方程组与秩](02-linear-systems-and-rank.md) · 下一章：[特征值与正定性](04-eigenvalues-and-positive-definiteness.md) · [English](../../en/math-foundations/03-orthogonality-and-least-squares.md)

**前置：** 向量、列空间与秩。**目标：** 理解长度、垂直性与正交投影，明白为何方程无精确解时依然存在“最近逼近”。

## 长度、夹角与 Cauchy–Schwarz 不等式

实向量内积与欧氏模长定义为：

$$
u^Tv=\sum_i u_i v_i,\qquad \|v\|_2=\sqrt{v^Tv},\qquad u^Tv=\|u\|_2\|v\|_2\cos\phi.
$$

内积为正代表锐角、为负代表钝角、为零代表**垂直（正交）**；两向量间距离为 $\|u-v\|_2$。**Cauchy–Schwarz 不等式** $|u^Tv|\le\|u\|_2\|v\|_2$ 表明对齐程度绝不超过模长乘积（共线时取等）。

## 推导到直线的正交投影

要在直线 $\{tu:t\in\mathbb R\}$（$u\ne 0$）上寻找距离 $v$ 最近的点 $p=tu$，记残差 $r=v-p$。最近点处残差必须垂直于直线方向 $u$（否则沿直线微移还能更近）：

$$
u^T(v-tu)=0
\quad\Longrightarrow\quad
t=\frac{u^Tv}{u^Tu},\qquad
p=\frac{u^Tv}{u^Tu}u.
$$

例：取 $u=(2,1)^T,\;v=(1,2.5)^T$，得 $p=(1.8,0.9)^T$，残差 $r=(-0.8,1.6)^T$ 满足 $u^Tr=0$。对直线上任意其他点 $p+su$，由正交勾股定理 $\|v-(p+su)\|_2^2=\|r\|_2^2+s^2\|u\|_2^2$，严格证明 $s=0$ 唯一最优。

![左：正交投影将向量拆分为沿直线的分量与垂直残差；右图将在多变量微积分一章回访。](../../figures/prerequisite-geometry.png)

## 推广到子空间与标准正交基

若矩阵 $Q$ 的各列构成**标准正交基**（单位长度且两两垂直），则 $Q^TQ=I$，向列空间投影极其简洁：

$$
p=QQ^Tv,\qquad r=v-p,\qquad Q^Tr=0.
$$

注意对非方阵 $Q$，$Q^TQ=I$ 并**不**意味着 $QQ^T=I$——$QQ^T$ 只是向列空间的投影矩阵。

## 最小二乘即正交投影

当 $b\notin\mathcal C(A)$ 时 $Ax=b$ 无精确解，最小二乘转而最小化 $\|Ax-b\|_2^2$。最优拟合向量 $p=Ax^*$ 就是 $b$ 在 $\mathcal C(A)$ 上的正交投影，残差垂直于 $A$ 的每一列：

$$
A^T(b-Ax^*)=0\quad\Longrightarrow\quad A^TAx^*=A^Tb.
$$

这就是**正规方程**。当 $A$ 列满秩时系数 $x^*$ 唯一；若列亏秩，投影向量 $Ax^*$ 依然唯一，但对应的系数组合不唯一。

**手算示例：** 用单个常数 $c$ 拟合目标 $1$ 和 $3$，即 $A=(1,1)^T,b=(1,3)^T$。正规方程为 $2c=4\Rightarrow c=2$，残差 $(-1,1)^T$ 垂直于 $(1,1)^T$。

## 进阶拓展：正交补与投影矩阵性质

子空间 $S$ 的**正交补** $S^\perp$ 包含与 $S$ 中所有向量垂直的向量。线性代数基本子空间满足两组正交补对偶：

$$
\mathcal C(A)^\perp=\mathcal N(A^T),\qquad \mathcal C(A^T)^\perp=\mathcal N(A).
$$

投影矩阵 $P=QQ^T$ 满足对称性 $P^T=P$ 与幂等性 $P^2=P$（对已落入子空间的向量再投影不会改变它）。

**CS229 联系：** 平方误差线性回归实质是在特征列空间中挑出离标签 $y$ 最近的预测向量，最优残差必然与所有特征列正交。

## 练习

1. 求 $v=(3,4)^T$ 的模长以及它到原点的距离。
2. 将 $v=(2,3)^T$ 投影到 $u=(1,0)^T$ 上，并写出残差。
3. 用最小二乘找单个常数拟合 $b=(1,2,6)^T$。
4. 最小二乘能否出现“拟合预测值唯一、但权重系数不唯一”？举例说明。

### 参考答案

1. 均为 $\sqrt{3^2+4^2}=5$。
2. 投影 $(2,0)^T$，残差 $(0,3)^T$（与 $u$ 垂直）。
3. $c=(1+2+6)/3=3$，残差 $(-2,-1,3)^T$ 各分量之和为 $0$。
4. 可以。例如 $A=\begin{bmatrix}1&1\\1&1\end{bmatrix},b=(2,2)^T$，任意满足 $x_1+x_2=2$ 的 $x$ 都精确拟合同一个 $b$。

**延伸阅读：** [MIT 投影矩阵与最小二乘](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/least-squares-determinants-and-eigenvalues/projection-matrices-and-least-squares/)。
