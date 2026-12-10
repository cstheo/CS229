# 线性方程组与秩

[学习路径](README.md) · 上一章：[向量、空间与矩阵](01-vectors-spaces-and-matrices.md) · 下一章：[正交性与最小二乘](03-orthogonality-and-least-squares.md) · [English](../../en/math-foundations/02-linear-systems-and-rank.md)

**前置：** 线性组合、张成空间与线性无关。**目标：** 将“秩”理解为维数，掌握用消元法求秩，并理清解的**存在性**与**唯一性**。

## 线性方程组在问什么

方程 $Ax=b$ 问的是：$A$ 的各列能否通过线性组合拼出 $b$？

$$
Ax=x_1a_1+\cdots+x_na_n=b.
$$

各列张成的空间称为**列空间** $\mathcal C(A)$，因此 $Ax=b$ 有解当且仅当 $b\in\mathcal C(A)$。**零空间** $\mathcal N(A)=\{x:Ax=0\}$ 收集所有被变换“压扁为零”的输入方向——只要存在非零 $z\in\mathcal N(A)$，不同输入就会映射到同一输出：$A(x+z)=Ax$。

## 秩（Rank）究竟在数什么

对 $A\in\mathbb R^{m\times n}$：

$$
\boxed{\operatorname{rank}(A)=\dim\mathcal C(A).}
$$

秩统计的是**真正存活下来的独立输出方向数**。它同时等于最大线性无关列数、最大线性无关行数以及消元后的主元（Pivot）个数，并满足 $0\le\operatorname{rank}(A)\le\min(m,n)$。即使矩阵每个元素都非零，只要所有列互成倍数，秩仍然只有 $1$。

![取决于秩的大小，矩阵变换可将平面保持为平面、压扁成一条直线，或彻底坍缩至零点。](../../figures/rank-transformations.png)

## 用高斯消元计算秩

初等行变换（交换两行、非零数乘某行、某行倍数加到另一行）均可逆，因此不改变矩阵的秩，也不改变增广矩阵 $[A\mid b]$ 的解集。以如下矩阵为例：

$$
A=\begin{bmatrix}1&2&3\\2&4&6\\1&1&2\end{bmatrix}
\;\xrightarrow{\text{行消元}}\;
\operatorname{rref}(A)=\begin{bmatrix}1&0&1\\0&1&1\\0&0&0\end{bmatrix}.
$$

化简后出现 2 个主元，故秩为 $2$；对应的**原矩阵**前两列构成 $\mathcal C(A)$ 的一组基（注意行变换会改变列空间本身，必须回原矩阵取主元列）。

## 秩与自由变量（秩-零化度定理）

由行最简形读出 $Ax=0$ 为 $x_1+x_3=0,\;x_2+x_3=0$。令自由变量 $x_3=t$，得 $x=t(-1,-1,1)^T$，零空间维数为 $1$。这正是**秩-零化度定理（Rank–Nullity Theorem）**：

$$
\boxed{\operatorname{rank}(A)+\dim\mathcal N(A)=n.}
$$

$n$ 个输入自由度一分为二：秩度量输出中可见的独立方向，零化度度量被压扁丢失的方向；每个自由变量对应零空间的一个基向量。

## 解的存在性与唯一性是两件不同的事

| 问题 | 充要条件 |
| --- | --- |
| 对给定 $b$ 是否有解？ | $b\in\mathcal C(A)$，等价于 $\operatorname{rank}[A\mid b]=\operatorname{rank}(A)$ |
| 若有解，解是否唯一？ | $\mathcal N(A)=\{0\}$，等价于列满秩 $\operatorname{rank}(A)=n$ |
| 是否对**任意** $b\in\mathbb R^m$ 都有解？ | 行满秩 $\operatorname{rank}(A)=m$ |
| 方阵是否可逆？ | 满秩，等价于 $\det A\ne 0$ |

只要存在特解 $x_p$，全体解即为 $x=x_p+z$（$z\in\mathcal N(A)$）。

## 进阶拓展：四个基本子空间

设 $A\in\mathbb R^{m\times n}$ 的秩为 $r$，矩阵天然划分出四个子空间：

| 子空间 | 所在空间 | 维数 |
| --- | --- | --- |
| 列空间 $\mathcal C(A)$ | $\mathbb R^m$ | $r$ |
| 行空间 $\mathcal C(A^T)$ | $\mathbb R^n$ | $r$ |
| 零空间 $\mathcal N(A)$ | $\mathbb R^n$ | $n-r$ |
| 左零空间 $\mathcal N(A^T)$ | $\mathbb R^m$ | $m-r$ |

为何行秩恒等于列秩？消元等价于左乘可逆阵 $E$，保持列间线性相关性（$Ac=0\iff EAc=0$）；在阶梯形中主元列与非零行均恰等于主元个数。

**CS229 联系：** 重复或高度共线的特征列会制造非平凡零空间，导致即便训练样本极多，最小二乘权重也无法唯一确定。

## 练习

1. 求 $B=\begin{bmatrix}1&2\\2&4\end{bmatrix}$ 的秩与零空间的一组基。
2. 若 $4\times 6$ 矩阵秩为 $3$，其零化度是多少？相容方程组的通解含几个自由参数？
3. $C=\begin{bmatrix}1&2\\2&4\\0&1\end{bmatrix}$ 是否列满秩？对任意 $b\in\mathbb R^3$，$Cx=b$ 是否总有解？
4. 实系数线性方程组能否恰好拥有两个不同解？请说明理由。

### 参考答案

1. 秩为 $1$；由 $x_1+2x_2=0$，零空间基为 $\{(-2,1)^T\}$。
2. 零化度 $6-3=3$；含 $3$ 个自由参数。
3. 是，两列线性无关故秩为 $2$；不是，列空间仅是 $\mathbb R^3$ 中的二维平面（须满足 $b_2=2b_1$）。
4. 不能。若有两不同解 $x_1\ne x_2$，则对任意实数 $t$，$x_1+t(x_2-x_1)$ 均为解，必有无穷多解。

**延伸阅读：** [MIT 线性方程组与四子空间](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/ax-b-and-the-four-subspaces/)、[Stanford 线代讲义 §§3.6–3.9](https://cs229.stanford.edu/section/cs229-linalg.pdf)。
