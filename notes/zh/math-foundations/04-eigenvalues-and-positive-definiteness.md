# 特征值与正定性

[学习路径](README.md) · 上一章：[正交性与最小二乘](03-orthogonality-and-least-squares.md) · 下一章：[单变量微积分](05-single-variable-calculus.md) · [English](../../en/math-foundations/04-eigenvalues-and-positive-definiteness.md)

**前置：** 矩阵乘法、秩、内积与正交性。**目标：** 透彻理解“正定”的精确定义、为何它比“可逆”更强，以及如何判别。

## 对称性是前提

本章讨论的正定与半正定矩阵默认均为**实对称矩阵**（$A=A^T$）。切勿把“矩阵所有元素大于零”与“正定”混为一谈——二者完全不同。

## 二次型在度量什么

**二次型**把向量映射为标量能量 $q(x)=x^TAx$。对 $2\times 2$ 对称阵 $A=\begin{bmatrix}a&b\\b&c\end{bmatrix}$ 与 $x=(s,t)^T$，有 $q(s,t)=as^2+2bst+ct^2$。

- **正定（PD / SPD）：**
$$
\boxed{x^TAx>0\quad\text{对所有 }x\ne 0\text{ 成立}.}
$$
- **半正定（PSD）：**
$$
\boxed{x^TAx\ge 0\quad\text{对所有 }x\text{ 成立}.}
$$

关键字是**“对所有”**——只检验几个方向远远不够。

### 三个典型例子
- $A=\begin{bmatrix}2&1\\1&2\end{bmatrix}$：$q=(s+t)^2+s^2+t^2>0$（$x\ne 0$）→ **正定（碗形）**。
- $B=\begin{bmatrix}1&1\\1&1\end{bmatrix}$：$q=(s+t)^2\ge 0$，但非零方向 $(1,-1)^T$ 能量为零 → **半正定（带平坦谷底）**。
- $C=\begin{bmatrix}1&2\\2&1\end{bmatrix}$：全正元素且可逆（$\det C=-3$），但 $q(1,1)=6,\;q(1,-1)=-2$ → **不定（鞍面）**。可见可逆绝不推出正定！

![正定二次型呈碗状；奇异半正定呈平坦峡谷；不定二次型呈鞍面。](../../figures/quadratic-forms.png)

## 特征值与谱定理

非零向量 $v$ 满足 $Av=\lambda v$ 时称为**特征向量**，沿该方向 $v^TAv=\lambda\|v\|_2^2$。**谱定理（Spectral Theorem）**指出每个实对称矩阵都可正交对角化：

$$
A=Q\Lambda Q^T,\qquad Q^TQ=I.
$$

作正交换元 $z=Q^Tx$，立即得 $x^TAx=\sum_i\lambda_i z_i^2$，从而严格证明特征值判据：

| 性质 | 特征值条件 | 二次型符号 |
| --- | --- | --- |
| 正定（PD） | 全部 $\lambda_i>0$ | 任意非零方向恒正 |
| 半正定（PSD） | 全部 $\lambda_i\ge 0$ | 永不为负（允许零能量方向） |
| 负定 / 半负定 | 全部 $\lambda_i<0$ / $\le 0$ | 恒负 / 永不为正 |
| 不定（Indefinite） | 至少一正一负 | 正负方向皆存在 |

## $2\times 2$ 对称阵的充要判别法

配方法立证 $A=\begin{bmatrix}a&b\\b&c\end{bmatrix}$ 为正定当且仅当：

$$
\boxed{a>0\quad\text{且}\quad ac-b^2>0.}
$$

半正定判据则为 $a\ge 0,\;c\ge 0,\;ac-b^2\ge 0$。高维正定推广为 **Sylvester 判据**（所有顺序主子式 $>0$；注意半正定需检查**全部**主子式 $\ge 0$，仅看顺序主子式不够）。

## 为何 Gram 矩阵 $M^TM$ 恒为半正定

对任意实矩阵 $M$ 与向量 $x$：

$$
x^TM^TMx=\|Mx\|_2^2\ge 0.
$$

因此 $M^TM$ 恒为半正定；且它严格正定当且仅当 $Mx=0\Rightarrow x=0$，即架起秩与正定性的核心桥梁：

$$
\boxed{M^TM\text{ 正定}\iff \mathcal N(M)=\{0\}\iff \operatorname{rank}(M)=n.}
$$

## 进阶拓展：Cholesky 分解与 $\lambda I$ 正则化

- 每个 SPD 矩阵均有 **Cholesky 分解** $A=LL^T$（$L$ 下三角且对角元为正），于是 $x^TAx=\|L^Tx\|_2^2$。
- 若 $A$ 仅半正定，加上 $\lambda I$（$\lambda>0$）会把所有特征值抬高 $\lambda$，使 $A+\lambda I$ 严格正定并消除零曲率平坦方向（正是 Ridge / $\ell_2$ 正则化的代数本质）。

**CS229 联系：** 最小二乘 Hessian 为 Gram 矩阵 $\frac1m X^TX$；高斯分布协方差矩阵 $\Sigma$ 与核方法 Gram 矩阵 $K$ 均要求半正定/正定。

## 练习

1. 判定 $\operatorname{diag}(2,0)$、$\operatorname{diag}(2,-1)$ 与 $-I$ 的定性。
2. 实数 $t$ 取何值时 $\begin{bmatrix}1&t\\t&1\end{bmatrix}$ 正定？何时半正定？
3. $\begin{bmatrix}2&0\\0&-3\end{bmatrix}$ 可逆吗？正定吗？为何两问答案不同？
4. 设 $M=\begin{bmatrix}1&1\\2&2\end{bmatrix}$，$M^TM$ 是正定还是仅半正定？写出一个零能量方向。

### 参考答案

1. 依次为：半正定（非正定）、不定、负定。
2. 特征值为 $1\pm t$：$|t|<1$ 时正定，$|t|\le 1$ 时半正定。
3. 可逆（行列式 $-6\ne 0$），但不正定（沿 $(0,1)^T$ 二次型为 $-3$）；可逆关乎是否丢信息，正定关乎能量符号。
4. $M^TM=\begin{bmatrix}5&5\\5&5\end{bmatrix}$ 仅半正定；$(1,-1)^T\in\mathcal N(M)$ 为零能量方向。

**延伸阅读：** [MIT 对称阵与正定性](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/symmetric-matrices-and-positive-definiteness/)、[Stanford 线代讲义 §§3.11–3.13](https://cs229.stanford.edu/section/cs229-linalg.pdf)。
