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

## 用高斯消元计算秩与求解（为什么只做行变换？）

**为什么高斯消元只在“行”之间算，不在“列”之间算？**
- **每一行 = 一条完整等式约束：** 初等行变换（换行 $R_i\leftrightarrow R_j$、非零数乘 $R_i\leftarrow cR_i$、倍加消元 $R_i\leftarrow R_i+cR_j$）等价于两边**左乘**可逆阵 $E$（$Ax=b\iff EAx=Eb$），未知数 $x$ 的含义纹丝不动，因此**严格保持解集、零空间与列依赖关系不变**（但会改变列空间本身）。
- **每一列 = 某个未知数 $x_j$ 的系数列：** 列变换等价于**右乘**可逆阵 $C$（$Ax=(AC)(C^{-1}x)$），虽然保持列空间不变，却会篡改未知数名字与解集！因此解方程**必须只做行变换**。

**两阶段逐帧演示：** 设 $A=\begin{bmatrix}1&2&3\\2&4&6\\1&1&2\end{bmatrix}$ 与 $b=\begin{bmatrix}1\\2\\0\end{bmatrix}$，拼成增广矩阵 $[A\mid b]$：

1. **阶段 1（向下消元 → 阶梯形 REF）：** 锁定第 1 列主元 `1`，做 $R_2\leftarrow R_2-2R_1$、$R_3\leftarrow R_3-R_1$，再换行 $R_2\leftrightarrow R_3$ 把非零元 `-1` 提到第 2 主元位：
$$
\left[\begin{array}{ccc|c}1&2&3&1\\2&4&6&2\\1&1&2&0\end{array}\right]
\;\longrightarrow\;
\left[\begin{array}{ccc|c}\mathbf{1}&2&3&1\\0&0&0&0\\0&-1&-1&-1\end{array}\right]
\;\xrightarrow{R_2\leftrightarrow R_3}\;
\left[\begin{array}{ccc|c}\mathbf{1}&2&3&1\\0&\mathbf{-1}&-1&-1\\0&0&0&0\end{array}\right].
$$
2. **阶段 2（主元归一 + 向上消元 → 行最简形 RREF）：** 做 $R_2\leftarrow -R_2$，再做 $R_1\leftarrow R_1-2R_2$ 把第 2 主元上方消零：
$$
\operatorname{rref}[A\mid b]=\left[\begin{array}{ccc|c}\mathbf{1}&0&1&-1\\0&\mathbf{1}&1&1\\0&0&0&0\end{array}\right].
$$

从最终 RREF 可一秒读出四样信息：(1) 最后一行 `0=0` 无矛盾（有解；若出现 `[0 0 0 | 非零]` 则立刻无解）；(2) 有 2 个主元，故 $\operatorname{rank}(A)=2$，**回原矩阵 $A$** 取第 1、2 主元列得 $\mathcal C(A)$ 的基；(3) 令自由变量 $x_3=0$ 得特解 $x_p=(-1,1,0)^T$；(4) 齐次部分 $x_1+x_3=0,\;x_2+x_3=0$ 得零空间 $z=t(-1,-1,1)^T$。*(工程上阶段 1 即 $PA=LU$ 分解，搭配部分选主元防止浮点误差放大。)*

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

只要存在特解 $x_p$，全体通解即为 $x=x_p+z$（$z\in\mathcal N(A)$）。

### 通解 $x = x_p + tz$ 的两幅 3D 几何画面
以上例通解 $x=(-1,1,0)^T + t(-1,-1,1)^T$ 为例：
- **列/映射视角（平行投影光束）：** $x_p=(-1,1,0)^T$ 是目标 $b$ 只用列空间基 $\{a_1,a_2\}$ 拼出的唯一坐标；零空间基 $z=(-1,-1,1)^T$ 揭示了列冗余配方 $a_3=a_1+a_2$。矩阵 $A$ 把整个 3D 输入空间切成无数根平行于 $\mathcal N(A)$ 的直线，每根平行线（**仿射子空间** $x_p+\mathcal N(A)$，不过原点，锚点 $x_p$ 可任取线上一点）都被 $A$ 压扁到 2D 列空间上的同一点 $b$！
- **行/方程视角（两平面相交平移）：** 第 2 行 $=2\times$ 第 1 行（重合平面），与第 3 行平面交出一条直线；齐次 $Ax=0$ 是过原点的交线 $\mathcal N(A)$，恢复 $b\ne 0$ 相当于把平面平行推出一段距离，交线随之整体平移成 $x_p+\mathcal N(A)$。

## 进阶拓展：四个基本子空间与 $A=CR$ 瓶颈证明

设 $A\in\mathbb R^{m\times n}$ 的秩为 $r$，矩阵把**输入世界 $\mathbb R^n$** 与**输出世界 $\mathbb R^m$** 各正交劈成两半：

| 所在世界 | 空间 | 维数 | 核心含义与正交关系 |
| --- | --- | --- | --- |
| 输入 $\mathbb R^n$ | **行空间 $\mathcal C(A^T)$** | $r$ | $A$ 的行竖起即 $A^T$ 的列（$\{A^Ty\}$），是**有效输入区**；反向传播 $\bar a=W^T\bar z$ 永远落在此空间 |
| 输入 $\mathbb R^n$ | **零空间 $\mathcal N(A)$** | $n-r$ | 盲区/冗余参数方向；因 $Ax=0$ 即 $x$ 与每行点积为 $0$，**严格满足 $\mathcal C(A^T)\perp\mathcal N(A)$** |
| 输出 $\mathbb R^m$ | **列空间 $\mathcal C(A)$** | $r$ | 可达输出区 $\{Ax\}$；**$A$ 在行空间 $\leftrightarrow$ 列空间之间是严格一一对应（可逆双射）** |
| 输出 $\mathbb R^m$ | **左零空间 $\mathcal N(A^T)$** | $m-r$ | 方程矛盾来源与最小二乘残差区（$A^Te=0$）；**严格满足 $\mathcal C(A)\perp\mathcal N(A^T)$** |

- **重要纠偏：** **行空间与列空间并不垂直！** 它们通常根本不在同一个维度的房间（$\mathbb R^n$ vs. $\mathbb R^m$）；真正垂直的是各自房间里的正交补对：$\mathcal C(A^T)\perp\mathcal N(A)$ 与 $\mathcal C(A)\perp\mathcal N(A^T)$。
- **为何行秩恒等于列秩（$A=CR$ 信息瓶颈证明）：** 取列空间 $r$ 个基列排成 $C\in\mathbb R^{m\times r}$，则 $A$ 的每列都是 $C$ 的线性组合，故 $A=CR$（$R\in\mathbb R^{r\times n}$）。换按行看，$A$ 的每一行都是 $R$ 那 $r$ 个行的线性组合 $\implies$ 行空间维数 $\le r$；对 $A^T$ 同理得反向不等式，故两者必相等！物理上，行空间与列空间共享同一个宽度为 $r$ 的信息瓶颈通道（例如 $A=\begin{bmatrix}1\\2\end{bmatrix}\begin{bmatrix}1&2&3\end{bmatrix}$ 中间只传递 $1$ 个标量）。

**CS229 联系：** 重复或高度共线的特征列会制造非平凡零空间，导致即便训练样本极多，最小二乘权重也无法唯一确定。


**延伸阅读：** [MIT 线性方程组与四子空间](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/ax-b-and-the-four-subspaces/)、[Stanford 线代讲义 §§3.6–3.9](https://cs229.stanford.edu/section/cs229-linalg.pdf)。
