# 向量、空间与矩阵

[学习路径](README.md) · 下一章：[线性方程组与秩](02-linear-systems-and-rank.md) · [English](../../en/math-foundations/01-vectors-spaces-and-matrices.md)

**目标：** 先真正看懂对象本身，再动手计算。向量是有序数组，矩阵则是向量空间之间的线性变换。

## 从标量到向量

**标量**是单个实数；向量 $v\in\mathbb R^n$ 包含 $n$ 个实数坐标。本系列默认所有向量写成**列向量**：

$$
v=\begin{bmatrix}2\\1\end{bmatrix}\in\mathbb R^2.
$$

几何上，$v$ 代表位移（水平向右 2 单位、竖直向上 1 单位）；在实际应用中，它的坐标可代表多个特征测量值，代数运算完全一致。向量加法合成位移，数乘缩放长度或反向：

$$
\begin{bmatrix}2\\1\end{bmatrix}+\begin{bmatrix}-1\\3\end{bmatrix}
=\begin{bmatrix}1\\4\end{bmatrix},\qquad
2\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}4\\2\end{bmatrix}.
$$

仅同维向量才能相加；全零坐标构成**零向量**。

## 线性组合与张成空间（Span）

**线性组合**指加权和 $c_1v_1+\cdots+c_kv_k$（系数可取任意实数，含零与负数）。这些向量能生成的所有线性组合的集合称为它们的**张成空间（Span）**——形象理解就像用这几根方向向量作为骨架，靠任意拉伸、反向与相加所能“撑开/触达”的全部点集。

- **术语辨析（别与“张量”混淆）：** **张成（Span）**是“撑开的可达空间”，而深度学习里的**张量（Tensor）**是“多维数组”（如 0D 标量、1D 向量、2D 矩阵、3D 批序列），二者毫无关系。

对 $v=(1,2)^T$，其张成空间是过原点的直线；加入 $w=(2,4)^T$ 不会扩大该空间，因为 $w=2v$。相反，$e_1=(1,0)^T$ 与 $e_2=(0,1)^T$ 张成整个二维平面：

$$
\begin{bmatrix}a\\b\end{bmatrix}=ae_1+be_2.
$$

**核心直觉：只有当已有向量无法合成某个新向量时，这个新向量才真正贡献了新方向。**

## 线性无关、基与维数

向量组 $v_1,\ldots,v_k$ 称为**线性无关**，当且仅当：

$$
c_1v_1+\cdots+c_kv_k=0
\quad\Longrightarrow\quad c_1=\cdots=c_k=0.
$$

若存在非零系数使组合为零（如 $2v-w=0$），说明存在冗余关系，向量组线性相关。

**基（Basis）**同时满足“能张成整个空间”与“线性无关”，不多不少恰好提供所有方向。**维数（Dimension）**是基中向量的个数，而非用来写坐标的数字个数——例如直线 $\{(t,2t):t\in\mathbb R\}$ 虽嵌入在 $\mathbb R^2$ 中，但维数为 $1$，基为 $\{(1,2)^T\}$。

## 什么是向量子空间（以及为什么 ML 处处离不开它）

$\mathbb R^n$ 的子集 $S$ 是**子空间**，当且仅当它像一个“自洽的小世界”，同时满足三条：(1) **包含零向量 $0$**（几何上必过原点）；(2) **对加法封闭**（$u,v\in S\Rightarrow u+v\in S$）；(3) **对数乘封闭**（$u\in S,c\in\mathbb R\Rightarrow cu\in S$）。

- 直线 $y=2x$ 是子空间；平行直线 $y=2x+1$ 不含原点且 $(0,1)+(0,1)=(0,2)$ 掉出直线，不是子空间；第一象限 $x\ge 0,y\ge 0$ 乘以 $-1$ 会跑到第三象限，也不是子空间。
- **为什么机器学习处处强调子空间？** 任意矩阵 $A$ 的所有可达输出（**列空间 $\mathcal C(A)$**）与盲区输入（**零空间 $\mathcal N(A)$**）天然都是子空间；同时只有集合**过原点且封闭**，纯线性投影矩阵 $P$（必满足 $P\cdot 0=0$）与勾股定理才能合法使用——这正是 **PCA 降维第一步必须先减均值（把数据搬回原点）**的根本原因！

## 矩阵即线性变换与列空间直觉

对 $A\in\mathbb R^{m\times n}$，映射 $x\mapsto Ax$ 将 $n$ 维输入变为 $m$ 维输出。设 $a_j$ 为 $A$ 的第 $j$ 列：

$$
Ax=x_1a_1+\cdots+x_na_n.
$$

由此可见矩阵各列的几何含义：$Ae_j=a_j$，第 $j$ 列就是第 $j$ 个标准基方向变换后的落点。把所有列向量张成的空间 $\mathcal C(A)=\operatorname{span}(a_1,\dots,a_n)=\{Ax:x\in\mathbb R^n\}$ 称为**列空间**——它代表矩阵 $A$ 作为变换所能输出的一切结果（模型表达的天花板）。

- **直觉辨析（特征数 vs. 复杂度）：** 增加冗余特征不会提高列空间维数，反而制造零空间；增加**独立**特征会提高列空间维数（秩），使训练集**更容易**拟合（甚至零误差过拟合），但会推高求解复杂度 $O(mp^2+p^3)$、数值条件数与泛化方差。因此**秩本质上度量矩阵内在的独立信息复杂度**（这正是 LoRA 低秩更新与 MLA 低秩 KV 压缩的几何基础）。

$$
A=\begin{bmatrix}1&2\\0&1\end{bmatrix},\qquad
A\begin{bmatrix}3\\1\end{bmatrix}
=3\begin{bmatrix}1\\0\end{bmatrix}+\begin{bmatrix}2\\1\end{bmatrix}
=\begin{bmatrix}5\\1\end{bmatrix}.
$$

因满足 $A(x+y)=Ax+Ay$ 与 $A(cx)=cAx$，该映射是**线性的**；加上非零偏置 $Ax+b$（$b\ne 0$）则称为**仿射变换（Affine）**。

## 矩阵乘法与转置

若 $A$ 为 $m\times n$、$B$ 为 $n\times p$，则 $AB$ 为 $m\times p$，含义是**先施加 $B$、再施加 $A$**。调换顺序通常会改变结果甚至无法相乘。转置交换行列 $(A^T)_{ij}=A_{ji}$，并满足：

$$
(AB)^T=B^TA^T,\qquad (Ax)^Ty=x^TA^Ty.
$$

单位矩阵 $I$ 保持任意向量不变；方阵存在逆矩阵 $A^{-1}$ 当且仅当变换可唯一还原（第 2 章详解）。

## 进阶拓展：外积、Hadamard 积与批处理张量

除普通矩阵乘法外，深度学习高频使用三类数组运算：

- **外积（Outer Product）** $uv^T\in\mathbb R^{m\times n}$（$u\in\mathbb R^m,v\in\mathbb R^n$）：秩至多为 $1$；反向传播中的权重梯度 $\bar z a^T$ 与 LoRA 低秩更新 $BA=\sum_{k=1}^r b_k a_k^T$ 全是外积之和。
- **Hadamard（逐元素）积** $(u\odot v)_i=u_i v_i$：广泛用于激活反向传播（$\bar a\odot\sigma'(z)$）与 SwiGLU 门控。
- **张量与批处理：** 真实 ML/LLM 负载将样本与序列位置堆叠为高阶张量如 $H\in\mathbb R^{B\times T\times d}$（批次 $\times$ 序列长度 $\times$ 隐藏维），在尾维上并行执行矩阵乘。


**延伸阅读：** [MIT 线性无关、基与维数](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/ax-b-and-the-four-subspaces/independence-basis-and-dimension/)、[Stanford 线代讲义 §§1–3.6](https://cs229.stanford.edu/section/cs229-linalg.pdf)。
