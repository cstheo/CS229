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

## 特征值、特征向量与谱定理

非零向量 $v$ 满足 $Av=\lambda v$ 时称为**特征向量**（方向纹丝不动的天然骨架轴），$\lambda$ 是沿该轴的拉伸倍率，且沿该方向 $v^TAv=\lambda\|v\|_2^2$。在不同场景下它们扮演五大角色：(1) **几何**：变换的不变主轴与伸缩倍数；(2) **迭代 $A^kx$**：$|\lambda|>1$ 发散、$|\lambda|<1$ 收敛；(3) **协方差阵 $\Sigma$（PCA）**：数据伸展主轴与方差大小；(4) **Hessian 矩阵 $H$**：损失地形主曲率与学习率上限 $\alpha<2/\lambda_{\max}$；(5) **验算彩蛋**：$\sum\lambda_i=\operatorname{tr}(A)$，$\prod\lambda_i=\det(A)$。

### 谱定理 $A=Q\Lambda Q^T$ 是怎么来的，以及“正交旋转”到底在干什么？
把实对称矩阵的 $n$ 个标准正交特征向量排成正交矩阵 $Q=[q_1,\dots,q_n]$，对应特征值按**同一顺序**排成对角阵 $\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_n)$，则 $AQ=Q\Lambda$，利用 $Q^{-1}=Q^T$ 立得两种等价写法：

$$\boxed{A=Q\Lambda Q^T=\sum_{i=1}^n \lambda_i\,q_iq_i^T \qquad\Longleftrightarrow\qquad Q^TAQ=\Lambda.}$$

- **角色绑定：** 特征向量决定**往哪个角度转**（构成 $Q$ 的各列），特征值决定**转正后沿每根轴拉几倍**（构成 $\Lambda$ 的对角线）。
- **几何动作与列空间变化：** 右乘 $AQ$ 不改变列空间；左乘 $QA$ 把列空间整体刚体旋转；$Q^TAQ=\Lambda$ 先借 $Q^T$ 旋转坐标系对齐主轴，再独立拉伸 $\Lambda$，再由 $Q$ 旋回原坐标系！其中**所有 $\lambda_i\ne 0$ 的特征向量构成列空间 $\mathcal C(A)$ 的标准正交基**（对称阵秩 $=$ 非零特征值个数），**所有 $\lambda_j=0$ 的特征向量构成零空间 $\mathcal N(A)$ 的标准正交基**。
- **为何必须用“正交基 $Q$”而不是普通斜基 $P$（$A=P\Lambda P^{-1}$）来看二次型？**
  若用普通斜基 $P$ 代入二次型，得 $x^TP\Lambda P^{-1}x=(P^Tx)^T\Lambda(P^{-1}x)$——因 $P^T\ne P^{-1}$，左右向量不匹配，根本化不成纯平方和！**只有正交矩阵满足 $Q^{-1}=Q^T$ 且严格保长（$\|z\|_2=\|Q^Tx\|_2=\|x\|_2$）**，才能令 $z=Q^Tx$ 严丝合缝地得到：
  $$x^TAx = z^T\Lambda z = \sum_{i=1}^n \lambda_i z_i^2, \qquad \lambda_{\min}\|x\|_2^2 \le x^TAx \le \lambda_{\max}\|x\|_2^2\;\text{（Rayleigh 商界）}.$$
- **为何“实正交对角化 $\iff$ 实对称矩阵”？**
  - *反向 1 行秒证：* 若 $A=Q\Lambda Q^T$，取转置得 $A^T=Q\Lambda Q^T=A$，必对称！
  - *正向核心（不同特征值必垂直）：* 若 $A=A^T$ 且 $\lambda_1\ne\lambda_2$，算 $v_1^TAv_2$ 两次得 $\lambda_2(v_1^Tv_2)=\lambda_1(v_1^Tv_2)\implies v_1^Tv_2=0$！
  - *非对称反例：* $\begin{bmatrix}1&1\\0&2\end{bmatrix}$ 可普通对角化但特征向量夹 $45^\circ$ 不垂直；旋转阵 $\begin{bmatrix}0&-1\\1&0\end{bmatrix}$ 无实特征值（$\pm i$）；剪切阵 $\begin{bmatrix}1&1\\0&1\end{bmatrix}$ 特征向量不够数，连普通对角化都做不到。

### 行列式与不可逆的等价链，以及如何计算正交特征向量与特征值

- **为什么求特征值必须解 $\det(A-\lambda I)=0$？（行列式与不可逆的几何本质）**
  方阵的 $|\det(A)|$ 是线性变换 $x\mapsto Ax$ 的**体积缩放倍数**。当 $\det(A)=0$ 时，空间被彻底“拍扁降维”（信息永久丢失、无法唯一复原），以下 **6 件事完全等价**：
  $$A\text{ 不可逆}\iff \det(A)=0 \iff \operatorname{rank}(A)<n \iff \mathcal N(A)\ne\{0\} \iff \text{存在 }\lambda=0 \iff \text{消元出现零主元}.$$
  要求 $(A-\lambda I)v=0$ 存在**非零**特征向量 $v\ne 0$，就等价于让 $(A-\lambda I)$ 不可逆，即 $\det(A-\lambda I)=0$（否则两边左乘逆矩阵只能强迫 $v=0$）。
- **手算标准 3 步（小矩阵，以 $H=\begin{bmatrix}2&4\\4&2\end{bmatrix}$ 为例）：**
  1. 解 $\det(H-\lambda I)=(2-\lambda)^2-16=0$ 得 $\lambda_1=6,\;\lambda_2=-2$（$2\times 2$ 速算：$\lambda_1+\lambda_2=\operatorname{tr}(H)=4$，$\lambda_1\lambda_2=\det(H)=-12$）；
  2. 将各 $\lambda$ 代回齐次方程 $(H-\lambda I)v=0$ 求零空间，得 $v^{(1)}=(1,1)^T,\;v^{(2)}=(1,-1)^T$（实对称阵不同特征值的向量天生自动正交；若遇**重根特征值**，对其同特征空间的一组基用 Gram–Schmidt 正交化即可）；
  3. 各自除以模长单位化，拼成 $Q=\frac{1}{\sqrt 2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}$。
- **计算机底层算法（大矩阵绝不解高次多项式！）：** 5 次以上多项式无求根公式且系数数值极不稳定。`np.linalg.eigh` / PyTorch 底层通过正交反射化三对角 + **对称 QR 迭代**（$A_k=Q_kR_k\to A_{k+1}=R_kQ_k$，保持特征值不变）算全谱；若只需最大特征值 $\lambda_{\max}$（如大模型 Hessian 曲率监测），直接用 **$O(d)$ 显存的幂迭代** $v_{k+1}=Av_k/\|Av_k\|_2$。

由此严格证明特征值判据：

| 性质 | 特征值条件 | 二次型符号 |
| --- | --- | --- |
| 正定（PD） | 全部 $\lambda_i>0$ | 任意非零方向恒正 |
| 半正定（PSD） | 全部 $\lambda_i\ge 0$ | 永不为负（允许零能量方向） |
| 负定 / 半负定 | 全部 $\lambda_i<0$ / $\le 0$ | 恒负 / 永不为正 |
| 不定（Indefinite） | 至少一正一负 | 正负方向皆存在 |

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


**延伸阅读：** [MIT 对称阵与正定性](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/symmetric-matrices-and-positive-definiteness/)、[Stanford 线代讲义 §§3.11–3.13](https://cs229.stanford.edu/section/cs229-linalg.pdf)。
