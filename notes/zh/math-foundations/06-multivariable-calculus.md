# 多变量微积分

[学习路径](README.md) · 上一章：[单变量微积分](05-single-variable-calculus.md) · 下一章：[矩阵分解与条件数](07-decompositions-and-conditioning.md) · [English](../../en/math-foundations/06-multivariable-calculus.md)

**前置：** 导数、内积与第 4 章正定性判别。**目标：** 从局部变化推导梯度、雅可比与 Hessian，并掌握深度学习高频使用的矩阵与 Softmax 求导捷径。

## 偏导数、梯度与方向导数

对多变量标量函数 $f:\mathbb R^n\to\mathbb R$，**偏导数** $\frac{\partial f}{\partial x_j}$ 只扰动第 $j$ 个坐标而固定其余坐标。把所有偏导收集成列向量即**梯度** $\nabla f(x)\in\mathbb R^n$，它打包了所有方向的一阶局部变化：

$$
f(x+\Delta)=f(x)+\nabla f(x)^T\Delta+o(\|\Delta\|_2).
$$

沿单位方向 $u$ 的**方向导数**为 $D_u f(x)=\nabla f(x)^Tu$。由 Cauchy–Schwarz 不等式，当梯度非零时，沿 $\nabla f/\|\nabla f\|_2$ 上升最快，沿 $-\nabla f/\|\nabla f\|_2$ 下降最快；且梯度垂直于光滑等高线的切线方向。

![梯度在非零点处垂直于等高线，负梯度指向局部下降最速方向。](../../figures/prerequisite-geometry.png)

## 雅可比矩阵与多元链式法则

向量函数 $g:\mathbb R^n\to\mathbb R^q$ 的**雅可比矩阵（Jacobian）**为 $q\times n$ 矩阵 $(J_g)_{ij}=\frac{\partial g_i}{\partial x_j}$。标量函数 $f$ 复合 $g(x)$ 时满足多元链式法则（反向传播的直接数学形式）：

$$
\boxed{\nabla_x(f\circ g)=J_g(x)^T\nabla f(g(x)).}
$$

**手算示例：** 设 $g(s,t)=(s^2+t,st)^T,\;f(u,v)=u^2+v^2$。在 $(1,2)$ 处，$g=(3,2)^T$，$J_g=\begin{bmatrix}2&1\\2&1\end{bmatrix}$，$\nabla f=(6,4)^T$，故 $\nabla_{s,t}(f\circ g)=J_g^T\nabla f=(20,10)^T$。

## Hessian 矩阵、曲率与驻点分类

**Hessian 矩阵**收集所有二阶偏导 $H_{ij}=\frac{\partial^2 f}{\partial x_i\partial x_j}$（对 $C^2$ 函数对称），给出二阶局部展开：

$$
f(x+\Delta)=f(x)+\nabla f(x)^T\Delta+\frac12\Delta^TH(x)\Delta+o(\|\Delta\|_2^2).
$$

在内部驻点 $\nabla f(x^*)=0$ 处：

| $H(x^*)$ 的定性 | 结论 |
| --- | --- |
| 正定（PD） | 严格局部极小值 |
| 负定（ND） | 严格局部极大值 |
| 不定（Indefinite） | 鞍点（Saddle point） |
| 含零特征值的半定矩阵 | 二阶检验无法判定（如 $x^4+y^4$ 与 $-x^4-y^4$） |

开凸域上的 $C^2$ 函数为**凸函数**当且仅当 Hessian **处处**半正定——此时任何驻点皆为全局极小值。

## 矩阵与深度学习高频求导捷径

对固定矩阵 $A,B$ 与向量 $x$：

$$
\nabla_x(c^Tx)=c,\qquad
\nabla_x(x^TBx)=(B+B^T)x,\qquad
\nabla_x\frac12\|Ax-b\|_2^2=A^T(Ax-b).
$$

### 深度学习矩阵与 Softmax 快捷公式
对权重矩阵 $W\in\mathbb R^{m\times n}$ 求标量损失梯度时，利用矩阵内积（迹技巧）$\langle A,B\rangle=\operatorname{tr}(A^TB)$ 并核对形状：

$$
\nabla_W\operatorname{tr}(A^TW)=A,\qquad
\text{若 } z=Wa+b\text{ 且 }\bar z=\nabla_z L,\text{ 则 }
\nabla_W L=\bar z a^T,\quad \nabla_a L=W^T\bar z.
$$

分类与大模型核心函数 **Log-Sum-Exp** $\operatorname{LSE}(z)=\log\sum_{j=1}^K e^{z_j}$ 光滑且凸，其梯度恰好是 Softmax：

$$
\nabla_z\log\!\left(\sum_{j=1}^K e^{z_j}\right)=\operatorname{softmax}(z),
\qquad
\nabla_z\bigl(-\log\operatorname{softmax}(z)_y\bigr)=\operatorname{softmax}(z)-e_y.
$$

## 进阶拓展：偏导存在不等于可微

某点各偏导存在并不自动保证一阶线性近似成立（反例：$h(x,y)=xy/\sqrt{x^2+y^2}$ 在原点偏导皆为零，但沿 $(t,t)$ 方向线性近似误差不趋于零）；偏导在邻域内**连续**才是可微的充分条件。

**CS229 联系：** 梯度提供更新方向，多元链式法则与矩阵求导直接驱动 [反向传播](../07-backpropagation-and-optimization.md)，Hessian 与凸性刻画损失地形。

## 练习

1. 求 $f(x,y)=x^2+xy+2y^2$ 在 $(1,-1)$ 处的梯度与 Hessian。
2. 求 $f(x,y)=x^2+3y^2$ 在 $(1,1)$ 处沿 $u=(1,-1)^T/\sqrt2$ 的方向导数。
3. 直接展开求导验证上文链式法则结果 $(20,10)^T$。
4. 某驻点处 Hessian 半正定，是否必为极小值？若开凸域上**处处**半正定呢？

### 参考答案

1. 梯度 $(1,-3)^T$；Hessian $\begin{bmatrix}2&1\\1&4\end{bmatrix}$。
2. $(2,6)^Tu=(2-6)/\sqrt2=-2\sqrt2$（负值表示沿 $u$ 方向函数初始下降）。
3. 偏导为 $4s(s^2+t)+2st^2$ 与 $2(s^2+t)+2s^2t$，代入 $(1,2)$ 得 $20$ 和 $10$。
4. 仅单点半正定不能保证（$-x^4-y^4$ 原点是极大值）；开凸域上处处半正定则函数凸，任意驻点必为全局极小。

**延伸阅读：** [MIT 18.02SC 多变量微积分](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/pages/2.-partial-derivatives/part-b-chain-rule-gradient-and-directional-derivatives/)、[Stanford 线代讲义 §4](https://cs229.stanford.edu/section/cs229-linalg.pdf)。
