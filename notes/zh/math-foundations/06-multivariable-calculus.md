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

## Hessian 矩阵、曲率、谱定理与驻点分类

**维度阶梯（切勿混淆主语）：** 对**标量**函数 $f(\theta):\mathbb R^d\to\mathbb R$ 求 1 阶导得到 $d$ 维**梯度向量** $\nabla_\theta f$；再对参数向量 $\theta$ 求 2 阶导，算出的**结果**是一个 $d\times d$ **Hessian 方阵** $H_{ij}=\frac{\partial^2 f}{\partial \theta_i\partial \theta_j}$（即梯度的雅可比，满足 $d(\nabla f)=H\,d\theta$）。对 $C^2$ 光滑函数，混合偏导与顺序无关，故 **$H$ 天生实对称**，给出二阶局部展开：

$$
f(x+\Delta)=f(x)+\nabla f(x)^T\Delta+\frac12\Delta^TH(x)\Delta+o(\|\Delta\|_2^2).
$$

- **每个格子的含义与反例：** 主对角线 $H_{ii}$ 度量沿第 $i$ 坐标轴单独移动的弯曲陡峭度；非对角线 $H_{ij}$ 度量参数 $i,j$ 间的**耦合与歪斜**。例如 $f(\theta_1,\theta_2)=\theta_1^2+3\theta_1\theta_2+2\theta_2^2$ 的 $H=\begin{bmatrix}2&3\\3&4\end{bmatrix}$ 对角线全正，但 $\det H=8-9=-1<0$，非对角耦合将其拧成了**鞍点**（如 $f(3,-2)=-1<0$）。
- **谱定理 $\leftrightarrow$ Hessian 桥梁：** 因 $H$ 实对称，由第 4 章谱定理存在正交旋转 $H=Q\Lambda Q^T$。令新坐标 $z=Q^T\Delta$，耦合二次型瞬间解耦为 $n$ 条独立 1 维抛物线 $\frac12\Delta^TH\Delta=\frac12\sum_i\lambda_i z_i^2$——特征向量 $q_i$ 是主弯曲轴，特征值 $\lambda_i$ 是真实主曲率！由此在二次优化里直接推出：
  - 梯度下降沿特征轴解耦为 $z_{i,t+1}=(1-\eta\lambda_i)z_{i,t}$，导出稳定步长红线 **$\eta<2/\lambda_{\max}$**；
  - 牛顿法 $H^{-1}=Q\Lambda^{-1}Q^T$ 在各主轴上精准除以各自曲率 $\lambda_i$，实现二次碗 1 步归零。

在内部驻点 $\nabla f(x^*)=0$ 处：

| $H(x^*)$ 的定性 | 结论 |
| --- | --- |
| 正定（PD） | 严格局部极小值 |
| 负定（ND） | 严格局部极大值 |
| 不定（Indefinite） | 鞍点（Saddle point） |
| 含零特征值的半定矩阵 | 二阶检验无法判定（如 $x^4+y^4$ 与 $-x^4-y^4$） |

开凸域上的 $C^2$ 函数为**全局凸函数（Convex）**当且仅当 Hessian **处处**半正定（$H(\theta)\succeq 0$）——此时整个参数空间是一个无坑洼的“大碗”，任何驻点皆为全局极小值。*(中英文术语避坑：国际与 ML 界把开口向上 U 形山谷 $f''\ge 0$ 称为 **Convex 凸**，开口向下山洞 $f''\le 0$ 称为 **Con-CAVE 凹**。)*

- **Hessian 在 ML vs. DL/LLM 中的实战应用：**
  - **传统 ML（低维可算 $H^{-1}$）：** 逻辑回归牛顿法 / IRLS（二阶快速收敛）、GLM 凸性证明、Laplace 近似后验协方差 $H^{-1}$；
  - **深度学习 / LLM（$d\sim 10^{10}$ 存不下完整 $H$）：** Adam（对角曲率近似）、Shampoo/K-FAC/Muon（Kronecker 结构化二阶近似）、**GPTQ / SparseGPT 大模型 4-bit 量化与剪枝**（利用可存的单层 $H_{\text{layer}}=2X^TX$ 补偿误差 $\Delta L\approx\frac12\Delta w^TH\Delta w$）、SAM（平坦极小值泛化）、Edge of Stability（监测 $\lambda_{\max}\approx 2/\eta$）与数据归因 Influence Functions；工程上借 **HVP（Pearlmutter Trick）** $Hv=\nabla_w(\nabla_w L^Tv)$ 以 $O(d)$ 显存直接计算矩阵-向量积。

## 矩阵求导：布局约定、微分与迹技巧

### 1. 术语与分子 / 分母布局

“**$A$ 对 $B$ 求导**”（$\frac{\partial A}{\partial B}$ 或 $\nabla_B A$）中，分子 $A$ 是**因变量（输出）**，分母 $B$ 是**自变量（输入）**。注意：**标量函数**指的是**输出**为单个实数（哪怕输入是百万参数的矩阵 $W$，如神经网络损失函数 $L(W)$）。

当分子或分母是向量/矩阵时，按谁的形状排版结果分为两种互为转置的布局：
- **分子布局（Numerator Layout）**：**保分子形状，转分母形状**；
- **分母布局（Denominator Layout）**：**保分母形状，转分子形状**。

下表以默认列向量 $x\in\mathbb R^n,\; y\in\mathbb R^m$、标量 $f,t\in\mathbb R$、矩阵 $W,Y\in\mathbb R^{p\times q}$ 为例（若把输入/输出显式改为行向量 $x^T,y^T$，结果形状同步整体转置）：

| 求导类型 | 记号 | 分子布局（保分子、转分母） | 分母布局（保分母、转分子） |
| :--- | :---: | :---: | :---: |
| 标量对向量 | $\frac{\partial f}{\partial x}$ | $1\times n$ 行向量 | $n\times 1$ 列向量（$\nabla_x f$） |
| 向量对标量 | $\frac{\partial y}{\partial t}$ | $m\times 1$ 列向量 | $1\times m$ 行向量 |
| 向量对向量 | $\frac{\partial y}{\partial x}$ | $m\times n$ 雅可比 $J$ | $n\times m$ 矩阵 $J^T$ |
| 标量对矩阵 | $\frac{\partial f}{\partial W}$ | $q\times p$（同 $W^T$） | $p\times q$（同 $W$，$\nabla_W f$） |
| 矩阵对标量 | $\frac{\partial Y}{\partial t}$ | $p\times q$（同 $Y$） | $q\times p$（同 $Y^T$） |
| 矩阵对矩阵 | $\frac{\partial Y}{\partial X}$ | 4 阶张量 / 拉直为 $(mn)\times(pq)$ | 4 阶张量 / 拉直为 $(pq)\times(mn)$ |

**机器学习的实用混合约定：** ML / CS229 / PyTorch 对**标量对向量或矩阵**一律用**分母布局**（$\nabla_x f,\nabla_W f$ 与参数严格同形，才能直接执行 $W\leftarrow W-\eta\nabla_W L$），对**向量对向量**用**分子布局**（$J_g\in\mathbb R^{q\times n}$ 使 $dg=J_g\,dx$ 最自然）——这正是多元链式法则 $\nabla_x(f\circ g)=J_g^T\nabla f$ 出现转置的原因。遇到“矩阵对矩阵”时，深度学习绝不显式构造 4 阶张量（显存会爆炸），而是直接沿标量损失 $L$ 做**微分接力（VJP）**。

### 2. 万能方法：微分 + 迹技巧

对任意矩阵 $W\in\mathbb R^{m\times n}$，其微小增量 $dW$ **永远与 $W$ 同形**（不涉及布局选择）。标量函数 $f(W)$ 的全微分为：

$$
df=\sum_{i=1}^m\sum_{j=1}^n\frac{\partial f}{\partial W_{ij}}\,dW_{ij}=\langle \nabla_W f,\,dW\rangle_F=\operatorname{tr}\!\bigl((\nabla_W f)^T dW\bigr).
$$

其中方阵的**迹** $\operatorname{tr}(M)=\sum_i M_{ii}$ 等于主对角线元素之和，$\operatorname{tr}(G^T dW)$ 正是“两个同形矩阵对应元素相乘再求和”的矩阵内积打包写法。因为各微调量 $dW_{ij}$ 相互独立，只要把 $df$ 整理成标准型：

$$
\boxed{df=\operatorname{tr}(M\,dW)\quad\Longrightarrow\quad \nabla_W f=M^T\text{（分母布局）},\qquad \frac{\partial f}{\partial W}=M\text{（分子布局）}.}
$$

> **核心洞见：** 前面所有微分与迹的变形完全**与布局无关**；布局只在最后一步决定是否把 $dW$ 左侧的系数矩阵 $M$ 转置。

**必备微分与迹规则：**
- **微分**：$d(XY)=(dX)Y+X(dY)$（不可交换顺序）；$d(X^T)=(dX)^T$；$d(\operatorname{tr}(X))=\operatorname{tr}(dX)$；$d\sigma(Z)=\sigma'(Z)\odot dZ$；进阶：$d(X^{-1})=-X^{-1}(dX)X^{-1}$，$d(\log|X|)=\operatorname{tr}(X^{-1}dX)$。
- **迹的 4 大搬运性质**：
  1. **标量恒等于自身的迹**：标量可视为 $1\times 1$ 方阵，故 $c=\operatorname{tr}(c)$（可无痛给标量 $df$ 套上 $\operatorname{tr}$）；
  2. **线性性**：$\operatorname{tr}(A+B)=\operatorname{tr}(A)+\operatorname{tr}(B)$；
  3. **转置不变性**：$\operatorname{tr}(A^T)=\operatorname{tr}(A)$（主对角线不动，专门用来消灭 $(dW)^T$）；
  4. **循环移位不变性**：$\operatorname{tr}(AB)=\operatorname{tr}(BA)$、$\operatorname{tr}(ABC)=\operatorname{tr}(CAB)$（**注意**：$A\in\mathbb R^{m\times n},B\in\mathbb R^{n\times m}$ 时，$AB$ 是 $m\times m$ 而 $BA$ 是 $n\times n$，括号内矩阵尺寸变化但标量迹值严格相等；只能循环轮换，不可随意两两交换）。此外，逐元素乘满足 $\operatorname{tr}\!\bigl(A^T(B\odot C)\bigr)=\operatorname{tr}\!\bigl((A\odot B)^T C\bigr)$。

**5 步流水线 + 形状校验：** ① 用迹改写范数（$\|M\|_F^2=\operatorname{tr}(M^TM)$） → ② 求 $df$ → ③ 给标量套 $\operatorname{tr}$ 并拆加号 → ④ 用转置消 $(dW)^T$、用循环移位把 $dW$ 移至最右，合并成 $\operatorname{tr}(M\,dW)$ → ⑤ 读出 $\nabla_W f=M^T$ 并核对结果是否与 $W$ 同形。

### 3. 经典矩阵求导与深度学习实战

**基础向量公式（对固定矩阵 $A,B$ 与列向量 $x$）：**

$$
\nabla_x(c^Tx)=c,\qquad
\nabla_x(x^TBx)=(B+B^T)x,\qquad
\nabla_x\frac12\|Ax-b\|_2^2=A^T(Ax-b).
$$

**示例 1（数字验算双线型）：** 设 $f(W)=a^TWb$，则 $df=a^T(dW)b=\operatorname{tr}(a^T(dW)b)=\operatorname{tr}(ba^T dW)\Rightarrow \nabla_W f=(ba^T)^T=ab^T$。代入 $a=(1,2)^T,b=(3,4)^T$，展开得 $f=3w_{11}+4w_{12}+6w_{21}+8w_{22}$，逐格偏导为 $\begin{bmatrix}3&4\\6&8\end{bmatrix}$，与 $ab^T$ 完全一致（而不转置的 $M=ba^T=\begin{bmatrix}3&6\\4&8\end{bmatrix}$ 恰为分子布局）。

**示例 2（含 $W$ 与 $W^T$ 的二次迹）：** 设 $f(W)=\operatorname{tr}(AWBW^T)$（$W\in\mathbb R^{m\times n},A\in\mathbb R^{m\times m},B\in\mathbb R^{n\times n}$）：

$$
\begin{aligned}
df &= \operatorname{tr}\!\bigl(A(dW)BW^T\bigr)+\operatorname{tr}\!\bigl(AWB(dW)^T\bigr) \\
   &= \operatorname{tr}\!\bigl(BW^TA\,dW\bigr)+\operatorname{tr}\!\bigl((dW)B^TW^TA^T\bigr) \\
   &= \operatorname{tr}\!\bigl((BW^TA+B^TW^TA^T)\,dW\bigr)
\quad\Longrightarrow\quad
\nabla_W f=A^TWB^T+AWB.
\end{aligned}
$$

**示例 3（多输出最小二乘）：** 设 $L(W)=\frac12\|XW-Y\|_F^2=\frac12\operatorname{tr}(R^TR)$（$R=XW-Y$）。由 $\operatorname{tr}((dR)^TR)=\operatorname{tr}(R^TdR)$ 得 $dL=\operatorname{tr}(R^TdR)=\operatorname{tr}(R^TX\,dW)\Rightarrow \nabla_W L=X^T(XW-Y)$。

**示例 4（深度学习反向传播“微分接力”与 Softmax）：**
对 Batch 线性层 $Y=XW+\mathbf 1_B b^T$（$X\in\mathbb R^{B\times d_{\text{in}}},\;W\in\mathbb R^{d_{\text{in}}\times d_{\text{out}}}$）与上游标量损失梯度 $\bar Y=\nabla_Y L$（满足 $dL=\operatorname{tr}(\bar Y^TdY)$），代入 $dY=(dX)W+X(dW)+\mathbf 1_B(db)^T$ 立得：

$$
\nabla_W L=X^T\bar Y,\qquad \nabla_X L=\bar Y W^T,\qquad \nabla_b L=\bar Y^T\mathbf 1_B=\sum_{i=1}^B \bar Y_{i,:}^T.
$$

（前向广播复制 $\iff$ 反向沿广播维求和；单样本形式 $z=Wa+b$ 即 $\nabla_W L=\bar za^T,\;\nabla_a L=W^T\bar z$。）
穿过逐元素激活层 $A=\sigma(Z)$ 时，由 $dA=\sigma'(Z)\odot dZ$ 得 $\bar Z=\bar A\odot\sigma'(Z)$；多层 MLP 即按 $\bar Y\to\bar A\to\bar Z\to\nabla_{W_1}L$ 逐层接力回传。

对分类与注意力机制的核心函数 **Softmax** $p=\operatorname{softmax}(z)$ 及 **Log-Sum-Exp** $\operatorname{LSE}(z)=\log\sum_{j=1}^K e^{z_j}$：

$$
\nabla_z\log\!\left(\sum_{j=1}^K e^{z_j}\right)=\operatorname{softmax}(z),
\qquad
\nabla_z\bigl(-\log\operatorname{softmax}(z)_y\bigr)=\operatorname{softmax}(z)-e_y,
$$

一般上游梯度 $\bar p=\nabla_p L$ 经 Softmax 回传的通用 VJP 为 $\bar z=p\odot\bigl(\bar p-(\bar p^Tp)\mathbf 1\bigr)$（无须构造 $K\times K$ 雅可比矩阵）。

> **工程验算：** 对一阶梯度再取微分 $d(\nabla f(x))=H(x)\,dx$ 可直接读出 Hessian；实现复杂反向传播算子时，用中心差分 $\frac{L(W+\epsilon E_{ij})-L(W-\epsilon E_{ij})}{2\epsilon}$（如 `torch.autograd.gradcheck`）可把截断误差压到 $O(\epsilon^2)$ 以校验推导无误。

**CS229 联系：** 梯度提供更新方向，多元链式法则与矩阵求导直接驱动 [反向传播](../07-backpropagation-and-optimization.md)，Hessian 与凸性刻画损失地形。


**延伸阅读：** [MIT 18.02SC 多变量微积分](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/pages/2.-partial-derivatives/part-b-chain-rule-gradient-and-directional-derivatives/)、[Stanford 线代讲义 §4](https://cs229.stanford.edu/section/cs229-linalg.pdf)。
