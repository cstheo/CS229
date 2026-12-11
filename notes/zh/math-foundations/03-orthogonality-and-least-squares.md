# 正交性与最小二乘

[学习路径](README.md) · 上一章：[线性方程组与秩](02-linear-systems-and-rank.md) · 下一章：[特征值与正定性](04-eigenvalues-and-positive-definiteness.md) · [English](../../en/math-foundations/03-orthogonality-and-least-squares.md)

**前置：** 向量、列空间与秩。**目标：** 理解长度、垂直性与正交投影，明白为何方程无精确解时依然存在“最近逼近”。

## 长度、夹角与 Cauchy–Schwarz 不等式

实向量内积与欧氏模长定义为：

$$
u^Tv=\sum_i u_i v_i,\qquad \|v\|_2=\sqrt{v^Tv},\qquad u^Tv=\|u\|_2\|v\|_2\cos\phi.
$$

内积为正代表锐角、为负代表钝角、为零代表**垂直（正交）**；两向量间距离为 $\|u-v\|_2$。**Cauchy–Schwarz 不等式** $|u^Tv|\le\|u\|_2\|v\|_2$ 表明对齐程度绝不超过模长乘积（共线时取等）。

- **直角三角形几何画面（别搞混三者的身份）：** 把向量 $v$ 投影到**单位方向 $\hat u$** 上时，**原向量模长 $\|v\|_2$ 是斜边**，**内积 $\hat u^T v = \|v\|_2\cos\phi$ 是带符号投影底边**（若 $u$ 非单位长则内积多乘了一个 $\|u\|_2$），而**残差模长 $\|r\|_2=\|v-p\|_2=\|v\|_2\sin\phi$ 才是高**！由勾股定理 $\|v\|_2^2=\|p\|_2^2+\|r\|_2^2$，最小二乘在最小化“高”，PCA 在最大化“底边”。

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

## 推广到子空间、标准正交基与正交矩阵

若矩阵 $Q$ 的各列构成**标准正交基**（两两垂直**且**各自单位长），则 $Q^TQ=I$，坐标彻底解耦、免解方程即可直接点积求投影：

$$
p=QQ^Tv,\qquad r=v-p,\qquad Q^Tr=0,\qquad \|v\|_2^2 = \sum_i (q_i^T v)^2\;\text{（当 }Q\text{ 铺满空间时）}.
$$

- **严格区分三类矩阵：**
  1. **正交矩阵（Orthogonal Matrix）：** 必须是 **$n\times n$ 方阵**，且各列（及各行）都是标准正交基，满足 **$Q^TQ=QQ^T=I \iff Q^{-1}=Q^T$**。几何上严格等价于**保长保角的刚体旋转或镜面反射**（$\det(Q)=\pm 1$，条件数 $\kappa_2(Q)=1$ 数值最稳）。
  2. **列标准正交矩形阵（$m>k$）：** 满足 $Q^TQ=I_k$，但 $QQ^T\ne I_m$——$QQ^T$ 是向列空间的低秩投影矩阵。
  3. **仅列正交（非单位长，如 $\operatorname{diag}(2,5)$）：** 不是正交矩阵（还差单位化一步）。
- **手算正交旋转实例（直连大模型 RoPE）：** 取 $Q=\begin{bmatrix}0.6&-0.8\\0.8&0.6\end{bmatrix}$（逆时针旋转约 $53.1^\circ$，$Q^TQ=I,\;\det=+1$）。对 $v=(5,0)^T$ 得 $Qv=(3,4)^T$（模长仍为 $5$），倒带还原只需转置 $Q^T(3,4)^T=(5,0)^T$；对 $w=(7,1)^T$ 直接点积得新坐标 $c=Q^Tw=(5,-5)^T$，满足 $7^2+1^2=50=5^2+(-5)^2$！Transformer 的 **RoPE 旋转位置编码**正是把 $q,k$ 按两维分组乘以 $2\times 2$ 正交旋转阵，既保模长稳定又使内积只依赖相对位置。

## 最小二乘即正交投影与正规方程推导

当 $b\notin\mathcal C(A)$ 时 $Ax=b$ 无精确解，最小二乘转而最小化 $\|Ax-b\|_2^2$。借助正交补 $\mathcal C(A)^\perp=\mathcal N(A^T)$ 把 $b$ 唯一正交分解为 $b=p+r$（$p\in\mathcal C(A),r\perp\mathcal C(A)$），由勾股定理 $\|b-Ax\|_2^2=\|r\|_2^2+\|p-Ax\|_2^2$，最短距离唯一在垂足 $p=Ax^*$ 处取得！

**为什么叫“正规（Normal）方程”？用二维平面（$A=[a_1,a_2]\in\mathbb R^{3\times 2}$）从零推导：**
- 平面上任意点 $p=x_1a_1+x_2a_2$；英文 **Normal** 即几何里的**垂直/法向**。
- 垂线残差 $r=b-x_1^*a_1-x_2^*a_2$ 必须同时垂直于撑开平面的两根列向量 $a_1,a_2$（否则沿某列微移还能更近）：
$$
\begin{cases}a_1^T(b-x_1^*a_1-x_2^*a_2)=0\\a_2^T(b-x_1^*a_1-x_2^*a_2)=0\end{cases}
\;\Longrightarrow\;
\underbrace{\begin{bmatrix}a_1^Ta_1&a_1^Ta_2\\a_2^Ta_1&a_2^Ta_2\end{bmatrix}}_{A^TA}\begin{bmatrix}x_1^*\\x_2^*\end{bmatrix}
=\underbrace{\begin{bmatrix}a_1^Tb\\a_2^Tb\end{bmatrix}}_{A^Tb}
\;\Longleftrightarrow\;
\boxed{A^TAx^*=A^Tb.}
$$

- **记清三者身份：** $x^*$ 是最优权重系数，$Ax^*$ 是最佳预测向量（垂足 $p$），$b-Ax^*$ 是垂直残差 $r$。
- **意义与工程升级：** 正规方程把无解的高瘦方程 $Ax=b$ 转化为**必有解**的 $n\times n$ 对称方阵方程；列满秩时 $x^*$ 唯一，列亏秩时垂足 $Ax^*$ 依然唯一但系数 $x^*$ 不唯一（如 $A_{\text{bad}}=\begin{bmatrix}1&1\\1&1\end{bmatrix}$ 拼 $(2,2)^T$ 只需 $c_1+c_2=2$）。若把列空间基升级为标准正交基 $Q$（$A=QR$）并补全为完整正交矩阵 $\tilde Q=[Q\;\;Q_\perp]$，因正交旋转保距，直接有 $\|Ax-b\|_2^2=\|Rx-Q^Tb\|_2^2+\|Q_\perp^Tb\|_2^2$，投影退化为免求逆的 $p=QQ^Tb$！

**手算示例 1（1D 直线）：** 用单个常数 $c$ 拟合目标 $1$ 和 $3$，即 $A=(1,1)^T,b=(1,3)^T$。正规方程为 $2c^*=4\Rightarrow c^*=2$，垂足 $Ac^*=(2,2)^T$，残差 $(-1,1)^T$ 垂直于 $(1,1)^T$。

**手算示例 2（2D 平面）：** 设 $A=\begin{bmatrix}1&1\\0&1\\0&0\end{bmatrix}$（两斜列张成 $xy$ 地板）、空中点 $b=(3,1,4)^T$。得 $A^TA=\begin{bmatrix}1&1\\1&2\end{bmatrix},\;A^Tb=\begin{bmatrix}3\\4\end{bmatrix}\Rightarrow x^*=(2,1)^T$，垂足 $p=Ax^*=(3,1,0)^T$，铅垂残差 $r=(0,0,4)^T$ 同时垂直于 $a_1,a_2$，且 $\|b\|_2^2=26=10+16=\|p\|_2^2+\|r\|_2^2$。

## 进阶拓展：正交补与投影矩阵性质

子空间 $S$ 的**正交补** $S^\perp$ 包含与 $S$ 中所有向量垂直的向量。线性代数基本子空间满足两组正交补对偶：

$$
\mathcal C(A)^\perp=\mathcal N(A^T),\qquad \mathcal C(A^T)^\perp=\mathcal N(A).
$$

投影矩阵 $P=QQ^T$ 满足对称性 $P^T=P$ 与幂等性 $P^2=P$（对已落入子空间的向量再投影不会改变它）。

**CS229 联系：** 平方误差线性回归实质是在特征列空间中挑出离标签 $y$ 最近的预测向量，最优残差必然与所有特征列正交。


**延伸阅读：** [MIT 投影矩阵与最小二乘](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/least-squares-determinants-and-eigenvalues/projection-matrices-and-least-squares/)。
