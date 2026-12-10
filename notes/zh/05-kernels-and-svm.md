# 核方法与支持向量机（SVM）

**CS229 Spring 2026 · Part I（监督学习）** · [English](../en/05-kernels-and-svm.md)  
[课程播放列表](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw) · [Stanford 讲义：Chapters 5–6](https://cs229.stanford.edu/main_notes.pdf#page=50)

前置复习：[线性回归与 LMS](01-linear-regression.md)、[微积分与线性代数前置速查](00-math-prerequisites.md)。

> **核心主旨：** 核技巧（Kernel Trick）能以 $O(d)$ 代价隐式计算高维乃至无穷维特征空间中的内积；SVM 将其与最大间隔几何结合，使最优分类面仅由边界附近极少数**支持向量**唯一决定。

## 特征映射与核技巧

为了用线性模型表达非线性规律，可将原始属性 $x\in\mathbb R^d$ 映射到高维特征 $\phi(x)\in\mathbb R^p$（$p\gg d$）。但显式构造 $\phi(x)$ 往往维数爆炸（例如 $k$ 次多项式特征达 $O(d^k)$ 维）。

**表示定理直觉（带特征的 LMS）：** 从 $\theta=0$ 出发，每步梯度更新都在叠加 $\phi(x^{(i)})$，因此权重始终落在训练特征的线性张成空间中：

$$
\theta=\sum_{i=1}^n\beta_i\phi(x^{(i)}),\qquad
\theta^T\phi(x)=\sum_{i=1}^n\beta_i\underbrace{\langle\phi(x^{(i)}),\phi(x)\rangle}_{K(x^{(i)},x)}
$$

无论训练还是推理，算法只需访问内积核函数 $K(x,z)=\phi(x)^T\phi(z)$，根本不必显式计算 $\phi(x)$。

| 核函数 | 公式 $K(x,z)$ | 隐式特征空间 |
| --- | --- | --- |
| 线性核 | $x^Tz$ | 原始空间 $\mathbb R^d$ |
| $k$ 次多项式核 | $(x^Tz+c)^k$ | 所有不超过 $k$ 次的单项式（$\binom{d+k}{k}$ 维） |
| 高斯 / RBF 核 | $\exp\!\bigl(-\|x-z\|_2^2/(2\sigma^2)\bigr)$ | **无穷维**光滑函数空间 |

**Mercer 定理（有效核判据）：** 对称函数 $K$ 是某个特征空间的内积，当且仅当对任意有限样本集 $\{x^{(1)},\dots,x^{(n)}\}$，其 **Gram 矩阵** $K_{ij}=K(x^{(i)},x^{(j)})$ 恒为**半正定矩阵**（$K\succeq 0$）。

![左：特征映射将同心圆数据抬升至线性可分空间。右：由支持向量唯一锁定的最大间隔超平面。](../figures/kernels-svm.png)

*合成数据；原创示意图。*

## 间隔与最优间隔分类器

记标签 $y\in\{-1,+1\}$，分类器 $h_{w,b}(x)=\operatorname{sign}(w^Tx+b)$。

- **函数间隔：** $\hat\gamma^{(i)}=y^{(i)}(w^Tx^{(i)}+b)$——随 $(w,b)$ 等比缩放而任意变化。
- **几何间隔：** $\gamma^{(i)}=y^{(i)}\!\left(\frac{w^T}{\|w\|_2}x^{(i)}+\frac{b}{\|w\|_2}\right)=\frac{\hat\gamma^{(i)}}{\|w\|_2}$——样本到超平面的真实欧氏距离。

固定最小函数间隔为 $1$，最大化几何间隔 $1/\|w\|_2$ 即可化为凸二次规划（**硬间隔 SVM 原问题**）：

$$
\boxed{\min_{w,b}\;\frac12\|w\|_2^2\qquad\text{s.t.}\quad y^{(i)}(w^Tx^{(i)}+b)\ge 1,\quad i=1,\dots,n}
$$

## 拉格朗日对偶、软间隔与 SMO

引入拉格朗日乘子 $\alpha_i\ge 0$，令 $\nabla_w\mathcal L=0$ 与 $\frac{\partial\mathcal L}{\partial b}=0$ 得 $w=\sum_{i=1}^n\alpha_i y^{(i)}x^{(i)}$ 与 $\sum_{i=1}^n\alpha_i y^{(i)}=0$，代回可得**对偶问题**：

$$
\max_{\alpha}\;\sum_{i=1}^n\alpha_i-\frac12\sum_{i,j=1}^n y^{(i)}y^{(j)}\alpha_i\alpha_j\,K(x^{(i)},x^{(j)})\qquad
\text{s.t.}\quad 0\le\alpha_i\le C,\;\sum_{i=1}^n\alpha_i y^{(i)}=0
$$

- **软间隔（处理线性不可分与离群点）：** 引入松弛变量 $\xi_i\ge 0$ 与惩罚 $C\sum_i\xi_i$（等价于 $\ell_2$ 正则化 + **Hinge 损失** $\max(0,1-y(w^Tx+b))$），对偶形式只需把乘子限制为盒约束 $0\le\alpha_i\le C$。
- **KKT 互补松弛与稀疏性：** 凡严格落在间隔外侧的样本（$y^{(i)}(w^Tx^{(i)}+b)>1$）均有 $\alpha_i=0$；只有落在边界或间隔内的**支持向量**（$\alpha_i>0$）参与最终决策。
- **SMO（序列最小优化）：** 因等式约束 $\sum_i\alpha_i y^{(i)}=0$，坐标上升无法只更新单个 $\alpha_i$，故 SMO 每步解析地联合优化**一对**乘子 $(\alpha_i,\alpha_j)$。

## 核心洞察

- **对偶形式解锁核技巧：** 原问题优化 $p$ 个特征权重，对偶问题转而优化 $n$ 个样本权重且只依赖内积 $K(x^{(i)},x^{(j)})$，从而支持无穷维 RBF 核。
- **稀疏性 vs. 大数据瓶颈：** 核矩阵规模为 $n\times n$，求解复杂度达 $O(n^2\text{–}n^3)$，这正是百万级样本时代深度学习取代核 SVM 的根本工程原因。
- **通向深度学习：** 核方法依赖**人工固定**的特征映射 $\phi(x)$；下一节的神经网络直接从数据中**端到端学习** $\phi_\beta(x)$。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 5–6）整理。*
