# 凸性、拉格朗日对偶与迭代优化

[学习路径](README.md) · 上一章：[信息论、Jensen 不等式与集中界](09-information-theory-and-bounds.md) · [English](../../en/math-foundations/10-convex-and-constrained-optimization.md)

**前置：** 梯度、Hessian、特征值与条件数（第 4、6、7 章）。**目标：** 理解为何凸性保证全局最优、拉格朗日乘子与 KKT 对偶如何求解约束优化问题（PCA、SVM），以及是什么决定了梯度下降的收敛速率。

## 凸集与凸函数

若集合 $C\subseteq\mathbb R^n$ 内任意两点的连线段 $(1-t)x+ty$（$t\in[0,1]$）仍留在 $C$ 中，则称 $C$ 为**凸集**。开凸域上光滑函数 $f$ 为**凸函数**有三条等价判据：

1. **零阶判据（弦在曲线上方）：** $f\bigl((1-t)x+ty\bigr)\le(1-t)f(x)+tf(y)$。
2. **一阶判据（切线是全局下界）：**
$$
\boxed{f(y)\ge f(x)+\nabla f(x)^T(y-x)\qquad\forall x,y\in C.}
$$
这直接揭示了凸性的魔力：一旦 $\nabla f(x^*)=0$，立得对**任意** $y$ 都有 $f(y)\ge f(x^*)$——任何驻点必为**全局极小值**！
3. **二阶判据（曲率处处非负）：** $\nabla^2 f(x)\succeq 0$。

**保凸运算：** 非负加权和 $\sum w_i f_i$、与仿射映射复合 $f(Ax+b)$、以及逐点取最大 $\max_i f_i(x)$（这保证 SVM 的 Hinge 损失与 $\ell_1/\ell_2$ 范数均为凸函数）。

![左：凸函数图像恒位于任意切线上方，保证零梯度驻点即全局最优。右：约束最优解处目标等高线与约束曲线相切，梯度方向平行。](../../figures/math-lagrange-convexity.png)

*原创示意图。*

## 等式约束：拉格朗日乘子法

考虑 $\min_x f(x)$ 满足 $h_i(x)=0$（$i=1,\dots,m$）。在约束最优解 $x^*$ 处，沿约束曲面切方向微移不能降低 $f$，说明 $\nabla f(x^*)$ 在切空间投影为零，必为各约束法向量 $\nabla h_i(x^*)$ 的线性组合。构造**拉格朗日函数** $\mathcal L(x,\nu)=f(x)+\sum_i\nu_i h_i(x)$ 并求解：

$$
\nabla_x\mathcal L(x,\nu)=0,\qquad \nabla_\nu\mathcal L(x,\nu)=0.
$$

**手算示例（推导 PCA）：** 最大化 $u^T\Sigma u$ 满足 $u^Tu-1=0$。写 $\mathcal L(u,\lambda)=u^T\Sigma u-\lambda(u^Tu-1)$，令 $\nabla_u\mathcal L=2\Sigma u-2\lambda u=0$，立即得到特征值方程 $\Sigma u=\lambda u$！

## 不等式约束、对偶性与 KKT 条件

对一般问题 $\min_x f(x)$ 满足 $g_i(x)\le 0$ 且 $h_j(x)=0$，引入非负乘子 $\alpha_i\ge 0$ 构造**广义拉格朗日函数**：

$$
\mathcal L(x,\alpha,\beta)=f(x)+\sum_i \alpha_i g_i(x)+\sum_j \beta_j h_j(x).
$$

- **原问题（Primal）：** $p^*=\min_x\max_{\alpha\ge 0,\beta}\mathcal L(x,\alpha,\beta)$（违反约束时内层 $\max$ 罚至 $+\infty$）。
- **对偶问题（Dual）：** $d^*=\max_{\alpha\ge 0,\beta}\min_x\mathcal L(x,\alpha,\beta)$（交换 $\min$ 与 $\max$ 顺序）。
- **弱对偶性：** $d^*\le p^*$ **恒成立**。
- **强对偶性（$d^*=p^*$）：** 对凸优化在温和正则条件（如 **Slater 条件**：存在严格可行内点）下成立。

强对偶成立时，原-对偶最优解 $(x^*,\alpha^*,\beta^*)$ 必满足 **KKT 条件**：
1. **平稳性：** $\nabla_x\mathcal L(x^*,\alpha^*,\beta^*)=0$。
2. **原/对偶可行性：** $g_i(x^*)\le 0,\;h_j(x^*)=0,\;\alpha_i^*\ge 0$。
3. **互补松弛性：** $\alpha_i^* g_i(x^*)=0$。*(要么约束紧绷 $g_i(x^*)=0$，要么乘子归零 $\alpha_i^*=0$——这正是 SVM 中只有边界上的支持向量才满足 $\alpha_i>0$ 的数学根源！)*

## 光滑性、强凸性与迭代优化收敛速率

对满足 $\mu I\preceq\nabla^2 f(x)\preceq L I$ 的无约束凸函数（$\mu>0$ 为**强凸参数**，$L$ 为**光滑度**，$\kappa=L/\mu$ 为**条件数**）：

| 优化算法 | 单步代价 | 达 $\varepsilon$ 误差所需步数 | 病态峡谷（$\kappa\gg 1$）表现 |
| --- | --- | --- | --- |
| **梯度下降 GD**（$\alpha=1/L$） | $O(d)$ | $O(\kappa\log(1/\varepsilon))$ | 高条件数下剧烈锯齿震荡、收敛慢 |
| **动量法 / Nesterov 加速** | $O(d)$ | $O(\sqrt{\kappa}\log(1/\varepsilon))$ | 沿平坦方向加速、抑制陡壁震荡 |
| **Adam / AdamW** | $O(d)$ + $2\times$ 状态内存 | 逐坐标自适应缩放 | 深度非凸网络中极强的对角预处理效果 |
| **牛顿法** | $O(d^3)$（Hessian 求逆） | $O(\log\log(1/\varepsilon))$（局部二次） | 尺度无关，但高维完全不可行 |

## 进阶拓展：为何非凸深度学习仍能稳定收敛

现代深度网络高度非凸，但一阶优化器（SGD/AdamW）依然有效，核心原因有三：(1) 高维空间的驻点绝大多数是**鞍点**而非糟糕的局部极小，随机梯度噪声很容易逃离鞍点；(2) 残差连接与归一化把局部条件数 $\kappa$ 控制在合理范围；(3) 过参数化使低损解连成平坦山谷，且梯度下降带有隐式正则化。

**CS229 联系：** 凸性保证 [线性回归](../01-linear-regression.md)、[逻辑回归](../02-classification-and-logistic-regression.md) 与 [GLM](../03-generalized-linear-models.md) 的全局唯一解；拉格朗日对偶与 KKT 解锁 [SVM](../05-kernels-and-svm.md) 与 [PCA](../10-dimensionality-reduction-pca-and-ica.md)；条件数解释 [反向传播与优化器](../07-backpropagation-and-optimization.md) 的行为。

## 练习

1. 通过计算二阶导数证明逻辑损失 $f(x)=\log(1+e^{-x})$ 在 $\mathbb R$ 上严格凸。
2. 用拉格朗日乘子法求 $\min x_1^2+x_2^2$ 满足 $x_1+2x_2=5$。
3. 在 $\min_x (x-3)^2$ 满足 $x\le 5$ 中，最优解处约束是否紧绷？其 KKT 乘子 $\alpha^*$ 必等于多少？
4. 若二次目标的特征值为 $\lambda_{\min}=1,\;\lambda_{\max}=100$，条件数 $\kappa$ 是多少？加速动量法比普通 GD 在迭代量级上约快几倍？

### 参考答案

1. $f'(x)=-\sigma(-x)$，$f''(x)=\sigma(-x)(1-\sigma(-x))>0$ 恒成立，故严格凸。
2. $\mathcal L=x_1^2+x_2^2+\nu(x_1+2x_2-5)\implies x_2=2x_1$，代入约束得 $x^*=(1,2)^T$。
3. 无约束极小值 $x^*=3<5$，约束严格松弛（$g(3)=-2<0$）；由互补松弛 $\alpha^*g(x^*)=0$ 必得 $\alpha^*=0$。
4. $\kappa=100$；普通 GD 为 $O(\kappa)=O(100)$，加速动量法为 $O(\sqrt\kappa)=O(10)$，快约 $10\times$。

**延伸阅读：** [Boyd & Vandenberghe《凸优化》第 3、5 章](https://web.stanford.edu/~boyd/cvxbook/)、[Stanford CS229 凸优化讲义](https://cs229.stanford.edu/section/cs229-cvxopt.pdf)。
