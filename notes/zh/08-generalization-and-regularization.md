# 泛化理论、双下降现象与正则化

**CS229 Spring 2026 · Part III（泛化与正则化）** · [English](../en/08-generalization-and-regularization.md)  
[课程录像：Lecture 6](https://www.youtube.com/watch?v=llnEgyyuYkQ) · [Stanford 讲义：Chapters 8–9](https://cs229.stanford.edu/main_notes.pdf#page=116)

前置复习：[线性回归与 LMS](01-linear-regression.md)、[反向传播与优化器](07-backpropagation-and-optimization.md)。

> **核心主旨：** 训练误差低绝不代表泛化好——经典学习理论以偏差-方差权衡与 VC 维刻画泛化界，而现代过参数化模型揭示了“双下降（Double Descent）”与优化算法自带的隐式正则化。

## 偏差–方差分解（Bias–Variance Tradeoff）

设数据由 $y=h^*(x)+\xi$（$\xi\sim\mathcal N(0,\sigma^2)$）生成，在随机训练集 $S$ 上训得模型 $h_S$，记“无穷多次抽样训练的平均模型”为 $h_{\mathrm{avg}}(x)=\mathbb E_S[h_S(x)]$。期望测试均方误差可正交分解为三项：

$$
\boxed{
\mathbb E_{S,\xi}\bigl[(y-h_S(x))^2\bigr]
=\underbrace{\sigma^2}_{\text{不可消除噪声}}
+\underbrace{\bigl(h^*(x)-h_{\mathrm{avg}}(x)\bigr)^2}_{\text{偏差}^2\;(\text{Bias}^2)}
+\underbrace{\operatorname{Var}_S\bigl(h_S(x)\bigr)}_{\text{方差}\;(\text{Variance})}
}
$$

- **高偏差（欠拟合 Underfitting）：** 模型族表达能力不足，即便数据无穷多也逼近不了 $h^*$（训练误差与验证误差双高）。对策：增加模型容量/特征、减弱正则化。
- **高方差（过拟合 Overfitting）：** 模型记住了有限训练集里的随机噪声 $\xi^{(i)}$（训练误差很低、验证误差很高）。对策：扩充数据、增强正则化、施加结构约束。

![左：经典偏差-方差权衡导出的 U 型测试误差曲线。右：现代模型级双下降现象——在 p≈n 插值阈值处出现峰值，随后在过参数化区二次下降。](../figures/generalization-double-descent.png)

*原创示意图。*

## 双下降现象与样本复杂度界

### 现代双下降（Double Descent）
经典 U 型曲线默认“参数量 $p$ = 模型复杂度”。但在随机特征线性模型与深度神经网络中，测试误差往往在**插值阈值**（$p\approx n$，参数刚好够强行插值含噪样本、权重剧烈震荡）处飙升至峰值，而在 $p\gg n$ 的**过参数化区**再次持续下降——因为梯度下降在众多零训练误差解中隐式偏向更平滑、范数更小的解。*(同理也存在样本级双下降：当增加 $n$ 恰好穿过插值阈值时测试误差可能短暂上升。)*

### 一致收敛与 VC 维
对有限假设类 $|\mathcal H|=k$，结合 Hoeffding 不等式与并集界可得**一致收敛（Uniform Convergence）**保证：以至少 $1-\delta$ 的概率，经验风险最小化解 $\hat h$ 满足：

$$
\varepsilon(\hat h)\le \min_{h\in\mathcal H}\varepsilon(h)+2\sqrt{\frac{1}{2n}\log\frac{2k}{\delta}}
\quad\Longrightarrow\quad
n=O\!\left(\frac{1}{\gamma^2}\log\frac{k}{\delta}\right)
$$

对无限假设类，用 **VC 维** $D=\operatorname{VC}(\mathcal H)$（假设类能**打散 / shatter** 的最大样本点数，即能实现全部 $2^D$ 种二分类标注；例如 $\mathbb R^d$ 线性分类器 $D=d+1$）替代 $\log k$，样本复杂度随 $D$ 线性增长：$n=O_{\gamma,\delta}(D)$。

## 显式正则化、隐式正则化与贝叶斯视角

在经验损失中加入复杂度惩罚项 $J_\lambda(\theta)=J(\theta)+\lambda R(\theta)$：

| 方法 | 形式 / 机制 | 核心作用 |
| --- | --- | --- |
| **$\ell_2$ 正则（Ridge / 权重衰减）** | $R(\theta)=\frac12\|\theta\|_2^2$ | 步进收缩权重 $\theta\leftarrow(1-\eta\lambda)\theta-\eta\nabla J(\theta)$；等价于**高斯先验 MAP 估计** |
| **$\ell_1$ 正则（LASSO）** | $R(\theta)=\|\theta\|_1$ | $\|\theta\|_0$ 的凸松弛，导出**精确稀疏解**（自动特征选择）；等价于**拉普拉斯先验 MAP** |
| **隐式正则化（Implicit Reg.）** | 从 $\theta=0$ 启动 GD / SGD | 在过参数化线性模型所有零误差解中，梯度下降无需显式惩罚也会自动收敛到**最小 $\ell_2$ 范数解** |
| **交叉验证（Cross Validation）** | 留出法 / $k$ 折交叉验证 | 在**验证集**上挑选超参数（$\lambda$、深度、特征），严守**测试集**隔离不泄密 |

## 核心洞察

- **参数个数 $\ne$ 真实复杂度：** 真正支配深度学习泛化的是权重范数、分类间隔、函数平滑度与优化轨迹——这解释了为何百亿参数模型在 $p\gg n$ 下依然能泛化。
- **正则化即贝叶斯先验：** MLE（$\arg\max_\theta p(S\mid\theta)$）假设无先验；MAP（$\arg\max_\theta p(S\mid\theta)p(\theta)$）自然引入 $-\log p(\theta)$ 作为正则项。
- **工程实践纪律（Lecture 6）：** 严格切分 Train / Dev / Test；调优前先画学习曲线定位是高偏差还是高方差，切忌在测试集上调参。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 8–9）与公开录像整理。*
