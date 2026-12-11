# 核方法与支持向量机（SVM）

**CS229 Spring 2026 · Part I（监督学习）** · [English](../en/05-kernels-and-svm.md)  
[课程播放列表](https://www.youtube.com/playlist?list=PLaqpC4kq8Gpw) · [Stanford 讲义：Chapters 5–6](https://cs229.stanford.edu/main_notes.pdf#page=50)

前置复习：[线性回归与 LMS](01-linear-regression.md)、[微积分与线性代数前置速查](00-math-prerequisites.md)。

> **核心主旨：** 核技巧（Kernel Trick）能以 $O(d)$ 代价隐式计算高维乃至无穷维特征空间中的内积；SVM 将其与最大间隔几何结合，使最优分类面仅由边界附近极少数**支持向量**唯一决定。

## 特征映射与核技巧

前四讲的 GLM 与 GDA/朴素贝叶斯本质上都画**线性决策边界**（超平面 $w^Tx+b=0$），面对同心圆等非线性数据束手无策。若把原始属性 $x\in\mathbb R^d$ 通过非线性映射抬升到高维特征 $\phi(x)\in\mathbb R^p$（例如把 2D 同心圆抬升为 $(x_1,x_2,x_1^2+x_2^2)^T$，高维平直超平面切回低维即为圆形曲线），显式构造 $\phi(x)$ 又会遭遇维数爆炸（$k$ 次多项式达 $\binom{d+k}{k}$ 维）。

### Kernel Trick 究竟如何生效？（从 $w^T\phi(x)$ 4 步推到核岭回归）
对带 $\ell_2$ 正则的高维岭回归 $J(w)=\frac12\|\Phi w-y\|_2^2+\frac\lambda2\|w\|_2^2$（$\Phi\in\mathbb R^{n\times p}$ 按行存放 $\phi(x^{(i)})^T$），令梯度 $\nabla_w J=\Phi^T(\Phi w-y)+\lambda w=0$，只需**移项除以 $\lambda$** 并记 $\alpha\triangleq(y-\Phi w)/\lambda$：

$$
w=\Phi^T\alpha=\sum_{i=1}^n\alpha_i\phi(x^{(i)})
\;\Longrightarrow\;
\bigl(\underbrace{\Phi\Phi^T}_{K}+ \lambda I\bigr)\alpha=y,\qquad
f(x)=w^T\phi(x)=\sum_{i=1}^n\alpha_i\underbrace{\langle\phi(x^{(i)}),\phi(x)\rangle}_{K(x^{(i)},x)}.
$$

**生效的两大环节：** ① 训练时只计算 $n\times n$ 核矩阵 $K_{ij}=K(x^{(i)},x^{(j)})$ 并解出样本权重 $\alpha$（完全无需构造 $p\times p$ 矩阵 $\Phi^T\Phi$）；② 预测时每个 $K(x^{(i)},x)$ 直接充当关于 $x$ 的“基函数积木”拼出最终非线性曲线。

- **3 点数字对照（$x\in\{-1,0,+1\}$，$y=\{+1,-1,+1\}$，解 $K\alpha=y$）：**
  - 线性核 $K=xz$：$K$ 秩仅 1、无解（拟合彻底失败）；
  - 多项式核 $K=(xz+1)^2$：解出 $\alpha=(1,-3,1)^T$，拼出精确抛物线 $f(x)=\mathbf{2x^2-1}$（外推到 $x=5$ 得 $+49$）；
  - 高斯 RBF 核 $K=e^{-(x-z)^2}$：解出 $\alpha\approx(1.83,-2.35,1.83)^T$，拼出 3 座局部高斯山丘（同样精准穿过 3 点，但外推到 $x=5$ 自动衰减回 $0$）。

| 核函数 | $O(d)$ 快捷算式 $K(x,z)$ | 隐式特征空间 $\phi(x)$ | 提取的信息（归纳偏置） |
| --- | --- | --- | --- |
| 线性核 | $x^Tz$ | 原始空间 $\mathbb R^d$ | 各特征独立线性累加，擅长全局外推 |
| $k$ 次多项式核 | $(x^Tz+c)^k$ | 所有不超过 $k$ 次单项式（$\binom{d+k}{k}$ 维） | 全局高阶特征交叉（AND 逻辑组合） |
| 高斯 / RBF 核 | $\exp\!\bigl(-\|x-z\|_2^2/(2\sigma^2)\bigr)$ | **无穷维**光滑基（由 $e^{xz}$ 泰勒级数展开） | 局部邻域小山丘（可围任意孤岛，外推弱） |
| 字符串 / 图核 | 共有子串 / 子图相似度计数 | 高维离散子结构计数向量 | 非欧氏离散结构模式（DNA、分子、代码树） |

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

## 核心洞察与监督学习四大范式全景对照

- **为何有了核岭回归还要 SVM？** 核岭回归解出的 $\alpha$ 是**稠密的**（每个训练样本都参与预测）；SVM 通过最大间隔 + KKT 互补松弛 $\alpha_i(y^{(i)}f(x^{(i)})-1)=0$ 实现**稀疏性**——远离马路的安全点自动 $\alpha_i=0$，仅边界附近的极少数支持向量决定模型。
- **算力与显存的代价转移（AI Infra 视角）：** 单次调用多项式/RBF 核仅需 $O(d)$（彻底消灭了特征维数 $p$ 爆炸），但把瓶颈转移到了**样本数 $n$**——训练需存 $O(n^2)$ Gram 矩阵（$n=10^7$ 时需数百 TB）、耗时 $O(n^2\text{–}n^3)$，推理需 $O(n_{\text{SV}}d)$。历史上虽有 Random Fourier Features / Nyström 低秩近似，但百万级以上数据最终由固定参数量的深度神经网络接棒。

| 范式 | 建模对象与损失 | 非线性机制 | 边界决定者 | 规模与主战场 |
| --- | --- | --- | --- | --- |
| **生成式（04）** | 联合分布 $p(x,y)$，闭式联合似然 | 分布假设（如 QDA） | 全体样本均值/协方差 | $O(d^2)/O(d)$，小样本、强假设高效 |
| **判别式 GLM（01–03）** | 条件分布 $p(y\mid x)$，凸 NLL | 人工造特征 | 全体样本条件概率 | $O(d)$，大数据稳健基线、好校准 |
| **核方法 & SVM（05）** | 最大间隔 + Hinge / 核岭 | 人工选定固定核 $K(x,z)$ | 极少数**支持向量** | $O(n^2)$ 核矩阵，中小样本复杂非线性 |
| **深度神经网络（06+）** | 条件分布 + 端到端表征 | 多层自动学习 $\phi_\theta(x)$ + 顶层 GLM 头 | Mini-batch 梯度驱动全参 | $O(|\theta|)$ 推理与 $n$ 无关，统治大模型时代 |

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 5–6）整理（注：2026 春季课表未在课堂讲授本章，改为 Lecture 6 数据划分与 ML 实战建议）。*
