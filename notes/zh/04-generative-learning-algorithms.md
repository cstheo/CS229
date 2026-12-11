# 生成式学习算法：GDA 与朴素贝叶斯

**CS229 Spring 2026 · Part I（监督学习）** · [English](../en/04-generative-learning-algorithms.md)  
[课程录像：Lecture 5](https://www.youtube.com/watch?v=zRdE8A4UZes) · [Stanford 讲义：Chapter 4](https://cs229.stanford.edu/main_notes.pdf#page=36)

前置复习：[广义线性模型（GLM）](03-generalized-linear-models.md)。

> **核心主旨：** 判别式模型直接拟合边界 $p(y\mid x)$，而生成式模型先学习“每个类别如何生成输入”的分布 $p(x\mid y)$ 与先验 $p(y)$，再用贝叶斯公式反推类别——以更强的分布假设换取更高的样本效率。

## 判别式 vs. 生成式范式

- **判别式算法**（GLM、逻辑回归、神经网络）直接走 $x\to y$ 建模后验 $p(y\mid x)$，对输入 $x$ 的分布不做假设。
- **生成式算法**顺着“造物主生成数据”的因果方向 $y\to x$，先建模类别先验 $p(y)$ 与每类的特征蓝图（类条件分布）$p(x\mid y)$，预测时由联合概率两种拆法 $p(x,y)=p(x\mid y)p(y)=p(y\mid x)p(x)$ 导出**贝叶斯定理**反推类别：

$$
p(y\mid x)=\frac{p(x\mid y)p(y)}{p(x)},\qquad \hat y=\arg\max_y\; p(x\mid y)p(y)
$$

因为对给定测试样本 $x$，分母 $p(x)$ 对所有候选类别 $y$ 都是同一个正数常数，比大小求 $\arg\max_y$ 时可直接省略；工程实现中为防连乘浮点下溢，统一取对数计算 $\hat y=\arg\max_y[\log p(x\mid y)+\log p(y)]$。

![左：GDA 用共享协方差矩阵的多元高斯分布建模两类数据，导出线性贝叶斯边界。右：判别式与生成式范式的核心对比。](../figures/generative-gda.png)

*合成数据；原创示意图。*

## 高斯判别分析（GDA）

对连续输入 $x\in\mathbb R^d$ 与二分类标签 $y\in\{0,1\}$，GDA 施加了 **3 条强假设**：

$$
y\sim\operatorname{Bernoulli}(\phi),\qquad
x\mid y=0\sim\mathcal N(\mu_0,\Sigma),\qquad
x\mid y=1\sim\mathcal N(\mu_1,\Sigma)
$$

按 i.i.d. 样本连乘取对数写出**联合**对数似然 $\ell(\phi,\mu_0,\mu_1,\Sigma)=\sum_{i=1}^n\log\bigl[p(x^{(i)}\mid y^{(i)};\mu_0,\mu_1,\Sigma)\,p(y^{(i)};\phi)\bigr]$，参数完全解耦，单遍扫描直接得闭式解：

$$
\boxed{
\phi=\frac1n\sum_{i=1}^n\mathbb 1\{y^{(i)}=1\},\quad
\mu_k=\frac{\sum_i\mathbb 1\{y^{(i)}=k\}x^{(i)}}{\sum_i\mathbb 1\{y^{(i)}=k\}},\quad
\Sigma=\frac1n\sum_{i=1}^n\bigl(x^{(i)}-\mu_{y^{(i)}}\bigr)\bigl(x^{(i)}-\mu_{y^{(i)}}\bigr)^T
}
$$

- **理解合并协方差矩阵 $\Sigma$：** 下标 $\mu_{y^{(i)}}$ 表示把两类高斯云**各自平移回原点叠在一起**，只量纯粹的类内散度（绝不能减全体样本均值 $\bar\mu$，否则会把两类中心间距污染成类内方差！）；合并估计相当于让有效样本量翻倍、小样本更稳，且最终边界法向量 $\theta=\Sigma^{-1}(\mu_1-\mu_0)$ 自动完成“白化校正”（抑制高噪声方向、突出紧凑区分方向）。

### GDA 为何能推出 Sigmoid？以及“联合似然 vs. 条件似然”的本质区别

- **为何必然推出 Sigmoid（3 个缺一不可的结构原因）：** ① 任意二分类贝叶斯比值 $\frac{A}{A+B}=\frac{1}{1+e^{-z}}$（$z=\log\frac{A}{B}$）天生给出 Sigmoid 外壳；② 高斯属于指数族，取 $\log$ 剥掉 $\exp$；③ 两类**共享 $\Sigma$** 使归一化常数约掉、二次项 $-\frac12 x^T\Sigma^{-1}x$ 与 $+\frac12 x^T\Sigma^{-1}x$ **精确抵消**，只剩一次项 $z=(\mu_1-\mu_0)^T\Sigma^{-1}x+\theta_0$，故 $p(y=1\mid x)=\sigma(\theta^Tx+\theta_0)$！
- **强假设子集关系（GDA $\subset$ 逻辑回归）：** 逻辑回归仅做 **1 条弱假设**（对数几率 $\log\frac{p(y=1\mid x)}{p(y=0\mid x)}$ 线性）；GDA 的 3 条强假设必推出它，但逆命题不成立——泊松、指数等大量非高斯类条件分布同样导出 Sigmoid。
- **联合似然 vs. 条件似然（1 行看透优劣根源）：**
  $$\underbrace{\sum_{i=1}^n\log p(x^{(i)},y^{(i)})}_{\text{GDA：联合对数似然}} = \underbrace{\sum_{i=1}^n\log p(y^{(i)}\mid x^{(i)})}_{\text{逻辑回归：条件对数似然}} + \underbrace{\sum_{i=1}^n\log p(x^{(i)})}_{\text{额外项：拟合输入分布形状}}.$$
  高斯假设成立且样本少时，额外项从 $x$ 的几何分布里榨出大量信息助 GDA 省数据；一旦真实数据偏态、多峰或有离群点，GDA 为迁就 $p(x)$ 强行拉歪 $\mu,\Sigma$，反而不如只管分类边界的逻辑回归稳健。

| 对比维度 | GDA（生成式） | 逻辑回归（判别式 GLM） |
| --- | --- | --- |
| 建模假设 | 3 条强假设（伯努利先验 + 高斯云 + 共享 $\Sigma$） | 1 条弱假设（仅要求对数几率线性） |
| 假设成立且小样本时 | 渐近统计效率更高，**所需样本更少** | 收敛到最优边界需要略多样本 |
| 分布失配（偏态/非高斯） | 迁就 $p(x)$ 导致边界偏差增大 | **鲁棒性更强**，通吃非高斯分布 |

*(若两类拥有各自协方差 $\Sigma_0\ne\Sigma_1$，二次项不再抵消，决策边界变为二次曲面，即 QDA。)*

## 朴素贝叶斯与拉普拉斯平滑

面对高维离散特征（如词表大小为 $V$ 的文本），直接建模联合分布 $p(x_1,\dots,x_d\mid y)$ 需要 $O(2^d)$ 参数。**朴素贝叶斯（Naive Bayes）**对类条件分布引入**条件独立性假设**（注意：是**给定类别 $y$ 后的条件独立**，并非无条件独立）：

$$
p(x_1,\dots,x_d\mid y)=\prod_{j=1}^d p(x_j\mid y)
$$

- **条件独立带来了什么？** ① 参数量从指数级 $O(2^d)$ 暴降到线性 $O(d)$；② 联合对数似然按特征彻底解耦，训练变成单遍数词频的毫秒级闭式解，且天然支持在线流式增量计数；③ 推理对数后验比 $\log\frac{\phi_y}{1-\phi_y}+\sum_k c_k\log\frac{\phi_{k\mid 1}}{\phi_{k\mid 0}}$ 本质仍是**线性分类器**；④ 代价是相关特征（如同义词）被重复连乘，导致预测概率值过度自信（校准失真），但通常不破坏分类排序 $\arg\max_y$。
- **伯努利 vs. 多项式事件模型：** 文本分类中多项式模型将文档视为词表 $\{1,\dots,V\}$ 上的词索引序列，能自然刻画词频信息。
- **拉普拉斯平滑（解决连乘零概率灾难）：** 若测试文档出现训练集中某类从未见过的词，MLE 估计为 $0$ 会导致整个乘积归零（甚至 $0/0$）。通过分子加 $1$、分母加类别数 $V$ 进行平滑（贝叶斯视角等价于加均匀 Dirichlet 先验的 MAP 估计）：

$$
\boxed{\phi_{k\mid y=1}=\frac{\sum_{i=1}^n\sum_{j=1}^{d_i}\mathbb 1\{x_j^{(i)}=k \land y^{(i)}=1\}+1}{\sum_{i=1}^n\mathbb 1\{y^{(i)}=1\}d_i+V}}
$$

## 核心洞察

- **假设强度决定“样本效率 vs. 鲁棒性”权衡：** 小样本且先验分布准确时生成式占优；大数据且分布复杂时判别式胜出。
- **为何独立性假设明显为假，朴素贝叶斯仍很好用：** 分类只关心 $p(y\mid x)$ 的**大小排序（argmax）**，并不要求联合概率数值精确无偏。
- **单遍扫描闭式统计：** GDA 与朴素贝叶斯都只需对数据集做一次线性扫描汇总充分统计量，是极快、极稳的基线模型。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 4）与公开录像整理。*
