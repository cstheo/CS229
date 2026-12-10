# 生成式学习算法：GDA 与朴素贝叶斯

**CS229 Spring 2026 · Part I（监督学习）** · [English](../en/04-generative-learning-algorithms.md)  
[课程录像：Lecture 5](https://www.youtube.com/watch?v=zRdE8A4UZes) · [Stanford 讲义：Chapter 4](https://cs229.stanford.edu/main_notes.pdf#page=36)

前置复习：[广义线性模型（GLM）](03-generalized-linear-models.md)。

> **核心主旨：** 判别式模型直接拟合边界 $p(y\mid x)$，而生成式模型先学习“每个类别如何生成输入”的分布 $p(x\mid y)$ 与先验 $p(y)$，再用贝叶斯公式反推类别——以更强的分布假设换取更高的样本效率。

## 判别式 vs. 生成式范式

- **判别式算法**（逻辑回归、神经网络）直接建模后验 $p(y\mid x)$ 或决策边界。
- **生成式算法**建模类条件分布 $p(x\mid y)$ 与类别先验 $p(y)$，预测时借助贝叶斯定理：

$$
p(y\mid x)=\frac{p(x\mid y)p(y)}{p(x)},\qquad \hat y=\arg\max_y\; p(x\mid y)p(y)
$$

分母 $p(x)$ 与 $y$ 无关，决策时可直接省略。

![左：GDA 用共享协方差矩阵的多元高斯分布建模两类数据，导出线性贝叶斯边界。右：判别式与生成式范式的核心对比。](../figures/generative-gda.png)

*合成数据；原创示意图。*

## 高斯判别分析（GDA）

对连续输入 $x\in\mathbb R^d$ 与二分类标签 $y\in\{0,1\}$，GDA 假设：

$$
y\sim\operatorname{Bernoulli}(\phi),\qquad
x\mid y=0\sim\mathcal N(\mu_0,\Sigma),\qquad
x\mid y=1\sim\mathcal N(\mu_1,\Sigma)
$$

最大化**联合**对数似然 $\ell(\phi,\mu_0,\mu_1,\Sigma)=\sum_{i=1}^n\log p(x^{(i)}\mid y^{(i)})p(y^{(i)})$ 可直接得到闭式解（无需梯度迭代）：

$$
\boxed{
\phi=\frac1n\sum_{i=1}^n\mathbb 1\{y^{(i)}=1\},\quad
\mu_k=\frac{\sum_i\mathbb 1\{y^{(i)}=k\}x^{(i)}}{\sum_i\mathbb 1\{y^{(i)}=k\}},\quad
\Sigma=\frac1n\sum_{i=1}^n\bigl(x^{(i)}-\mu_{y^{(i)}}\bigr)\bigl(x^{(i)}-\mu_{y^{(i)}}\bigr)^T
}
$$

### GDA 与逻辑回归的深层关系

当两类共享同一协方差矩阵 $\Sigma$ 时，对数几率 $\log\frac{p(y=1\mid x)}{p(y=0\mid x)}$ 中的二次项 $x^T\Sigma^{-1}x$ 相互抵消，后验 $p(y=1\mid x)$ **严格退化为逻辑函数** $\sigma(\theta^Tx+\theta_0)$！但逆命题不成立：许多非高斯指数族分布（如泊松）同样导出逻辑后验。

| 对比维度 | GDA（生成式） | 逻辑回归（判别式） |
| --- | --- | --- |
| 建模假设 | 强假设（类条件为同方差高斯） | 弱假设（仅要求对数几率线性） |
| 假设成立时 | 渐近统计效率更高，**所需样本更少** | 收敛到最优边界需要略多样本 |
| 分布失配（偏态/非高斯） | 偏差增大、概率校准变差 | **鲁棒性更强**，不易被异常分布拖垮 |

*(若两类拥有各自协方差 $\Sigma_0\ne\Sigma_1$，二次项不再抵消，决策边界变为二次曲面，即 QDA。)*

## 朴素贝叶斯与拉普拉斯平滑

面对高维离散特征（如词表大小为 $V$ 的文本），直接建模联合分布 $p(x_1,\dots,x_d\mid y)$ 需要 $O(2^d)$ 参数。**朴素贝叶斯（Naive Bayes）**引入“给定类别 $y$ 时各特征条件独立”的强假设：

$$
p(x_1,\dots,x_d\mid y)=\prod_{j=1}^d p(x_j\mid y)
$$

- **伯努利 vs. 多项式事件模型：** 文本分类中多项式模型将文档视为词表 $\{1,\dots,V\}$ 上的词索引序列，能自然刻画词频信息。
- **拉普拉斯平滑（解决零概率灾难）：** 若测试文档出现训练集中某类从未见过的词，MLE 估计为 $0$ 会导致整个乘积归零。通过分子加 $1$、分母加类别数 $V$ 进行平滑：

$$
\boxed{\phi_{k\mid y=1}=\frac{\sum_{i=1}^n\sum_{j=1}^{d_i}\mathbb 1\{x_j^{(i)}=k \land y^{(i)}=1\}+1}{\sum_{i=1}^n\mathbb 1\{y^{(i)}=1\}d_i+V}}
$$

## 核心洞察

- **假设强度决定“样本效率 vs. 鲁棒性”权衡：** 小样本且先验分布准确时生成式占优；大数据且分布复杂时判别式胜出。
- **为何独立性假设明显为假，朴素贝叶斯仍很好用：** 分类只关心 $p(y\mid x)$ 的**大小排序（argmax）**，并不要求联合概率数值精确无偏。
- **单遍扫描闭式统计：** GDA 与朴素贝叶斯都只需对数据集做一次线性扫描汇总充分统计量，是极快、极稳的基线模型。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 4）与公开录像整理。*
