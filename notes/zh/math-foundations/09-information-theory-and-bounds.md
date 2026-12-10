# 信息论、Jensen 不等式与集中不等式

[学习路径](README.md) · 上一章：[概率论与多元高斯](08-probability-and-distributions.md) · 下一章：[凸性、拉格朗日对偶与迭代优化](10-convex-and-constrained-optimization.md) · [English](../../en/math-foundations/09-information-theory-and-bounds.md)

**前置：** 概率、期望、对数与凹凸性（第 5、6、8 章）。**目标：** 掌握熵、交叉熵、KL 散度、Jensen 不等式（ELBO）与 Hoeffding 集中界——它们是 LLM 损失函数、EM/VAE、扩散模型、RLVR 与泛化理论的共同分析引擎。

## 熵、交叉熵与 KL 散度

信息论定量度量分布的不确定度以及用模型分布 $Q$ 逼近真实分布 $P$ 的代价（自然对数单位为 nat，以 2 为底单位为 bit）：

- **熵（Entropy，分布 $P$ 的内在不确定性）：**
$$
H(P)=\mathbb E_{x\sim P}[-\log P(x)]=-\sum_x P(x)\log P(x)\ge 0.
$$
- **交叉熵（Cross-Entropy，按真实 $P$ 采样却用 $Q$ 编码的平均码长）：**
$$
H(P,Q)=\mathbb E_{x\sim P}[-\log Q(x)]=-\sum_x P(x)\log Q(x).
$$
- **KL 散度（Kullback–Leibler Divergence，用 $Q$ 替代真实 $P$ 付出的额外代价）：**
$$
\boxed{D_{\mathrm{KL}}(P\,\|\,Q)=\mathbb E_{x\sim P}\!\left[\log\frac{P(x)}{Q(x)}\right]=H(P,Q)-H(P).}
$$

### KL 散度的三条关键性质

1. **Gibbs 不等式（非负性）：** $D_{\mathrm{KL}}(P\|Q)\ge 0$，取等号**当且仅当** $P=Q$ 几乎处处成立。
2. **非对称性：** 一般有 $D_{\mathrm{KL}}(P\|Q)\ne D_{\mathrm{KL}}(Q\|P)$！
   - 最小化**前向 KL** $D_{\mathrm{KL}}(p_{\mathrm{data}}\|p_\theta)$ 倾向**覆盖所有众数（Mass-covering）**，因为 $H(p_{\mathrm{data}})$ 与 $\theta$ 无关，故它**严格等价于 MLE / 交叉熵最小化**。
   - 最小化**反向 KL** $D_{\mathrm{KL}}(q_\phi\|p)$（用于变分推断与 RLVR 惩罚项 $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})$）倾向**锁定高概率峰值（Mode-seeking）**，严惩 $q_\phi$ 在 $p$ 概率为零处分配质量。
3. **等协方差高斯间 KL 闭式解（CS229 Lemma A.1.3）：** 对 $P=\mathcal N(m_1,\Sigma)$ 与 $Q=\mathcal N(m_2,\Sigma)$，
$$
D_{\mathrm{KL}}(P\,\|\,Q)=\frac12(m_1-m_2)^T\Sigma^{-1}(m_1-m_2).
$$
*(正是这一行公式把扩散模型 ELBO 中的 KL 项直接化简为均方噪声预测损失！)*

## Jensen 不等式与 ELBO

凸函数弦在曲线上方（$f''\ge 0$），凹函数（如 $\log x$）弦在曲线下方（$f''\le 0$）。**Jensen 不等式**将弦与曲线关系推广至随机变量期望：

$$
\boxed{
\text{凸函数 } f:\; f(\mathbb E[X])\le \mathbb E[f(X)],\qquad
\text{凹函数 } \log:\; \log(\mathbb E[X])\ge \mathbb E[\log X].
}
$$

对严格凸/凹函数，等号成立当且仅当 $X$ 几乎必然为常数。

- **两行证明 Gibbs 不等式：** 对凹函数 $\log$ 用 Jensen，
$$
-D_{\mathrm{KL}}(P\|Q)=\mathbb E_{x\sim P}\!\left[\log\frac{Q(x)}{P(x)}\right]\le\log\mathbb E_{x\sim P}\!\left[\frac{Q(x)}{P(x)}\right]=\log\sum_x Q(x)=0.
$$
- **两行导出 ELBO：** 对任意隐变量分布 $Q(z)$，
$$
\log p(x;\theta)=\log\mathbb E_{z\sim Q}\!\left[\frac{p(x,z;\theta)}{Q(z)}\right]\ge \mathbb E_{z\sim Q}\!\left[\log\frac{p(x,z;\theta)}{Q(z)}\right]=\operatorname{ELBO}(x;Q,\theta),
$$
且精确松弛间隙恰好等于 $\log p(x;\theta)-\operatorname{ELBO}(x;Q,\theta)=D_{\mathrm{KL}}(Q(z)\|p(z\mid x;\theta))$。

![左：凹函数 log 位于弦上方，形成 Jensen 间隙（对应 ELBO 中的 KL 间隙）。右：Hoeffding 不等式刻画经验均值误差随样本量 n 呈指数级快速集中。](../../figures/math-jensen-kl.png)

*原创示意图。*

## 集中不等式与并集界

有限训练集上的经验均值 $\hat\mu_n=\frac1n\sum_{i=1}^n Z_i$ 离真实期望 $\mu$ 有多近？

- **Markov 不等式**（$X\ge 0,a>0$）：$P(X\ge a)\le\frac{\mathbb E[X]}{a}$。
- **Chebyshev 不等式**（利用方差）：$P(|X-\mu|\ge\gamma)\le\frac{\operatorname{Var}(X)}{\gamma^2}$——对 $n$ 个独立样本均值仅按 $O(1/n)$ 慢速衰减。
- **Hoeffding 不等式**（有界独立同分布 $Z_i\in[0,1]$，如 $0$–$1$ 分类错误指示变量）：
$$
\boxed{P\bigl(|\hat\mu_n-\mu|>\gamma\bigr)\le 2\exp(-2\gamma^2 n).}
$$
尾概率随样本量 $n$ **指数级**衰减！
- **并集界（Union Bound）：** 对任意（即便高度相关的）事件 $A_1,\dots,A_k$，恒有 $P(\bigcup_{i=1}^k A_i)\le\sum_{i=1}^k P(A_i)$。

将 Hoeffding 与并集界联用于含 $k$ 个假设的假设类 $\mathcal H$，立得 $P(\exists h\in\mathcal H:|\hat\varepsilon(h)-\varepsilon(h)|>\gamma)\le 2k e^{-2\gamma^2 n}$，从而证明样本复杂度 $n=O\!\bigl(\frac{1}{\gamma^2}\log\frac{k}{\delta}\bigr)$ 只随模型数量 $k$ **对数增长**。

**CS229 联系：** 交叉熵训练逻辑回归、Softmax 与 [大语言模型](../13-large-language-models-and-transformers.md)；Jensen + KL 支撑 [EM/VAE](../09-clustering-em-and-vae.md) 与 [扩散模型](../11-diffusion-models.md)；Hoeffding + 并集界证明 [泛化与样本复杂度](../08-generalization-and-regularization.md)；反向 KL 约束 [RLVR/PPO](../14-reasoning-in-llms.md)。

## 练习

1. 计算公平硬币 $P=(0.5,0.5)$ 与偏置硬币 $Q=(0.9,0.1)$ 的熵（单位 bit）。
2. 分别计算 $D_{\mathrm{KL}}(P\|Q)$ 与 $D_{\mathrm{KL}}(Q\|P)$（单位 nat），观察二者差异。
3. 设 $X$ 以各 $0.5$ 概率取 $1$ 和 $9$，分别对 $\log X$ 和 $X^2$ 验证 Jensen 不等式。
4. 由 Hoeffding 不等式，至少需多少独立伯努利样本 $n$ 才能保证 $P(|\hat\mu_n-\mu|>0.1)\le 0.05$？

### 参考答案

1. $H(P)=1.0$ bit；$H(Q)=-0.9\log_2 0.9-0.1\log_2 0.1\approx 0.469$ bit（确定性更高）。
2. $D_{\mathrm{KL}}(P\|Q)\approx 0.511$ nat；$D_{\mathrm{KL}}(Q\|P)\approx 0.368$ nat。
3. $\log(\mathbb E[X])=\log 5\approx 1.609 > \mathbb E[\log X]=\log 3\approx 1.099$；$(\mathbb E[X])^2=25 < \mathbb E[X^2]=41$。
4. 令 $2e^{-2(0.01)n}\le 0.05 \implies n\ge \frac{1}{0.02}\ln(40)\approx 185$ 个样本。

**延伸阅读：** [Cover & Thomas 信息论第 2 章](https://web.stanford.edu/class/ee376a/)、[CS229 泛化理论讲义（Ch. 8）](https://cs229.stanford.edu/main_notes.pdf#page=129)。
