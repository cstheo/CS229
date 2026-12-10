# 基础模型、LoRA、表征学习与 RAG

**CS229 Spring 2026 · Part V（生成模型与基础模型）** · [English](../en/12-foundation-models-and-representation-learning.md)  
[课程录像：Lecture 12](https://www.youtube.com/watch?v=_kREM2UAiJ8) · [Stanford 讲义：Chapters 15–16](https://cs229.stanford.edu/main_notes.pdf#page=192)

前置复习：[神经网络架构](06-neural-networks-architecture.md)。

> **核心主旨：** 基础模型范式将机器学习拆分为海量自监督**预训练（Pretraining）**与轻量**适配（Adaptation）**两个阶段——借助一套通用骨干网络，通过线性探针、低秩适配（LoRA）、对比学习嵌入与检索增强生成（RAG）赋能千行百业下游任务。

## 预训练与适配谱系

预训练在海量（多为无标注）数据上最小化自监督损失 $L_{\mathrm{pre}}(\theta)=\frac1n\sum_{i=1}^n\ell_{\mathrm{pre}}(x^{(i)},\theta)$ 得到 $\hat\theta$；适配阶段则在少量下游数据（$n_{\mathrm{task}}\ll n$）上迁移：

| 适配方法 | 更新参数 | 核心优势与权衡 |
| --- | --- | --- |
| **线性探针（Linear Probing, LP）** | 冻结 $\phi_{\hat\theta}$，仅训练线性头 $w$ | 极快、保护预训练表征；当下游需新特征时表达受限 |
| **全量微调（Full Finetuning, FT）** | 同时更新 $w$ 与 $\theta$（$\theta\leftarrow\hat\theta$） | 表达力最强；但在 OOD 分布偏移下易发生**特征畸变**，且优化器显存大 |
| **LP-FT（先探针后微调）** | 先冻结 $\theta$ 训好 $w$，再联合微调 | 避免随机初始化预测头在前期大梯度破坏预训练特征，OOD 泛化更优 |
| **LoRA（低秩适配）** | 冻结 $W_0$，仅训低秩增量 $\Delta W=\frac{\alpha}{r}BA$ | 适配器极小（$r(d_{\mathrm{in}}+d_{\mathrm{out}})\ll d_{\mathrm{in}}d_{\mathrm{out}}$），适合多租户共享部署 |

### 低秩适配（LoRA）
对预训练线性层 $h=W_0 x$（$W_0\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$），LoRA 冻结 $W_0$，仅训练秩 $r\ll\min(d_{\mathrm{in}},d_{\mathrm{out}})$ 的两个低秩矩阵 $B\in\mathbb R^{d_{\mathrm{out}}\times r},A\in\mathbb R^{r\times d_{\mathrm{in}}}$，常令初始 $B=0$ 以保证起始输出严格等于原模型：

$$
\boxed{h = W_0 x + \frac{\alpha}{r}BAx}
$$

- **系统层真相（CS229 §15.2）：** LoRA 显著削减了**可训练参数的梯度与优化器状态显存**，但**不会减少**冻结基座权重 $W_0$ 的存储、反向所需的激活显存以及主干前/反向计算量（FLOPs）。其最大的生产价值在于**多租户共享推理与训练**——多用户共用显存中同一份基座权重，从 CPU/GPU 内存毫秒级热切换极轻量的专属 LoRA 适配器。

![左：LoRA 冻结预训练基座权重并并行学习低秩更新分支。右：对比学习在单位超球面上拉近正样本对、推开负样本对，支撑几何余弦检索。](../figures/foundation-lora-retrieval.png)

*原创示意图。*

## 对比表征学习（SimCLR）

在无标注条件下，**对比学习**训练编码器 $\phi_\theta$ 使同一样本的两种随机数据增强 $(\hat x^{(i)},\tilde x^{(i)})$（**正样本对**）内积尽可能大，不同样本的增强 $(\hat x^{(i)},\tilde x^{(j)})$（**负样本/随机样本对**）内积尽可能小。对大小为 $B$ 的批次：

$$
\boxed{L_{\mathrm{pre}}(\theta)=-\sum_{i=1}^B \log\frac{\exp\!\bigl(\phi_\theta(\hat x^{(i)})^T\phi_\theta(\tilde x^{(i)})\bigr)}{\exp\!\bigl(\phi_\theta(\hat x^{(i)})^T\phi_\theta(\tilde x^{(i)})\bigr)+\sum_{j\ne i}\exp\!\bigl(\phi_\theta(\hat x^{(i)})^T\phi_\theta(\tilde x^{(j)})\bigr)}}
$$

本质上这是一个 $B$ 分类交叉熵任务：要求模型从 $B-1$ 个干扰项中准确辨认出同源增强视图。

## 语义检索与检索增强生成（RAG）

归一化嵌入将信息检索转化为**向量空间近邻搜索**（余弦相似度 $s(q,d)=\phi_\theta(q)^T\phi_\theta(d)$），无需字面关键词重合即可命中语义相关文档。

- **近似近邻索引（ANN）与存储协同：** 暴力 $O(Nm)$ 扫描在大规模语料上过慢，工程上采用 **HNSW** 图索引、向量量化、倒排索引（IVF）或**基于聚类中心的 ANN**——CS229 特别指出：当向量存于**对象存储 / NVMe 外存**时，先检索小型质心索引再按簇发起少量大块顺序读，可避免图遍历带来的大量随机 I/O 往返延迟。
- **检索评测指标：**
  - $\operatorname{Recall}@k(q)=|R(q)\cap\hat R_k(q)|/|R(q)|$（不区分排序先后）。
  - **NDCG@k** 通过位置折损 $\operatorname{DCG}@k=\sum_{j=1}^k\frac{s^*(q,d_{i_j})}{\log_2(j+1)}$ 除以理想排序 $\operatorname{IDCG}@k$，显式奖励高相关文档排在更前面。
- **检索增强生成（RAG）：** 先从外部语料库检索 Top-$k$ 片段 $\hat R(q)$，再令大语言模型以 $y\sim p_\psi(y\mid q,\hat R(q))$ 条件生成。知识更新从此变为**更新外部语料/索引**，无需昂贵的模型重训。

## 核心洞察

- **LoRA 并非让微调后的权重变低秩：** $W_0$ 依然满秩，低秩的只是相对基座的变化量 $\Delta W=BA$。
- **存储介质直接决定检索算法形态：** 纯 DRAM 场景下 HNSW 图遍历占优，而盘/对象存储场景更偏好“粗粒度聚类 + 大块批量读取”以摊薄存储访问延迟。
- **RAG 解耦了“参数化推理”与“非参数化记忆”：** 成为连接 LLM 推理与底层向量/文档存储系统的核心架构接口。

*基于 CS229 Spring 2026 官方讲义（`sources/notes.pdf`，Ch. 15–16）与公开录像整理。*
