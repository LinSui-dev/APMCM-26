> 过时设计草稿，不是现行口径。正式模型、参数和数字见 `shared/p5/derived`、`analysis/paper_sections_p3p4p5.md` 和 `analysis/p5_note.md`。本文的 1 km 需求点、7 天保障期、删边情景和两阶段 CVaR 方案均未被采用。

# P5 设计：洪涝情景下的应急物资调配（Supply Allocation）

题目在选址 / 物资调配 / 运输路径 / 居民疏散 四者中任选其一。我们选**物资调配**，并把它
写成"多仓库、多品类、带路网损毁情景的两阶段模型"，p3 的新增淹没范围同时充当**需求空间**
与**路网损毁空间**——这是本题各问能够串成一条线的关键。

## 1. 数据与符号

| 符号 | 含义 | 来源 |
|---|---|---|
| $i \in I$ | 需求点：将研究区按 1 km 网格切分，淹没比例 > 0 的网格 | P3 `newflood_final_20260716.tif` |
| $j \in J$ | 供应点（仓库）：市级储备库 + 乡镇转运点（候选） | OSM 道路/POI + 行政区 |
| $k \in K$ | 物资品类：饮用水、食品、帐篷/棉被、医疗包 | 假设参数，需与观测区分 |
| $p_i$ | 需求点人口 | WorldPop 2020 UNadj 100 m（按淹没比例加权） |
| $d_{ik}$ | 需求量 = $p_i \cdot \rho_k \cdot T$，$T$ 为保障天数（取 7 天） | $\rho_k$ 见 §4 |
| $s_{jk}$ | 仓库 $j$ 品类 $k$ 的库存 | 假设参数 |
| $c_{ij}$ | 路网最短路运输时间（min），损毁边赋大值或删除 | OSM + 淹没叠加 |
| $Q, V$ | 单车容量、可用车辆数 | 假设参数 |
| $t_{ij}$ | 单车单程时间 | $c_{ij}$ |

## 2. 决策变量

- $x_{ijk} \ge 0$：$j \to i$ 的品类 $k$ 运量
- $y_{ij} \in \{0,1\}$：是否启用 $j \to i$ 路径
- $u_{ik} \ge 0$：需求点 $i$ 品类 $k$ 的缺货量
- $z_{ij} \in \mathbb{Z}_{\ge 0}$：该路径派车数

## 3. 模型（第一阶段：确定性）

$$\min \; \alpha\sum_{i,k} w_k\,u_{ik} \;+\; \beta\sum_{i,j} c_{ij}\frac{\sum_k x_{ijk}}{Q} \;+\; \gamma\sum_{i,j} y_{ij}$$

s.t.

$$\sum_j x_{ijk} + u_{ik} = d_{ik}, \quad \forall i,k \qquad \text{(需求满足/缺货)}$$
$$\sum_i x_{ijk} \le s_{jk}, \quad \forall j,k \qquad \text{(库存) }$$
$$x_{ijk} \le d_{ik}\,y_{ij}, \quad \sum_k x_{ijk} \le Q\,z_{ij}, \quad \sum_j z_{ij} \ge n_i$$
$$\sum_{i,j} z_{ij} \le V \qquad \text{(车辆总数)}$$
$$\frac{\max_i \text{cov}_i - \min_i \text{cov}_i}{\overline{\text{cov}}} \le \epsilon \quad \text{或} \quad \text{Gini}\le \epsilon \qquad \text{(公平性)}$$

其中 $\text{cov}_i = \sum_k (d_{ik}-u_{ik}) / \sum_k d_{ik}$，$w_k$ 为品类紧急权重。

**为什么需要公平性约束**：单纯最小化"加权缺货量"会放弃偏远小村（单位运输成本高），
在应急场景里不可接受；用覆盖率极差或 Gini 约束把"效率 vs 公平"显式化，是做 Pareto 前沿的抓手。

## 4. 参数（须在论文里与观测严格区分）

参考 Sphere Handbook / 国内应急储备标准，按"每人每天"取：

| 品类 | 单位需求 $\rho_k$ | 说明 |
|---|---|---|
| 饮用水 | 15 L/人/日 | Sphere 最低 15 L（含饮用+基本卫生） |
| 食品 | 0.5 kg/人/日 | 2100 kcal 口粮折算 |
| 帐篷/棉被 | 1 套/户，户≈3.2 人 | 一次性 |
| 医疗包 | 1 包/50 人 | 一次性 |

$T=7$ 天，$\alpha:\beta:\gamma = 1000:1:10$（缺货 1 单位 = 1000，运输 1 车时 = 1），
这些是**假设参数**，论文中单列一张表并做 ±30% 敏感性。

## 5. 第二阶段：路网损毁情景（这是本题的加分项）

洪水同时决定了"哪里有需求"和"哪里路断了"。构造 3 个情景：

- $S_1$：无路网损毁（乐观，仅淹水体不影响通行）
- $S_2$：淹没水深代理下，与淹水体相交的道路边速度 ×0.3（谨慎通行）
- $S_3$：相交边直接删除（悲观，桥梁/低洼路段中断）

两阶段随机规划：第一阶段决定仓库启用与预置量（here-and-now），第二阶段在各情景下调配
(recourse)，目标为期望总代价 + CVaR$_{0.9}$。求解用 HiGHS（`scipy.optimize.milp`），
情景数 3、节点数约 100–300，规模可控。

## 6. 交付物

```
shared/p5/
  network/build_graph.py      OSM → 路网图，叠加淹没 → 三情景边权
  demand/build_demand.py      1 km 网格 × WorldPop × 淹没比例 → d_ik
  model/milp.py               两阶段模型 + HiGHS 求解
  model/scenarios.py          敏感性/Pareto
  figures/                    路网+淹没图、调配方案图、Pareto 前沿
  results/*.csv
```

## 7. 与 P4 的接口

P4 的暴露量（人口/建筑/道路/医院/避难所）直接成为 P5 的 $p_i$、$d_{ik}$ 与路网权重，
所以 P4 只要产出**逐 1 km 网格的暴露表**，P5 就能自动接上。
