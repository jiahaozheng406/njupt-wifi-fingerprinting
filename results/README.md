# 结果表与字段

[项目首页](../README.md) · [实验方法](../docs/method.md) · [如何复算](../docs/reproduce.md)

本目录顶层的 11 张表使用公开 Wi-Fi 数据。表中的角度以度计，距离以米计，时间以秒计。`scope` 取 HPS、S3 或 A5，分别表示 OpenHPS、UJI 的主设备跨月序列和末月第二设备序列。

| 文件 | 每一行对应的对象 | 重点字段 |
|:---|:---|:---|
| [accuracy.csv](accuracy.csv) | 评价子集 × 方法 × 扫描窗口 | `arm`、`window`、平均帧数 `avg_scans`、平均时间跨度 `avg_span`、无已知地址数 `blank` |
| [contrasts.csv](contrasts.csv) | 同一批查询上两个方法的差 | `a` 减 `b`，`window=budget` 时将 Stop 与指定固定窗口比较 |
| [stopping.csv](stopping.csv) | 8 种输出规则 × 3 个查询子集 | `same` 和 `different` 按原始首两帧是否逐列一致分组 |
| [stopping_pairs.csv](stopping_pairs.csv) | 逐查询配对的停止策略差异 | `wins` 表示第二种策略误差更低 |
| [equal_budget.csv](equal_budget.csv) | 保持帧数分布的随机分配 | `random_expected` 减 `actual`。Unique 两组也改变了聚合方式 |
| [ablation.csv](ablation.csv) | 固定轮数和扰动次数的成对实验 | `Actual`、`Shuffled`、`RandFixed`、`ActualZero`、`RandZero` |
| [drift.csv](drift.csv) | UJI S3 第 2–25 月，按月汇总 | `coverage=known/total`，`gain=perm-real` |
| [shelves.csv](shelves.csv) | 设备 × 方法 × 窗口的几何校正 | `inside` 为校正前落入书架数，`under2_rate` 为误差 ≤ 2 m 样本中的落入比例 |
| [stress.csv](stress.csv) | 全窗功率偏移或地址删除 | `level` 对偏移单位为 dB，对删除为百分数。`distinct` 为查询数，`repeats` 为重复数 |
| [retention.csv](retention.csv) | 强度分层与窗口的地址保留率 | `count / universe` 按完整指纹中每次出现的地址计数 |
| [folds.csv](folds.csv) | 开发集折外诊断与测试诊断 | `n` 为当前子集大小，`repeated` 为原集合中首对相同的查询数 |

## 指标

- `n` 为参与统计的误差值个数。随机删除重复试验的观测数多于独立的查询数。
- `mean`、`median`、`rmse`、`p90` 和 `maximum` 分别为平均距离、中位距离、均方根距离、90% 分位距离和最大距离。
- `within2` 与 `within5` 是误差不超过 2 m 与 5 m 的比例，范围为 0–1。
- `groups` 为重采样组数。用位置或月份作为成组单位，`low` 与 `high` 为 10,000 次重采样的 2.5% 与 97.5% 分位点。
- `gain` 是逐查询误差之差的平均值。`wins`、`losses` 和 `ties` 分别记录正差、负差和绝对值不超过 1e−7 m 的差。

## 回放数据

[frames.js](../demo/frames.js) 按 1–120 排列公开测试序列。每条记录包含参考坐标 `xy`、朝向 `heading`、首对重复标志、两种规则的停止帧和四个累计窗口。各帧的 `ms` 是相对第一帧的毫秒数，`aps` 为累计已知地址数，`dae`、`perm` 和 `knn` 为三种模型的二维预测。页面重点显示 True-DAE 和 WKNN。原始时钟、接入点地址和强度向量不在该文件中。

完整逐样本表在本地运行后写入 `runs/<name>/results/`。公开字段选择逻辑见 [snapshot.py](../tools/snapshot.py)。

## 校内网格汇总

[网格实验](../docs/grid.md)以格为距离单位。以下五张表单独存放，不进入公开数据训练与复算流程。

- [comparison.csv](grid/comparison.csv)　单窗结果及不同的训练覆盖条件。
- [neighbors.csv](grid/neighbors.csv)　相同五折下的 KNN、WKNN 均值。
- [prefix.csv](grid/prefix.csv)　固定 229 个起点，一至四个窗口的累计估计。
- [stress.csv](grid/stress.csv)　强弱地址删减、整体偏移与零值重训。
- [paired.csv](grid/paired.csv)　前项减后项以及按位置重采样的 95% 区间。
