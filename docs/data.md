# 数据来源与实验划分

[项目首页](../README.md) · [实验方法](method.md) · [复现说明](reproduce.md)

数据导入器按固定清单从两个公开 ZIP 中读取指定文件。仓库不含完整原始扫描、设备地址清单、用户运动轨迹或校内原始采集数据。演示只使用公开测点的局部坐标、朝向、累计接入点数量、相对用时和预测坐标。

## OpenHPS · 位置留出

**Maxim Van de Wynckel, Beat Signer.** [OpenHPS: Single Floor Fingerprinting and Trajectory Dataset](https://doi.org/10.5281/zenodo.4744380). Zenodo, 2021-05-09. [发布记录和原始文件](https://zenodo.org/records/4744380) · [Apache License 2.0](OpenHPS-Apache-2.0.txt)

场地位于比利时布鲁塞尔自由大学（VUB）WISE 实验室。这里只使用静止 Wi-Fi 指纹。发布包还包括蓝牙、惯性和运动轨迹数据，导入器不读取这些测量。

| 集合 | 平面位置 | 朝向数 | 指纹序列 | 原始扫描 |
|:---|---:|---:|---:|---:|
| train | 110 | 4 | 440 | 2,653 |
| test | 30 | 4 | 120 | 732 |

按平面位置和朝向组合原始行，先比较时间戳，再用原始行号处理并列。每个序列有 4 至 8 帧。使用训练聚合表的 220 个 WAP 列构建字典，按列忽略缺失值 100。完整窗口均值与发布方聚合表逐列对齐。训练部分采用按位置分组的五折验证，同一位置的四个朝向始终在同一折，正式测试位置不进入选轮。

**地图说明**　[离线底图](../demo/floor.png) 来自原包 `misc/floorplan_medium.png`，保留原图。地图按 `misc/datapoints.svg` 的坐标变换等比例绘制。测点、模型输出和误差标记为本项目添加的独立图层。图中的 102、050 和 086 都是按公开测试聚合表顺序、从 1 开始的查询序号。

## UJI Library · 时间留出

**Germán Martín Mendoza-Silva, Philipp Richter, Joaquín Torres-Sospedra, Elena Simona Lohan, Joaquín Huerta.** [Long-Term Wi-Fi fingerprinting dataset and supporting material, v2.0](https://doi.org/10.5281/zenodo.1309317). Zenodo, 2018-08-17. [发布记录](https://zenodo.org/records/1309317) · [数据论文](https://doi.org/10.3390/data3010003)

按原包 `Readme.txt` 与 `db/Readme.txt` 署名。Copyright © 2018 Universitat Jaume I (UJI)。测量数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原包的示例脚本另列 MIT 许可。此项目使用数据和书架几何，自行实现 Python 处理流程。衍生处理包括批次选择、前缀均值、误差计算、楼层投影和按月聚合。

| 用途 | 月份 | 设备及批次 | 序列数 |
|:---|:---|:---|---:|
| 训练 | 01 | S3，trn02–09 | 768 |
| 选轮 | 01 | S3，trn10–13 | 384 |
| 跨月评价 | 02–25 | S3，tst01–05 | 12,480 |
| 设备对照 | 25 | A5，tst06–10 | 520 |

每批有 `rss`、`crd`、`ids` 和 `tms` 四张表，分别存强度、坐标、序列编号和时间。137 批合计 84,912 行，每六行对应一次静止查询。数据读取时检查坐标、序列前缀与时间的顺序。三条秒位为 60 的时间按分钟起点加毫秒偏移换算。

选轮后以首月全部 1,152 条序列重训。620 个候选地址中，只有首月出现过的 181 个进入最终网络。以楼层和二维坐标标识位置，后续测试含 212 个位置，其中 48 个见于首月。楼层用于分组，误差按平面坐标计算。末月两个设备的对照同时受到时间和采样顺序影响。

## 下载或离线导入

以下命令在项目根目录执行。导入器只使用 Python 标准库，固定版本并检查文件摘要。

```bash
python tools/datasets.py
```

若已经从上述发布记录下载两个原始 ZIP，可以改用本地路径。

```bash
python tools/datasets.py --openhps "2021-05-09_OpenHPS-Single-Floor-Fingerprinting-and-Trajectory-Dataset.zip" --uji "UJI_LIB_DB_v2.zip"
```

默认保存至 `data/OpenHPS/`、`data/Library/`。设置 `WIFI_DATA_DIR` 时，请在导入和运行阶段指向同一个绝对路径。已有完整导入会直接复用，若出现残缺目录，请另选数据目录。使用 `--only openhps` 或 `--only uji` 可单独导入一个包，完整实验需要二者。

原数据与衍生图表的出处以上述记录为准。南京邮电大学为本课程所属学校，实验测点属于公开数据集中的两个场地。

## 校内测量的公开范围

[网格验证](grid.md)只提供跨位置汇总统计和通用算法。采集库、点位与设备对应关系、实测指纹、单次预测、场地地图和现场回放均在课程环境内保留。公开演示中的定位样本仍使用 OpenHPS。
