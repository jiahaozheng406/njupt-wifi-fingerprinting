# 运行与复现

[项目首页](../README.md) · [数据导入](data.md) · [结果字段](../results/README.md)

## 选择入口

| 目标 | 命令或文件 | 准备工作 |
|:---|:---|:---|
| 查看 120 条历史预测 | 打开 [demo/index.html](../demo/index.html) | 下载整个仓库，保留同目录文件 |
| 重算主要结果 | `python run.py verify` | Python 3.10 标准库 |
| 跑单元测试 | `python -m unittest discover -s tests -v` | 安装 Python 依赖，无需训练与数据 |
| 从零训练 | `python run.py reproduce --jobs 2` | 导入两套公开数据 |
| 对照复跑输出 | `python run.py compare` | 已完成相应实验 |
| 调整输入并重新预测 | `python run.py serve` | 已训练，保留数据、预处理结果、策略与权重 |

## 本机环境

参考运行使用 64 位 Python 3.10 与 CPU。训练部分使用 PyTorch 2.7.1、NumPy 2.2.6、scikit-learn 1.6.1。建议创建独立环境。所有命令都在仓库根目录执行。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果当前终端不允许激活脚本，可将后续命令中的 `python` 换为 `.\.venv\Scripts\python.exe`。

**Linux 或 macOS**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**导入及训练**

```bash
python tools/datasets.py
python run.py reproduce --name baseline --jobs 2
```

默认运行名为 `baseline`。完整运行拒绝覆盖同名目录。内存紧张时可用 `--jobs 1`，它控制训练并行数。各工作进程将矩阵运算线程数设为 1。无需 GPU。数据包也支持[离线导入](data.md)。

## 各阶段的输入输出

| 阶段 | 作用 | 主要产物 |
|:---|:---|:---|
| [radio](../src/radio.py) | 按时间构造可见均值与位置分组 | prepared/ 下的 NPZ 和样本索引 |
| [train](../src/train.py) | 两地各训练 7 种方案，选择轮数并用 5 个种子重训 | weights/ 下 70 份权重，logs/ 下的选择记录 |
| [evaluate](../src/evaluate.py) | 近邻基准、神经网络、阈值搜索、成组区间 | HPS 与 LIB 的逐查询预测、均值和差值 |
| [controlled](../src/controlled.py) | 五种固定轮数干预，各场地五个种子 | 50 份诊断权重及配对汇总 |
| [duplicates](../src/duplicates.py) · [probe](../src/probe.py) | 重复帧、折外验证与位置影响 | 停止策略结果、同预算比较 |
| [stress](../src/stress.py) | 信号偏移、地址失效、滑动窗口与跨月变化 | 失效曲线、时间序列、跨设备配对 |
| [replay](../src/replay.py) · [cases](../src/cases.py) | 本机 HTTP 逐帧请求与单因素干预 | service.json、HTTP_positions.csv、live_cases.csv |
| [plots](../src/plots.py) · [shelf_map](../src/shelf_map.py) · [floors](../src/floors.py) · [case_maps](../src/case_maps.py) | 误差分布、空间分析及书架投影 | figures/ 下的 20 组 PNG、PDF、数据和索引 |

输出均位于 `runs/<name>/`。仅需重画时，可以单独执行以下阶段。先运行 plots 再运行三个地图阶段，确保图表索引完整。

```bash
python run.py stage plots
python run.py stage shelf_map
python run.py stage floors
python run.py stage case_maps
python run.py compare
python tools/snapshot.py --run runs/baseline
```

最后一条命令在运行目录下生成 `snapshot/`，只按预设字段导出表格、回放数据与配图。重绘的字体可能随操作系统变化，图题使用 Times New Roman 和宋体，缺少时采用可用的替代字体。

## 本机推断接口

```bash
python run.py serve --port 8799
```

浏览器打开 [本机页面](http://127.0.0.1:8799/)。选择查询与帧号后，可以移动功率偏移滑块、删除地址、改变近邻数或导出当前结果。页面读取公开数据，不启用设备扫描。

| 操作 | 在第 3 帧观察到的结果 |
|:---|:---|
| 102 号、K = 5、原始输入 | DAE 4.169 m，WKNN 0.754 m |
| 102 号、所有可见信号 −6 dB | DAE 5.587 m，WKNN 6.957 m |
| 102 号、复位后移除 WAP_152 | DAE 4.534 m，WKNN 0.761 m |
| 050 号、K 从 5 调到 9 | DAE 保持 4.290 m，WKNN 从 1.613 m 变为 1.669 m |

**请求示例**　`GET /sample?id=HPS-TE00102` 只用于取得历史案例。下面的 Python 片段从案例中取前三帧，将观测和 K 发送给 `POST /predict`。推断接口不接收样本号、参考坐标或朝向。

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8799"
with urlopen(base + "/sample?id=HPS-TE00102", timeout=5) as response:
    case = json.load(response)
payload = {"frames": case["frames"][:3], "k": 5}
request = Request(
    base + "/predict",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=5) as response:
    result = json.load(response)
print(result["stop"], result["guard"], result["tracks"][-1]["xy"])
```

每帧包含递增的整数毫秒数 `ms` 和非空的 `signals` 字典。信号强度满足 −127 ≤ RSSI < 0，K 取 1 到 20。单次请求包含 1–4 帧。任何帧都需要至少一个模型已知地址。非法 JSON 返回 400，字段、帧数、时序或取值异常返回 422。尚未满足规则时，停止帧返回 null。

## 核对范围

`verify` 从演示坐标计算三种方法的四帧距离指标，检查停止统计、样本规模和跨月加权均值。`compare` 额外读取本机的运行目录，按字段比对 11 份公开表格与 480 个前缀，数值容许绝对或相对差 1e−5。计时不参与一致性判断。若平台导致数值差异，命令会指出首个存在差异的表、行和列。

回环测试涵盖 480 个真实前缀请求、17 个异常输入和 28 个重载检查。具体耗时受机器负载影响，记录在本次运行的 `logs/service.json`。HTTP 处理时间和手机等待无线扫描的时间分别统计。
