# 智能工厂多机器人任务调度

本项目使用 Python 和 Webots 模拟工厂内的运输任务。调度器选择机器人与任务的配对，路径规划和运动控制模块负责执行。项目提供 9 种调度器、3 个负载场景，以及可重复使用的任务清单。

[仿真演示视频](webots_video/smart_factory.mp4) · [Webots 场景](worlds/smart_factory.wbt) · [评分配置](config/formal_1800/calibration.json)

| 场景 | 机器人数量 | 平均任务到达间隔 |
| --- | ---: | ---: |
| A | 3 | 30 秒 |
| B | 5 | 15 秒 |
| C | 8 | 8 秒 |

## 快速开始

以下命令在仓库根目录的 PowerShell 中执行。已验证的环境为 Windows、Python 3.12 和 Webots R2023b。单模型训练、独立评估和自动化测试只需要 Python 依赖。仓库未附带训练好的权重。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B scripts/verify_workflows.py -v
```

如果 PowerShell 限制激活脚本，可用 `.\.venv\Scripts\python.exe` 代替下文的 `python`。示例中的 `-B` 可以避免更新仓库中的 Python 字节码缓存。

先用同一场景和验证种子比较 FCFS 与 GraphPPO。每次运行包含 1,800 秒**仿真时间**，实际耗时取决于设备与场景负载。

```powershell
python -B scripts/evaluate.py --scheduler FCFS --scenario A --seed 31000
python -B scripts/train.py --scheduler GraphPPO --objective count --scenario A --seed 21000 --rounds 1 --output-dir results/demo_graphppo
python -B scripts/evaluate.py --scheduler GraphPPO --objective count --model results/demo_graphppo/model.npz --scenario A --seed 31000
```

训练结束后，`results/demo_graphppo/` 下有最终模型、模型身份文件、`training.json` 和各回合的 `episodes/` 记录。评估命令会打印完成任务数、效用分数和 `summary.json` 路径。默认评估目录为 `results/validation/`，按数据分区、调度器、目标、模型哈希、场景和种子分开保存。

一次训练适合验证安装和模型读写。比较算法性能时应覆盖多个场景和种子，并明确模型的训练预算。

## 选择调度器

| `--scheduler` | 训练或准备方式 | `--model` 文件 |
| --- | --- | --- |
| `FCFS` | 先到先服务 | 无 |
| `NearestNeighbour` | 最近邻 | 无 |
| `TrafficHungarian` | 交通代价与匈牙利匹配，可离线优化代价系数 | `model.json` |
| `LearnedHungarian` | 学习配对代价后进行匈牙利匹配 | `model.npz` |
| `GraphImitation` | 从专家决策学习图边评分 | `model.npz` |
| `GraphPPO` | 图策略与近端策略优化 | `model.npz` |
| `DQN` | 深度 Q 学习 | `model.pkl` |
| `RainbowDQN` | Rainbow DQN | `model.npz` |
| `NeuralSARSA` | 神经网络 Expected SARSA | `model.pt` |

### 训练单个模型

`scripts/train.py` 使用固定的默认超参数。每轮按指定场景运行一个种子，下一轮种子加一。`--scenario all` 每轮依次运行 A、B、C。每次训练请指定新的或空的输出目录。需要自动调参、断点续跑和多阶段选模时，使用下文的严格实验流程。

```powershell
python -B scripts/train.py --scheduler DQN --objective utility_v2 --rounds 2 --output-dir results/dqn_utility
python -B scripts/evaluate.py --scheduler DQN --objective utility_v2 --model results/dqn_utility/model.pkl
python -B scripts/train.py --scheduler NeuralSARSA --device cpu --output-dir results/sarsa
python -B scripts/evaluate.py --scheduler NeuralSARSA --model results/sarsa/model.pt
```

NeuralSARSA 支持 `--device cpu`、`cuda` 和 `auto`。默认使用 CPU。训练时只对运行环境已处理的决策更新状态。评估时冻结参数。

TrafficHungarian 默认导出当前目标的解析策略描述文件。指定 `--generations` 和 `--population` 可使用可分离 CMA-ES 搜索系数。每一代的所有候选都使用相同的训练任务，评估使用另一组种子。

```powershell
python -B scripts/train.py --scheduler TrafficHungarian --objective utility_v2 --generations 1 --population 2 --output-dir results/traffic
python -B scripts/evaluate.py --scheduler TrafficHungarian --objective utility_v2 --model results/traffic/model.json
```

### 评估指标

- `count` 以仿真结束前完成的任务数为目标。
- `utility_v2` 使用优先级加权完成率、时效、排队和路径效率，基础权重分别为 50%、30%、10% 和 10%，再根据截止时间计算扣分。具体实现见 [dual_objective.py](controllers/factory_supervisor/dual_objective.py)。
- 每次 `evaluate.py` 同时输出 `completed_tasks` 和 `utility_score_deadline_v2`。对有模型的调度器，`--objective` 应与训练时一致，默认值为 `count`。
- 独立仿真复用任务、调度和路径规划逻辑。物理碰撞数据需要运行 Webots。两种环境的结果应分别汇总。
- 评估会检查模型身份和内容哈希。复制主流程的模型时，请一并保留同名的 `.identity.json` 文件。只加载可信来源的模型，尤其是 `.pkl` 文件。

## Webots 物理仿真

单独安装 Webots。场景使用 R2023b 的 PROTO 资源，首次加载可能需要联网。启动脚本优先查找 `WEBOTS_HOME`、Windows 默认安装目录和系统 PATH，也可用 `--webots` 指定可执行文件。

```powershell
$env:WEBOTS_HOME = "C:\Program Files\Webots"
python -B scripts/run_experiments.py --scheduler FCFS --scenario A --seed 42 --duration 42
python -B scripts/evaluate.py --runtime webots --scheduler FCFS --scenario A --seed 61000
```

第一条 Python 命令用于检查控制器连接和结果写入。输出位于 `results/webots/` 下的独立子目录，包括 `experiment_*.json` 和 `.webots_runtime/` 日志。短仿真没有正式效用评分。

第二条命令使用正式任务清单运行 1,800 秒，输出经过校验的 `result.json` 和 `summary.json`。重复同一命令时，只有符合当前模型、任务清单和评分配置的结果才能复用。评估已训练的模型时可使用以下命令。

```powershell
python -B scripts/evaluate.py --runtime webots --scheduler GraphPPO --objective count --model results/demo_graphppo/model.npz --scenario A --seed 61000
```

启动器会在结果目录创建临时场景，用当前 Python 解释器通过本机 TCP 启动外部控制器。连接失败时，先检查 `.webots_runtime/` 中的 `webots_*.log`、`robot_1_*.log` 和 `factory_supervisor_*.log`。Webots 启动失败会报错并退出。

## 严格的 1,800 秒实验流程

[run_strict_1800_workflow.py](scripts/run_strict_1800_workflow.py) 保留项目的正式实验范围。GraphPPO、RainbowDQN、DQN、LearnedHungarian 和 GraphImitation 各训练两个目标，共 10 个模型。最终评估另含 FCFS 和 NearestNeighbour 两种基线。NeuralSARSA 与 TrafficHungarian 通过上面的单模型命令单独运行。

| 阶段 | 当前流程使用的种子 | 用途 |
| --- | --- | --- |
| `standalone_tuning_training` | 11000–11004 | 训练调参候选 |
| `standalone_tuning_validation` | 12000–12001 | 选择超参数 |
| `standalone_training` | 21000–21199 | 独立训练 |
| `standalone_validation` | 31000–31001 | 冻结模型验证 |
| `webots_finetune` | 41000–41009 | Webots 微调 |
| `webots_regression` | 51000–51001 | 微调前后配对回归检查 |
| `final_evaluation` | 61000–61005 | 最终物理评估 |

任务清单位于 [config/formal_1800/manifests](config/formal_1800/manifests/)。表中列出脚本实际使用的范围，目录中还包含备用清单。启动严格流程时会检查校准数据和清单，一旦发现已登记的清单哈希不一致就停止。

### 限制运行量

以下命令分别只新增一个训练回合和一个基线评估回合。训练从调参阶段开始。`--max-standalone-episodes` 不统计验证回合。限制为 0 时可检查已有进度，达到限制后状态为 `stopped_at_requested_run_limit`。

```powershell
python -B scripts/run_strict_1800_workflow.py --phase standalone --max-standalone-episodes 1 --output-dir results/strict_demo
python -B scripts/run_strict_1800_workflow.py --phase baselines --max-evaluation-runs 1 --output-dir results/baseline_demo
```

### 完整训练、微调和评估

完整流程耗时较长，仅最终评估就包含 12 个策略 × 3 个场景 × 6 个种子，共 216 个 Webots 回合。建议先运行上面的有限回合命令。

```powershell
python -B scripts/run_strict_1800_workflow.py --phase all --output-dir results/formal --report-path results/formal/report.md
```

也可以按阶段执行，以下四行共用一个实验目录，按顺序运行。

```powershell
python -B scripts/run_strict_1800_workflow.py --phase standalone --output-dir results/staged
python -B scripts/run_strict_1800_workflow.py --phase fine-tune --output-dir results/staged
python -B scripts/run_strict_1800_workflow.py --phase baselines --output-dir results/staged
python -B scripts/run_strict_1800_workflow.py --phase evaluate --output-dir results/staged --report-path results/staged/report.md
```

独立训练每 5 个 A/B/C 完整轮次进行验证，通常在第 20 至 200 轮间根据收敛条件结束。Webots 微调最多 10 轮。微调与回归阶段可分别使用 `--max-fine-tune-episodes`、`--max-regression-runs` 控制新增运行量。`evaluate` 会复用合格的基线结果，也可自行补跑基线。

中断后使用相同的输出目录和阶段重新执行。可查看 `workflow_state.json` 中的 `status`、`stage`、`current` 和 `error`。严格流程需要自己的调参记录和检查点，请将它与单模型输出目录分开。

| 相对实验目录的路径 | 内容 |
| --- | --- |
| `headless/<策略>/` | 调参、训练、验证及独立模型 |
| `webots_fine_tune/<策略>/` | 微调模型、回归检查及最终选定模型 |
| `evaluation/episodes/<策略>/<场景>/<种子>/result.json` | 单回合物理评估 |
| `evaluation/baselines_evaluation.json` | 两个基线的汇总 |
| `evaluation/all_schedulers_evaluation.json` | 完整评估及两个目标的排名 |

完整汇总生成后，可以只重新生成 Markdown 报告。仅有完整基线汇总时，追加 `--baselines`。

```powershell
python -B scripts/generate_strict_1800_report.py --output-dir results/formal --report-path results/formal/report.md
```

正式排名会排除出现备用调度器提交、无效输出或调度超时的策略。报告仍列出这些策略及相关计数。两个基线参与两组排名，每个学习模型只参与对应训练目标的排名。

## 代码位置

- [controllers/factory_supervisor](controllers/factory_supervisor/) 包含场景配置、任务生成、调度器、训练环境、路径规划和指标计算。
- [controllers/robot_controller](controllers/robot_controller/) 负责单台机器人的运动与传感器控制。
- [scripts](scripts/) 提供训练、评估、Webots 启动和报告生成入口，使用 `--help` 查看参数。
- [scripts/verify_workflows.py](scripts/verify_workflows.py) 检查数据分区、模型读写、缓存、奖励守恒和报告排名。测试使用临时目录，不会启动 Webots。
- `results/` 保存本地模型、结果和日志，默认由 Git 忽略。
