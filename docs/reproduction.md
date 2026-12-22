# 实验复算

## 使用仓库中的数据

在仓库根目录使用 Python 3.10 或更高版本。以下命令仅依赖标准库，均可离线运行。

~~~bash
python -B verify.py
python -B -m unittest discover -s tests -v
~~~

第一条命令从历史动作概率重算 24 组候选的分数和接纳决定，核对 480 局对局的动作、反馈、奖励和 token 计数，并重新计算按题配对的置信区间。第二条命令还会用记录中的模型回答回放选技和终止判断，检查程序重建的提示以及处理结果。测试不调用语言模型。

要生成一份可比较的结果副本，可运行以下命令。输出目录应为新目录。

~~~bash
python -B verify.py --out recomputed
~~~

### 读取单个案例

~~~bash
python -B -m rsi_skill_pro.analysis.inspect_case --round M2r5 --seed 971094 --step 10
python -B -m rsi_skill_pro.analysis.inspect_case --round M2r6 --seed 971002 --step 2 --prompt
python -B -m rsi_skill_pro.analysis.clipping
~~~

第一条命令展示技能菜单变化后的选技分歧。第二条命令展示首次反馈后的终止判断及完整提示。第三条命令比较裁剪上界和评分范围对候选排序及接纳的影响。案例说明见[行为分析](observations.md)。

## 数据和统计口径

| 路径 | 内容 |
| --- | --- |
| [candidates.json.gz](../data/candidates.json.gz) | 72 个候选的历史动作、执行技能、优势值和对数概率 |
| [trajectories.json.gz](../data/trajectories.json.gz) | 技能库快照、逐局结果、7,694 步记录和控制器输入输出 |
| [mastermind](../data/mastermind/) 和 [frozenlake](../data/frozenlake/) | 两项任务的候选分组及初始库与演化库的逐题对照 |
| [training_summary.json](../data/training_summary.json) | 训练归档的统计摘要 |
| [results](../results/) | 固定技能库的配对结果、路由变化、裁剪对照与推理环境记录 |

主实验在 6 个历史更新点分别改变评分范围，使用同一批 32 道新题对比两种选择，共 384 局。每题先对 6 个更新点的奖励差取均值，再按题重采样。另有 96 局比较初始库、演化库和替换策略正文的演化库。训练时的测试题和这里的 32 道新题分开统计。

## 完整归档的可选校验

持有解压后的原始归档时，将下面两个路径分别换成包含训练记录和完整评估记录的目录。原始文件由清单校验，输出另存到新目录。

~~~bash
python -B verify.py --training-archive /path/to/training --evaluation-archive /path/to/evaluation
python -B -m tests.check_archive /path/to/training
python -B -m experiments.evaluation.rescore /path/to/training recomputed-training
~~~

训练归档应含有训练日志、技能快照和实验清单。评估归档应含有完整运行目录和清单。仓库中的精简数据可独立用于前面的离线复算。

## 模型实验

[训练入口](../experiments/training/train.py)负责演化技能，[对照入口](../experiments/evaluation/compare.py)负责从冻结的更新点构造配对实验。[智能体](../rsi_skill_pro/agent/)与[交互循环](../rsi_skill_pro/rollout.py)由两者共用。

~~~bash
python -B -m experiments.training.train --help
python -B -m experiments.evaluation.compare --help
~~~

重新生成对局需要 GPU、模型权重、文本编码器、题目划分和相应的完整快照。仓库只保留用于复算的数据。模型实验使用独立工作目录，设置 MODEL_PATH、ENCODER_PATH、TASK 和对应的题目清单 RESERVED。已记录的推理环境见 [inference_metadata.json](../results/inference_metadata.json)。[上游依赖文件](../configs/upstream_requirements.txt) 仅供查阅，版本与本实验有差异。
