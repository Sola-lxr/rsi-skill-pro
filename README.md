# RSI-Skill-Pro

本项目研究智能体递归自我改进（RSI）中的技能验证。智能体从历史经验中生成新技能后，**怎样判断把它加入技能库，能否让智能体在新任务上表现得更好？**

我们基于 [Skill-Pro](https://github.com/Miracle1207/Skill-Pro) 比较两种评分方法。假设一局游戏由规划技能负责开局，推理技能负责后续决策。评估新版规划技能时，**整局评分**使用这局的全部动作，**执行归因评分**只使用旧版规划技能实际执行的动作。

## 实验结果

在 Mastermind-v0 上，我们固定 Qwen2.5-7B-Instruct 的模型参数、候选技能和接纳门槛，只改变参与评分的历史动作。24 组候选中，有 7 组的入库决定发生变化。

我们从 6 个历史更新点分别构建两份技能库，在相同的 32 道新题上进行配对测试。

| 评分方法 | 平均奖励 | 通关局数 | 重复动作率 | 总 token 消耗 |
| --- | ---: | ---: | ---: | ---: |
| 整局评分（`full`） | 0.4518 | 6 / 192 | 14.54% | 396 万 |
| 执行归因评分（`matched`） | 0.4655 | 10 / 192 | 10.45% | 470 万 |

执行归因评分下的平均奖励相对提高 3.03%，同时多消耗了 18.6% 的 token。按题配对计算，平均奖励差为 +0.0137，95% 置信区间为 [−0.0156, +0.0436]。现有结果尚不足以确认收益能稳定复现。

## 当前研究重点

- **技能的执行范围。** 部分规划技能只根据开局动作获得评分，实际对局中却连续执行了 8 步。收到反馈以后，继续使用开局技能还是切换到其他技能，哪种选择能带来更高的收益？
- **技能库对选择的影响。** 在一组对照中，新增技能从未被调用，但智能体在 32 道题中的 7 道改选了其他已有技能，其中 2 道的奖励发生变化。我们希望在接纳新技能前就能评估这种影响。

## 离线复算

使用 Python 3.10 或更高版本，在仓库根目录运行以下命令。脚本读取已有实验记录，只依赖 Python 标准库，无需 GPU 或模型权重。

```bash
python -B verify.py
```

复算覆盖 384 局评分对照和 96 局技能库与策略文本对照，共 480 局。

[结果汇总](results/summary.json)、[逐题奖励差](results/cases.csv)、[选技变化](results/routing.csv)、[裁剪上界对照](results/clip.json)。

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [rsi_skill_pro](rsi_skill_pro/) | 智能体、技能库、对局执行与离线分析 |
| [experiments](experiments/) | [技能训练](experiments/training/)与[配对评估](experiments/evaluation/) |
| [configs](configs/) | 环境配置与上游依赖记录 |
| [data](data/) | 候选评分数据、对局轨迹和分任务统计 |
| [results](results/) | 逐题结果、评分对照和推理环境记录 |
| [tests](tests/) | 回归测试和归档校验 |
| [docs](docs/) | [实验概览](docs/experiment_summary.pdf)、[复算说明](docs/reproduction.md)和[行为分析](docs/observations.md) |

运行回归测试可检查评分规则、实验数据和选技与终止判断的回放结果。

~~~bash
python -B -m unittest discover -s tests -v
~~~

## 相关工作

本项目基于 [Skill-Pro: Learning Reusable Skills from Experience via Non-Parametric PPO for LLM Agents](https://arxiv.org/abs/2602.01869)。上游代码版本与引用信息见[来源说明](docs/upstream.md)。
