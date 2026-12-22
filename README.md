# Skill-Pro 第七阶段实验复核

我们想知道，智能体给新技能打分时，该看整局动作，还是只看旧版技能亲自执行的动作。这里收录第六阶段的训练与执行代码、第七阶段的对照代码、可离线复算的数据和两个能逐步核对的例子。

先看 [两页进展说明](docs/SkillPro_第七阶段组内核对.pdf)，再按下列步骤检查。第七阶段固定模型、历史候选和技能库快照，单独比较每轮接纳后在新题上的表现。各轮从历史快照重新开始。实验没有让新规则沿着后续轮次继续演化。

## 参与核对的同学从这里开始

在本目录运行，使用 Python 3.10 以上版本和标准库，无需模型、网络或 GPU。Linux 或 macOS 可用 python3，Windows 也可用 py。

```bash
python verify.py
python clip_check.py
python inspect_case.py --round M2r6 --seed 971002 --step 2 --prompt
python inspect_case.py --round M2r5 --seed 971094 --step 10
```

- 第一条核验 72 个候选的分数与入库选择、480 局的动作哈希和奖励、32 题的配对差及重采样结果。成功时打印主差值 0.013671875。默认只读取包内数据。
- 第二条单独检查放宽裁剪上界后有多少候选改分、改第一名、改变是否接纳或改了最终入库技能。
- 第三条对比控制器收到第一次反馈时的输入与回答。第 252 号请求的终止条件要求此时停止，实际返回 CONTINUE。两边的开局技能不同。追加 --prompt 会显示选技和终止提示。
- 第四条只显示选技输入差异。第 10 步之前的技能、动作、反馈都相同，菜单里多了一个从未调用的开局技能。旧技能从 ReActDecision 换成 StructuredCoT_v1。奖励从 0.375 升至 0.500，均未解题。把题号换成 971049，可见选技改变但动作和奖励均未改变的例子。

需要另存复算结果时使用 `python verify.py --out recomputed`。目标目录须尚未创建。手头也有两份完整解压归档时，可选用以下命令逐项比对精简数据与原件。路径分别指向含 trainM1 的目录和含 run01 的目录。

```bash
python verify.py --phase6 ../SkillPro_Phase6 --original ../SkillPro_Phase7
```

## 看哪个文件

| 关注点 | 文件和入口 |
| --- | --- |
| 每轮怎样演化技能 | [train6.py](study/phase6/v2/train6.py) 与 [skill_evolution.py](study/phase6/v2/skill/Skills/skill_evolution.py) |
| 历史概率、优势、按执行技能保留动作 | [recheck.py](study/phase7/recheck.py) 的 group_data，独立复算见 [gate_check.py](gate_check.py) |
| 生成成对的技能库、维护、锁定题目、正文替换 | [phase7.py](study/phase7/phase7.py) 的 decisions、policies、execute、score |
| 激活时长与硬上限 | [play6.py](study/phase7/reference/blind/play6.py) 的 play 与 [run.py](study/phase7/reference/blind/skill/run.py) 的 _should_terminate |
| 菜单与选择 | [skill_pool.py](study/phase7/reference/blind/skill/Skills/skill_pool.py) 的 select_skill 和 _select_by_llm |
| 24 组候选，含 7 处入库变化 | [M_groups.csv](study/phase7/data/M_groups.csv) 和 [M_changed.csv](study/phase7/data/M_changed.csv) |
| 逐题、分支、路由分歧 | [cases.csv](results/cases.csv)、[summary.json](results/summary.json)、[routing.csv](results/routing.csv) |
| 上界敏感性 | [clip_check.py](clip_check.py) 与 [clip.json](results/clip.json) |
| 建议先查什么 | [审查问题](docs/核对清单.md) |

## 两批题是怎么比较的

[第六阶段逐题表](study/phase7/data/M_paired.csv) 的 B 和 C1 两列对应训练种子 62261 的初始库和第 8 轮末库。第七阶段在新题上重新对比这两份库，详见 [第七阶段汇总](results/summary.json) 的 B 和 C。请分别在每一批内部计算差值。

| 测试批次 | 题数 | 初始库奖励 | 演化库奖励 | 奖励差 | 初始库通关 | 演化库通关 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第六阶段 | 32 | 0.4023 | 0.5117 | +0.1094 | 1 | 2 |
| 第七阶段 | 32 | 0.4375 | 0.4766 | +0.0391 | 1 | 1 |

下面的主实验另行检验了改变评分范围的效果。两个问题分别看，避免把首次训练得到的平均奖励和后续新题的基线混用。

## 如何解释结果

主实验用 32 道新题，每题在 6 个历史更新点比较 full 和 matched，共 384 局。另 96 局比较初始库 B、第一种子第 8 轮末库 C 和 C_old_steps。后者只将一个 ReActDecision_v1 的动作策略步骤恢复为父版，控制器仍使用当前版本。它检验这段文字改变对整局的影响。三项差值的 95% 区间均跨零。

full 主对照保留历史整局动作。matched 只保留父技能实际执行的动作，分母随保留步数改变。两边使用相同的整局长度、原始基线、裁剪以及最高分严格大于零的接纳门槛。主差值按题先平均六轮，再对 32 题等权平均。每轮权重相同，固定种子 62262 按题成对重采样 5000 次。结果刻画这几份固定技能库在不同题目上的波动。不能将 480 局当成 480 个独立样本。

[Skill-Pro 论文表 3](https://arxiv.org/pdf/2602.01869#page=8) 对应的最近比较是 B 与 C。原论文在 Mastermind-v0 上报告固定初始技能 0.482，完整方法 0.606。附录 B.3 指出 TextArena 主模型为 Gemma-2-9B。本项目使用 Qwen2.5-7B-Instruct，执行协议与训练长度也有差异。这里的 3.03% 是 matched 相对 full 的平均奖励变化，和这项论文消融分开解读。

## 导出范围与来源

- Git 历史由实验归档整理而成。phase6-review 和 phase7-review 是两个阶段的源码快照，review-v1 增加了离线复算工具，review-v1.1 补全两批测试题的对照说明。标签只描述本次整理，服务器原始提交记录未随包导出。数据含已评测过的题号、动作、技能和局部提示，请仅在项目团队内使用，后续正式盲测另选新题。
- study 下保留归档内相关源文件。上游为 [Miracle1207/Skill-Pro](https://github.com/Miracle1207/Skill-Pro/tree/3be7a9be2d4c024d132efe394d537404eba7e4c8)，[上游许可](study/phase7/reference/blind/skill/LICENSE) 随源码保留。根目录的四个 Python 脚本由本次复核新增。
- data/gates.json.gz 由第六阶段 Mastermind 的两份事件日志提取，保留状态哈希、技能身份、动作、回报、逐步对数概率与评分。data/study.json.gz 来自第七阶段锁定计划、逐局逐步日志和请求记录，保留决策所需的终止及选技提示、动作、反馈与用量。可用 Python gzip 和 json 直接读取。未打包服务器配置、权重、模型缓存、完整训练归档或原始 token 序列。
- 此仓库用于读代码和复算已完成的实验。重新推理需要第六阶段完整快照、环境和模型权重。服务器版本见 [preflight.json](study/phase7/preflight.json)。上游 requirements.txt 只作为来源记录。复算无需安装其中依赖。

## 可以交给 Codex 的审查任务

> 先读 README.md 和 docs/核对清单.md。在本目录运行 python verify.py 和两个 inspect_case.py 示例。只读检查第 252 号请求的终止判断、M2r5 的 7 处第 10 步改选、24 组候选重评分，以及统计是否按 32 题配对。区分已证实的实现问题、模型行为和待验证假设，每项给出文件、函数和案例编号。不要启动训练、联网、推送或修改原始资料。
