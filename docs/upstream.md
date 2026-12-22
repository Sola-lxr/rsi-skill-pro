# 上游代码与引用

智能体实现改编自 [Mi 等人的 Skill-Pro](https://github.com/Miracle1207/Skill-Pro/tree/3be7a9be2d4c024d132efe394d537404eba7e4c8)。[原始 MIT 许可](../rsi_skill_pro/agent/LICENSE)随代码保留，适用于上游代码及其衍生部分。

[rsi_skill_pro/agent](../rsi_skill_pro/agent) 包含技能库、演化、控制器和动作概率计算。这里保留了实验使用的技能标识、逐步日志和动作分词校验。[legacy_pool.py](../rsi_skill_pro/legacy_pool.py) 用于对照早期按技能名称选择的行为。

[上游依赖表](../configs/upstream_requirements.txt) 是上游版本的记录。配对实验实际使用的版本见 [inference_metadata.json](../results/inference_metadata.json)。离线复算只依赖 Python 标准库。

## 论文

```bibtex
@inproceedings{mi2026skillpro,
  title     = {Skill-Pro: Learning Reusable Skills from Experience via Non-Parametric PPO for LLM Agents},
  author    = {Mi, Qirui and Ma, Zhijian and Yang, Mengyue and Li, Haoxuan and Wang, Yisen and Zhang, Haifeng and Wang, Jun},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)},
  year      = {2026},
  note      = {Spotlight},
  url       = {https://arxiv.org/abs/2602.01869}
}
```
