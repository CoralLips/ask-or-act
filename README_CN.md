# Ask or act

[English](README.md)

用户说“用平时那个”，助手面前却有两个可能的工作区。直接选一个会承担出错代价，问一句又会打断用户。`ask-or-act` 计算每个候选问题的回答能让决策改善多少，再与提问成本比较。它返回一个可以直接选择的动作，或一个问题和收到各个答案后该选的动作。库只依赖 NumPy，实际动作由调用方执行。

## 试用

在项目目录中使用 Python 3.10 或以上版本的虚拟环境。`python -m pip install -e .` 安装库，`python -m pip install -e ".[dev]"` 同时安装测试和绘图工具。

```python
import numpy as np
from ask_or_act import Question, VOIRouter

prior = [0.6, 0.4]
reward = np.eye(2)
question = Question("Which workspace?", [[0.9, 0.1], [0.1, 0.9]])
router = VOIRouter()
decision = router.decide(prior, reward, [question], c_ask=0.10)
assert decision.question == "Which workspace?" and decision.response_actions == (0, 1)
assert router.decide(prior, reward, [question], c_ask=0.30).question is None
```

选对得 1 分，立即行动的期望收益是 0.60。问完再按回答选，扣除打断成本前的期望收益是 0.90。提问最多值得花 0.30，成本到 0.30 时直接行动。运行 `python examples/cli_demo.py --demo` 可看[离线演示](examples/cli_demo.py)，去掉 `--demo` 就能输入自己的别称。[LLM 适配示例](examples/llm_adapter.py) 同时演示如何接入意图概率以及兼容 OpenAI 格式的单 token 标签分数。

## 什么时候适合用

先列出可能的意图、各个意图下每种操作的收益，以及用户对候选问题给出各个回答的概率。提问成本和收益使用相同单位。回答概率矩阵的每一行代表一个意图，每一列代表一个回答。需要澄清时，收到回答后执行 `response_actions[reply_index]` 对应的动作。可以直接行动时使用 `action`。

学习用户反复使用的别称时，收到明确反馈再更新跟踪器。用另外一组用户或对话的已标注数据拟合温度，传入整数目标下标，温度宜用默认网格 0.15–3.00 或同等量级。本版有两个输入边界：非整数下标会被转换为整数，极小的正温度可能产生非有限值。

如果可能的意图列不全，或者缺少回答可靠性和错误代价的估计，算出的优先级可能失真。多轮追问还要评估后续决策。必须由用户确认或授权的操作，应由调用方实施相应检查。

## 基准结果

**工具路由仿真。** 用训练时未见的 80 个模拟用户、5,760 轮请求评估。下表的提问成本为 0.20，规划时使用的回答噪声与生成时相同，平均成本越低越好。[完整结果](results/agent.json)

| 跟踪器配合 VOI | 提问率 | 总体成本 | 稳定用户 | 习惯变化用户 |
|---|---:|---:|---:|---:|
| PositiveCount | 38.14% | 0.5873 | 0.5578 | 0.6168 |
| ContextualAssoc | 36.39% | 0.5709 | 0.5422 | 0.5996 |
| TwoTimescalePRD | 35.42% | 0.5747 | 0.5555 | 0.5938 |

ContextualAssoc 配合 VOI，每轮比按风险拟合的阈值少花 0.00989。按用户配对重抽样，VOI 减阈值的 95% 区间为 [−0.01697, −0.00319]。换成同时按风险和回答质量拟合的更强阈值，差值为 −0.00531 [−0.01336, +0.00209]，区间包含零。成本为 1.00 时，高估回答可靠性让 VOI 比直接行动每轮多花 0.02037 [0.00323, 0.03735]。[实验设计](STAGE1_BENCHMARK.md)

![六种策略的成本和提问率，以及稳定用户和习惯变化用户的比较](assets/agent_pareto.png)

**Hawkins 真人指称游戏回放。** 12,192 轮的目标和点击来自 127 对真人搭档。对澄清问题的回答由模型模拟。下表中，错误动作成本为 1，提问成本为 0.10，规划和模拟均采用 10% 的回答出错率。温度和阈值分别按搭档划分五折。差值按每轮平均成本计算，95% 区间按搭档配对重抽样，以已拟合的策略为条件。[完整结果](results/hawkins.json)

| 校准后的跟踪器 | VOI 提问率 | VOI 成本 | 阈值成本 | VOI 减阈值 [95% 区间] |
|---|---:|---:|---:|---:|
| PositiveCount | 34.40% | 0.26493 | 0.26781 | −0.00288 [−0.00490, −0.00079] |
| ContextualAssoc | 35.35% | 0.26557 | 0.26963 | −0.00406 [−0.00591, −0.00225] |
| TwoTimescalePRD | 32.01% | 0.26536 | 0.27190 | −0.00654 [−0.00904, −0.00381] |

原始阈值比较复用了各折留出的校准概率。我们额外做了嵌套检验，把测试搭档同时排除在温度拟合和阈值训练之外。ContextualAssoc 的差值缩小至 −0.00348 [−0.00543, −0.00157]，另外两项差值和区间在报告精度下相同。[可复算的嵌套检验](tests/test_hawkins_nested_sensitivity.py)

未经校准的 PositiveCount 在 58.21% 的轮次提问，每轮比阈值多花 0.00941 [0.00687, 0.01204]。回放给出的是指定回答机制下的效果。真实部署时，用户如何回答、提问怎样改变后续对话，都需要另行观察。[回放方法](benchmarks/HAWKINS_REPLAY.md)

![三个跟踪器在校准前后的路由成本比较](assets/hawkins_calibration.png)

**ConFETTI 工具对话。** 在 109 段对话的 343 个首步决定中，文本模型配合拟合阈值，与参考动作的一致率为 80.17%，始终调用工具为 79.30%。增益为 0.87 个百分点，95% 区间为 [−3.03, +4.69]。对话只记录了实际首步，缺少用户对其他问题的回答以及其他动作的成本，因此无法用这组数据估计澄清能省多少成本。[完整结果](results/confetti.json) · [数据选取与署名](benchmarks/CONFETTI.md)

## 复现

```sh
python -m pytest -q
python run_benchmarks.py --only check
python run_benchmarks.py --only agent
python run_benchmarks.py --only confetti
python run_benchmarks.py --only hawkins --hawkins-data /path/to/experiment2
python scripts/plot_pareto.py
```

从[锁定版本的原始数据](https://github.com/hawkrobe/conventions_model/tree/efafcf84e27bb5fb0a3f681f80a63cd5eb0c5f21/data/experiment2) 取 `allClicks.csv` 和 `allDrops.csv` 放在同一目录。将环境变量 `HAWKINS_DATA` 指向该目录，即可在 pytest 中运行需要真人数据的测试。加载时会验证两份文件的哈希。缺少数据时，仅跳过依赖这两份文件的测试。绘图读取仓库中的 JSON，无需另行下载 Hawkins 数据。

## 论文与许可

相关综述是 Chengyi Liang 的 *Formal models of understanding and semantic information: Construction, use, and communication*。配套的第二篇研究稿为 *What Carries from One Inference to the Next? Predictive Fit, Mechanism Tests, and Decision Accuracy across Four Behavioral Tasks*。第二篇的认知模型比较与本项目的工程基准使用各自的评估方法。[第一篇论文](https://doi.org/10.5281/zenodo.24460714) · [第二篇预印本](https://doi.org/10.5281/zenodo.24594966)

原创软件采用 [MIT 许可](LICENSE)。随项目分发的 ConFETTI 数据沿用原作者的 [CC BY 4.0 许可](benchmarks/confetti_data/LICENSE)。
