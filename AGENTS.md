# Context Check 协作指南

本文件适用于整个项目。用中文向用户简要说明做了什么、如何验证、还缺什么。涉及代码时保留英文标识符。优先阅读 [README.md](README.md) 中的分档、样本和评分说明。

## 先确定你在做什么

- **只负责出题**时，交付能跑的候选题生成器和独立测试。不要只交几条聊天提示词，也不要直接改动已发布试卷。下文有文件命名和代码接口。
- **负责审题**时，先只看可见题面，独立求解，再与参考答案比对。记录反例、歧义和触发种子。优先补能复现问题的测试。
- **负责把题接入平台**时，完成组卷、版本隔离、界面、预算、测试与文档的联调。候选模块不会自动显示在网页里。
- **作为被测模型**时，只使用提供的题面。不要查看本项目的生成器、测试、样例、数据库和参考答案。读过答案的会话不能再当作盲测样本。

用户如果直接指定了工作范围，以本次任务为准。多模型合作时先检查工作区内已有改动，不覆盖别人的文件。

## 给出题模型的任务

让本地模型和不同版本的 GPT、Claude 能用同一张试卷进行比较。优先设计能够区分强模型的原创题。先列出已有题型，避免把换名字、换数字当成新题型。

```sh
python3 -B -c "from cc.suite import build; print(*[(q['id'],q['category'],q['title']) for q in build('expert',42)],sep='\n')"
```

1. 每批选择一个独立、未占用的英文前缀，例如 `causal_a`。新增 `cc/causal_a.py`、`tests/test_causal_a.py`。文件与题目 ID 均使用自己的前缀。多个模型并行时各自拥有不同的前缀，避免同时修改注册表和公共评分器。
2. 在模块说明里写明每道题测什么、最容易犯什么错、标准答案如何得到、有什么边界。未指定数量时，优先完成少量经独立验证的题型。
3. 每个模块导出 `build(seed: int) -> list[dict]`。同一题型跨种子保持 ID、类别和位置稳定。每题用独立的局部随机源，例如 `random.Random(f"causal_a/v1/{seed}/rule")`。种子范围 0 到 9,999,999。避免时间、全局随机状态、Python 的 `hash()` 或集合遍历顺序影响题面。
4. 调用 [cc/suite.py](cc/suite.py) 的 `_case(name, category, title, prompt, expected, budget)`。它会生成 `id`、`category`、`title`、`messages`、`max_tokens`、`expected`、`kind` 和 `input_chars`。每题只有一条独立的 user 消息，任何必需条件都要写入消息正文，不能依赖标题、前一道题或外部资料。
5. 沿用现有九个类别之一，分别为 `math`、`reasoning`、`coding`、`workflow`、`context`、`data`、`science`、`spatial`、`language`。要新增类别时先说明现有分类缺了什么。
6. 高难题可参考现有的 4,096 至 12,288 个生成 token 预算。预估题面字符数、参考求解复杂度和最坏生成开销。生成器和标准答案必须可以在普通电脑上快速、离线计算。平台会在打开页面时生成题库，避免无界重试或大规模穷举。

### 接口示例

以下片段只展示接法，实际题目需要更有区分度。把 `solve` 和 `render` 换成模块内部实现。参考答案和求解过程只留在本地。

```python
import random

def build(seed):
    from .suite import _case
    r = random.Random(f"causal_a/v1/{seed}/rule")
    instance = generate(r)
    return [_case("causal_a_rule", "data", "规则冲突下的归因",
                  render(instance), solve(instance), 8192)]
```

- 字符串答案需要题面说清大小写、顺序、分隔和输出格式。整数与 JSON 题会自动补格式要求。分数优先用最简整数对，明确正分母和零的表示。JSON 数组顺序、键集合、标量类型必须明确，禁止多余字段或重复键。
- 解不唯一时规定严格的取舍顺序，或要求返回所有解的规范化集合。写清空集、平局、边界是否包含、索引基数、单位、舍入、时区、同一时刻事件先后等真正影响答案的规则。需要多解验证器或容差判分时独立设计，不能放宽旧试卷评分。
- 难度来自多约束推理、辨别信息不足、反事实、边界条件、跨证据合并或最优解证明。避免靠含糊措辞、超长抄写、超低 token 上限制造失败。可优先补因果识别、反例构造、跨轮状态推演、实验设计和程序语义等现有题覆盖较少的技能。
- 只用原创或具备使用授权的材料，优先合成数据。不要把私有日志、人名账号、真实地址、密钥、答案提示或可直接反推整套答案的生成代码塞入题面。不要执行模型生成的程序、命令或工具调用。

## 验题标准

从 [tests/test_logic.py](tests/test_logic.py)、[tests/test_operations.py](tests/test_operations.py) 和 [tests/test_lab.py](tests/test_lab.py) 学习如何做独立复核。

- **独立性**　测试应从 `case["messages"][0]["content"]` 解析输入，再用另一种方法求出答案。例如生成器用动态规划，测试用小规模枚举。不能只从生成器读取 expected 再原样比对。空解、并列最优和最小规模都要覆盖。
- **可复现性**　至少检查种子 0、42、913、9,999,999 和连续三个种子。核对同种子结果相同、不同种子题面有实际变化、ID 不冲突、JSON 序列化往返不改变类型。生成有死循环风险的题要有上限和明确的失败处理。
- **防误判**　`suite.grade(case, suite.answer(case))` 应通过。还要验证错误数值、遗漏限制、错误顺序、空正文和错误 JSON 类型等应被拒绝的回答。输出截断、拒绝和接口错误由 [cc/core.py](cc/core.py) 处理，不能作为智力下降的证据。
- **公平性**　验证不同模型收到同一题面，输出预算、工具权限、温度和推理强度有记录。只有实测后才能声称具备区分度。未跑过的 GPT、Claude 型号写“未验证”，不能伪造排名或样本。

## 集成正式题库

先确认用户要修改正式试卷还是只收集候选题。已发布题库对已有运行和历史基线有影响。

- v1 基础套题与压力题在 [cc/suite.py](cc/suite.py)。v2 入口为 [cc/challenge.py](cc/challenge.py)，题源分别是 [logic](cc/logic.py)、[programming](cc/programming.py)、[operations](cc/operations.py)、[lab](cc/lab.py)。
- v2 的 `challenge` 是 `PICKS` 指定的前 12 题，`expert` 是 40 题，`robust` 是 40 个题型各 3 个不同实例，共 120 题。重复题面按步长 3 重抽，记录 `case_seed`。不要把新增模块直接拼进 v2 或只删掉 40 题断言。
- 要发布新套题，优先使用独立档位键和版本号，保留旧组卷、重放和评分路径。题意、预算、答案或判分规则发生变化时要隔离历史基线。变更 `suite.VERSION` 会改变部分旧题的随机输入。
- 核对 `cc/core.py` 的 `LABELS`、`version`、`catalog`、`cases` 和定时白名单，`cc/suite.py` 的 `build`，`app.py` 的试卷与判分接口，以及 `web/app.js` 的档位、预算、组卷统计与对比逻辑。检索硬编码的 12、40、120、每卷分母和现有档位键。大额评测默认仅手动启动。
- 同步更新 README、相关测试和 `verify_sample.py`。旧样例必须仍可复查。无答案试卷只允许输出题目 ID、标题、分类、上限和消息等公开字段。手动判分不写入自动巡检基线。

## 验收与交付

项目使用 Python 3.9+ 标准库、SQLite 和原生网页。无需 pip 或 npm 安装依赖。以下命令均在项目根目录执行，Windows 可把 `python3` 换成 `py -3`。

```sh
python3 -B -m unittest discover -s tests -v
python3 -B verify_sample.py
node --check web/app.js
```

Node 仅用于前端语法检查。HTTP 测试短暂绑定本机回环端口，不调用真实模型。要单独验证候选模块，可运行 `python3 -B -m unittest tests.test_causal_a -v`，替换为实际前缀。测试网页时用独立目录和空闲端口，例如 `python3 -B app.py --data-dir ./data/dev --port 8722`。

日常实例地址为 `http://127.0.0.1:8721/`。出题和验题时不需要读写真实数据库、重启用户服务、启动定时巡检、访问付费 API 或提交远程仓库。不要提交 `data/`、环境变量文件、私有导出或临时密钥。实机评测只在用户授权范围内进行。

交付时列出题目 ID、能力维度、生成预算、独立校验方法、测试结果、已知局限，明确说明是“候选题”还是“已接入平台”。若有其他模型在并行出题，给集成人员留出清晰的合并清单。
