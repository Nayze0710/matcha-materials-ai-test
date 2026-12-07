# MatCha 显微图像视觉问答小样本评测

用公开的 MatCha 材料表征多模态题库，抽取显微图像单选题，检验一个多模态模型"看图答题"的能力。
本仓库包含题库整理脚本、评分脚本、自测脚本、聚合结果与通用 Skill（不含原始题库、图片与标准答案）。

## 结论（先看这里）

**本次为单模型、5 题小样本：豆包答对 3 题，正确率 60.0%（3/5），有效回答率 100%。**
5 题每题权重 20 个百分点，样本量过小，只能作为流程跑通的初步观察，不能据此评价模型在材料表征任务上的整体水平。

![Accuracy comparison](results/accuracy_comparison.png)

## 1. 数据来源

| 项目 | 内容 |
|---|---|
| 论文 | Lai et al., *Can Multimodal LLMs See Materials Clearly?*, Findings of EMNLP 2025, DOI 10.18653/v1/2025.findings-emnlp.235 |
| 代码 | <https://github.com/FreedomIntelligence/MatCha>（main 分支快照 `fef9007`） |
| 数据 | <https://huggingface.co/datasets/FreedomIntelligence/MatCha>，`data/matcha_vqa_inputs.jsonl` + `data/images.zip` |
| 下载日期 | 2026-12-07 |
| 规模 | 1261 条记录 / 1500 道题 / 21 个任务类别；图像类别 microscopy 779、graph 324、diffraction 90、parent 68 |

文件哈希、许可与子集规则见 [DATA_SOURCE.md](DATA_SOURCE.md)。原始数据与题目包保留在本地 `raw_data/`、`private/`，不进入仓库。

## 2. 方法

数据准备（`prepare_questions.py`）：

1. 逐行解析 JSONL，一条记录可含多道 `vqa`，题目用"记录 ID + vqa 序号"定位；
2. 筛选口径：单图记录、图像类别 `microscopy`、JPG/PNG、单选题且答案属于真实选项、选项字母连续不重复；
3. 裁剪按 `geometry` 外接矩形并把坐标限制在图像内，`geometry` 为空用全图；
4. 图像质量门槛：最短边 ≥ 96 px、面积 ≥ 20000 px²、拉普拉斯方差 ≥ 300（防模糊）、
   灰度标准差 ≥ 25 且动态范围 ≥ 60（防欠曝）；
5. 固定种子 42 抽样，一图一题、一题干一题、一文献一题；抽样顺序用"种子 + 题目标识"生成的
   固定随机键排序，人工剔除某题不会连带换掉其他题；
6. 人工复核剔除 9 条：裁剪后标尺数字缺失、图内文字直接写出答案、裁到相邻子图、内容属生物学体系等；
7. 题目与答案分离：答题只给"裁剪图 + 题干"，标准答案、原始 ID、文献链接只存在私有目录。

答题与评分（`evaluate_results.py`）：

- 每题一张图片 + 固定提示词（P1），第一次正式回答即记录，不追问、不重试；
- 拒答 `REFUSED`、无唯一选项 `INVALID`、网络失败 `ERROR`、未测留空，均如实记录，不用标准答案补齐；
- 按题号一对一匹配，只有"单个合法选项字母"参与对错判断，其余状态单独计数；
- 正确率分母为全部题数；有效回答率 = 合法单字母题数 / 总题数，两者不混用。

## 3. 安装与运行

```powershell
$py = "C:\Users\26734\anaconda3\python.exe"   # 本机 Anaconda 解释器，勿用系统 python

# 依赖（复用已有环境，未安装 PyTorch / Transformers / 任何付费 API）
& $py -m pip install -r requirements.txt

# 1) 整理题库（需把 images.zip 解压到 raw_data/data/images/）
& $py prepare_questions.py --n 5

# 2) 评分与绘图（预测表填好后）
& $py evaluate_results.py

# 3) 评分逻辑自测（人造五题算例，不碰正式数据）
& $py test_workflow.py
```

`prepare_questions.py` 默认生成 10 题；`--n 5` 为小样本实验。若 `private/predictions.csv`
已存在且填过内容，默认不覆盖，需显式加 `--resample`。

## 4. 结果

| 模型 | 总题数 | 答对 | 答错 | 拒答 | 无效 | 失败 | 缺失 | 有效回答 | 正确率 | 有效回答率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 豆包 | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 5 | 60.0% | 100.0% |

| 任务类别 | 题数 | 正确率 |
|---|---:|---:|
| Surface Microstructure Assessment | 2 | 1/2 |
| Characterization Technique Identification | 1 | 1/1 |
| Crystallinity Classification | 1 | 0/1 |
| Defect Type Classification | 1 | 1/1 |

![Topic accuracy](results/topic_accuracy.png)

逐题明细与含标准答案的错误清单保存在本地 `results/evaluation_results.csv` 与
`private/wrong_answers.csv`，**不进入仓库**（逐题对错可能反推答案）。

## 5. 自测

`test_workflow.py` 用人造五题算例（T01–T05）验证评分核心，10 项全部通过：
五题指标、行序无关、大小写与空格规范化、越界字母记无效、多字母与自由文本记无效、
重复编号报错、未知编号报错、答案越界报错、裁剪 100×80→30×30。
详见 [results/test_summary.md](results/test_summary.md)（明确标注为测试数据，非模型结果）。

## 6. 局限

1. 单模型、5 题，无第二组数据，**不构成模型对比**，也不宜与其他同学的正确率直接排名；
2. 每题权重 20 个百分点，分类统计多数类别只有 1 题，无法支撑"哪种模型更强"的结论；
3. 题目经过教学化筛选（显微、单图、清晰度与对比度阈值），与原论文完整基准不可直接比较；
4. 提示词固定为"一个字母 + 一句理由"，与原作者默认评测提示不同；
5. 平台后端版本未披露、是否联网无法确认、图像可能被压缩，且未做重复测量；
6. 选项正确不代表推理正确，错误原因未做人工归因（未从选项字母反推原因）。

## 7. AI 使用声明

- 题库整理脚本、评分脚本、自测脚本、本 README 与 Skill 文件由 AI Agent 辅助编写，均实际运行验证；
- 模型回答由答题平台首次输出后人工记录，未由 AI 生成或补全；
- 未使用任何付费 API，未训练模型，未修改原始题库与图像。

## 8. 目录结构

```text
matcha-materials-ai-test/
├── README.md
├── DATA_SOURCE.md
├── prepare_questions.py
├── evaluate_results.py
├── test_workflow.py
├── requirements.txt
├── .gitignore
├── skills/
│   └── materials-vision-evaluation/
│       └── SKILL.md
└── results/
    ├── dataset_statistics.csv
    ├── dataset_statistics.png
    ├── metrics.csv
    ├── topic_metrics.csv
    ├── accuracy_comparison.png
    ├── topic_accuracy.png
    ├── test_summary.md
    └── report.md
```

`private/`（题目包、答案表、预测表、答题证据）与 `raw_data/`（原始数据）在本地存在，已被 `.gitignore` 排除。