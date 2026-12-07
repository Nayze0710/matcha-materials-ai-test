# 数据来源与许可说明

## 1. 原始项目与论文

- 论文：Zhengzhao Lai, Youbin Zheng, Zhenyang Cai, Haonan Lyu, Jingpu Yang, Hong-Qing Liang, Yan Hu, Benyou Wang.
  *Can Multimodal LLMs See Materials Clearly? A Multimodal Benchmark on Materials Characterization.*
  Findings of EMNLP 2025, pp. 4384–4404.
  DOI: [10.18653/v1/2025.findings-emnlp.235](https://doi.org/10.18653/v1/2025.findings-emnlp.235)
- 项目主页 / 代码：<https://github.com/FreedomIntelligence/MatCha>
- 上游快照：main 分支，提交 `fef900719ae08b7cdbd2df90b35331b3649f88d6`（本地以 GitHub 源码 ZIP 方式获取，未复制其 `.git`）

## 2. 数据集

- 数据集主页：<https://huggingface.co/datasets/FreedomIntelligence/MatCha>
- 数据目录：<https://huggingface.co/datasets/FreedomIntelligence/MatCha/tree/main/data>
- 使用的文件：
  - `data/matcha_vqa_inputs.jsonl`（题目、选项、参考答案、图像路径、任务类别、文献许可字段）
  - `data/images.zip`（图像归档）
  - `README.md`（Dataset Card）
- 下载日期：2026-12-07
- 下载渠道：Hugging Face 官方 resolve 地址（本地环境直连 huggingface.co 超时，改用官方镜像 `hf-mirror.com` 的同名路径，文件内容一致）

## 3. 文件哈希（SHA256）

| 文件 | 大小 | SHA256 |
|---|---:|---|
| `images.zip` | 634.8 MB | `1dea6b1065d33ca09266989fecd3543ab7dbfb171b923efd9584e01664021e35` |
| `matcha_vqa_inputs.jsonl` | 1.26 MB | `d80382468646ab7d58ef638780754f5a602e6a2c2a98c0564dfd260ae89bd916` |

本地哈希用于复现比对，不能替代官方完整性校验。

## 4. 数据规模（实测）

- JSONL 记录数：1261
- 展开后的题目总数：1500（一条记录可含多道 vqa）
- 任务类别（topic）：21 类
- 图像类别计数：microscopy 779、graph 324、diffraction 90、parent 68

## 5. 本实验采用的子集规则

只取 MatCha 中与显微组织判读相关的单选题，用于课堂小样本评测：

1. 单图记录且图像类别为 `microscopy`；
2. 图像为可解码的 JPG/PNG；
3. 按 `geometry` 外接矩形裁剪后，最短边 ≥ 96 px、面积 ≥ 20000 px²，
   拉普拉斯方差 ≥ 300，灰度标准差 ≥ 25 且动态范围 ≥ 60（排除模糊、欠曝图像）；
4. 单选题，答案属于真实选项集合，选项字母连续、文本不重复；
5. 固定随机种子 42；每条记录、每张图、每种题干、每篇文献最多取一题；
6. 人工复核后剔除 9 条"裁剪后缺关键标尺/含答案文字/不属材料表征"的记录（见私有 `selection_log.md`）。

最终抽取 10 道题（Q01–Q10），题目与答案严格隔离。

## 6. 许可注意事项

- Dataset Card 标注 **Apache-2.0**，但部分原始论文图像另有独立许可：
  本实验抽中的 10 题中 9 题来源为 CC BY 4.0，1 题来源未标注许可。
- 因此本仓库**不重新发布**原始图片、完整题库、标准答案或逐题答案映射；
  仅公开聚合统计、通用脚本与不含题目内容的说明。
- 原始数据、题目包、答案表、模型回复均保存在本地 `raw_data/` 与 `private/`，
  已被 `.gitignore` 排除。
- 如需对外分发题目或图像，须先核对具体图像的 `article_info.license` 并取得授权。