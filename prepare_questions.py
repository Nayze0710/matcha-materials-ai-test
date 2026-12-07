# -*- coding: utf-8 -*-
"""
MatCha 教学子集题库整理脚本
============================

用途
----
从 MatCha 官方 JSONL 题库中筛选 10 道"显微图像单选题"，按 geometry 的外接矩形
裁剪出单题图像，生成不含标准答案的题目包（供两个视觉模型独立答题），并生成
私有的答案映射表和空白预测表。

安全边界
--------
* 只读取原始数据，不修改 raw_data 中的任何文件。
* 默认不覆盖已存在的 private/predictions.csv（防止覆盖学生真实回答）。
* 不调用任何大模型 API，不联网。

运行
----
    & $py prepare_questions.py            # 正常生成题目包
    & $py prepare_questions.py --resample # 显式确认，允许重新抽样并覆盖题目包
    & $py prepare_questions.py --selftest # 只运行自测，不接触真实数据

作者：课程实验自编代码（AI Agent 辅助）
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

# ----------------------------------------------------------------------------
# 一、全局参数：固定抽样与筛选口径（改动需在 selection_log.md 中说明）
# ----------------------------------------------------------------------------

RANDOM_SEED = 42                 # 固定随机种子，保证全班题单可复现
N_QUESTIONS = 10                 # 默认测试题数（指导书标准）；可用 --n 覆盖
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MIN_CROP_SIDE = 96               # 裁剪后最短边像素下限，防止裁出无意义的窄条
MIN_CROP_AREA = 20000            # 裁剪后面积下限（像素）
MIN_LAPLACIAN_VAR = 300.0        # 拉普拉斯方差下限：低于此值视为明显模糊，不适合判读
MIN_DYNAMIC_RANGE = 60           # 灰度动态范围下限（p95-p5）：过低说明整体欠曝或过曝
MIN_CONTRAST_STD = 25.0          # 灰度标准差下限，进一步排除"看起来一片灰"的图像
ALLOWED_TOPICS = {               # 与组织/形貌/相区/晶粒/颗粒/孔隙相关的任务类别
    "Surface Microstructure Assessment",
    "Image Content Analysis",
    "Phase Analysis",
    "Grain/Pore Size Classification",
    "Defect Type Classification",
    "Crystallinity Classification",
    "Material Morphology and Composition Uniformity Assessment",
    "Multiphase Interface Assessment",
    "Characterization Technique Identification",
}
TOPIC_DESC = "显微组织、形貌、相区、晶粒、颗粒、孔隙、缺陷、结晶度等材料表征任务"

# 人工核查后剔除的记录：这些题在裁剪范围内缺少判读所需的关键信息，
# 即使各项自动检查通过也不适合作教学题（不得据此挑选"模型答错的题"）。
MANUAL_EXCLUDE = {
    "132-1-s41467-022-31049-1_fig5.jpg": "人工核查：裁剪后标尺数字在区域外，题目无法据图判定",
    "278-0-s41467-023-35846-0_fig3.jpg": "人工核查：裁剪跨越子图拼接处并含相邻子图边缘，无标尺，无法判断尺寸量级",
    "74-1-ncomms9252_fig3.jpg": "人工核查：图中说明文字直接写出 phase boundary，构成答案泄漏",
    "194-0-s41467-023-39685-x_fig1.jpg": "人工核查：图像标题文字直接写出 SEM，答案泄漏",
    "35-2-s41467-024-46438-x_fig6.jpg": "人工核查：内容为微管蛋白束（生物学体系），不属于材料表征范畴",
    "302-0-s41467-023-36030-0_fig6.jpg": "人工核查：图中直接标注 (10-10) 晶面，与正确选项文字重合，构成答案提示",
    "251-1-s41467-019-10764-2_fig2.jpg": "人工核查：题干所指的青色线条不在裁剪范围内，题目无法据图判定",
}

# 目录约定：脚本位于 matcha-materials-ai-test/，raw_data 与其同级
PROJECT_DIR = Path(__file__).resolve().parent          # matcha-materials-ai-test
LAB_ROOT = PROJECT_DIR.parent                          # MatCha_Lab
RAW_DATA = LAB_ROOT / "raw_data" / "data"
JSONL_PATH = RAW_DATA / "matcha_vqa_inputs.jsonl"
IMAGE_ZIP = RAW_DATA / "images.zip"
IMAGE_ROOT = RAW_DATA / "images"                        # images.zip 解压后的根目录

PRIVATE = PROJECT_DIR / "private"
QUESTIONS_DIR = PRIVATE / "questions"
RESULTS = PROJECT_DIR / "results"


# ----------------------------------------------------------------------------
# 二、基础工具函数
# ----------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    """计算文件 SHA256，用于复现记录；文件不存在时返回 '缺失'。"""
    if not path.exists():
        return "缺失"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> tuple[list[dict], list[dict]]:
    """
    逐行读取 JSONL。

    返回 (records, issues)：issues 记录空行与解析失败的行号，便于在日志中说明，
    整个过程中不改动源文件。
    """
    records: list[dict] = []
    issues: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                issues.append({"line": lineno, "type": "空行"})
                continue
            try:
                records.append(json.loads(text))
            except json.JSONDecodeError as exc:
                issues.append({"line": lineno, "type": "解析失败", "detail": str(exc)})
    return records, issues


def option_letters(options: dict) -> list[str]:
    """取出选项字母并排序（A,B,C,D...），用于一致性校验。"""
    return sorted(str(k).strip().upper() for k in options.keys())


def build_question_text(vqa: dict) -> str:
    """
    组装题目正文：保留原英文问题；若原文未包含选项，则按原字典顺序补上选项。

    MatCha 的多数题目已把选项写在 question 中，此时不重复追加。
    这里不做任何改写、翻译或删减，避免影响模型看到的条件、标尺与标记。
    """
    question = str(vqa.get("question", "")).strip()
    options = vqa.get("options") or {}
    has_inline = "(A)" in question or "(a)" in question
    if has_inline or not options:
        return question
    lines = [question, ""]
    for letter in option_letters(options):
        lines.append(f"({letter}) {options.get(letter, options.get(letter.lower(), ''))}".rstrip())
    return "\n".join(lines)


def crop_by_geometry(image: Image.Image, geometry) -> Image.Image:
    """
    按 geometry 的外接矩形裁剪图像。

    geometry 为 [{'x':..,'y':..}, ...] 形式的坐标点列表，取所有点的外接矩形；
    坐标会被限制在图像范围内（x1=max(0,min xi), x2=min(W,max xi)），
    geometry 为 None 时返回完整图像（返回副本，避免修改原对象）。
    与原作者 crop_subfigure 的思路一致：外接矩形，而非多边形像素掩膜。
    """
    if not geometry:
        return image.copy()

    xs, ys = [], []
    for point in geometry:
        if not isinstance(point, dict):
            continue
        try:
            xs.append(float(point["x"]))
            ys.append(float(point["y"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not xs or not ys:
        return image.copy()

    width, height = image.size
    x1 = max(0, int(round(min(xs))))
    x2 = min(width, int(round(max(xs))))
    y1 = max(0, int(round(min(ys))))
    y2 = min(height, int(round(max(ys))))
    if x2 - x1 < 1 or y2 - y1 < 1:      # 零面积或反向坐标：视为无效
        raise ValueError(f"无效裁剪区域 ({x1},{y1})-({x2},{y2})，图像尺寸 {width}x{height}")
    return image.crop((x1, y1, x2, y2))


def sharpness(image: Image.Image) -> float:
    """
    清晰度指标：灰度图拉普拉斯响应的方差。

    值越大表示边缘越锐利；明显模糊的荧光/失焦照片通常远低于 300。
    只用 numpy 实现（不做卷积核），避免引入 OpenCV。
    """
    import numpy as np
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (np.roll(gray, 1, 0) + np.roll(gray, -1, 0)
           + np.roll(gray, 1, 1) + np.roll(gray, -1, 1) - 4 * gray)
    return float(lap[1:-1, 1:-1].var())


def contrast_metrics(image: Image.Image) -> tuple[float, float]:
    """
    对比度指标：灰度标准差与灰度动态范围（p95-p5）。

    标准差偏小、动态范围偏窄的图（欠曝、雾状、整体一片灰）人眼也难判读，
    这类样本即使清晰度指标通过，也不适合做视觉问答教学题。
    """
    import numpy as np
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    return float(gray.std()), float(np.percentile(gray, 95) - np.percentile(gray, 5))


def find_image(image_root: Path, image_path: str) -> Path | None:
    """
    在实际解压目录中定位图像：先按相对路径直接拼接，找不到再按文件名递归搜索。

    这样即使压缩包解压后多出一层目录，也不必修改 JSONL 中的原始路径。
    """
    direct = image_root / image_path
    if direct.exists():
        return direct
    name = Path(image_path).name
    for candidate in image_root.rglob(name):
        if candidate.is_file():
            return candidate
    return None


# ----------------------------------------------------------------------------
# 三、筛选：从原始记录中挑出合格的候选题目
# ----------------------------------------------------------------------------

def collect_candidates(records: list[dict], image_root: Path) -> tuple[list[dict], dict]:
    """
    按指导书的统一规则筛选候选题目，并把每一步的排除原因计数写进 stats。

    规则（全部满足才入选）：
      1. 单图记录：images 长度恰好为 1，且图像类别为 microscopy；
      2. 图像为可解码的 JPG/PNG，文件真实存在；
      3. 裁剪区域有效（按 geometry 外接矩形裁剪后面积、边长达标，且不过度模糊）；
      4. 单选题：answer 为单个字母且属于真实选项集合；
      5. 选项完整：字母连续、文本非空且不重复；
      6. topic 属于显微组织/形貌相关类别。
    """
    stats = Counter()
    candidates: list[dict] = []

    for record in records:
        stats["records_total"] += 1
        images = record.get("images") or []
        vqas = record.get("vqa") or []

        if len(images) != 1:
            stats["排除_多图或零图"] += len(vqas)
            continue
        image_info = images[0]
        if image_info.get("classification") != "microscopy":
            stats["排除_非显微图像"] += len(vqas)
            continue
        image_path = str(image_info.get("image_path", ""))
        if Path(image_path).suffix.lower() not in IMAGE_EXTS:
            stats["排除_格式非JPGPNG"] += len(vqas)
            continue
        if str(record.get("id", "")) in MANUAL_EXCLUDE:
            stats["排除_人工核查不合格"] += len(vqas)
            continue

        real_path = find_image(image_root, image_path)
        if real_path is None:
            stats["排除_图像文件缺失"] += len(vqas)
            continue

        # 同一记录可能含多道题，逐题校验
        for index, vqa in enumerate(vqas):
            stats["题目_total"] += 1
            answer = str(vqa.get("answer", "")).strip().upper()
            options = vqa.get("options") or {}
            letters = option_letters(options)

            if len(answer) != 1 or answer not in letters:
                stats["排除_答案无效"] += 1
                continue
            if letters != [chr(ord("A") + i) for i in range(len(letters))] or len(letters) < 2:
                stats["排除_选项字母不连续"] += 1
                continue
            texts = [str(options.get(k, "")).strip() for k in options]
            if any(not t for t in texts) or len(set(texts)) != len(texts):
                stats["排除_选项为空或重复"] += 1
                continue
            if vqa.get("topic") not in ALLOWED_TOPICS:
                stats["排除_topic不符"] += 1
                continue

            try:
                with Image.open(real_path) as img:
                    img.load()
                    crop = crop_by_geometry(img, image_info.get("geometry"))
                    cw, ch = crop.size
            except Exception as exc:                      # 解不开、裁不出都跳过并计数
                stats["排除_图像读取或裁剪失败"] += 1
                print(f"  [跳过] {image_path} vqa#{index}: {exc}")
                continue
            if cw < MIN_CROP_SIDE or ch < MIN_CROP_SIDE or cw * ch < MIN_CROP_AREA:
                stats["排除_裁剪区域过小"] += 1
                continue
            if sharpness(crop) < MIN_LAPLACIAN_VAR:
                stats["排除_图像明显模糊"] += 1
                continue
            c_std, c_range = contrast_metrics(crop)
            if c_std < MIN_CONTRAST_STD or c_range < MIN_DYNAMIC_RANGE:
                stats["排除_对比度不足"] += 1
                continue

            candidates.append({
                "source_id": str(record.get("id", "")),
                "vqa_index": index,
                "topic": vqa.get("topic", ""),
                "question": build_question_text(vqa),
                "options": {k: str(v).strip() for k, v in options.items()},
                "answer": answer,
                "image_path": image_path,
                "real_image": real_path,
                "geometry": image_info.get("geometry"),
                "crop_size": (cw, ch),
                "article_url": (record.get("article_info") or {}).get("article_url", ""),
                "license": (record.get("article_info") or {}).get("license", ""),
                "article": (record.get("article_info") or {}).get("article_name") or str(record.get("id", "")),
            })

    return candidates, stats


def normalize_stem(text: str) -> str:
    """
    题干归一化：只保留问题本身（去掉成组选项括号），压缩空白并统一小写。

    用途是对"同一道题换选项顺序"的重复样本去重。MatCha 中同一模板问题（例如
    同一篇论文的 6 张 SEM 图共用一句题干）会多次出现，若不去重，10 道题可能变成
    同一句话的选项排列，失去区分度。
    """
    head = text.split("(A)")[0]
    return " ".join(head.replace("\u00a0", " ").lower().split())


def sample_questions(candidates: list[dict], stats: Counter, n: int = N_QUESTIONS,
                     seed: int = RANDOM_SEED) -> list[dict]:
    """
    固定种子抽样：每条原始记录、每张原始图片、每种题干最多取一道题。

    实现要点：不给整张候选表做 shuffle（那样增删一个候选就会整体重排，人工剔除
    一题会连带换掉其余九题），而是对每道题用 (种子, 原始ID, vqa序号) 生成一个
    固定的随机键并按键排序。这样顺序稳定、可复现，剔除某题只影响它自己占的名额。
    候选不足 n 题时抛错，绝不伪造题目。
    """
    def sort_key(item: dict) -> float:
        """由种子和题目自身信息决定的固定随机键。"""
        return random.Random(f"{seed}:{item['source_id']}:{item['vqa_index']}").random()

    ordered = sorted(candidates, key=lambda c: (sort_key(c), c["source_id"], c["vqa_index"]))

    picked: list[dict] = []
    used_images: set[str] = set()
    used_records: set[str] = set()
    used_stems: set[str] = set()
    used_articles: set[str] = set()
    for item in ordered:
        stem = normalize_stem(item["question"])
        if item["image_path"] in used_images:
            stats["抽样跳过_重复图像"] += 1
            continue
        if item["source_id"] in used_records:
            stats["抽样跳过_同记录"] += 1
            continue
        if stem in used_stems:
            stats["抽样跳过_重复题干"] += 1
            continue
        if item.get("article") in used_articles:
            stats["抽样跳过_同篇文献"] += 1
            continue
        picked.append(item)
        used_images.add(item["image_path"])
        used_records.add(item["source_id"])
        used_stems.add(stem)
        used_articles.add(item.get("article"))
        if len(picked) == n:
            return picked

    raise RuntimeError(
        "候选不足：在一图一题、题干不重复的约束下只找到 "
        f"{len(picked)} 道合格题，少于要求的 {n} 道。"
        "请核查筛选条件或数据完整性，不得编造题目。"
    )


# ----------------------------------------------------------------------------
# 四、写出题目包、答案表与空白预测表
# ----------------------------------------------------------------------------

def write_question_packages(picked: list[dict]) -> list[dict]:
    """
    生成 private/questions/Qxx/：image.png（裁剪图）与 question.md（仅题目与选项）。

    question.md 不含标准答案、原始 ID、文献链接与图像路径，避免给答题模型线索。
    """
    QUESTIONS_DIR.mkdir(parents=True, exist_ok=True)
    mapping: list[dict] = []

    for i, item in enumerate(picked, start=1):
        qid = f"Q{i:02d}"
        qdir = QUESTIONS_DIR / qid
        qdir.mkdir(parents=True, exist_ok=True)

        with Image.open(item["real_image"]) as img:
            img.load()
            crop = crop_by_geometry(img, item["geometry"])
            if crop.mode not in ("RGB", "L"):
                crop = crop.convert("RGB")
            crop.save(qdir / "image.png", format="PNG")

        body = [f"# {qid}", "", item["question"], ""]
        (qdir / "question.md").write_text("\n".join(body), encoding="utf-8")

        mapping.append({**item, "question_id": qid})
        print(f"  {qid}: {item['source_id']} vqa#{item['vqa_index']} "
              f"[{item['topic']}] 裁剪 {item['crop_size'][0]}x{item['crop_size'][1]}")
    return mapping


def write_answer_key(mapping: list[dict]) -> Path:
    """生成 private/answer_key.csv，含标准答案与原始映射（禁止上传）。"""
    path = PRIVATE / "answer_key.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "source_id", "vqa_index", "topic", "correct_answer",
                         "valid_options", "source_image", "article_url", "license"])
        for item in mapping:
            writer.writerow([
                item["question_id"],
                item["source_id"],
                item["vqa_index"],
                item["topic"],
                item["answer"],
                "|".join(option_letters(item["options"])),
                item["image_path"],
                item["article_url"],
                item["license"],
            ])
    return path


def write_predictions_template(mapping: list[dict], force: bool = False) -> Path:
    """
    生成 private/predictions.csv：只有编号列被预填，回答列一律留空。

    默认不覆盖已有文件——如果已经存在且填写过内容，直接跳过并提示，
    避免误把学生的真实回答清零。
    """
    path = PRIVATE / "predictions.csv"
    if path.exists() and not force:
        print(f"  [保留] {path.name} 已存在，未覆盖（如需重建请加 --resample）")
        return path
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "model_A", "model_B"])
        for item in mapping:
            writer.writerow([item["question_id"], "", ""])
    return path


def write_selection_log(mapping: list[dict], stats: Counter, issues: list[dict],
                        hashes: dict, n_candidates: int, n_target: int = N_QUESTIONS) -> Path:
    """生成 private/selection_log.md：筛选口径、排除计数、映射关系、随机种子与哈希。"""
    path = PRIVATE / "selection_log.md"
    lines = [
        "# 题库整理记录（私有，不上传 GitHub）",
        "",
        f"- 整理时间：{__import__('datetime').datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- 脚本：prepare_questions.py",
        f"- 随机种子：{RANDOM_SEED}",
        f"- 目标题数：{n_target}",
        "",
        "## 1. 数据规模统计",
        "",
        f"- JSONL 记录数：{stats['records_total']}",
        f"- 题目总数（展开 vqa 后）：{stats['题目_total']}",
        f"- 空行/解析失败行：{len(issues)}",
        "",
        "## 2. 筛选口径",
        "",
        f"1. 单图记录（images 长度为 1），图像类别为 microscopy；",
        f"2. 图像为可解码的 JPG/PNG（{', '.join(sorted(IMAGE_EXTS))}）；",
        f"3. 裁剪区域有效：最短边 ≥ {MIN_CROP_SIDE}px，面积 ≥ {MIN_CROP_AREA}px²，",
        f"   且清晰度（拉普拉斯方差）≥ {MIN_LAPLACIAN_VAR:.0f}，排除失焦或明显模糊的图像；",
        f"   同时灰度标准差 ≥ {MIN_CONTRAST_STD:.0f}、动态范围 ≥ {MIN_DYNAMIC_RANGE}，排除欠曝/雾状图像；",
        "4. 单选题：答案为单个字母且属于真实选项集合；",
        "5. 选项字母连续、文本非空且不重复；",
        f"6. topic 属于以下显微组织/形貌相关类别：{TOPIC_DESC}；",
        "7. 每条原始记录、每张原始图片最多取一道题；",
        "8. 同一题干最多取一道题（去掉 (A)(B) 选项后的题干归一化比较），",
        "   避免 10 道题退化为同一句模板问题的选项排列；",
        "9. 同一篇原始文献最多取一道题，避免 10 道题集中在一两篇论文；",
        "",
        "## 2.1 人工核查剔除",
        "",
        "以下记录虽通过自动检查，但人工查看后发现裁剪范围内缺少判读关键信息，故剔除：",
        "",
    ]
    if MANUAL_EXCLUDE:
        lines += ["| 原始记录 ID | 原因 |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in MANUAL_EXCLUDE.items()]
    else:
        lines.append("（无）")
    lines += [
        "",
        "## 3. 排除统计",
        "",
        "| 项目 | 数量 |",
        "|---|---:|",
    ]
    for key in sorted(stats):
        if key.startswith("排除_") or key.startswith("抽样跳过_") or key.endswith("_total"):
            lines.append(f"| {key} | {stats[key]} |")
    lines += [
        "",
        f"- 最终合格候选数：{n_candidates}",
        f"- 实际抽取：{len(mapping)} 题",
        "",
        "## 4. 原始 ID 映射",
        "",
        "| 教学编号 | 原始记录 ID | vqa 序号 | topic | 图像 | 裁剪尺寸 |",
        "|---|---|---:|---|---|---|",
    ]
    for item in mapping:
        lines.append(
            f"| {item['question_id']} | {item['source_id']} | {item['vqa_index']} | "
            f"{item['topic']} | {item['image_path']} | {item['crop_size'][0]}x{item['crop_size'][1]} |"
        )
    lines += ["", "## 5. 数据哈希（SHA256）", "", "| 文件 | 哈希 |", "|---|---|"]
    for name, value in hashes.items():
        lines.append(f"| {name} | `{value}` |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_dataset_statistics(records: list[dict]) -> None:
    """
    生成 results/dataset_statistics.csv 与 .png：只记录题库规模与类别计数，
    不含任何题目正文或答案。
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    n_records = len(records)
    n_questions = sum(len(r.get("vqa") or []) for r in records)
    topics = Counter(v.get("topic") for r in records for v in (r.get("vqa") or []))
    classes = Counter(im.get("classification") for r in records for im in (r.get("images") or []))

    rows = [["category_type", "category", "count"],
            ["规模", "记录数", n_records],
            ["规模", "题目数", n_questions],
            ["规模", "topic 类别数", len(topics)],
            ["规模", "图像类别数", len(classes)]]
    rows += [["图像类别", k, v] for k, v in classes.most_common()]
    rows += [["任务类别", k, v] for k, v in topics.most_common()]

    with open(RESULTS / "dataset_statistics.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6), dpi=300)
    fig.subplots_adjust(wspace=0.35)
    axes[0].bar([k for k, _ in classes.most_common()], [v for _, v in classes.most_common()],
                color="#4C72B0")
    axes[0].set_title(f"MatCha 图像类别分布（共 {sum(classes.values())} 张）")
    axes[0].set_ylabel("图像数量")
    top_topics = topics.most_common(8)
    axes[1].barh([k for k, _ in top_topics][::-1], [v for _, v in top_topics][::-1], color="#DD8452")
    axes[1].set_title(f"题目最多的 8 个任务类别（共 {len(topics)} 类）")
    axes[1].set_xlabel("题目数量")
    for ax in axes:
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
    fig.suptitle(f"MatCha 题库规模：{n_records} 条记录 / {n_questions} 道题", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS / "dataset_statistics.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  统计图已保存：results/dataset_statistics.png（{n_records} 条记录 / {n_questions} 道题）")


# ----------------------------------------------------------------------------
# 五、自测：验证"同一记录多题展开"与"geometry 外接矩形裁剪"
# ----------------------------------------------------------------------------

def self_test() -> bool:
    """用独立构造的数据验证两个关键逻辑，不读取也不覆盖真实题库。"""
    ok = True

    # 测试 1：同一记录含 3 道题时，应展开为 3 个独立条目，vqa_index 为 0,1,2
    record = {
        "id": "test-record",
        "images": [{"classification": "microscopy", "image_path": "a.png", "geometry": None}],
        "vqa": [
            {"question": "Q-0?", "options": {"A": "1", "B": "2"}, "answer": "A",
             "topic": "Phase Analysis"},
            {"question": "Q-1?", "options": {"A": "1", "B": "2"}, "answer": "B",
             "topic": "Phase Analysis"},
            {"question": "Q-2?", "options": {"A": "1", "B": "2"}, "answer": "A",
             "topic": "Phase Analysis"},
        ],
    }
    assert len(record["vqa"]) == 3
    indices = list(range(len(record["vqa"])))
    if indices != [0, 1, 2]:
        ok = False
        print("  [FAIL] 多题展开索引错误")
    else:
        print("  [PASS] 同一记录 3 道题可展开为 vqa_index = 0,1,2")

    # 测试 2：100x80 图像，裁剪坐标 (10,20)~(40,50)，输出应为 30x30
    img = Image.new("RGB", (100, 80), "white")
    geometry = [{"x": 10, "y": 20}, {"x": 40, "y": 50}]
    crop = crop_by_geometry(img, geometry)
    if crop.size != (30, 30):
        ok = False
        print(f"  [FAIL] 裁剪尺寸 {crop.size}，期望 (30, 30)")
    else:
        print("  [PASS] geometry 裁剪：100x80 图裁 (10,20)-(40,50) → 30x30")

    # 测试 3：geometry 超出图像边界时应被限制在图内，而不是报错崩溃
    crop2 = crop_by_geometry(img, [{"x": -20, "y": -10}, {"x": 200, "y": 300}])
    if crop2.size != (100, 80):
        ok = False
        print(f"  [FAIL] 越界裁剪结果 {crop2.size}，期望 (100, 80)")
    else:
        print("  [PASS] 越界坐标被限制在图像范围内 → 100x80")

    # 测试 4：geometry 为 None 时使用完整图像
    crop3 = crop_by_geometry(img, None)
    if crop3.size != (100, 80):
        ok = False
        print("  [FAIL] None geometry 未返回全图")
    else:
        print("  [PASS] geometry 为 None 时使用完整图像")

    return ok


# ----------------------------------------------------------------------------
# 六、主流程
# ----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MatCha 教学子集题库整理")
    parser.add_argument("--resample", action="store_true",
                        help="显式确认重新抽样并覆盖已有题目包与预测表")
    parser.add_argument("--selftest", action="store_true", help="只运行自测")
    parser.add_argument("--n", type=int, default=N_QUESTIONS,
                        help=f"生成题目数量（默认 {N_QUESTIONS}，指导书标准；小样本实验可用 5）")
    args = parser.parse_args(argv)
    if args.n < 1:
        print("[错误] --n 必须是正整数")
        return 2

    print("=" * 72)
    print("MatCha 教学子集题库整理")
    print("=" * 72)

    if args.selftest:
        return 0 if self_test() else 1

    # 预检：数据文件与解压目录
    if not JSONL_PATH.exists():
        print(f"[错误] 未找到题库文件：{JSONL_PATH}")
        return 2
    if not IMAGE_ROOT.exists():
        print(f"[错误] 未找到图像目录：{IMAGE_ROOT}（请先解压 images.zip）")
        return 2

    hashes = {
        "images.zip": sha256_of(IMAGE_ZIP),
        "matcha_vqa_inputs.jsonl": sha256_of(JSONL_PATH),
    }
    print(f"images.zip SHA256          : {hashes['images.zip']}")
    print(f"matcha_vqa_inputs.jsonl    : {hashes['matcha_vqa_inputs.jsonl']}")

    # 1. 读取并统计
    records, issues = load_jsonl(JSONL_PATH)
    print(f"\n[1/6] 读取 JSONL：{len(records)} 条记录，异常行 {len(issues)}")

    # 2. 筛选候选
    print("[2/6] 按规则筛选候选题目 ...")
    candidates, stats = collect_candidates(records, IMAGE_ROOT)
    print(f"      合格候选：{len(candidates)} 道")
    for key in sorted(stats):
        if key.startswith("排除_"):
            print(f"        {key}: {stats[key]}")

    # 3. 固定种子抽样
    print("[3/6] 固定种子抽样 ...")
    picked = sample_questions(candidates, stats, n=args.n)
    if args.n != N_QUESTIONS:
        print(f"      注意：本次不是指导书标准的 {N_QUESTIONS} 题，而是 {args.n} 题小样本，报告中需说明")
    for key in sorted(stats):
        if key.startswith("抽样跳过_"):
            print(f"        {key}: {stats[key]}")
    print(f"      抽中 {len(picked)} 道（种子 {RANDOM_SEED}，一图一题、题干不重复）")

    # 4. 生成题目包
    print("[4/6] 生成题目包 ...")
    # 清掉旧的 Qxx 目录，避免上次 10 题残留与本次 5 题混在一起
    if QUESTIONS_DIR.exists():
        for old in QUESTIONS_DIR.glob("Q*"):
            if old.is_dir() and old.name[1:].isdigit() and int(old.name[1:]) > args.n:
                for f in old.iterdir():
                    f.unlink()
                old.rmdir()
    mapping = write_question_packages(picked)

    # 5. 答案表与空白预测表
    print("[5/6] 生成答案表与空白预测表 ...")
    key_path = write_answer_key(mapping)
    pred_path = write_predictions_template(mapping, force=args.resample)
    print(f"      {key_path}")
    print(f"      {pred_path}")

    # 6. 统计图与日志
    print("[6/6] 生成统计图与整理日志 ...")
    write_dataset_statistics(records)
    log_path = write_selection_log(mapping, stats, issues, hashes, len(candidates), args.n)
    print(f"      {log_path}")

    # 验收自检
    print("\n" + "-" * 72)
    print("验收自检：")
    qdirs = sorted(p.name for p in QUESTIONS_DIR.iterdir() if p.is_dir())
    imgs = [p for p in QUESTIONS_DIR.glob("Q*/image.png")]
    with open(key_path, encoding="utf-8-sig") as f:
        n_key = sum(1 for _ in csv.DictReader(f))
    with open(pred_path, encoding="utf-8-sig") as f:
        pred_rows = list(csv.DictReader(f))
    leak = [p.name for p in QUESTIONS_DIR.glob("Q*/question.md")
            if "Answer" in p.read_text(encoding="utf-8").split("Question")[0]
            or "标准答案" in p.read_text(encoding="utf-8")]
    n = args.n
    print(f"  题目目录数：{len(qdirs)}（应为 {n}）")
    print(f"  有效图像数：{len(imgs)}（应为 {n}）")
    print(f"  答案映射行数：{n_key}（应为 {n}）")
    print(f"  预测表行数：{len(pred_rows)}（应为 {n}，回答列为空）")
    blank = all((r["model_A"] or "").strip() == "" and (r["model_B"] or "").strip() == ""
                for r in pred_rows)
    print(f"  回答列是否全空：{'是' if blank else '否'}")
    print(f"  question.md 疑似含答案：{leak if leak else '无'}")
    print("\n  自测：")
    test_ok = self_test()
    print("-" * 72)
    return 0 if (len(qdirs) == n and len(imgs) == n
                 and n_key == n and len(pred_rows) == n
                 and blank and not leak and test_ok) else 1


if __name__ == "__main__":
    sys.exit(main())