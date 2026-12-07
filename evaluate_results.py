# -*- coding: utf-8 -*-
"""
MatCha 教学子集自动评分脚本
===========================

读取
----
* private/answer_key.csv      题目编号、原始索引、标准答案、有效选项、类别（私有）
* private/predictions.csv     模型 A / B 的真实回答（由学生逐个平台答题后手工填写）
* private/model_info.md       模型名称、测试日期与模式（用于图表标注）

输出（results/）
----
* metrics.csv                总体指标
* evaluation_results.csv     逐题状态与对错（不含标准答案，默认不上传）
* topic_metrics.csv          分类指标
* accuracy_comparison.png    两模型正确率对比图
* topic_accuracy.png         分类正确率图
* report.md                  结果与局限说明
私有输出：private/wrong_answers.csv（含标准答案）

计数口径
--------
以答案表的实际题数作分母（指导书标准为 10 题；小样本实验可用 5 题，报告中需说明）。
合法单字母选项 -> 判对/判错；REFUSED / INVALID / ERROR / MISSING 计入分母但不计为答对；
有效回答率（coverage）只统计返回合法单字母的题数。

运行
----
    & $py evaluate_results.py             # 正式评分（预测表未填写时会拒绝执行）
    & $py evaluate_results.py --dry-run   # 只打印指标，不写任何结果文件

不调用任何大模型 API，不修改 predictions.csv。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
PRIVATE = PROJECT_DIR / "private"
RESULTS = PROJECT_DIR / "results"
ANSWER_KEY = PRIVATE / "answer_key.csv"
PREDICTIONS = PRIVATE / "predictions.csv"
MODEL_INFO = PRIVATE / "model_info.md"

EXPECTED_N = 10                  # 正式评分固定题数
STATUS_LABELS = {                # 状态 -> 中文说明，仅用于图表与报告
    "CORRECT": "答对",
    "WRONG": "答错",
    "REFUSED": "拒答",
    "INVALID": "无效选项",
    "ERROR": "调用失败",
    "MISSING": "未记录",
}


# ----------------------------------------------------------------------------
# 一、读取与校验
# ----------------------------------------------------------------------------

def read_csv_rows(path: Path) -> list[dict]:
    """读取 CSV，兼容 UTF-8 BOM（Excel 另存后常见）。"""
    if not path.exists():
        raise FileNotFoundError(f"未找到文件：{path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_answer_key(path: Path = ANSWER_KEY, expected_n: int | None = EXPECTED_N) -> "OrderedDict[str, dict]":
    """
    读取并校验答案表：

    * 编号唯一、非空；
    * 题数等于 expected_n（自测可传 None 跳过）；
    * 标准答案必须是有效选项中的单个字母；
    * valid_options 用 | 分隔，可解析。
    """
    rows = read_csv_rows(path)
    key: "OrderedDict[str, dict]" = OrderedDict()
    for row in rows:
        qid = (row.get("question_id") or "").strip()
        if not qid:
            raise ValueError("answer_key.csv 中存在空的 question_id")
        if qid in key:
            raise ValueError(f"answer_key.csv 中 question_id 重复：{qid}")
        valid = [v.strip().upper() for v in (row.get("valid_options") or "").split("|") if v.strip()]
        answer = (row.get("correct_answer") or "").strip().upper()
        if not valid:
            raise ValueError(f"{qid} 的 valid_options 为空")
        if len(answer) != 1 or answer not in valid:
            raise ValueError(f"{qid} 的标准答案 {answer!r} 不在有效选项 {valid} 中")
        row["valid_list"] = valid
        row["correct_answer"] = answer
        key[qid] = row
    if expected_n is not None and len(key) != expected_n:
        raise ValueError(f"答案表应有 {expected_n} 题，实际 {len(key)} 题")
    return key


def load_predictions(path: Path = PREDICTIONS) -> dict[str, dict]:
    """
    读取预测表，只做结构校验，不改写任何内容：

    * question_id 不能重复；
    * 未知编号先记录下来，由主流程统一与答案表比对后报错。
    """
    rows = read_csv_rows(path)
    preds: dict[str, dict] = {}
    for row in rows:
        qid = (row.get("question_id") or "").strip()
        if not qid:
            raise ValueError("predictions.csv 中存在空的 question_id")
        if qid in preds:
            raise ValueError(f"predictions.csv 中 question_id 重复：{qid}（请依据真实记录人工修正，不要随便删一条）")
        preds[qid] = {
            "model_A": row.get("model_A", "") or "",
            "model_B": row.get("model_B", "") or "",
        }
    return preds


def check_id_consistency(key: dict, preds: dict) -> list[str]:
    """校验预测编号与答案表一致；返回未知编号列表（非空即报错）。"""
    unknown = [qid for qid in preds if qid not in key]
    if unknown:
        raise ValueError(f"预测表中出现答案表里没有的编号：{unknown}")
    return unknown


# ----------------------------------------------------------------------------
# 二、评分核心（可接受任意题数，供自测使用）
# ----------------------------------------------------------------------------

def normalize_prediction(raw: str, valid_list: list[str]) -> tuple[str, str | None]:
    """
    把一条原始回答规范化为 (状态, 字母)。

    * 空白 -> MISSING；
    * 显式写 REFUSED / INVALID / ERROR -> 对应状态；
    * 单个字母且在有效选项内 -> VALID（大小写、首尾空格不影响）；
    * 其余一律 INVALID（含多选、多个字母、自由文本、越界字母）。
    不做模糊匹配，也不从解释里猜字母。
    """
    text = (raw or "").strip()
    if not text:
        return "MISSING", None
    upper = text.upper()
    if upper in ("REFUSED", "INVALID", "ERROR"):
        return upper, None
    if len(upper) == 1 and upper in valid_list:
        return "VALID", upper
    return "INVALID", None


def score_model(expected: dict[str, str], preds: dict[str, str], valid: dict[str, list[str]]) -> dict:
    """
    对单个模型计分。

    参数
    ----
    expected : {question_id: 标准答案字母}
    preds    : {question_id: 原始回答文本}（缺失编号按 MISSING 处理）
    valid    : {question_id: [有效选项字母]}

    返回各项计数与百分比，分母固定为 expected 的题数。
    """
    n_total = len(expected)
    if n_total == 0:
        raise ValueError("没有可用于评分的题目")

    counts = {"n_correct": 0, "n_wrong": 0, "n_refused": 0,
              "n_invalid": 0, "n_error": 0, "n_missing": 0, "n_valid": 0}
    per_question: dict[str, dict] = {}

    for qid, answer in expected.items():
        status, letter = normalize_prediction(preds.get(qid, ""), valid[qid])
        if status == "VALID":
            counts["n_valid"] += 1
            if letter == answer:
                counts["n_correct"] += 1
                final = "CORRECT"
            else:
                counts["n_wrong"] += 1
                final = "WRONG"
        else:
            counts["n_" + status.lower()] += 1
            final = status
        per_question[qid] = {"status": final, "letter": letter}

    result = {
        "n_total": n_total,
        **counts,
        "accuracy_percent": round(counts["n_correct"] / n_total * 100, 1),
        "coverage_percent": round(counts["n_valid"] / n_total * 100, 1),
        "per_question": per_question,
    }
    return result


def topic_breakdown(key: dict, scores: dict[str, dict], models: list[str]) -> list[dict]:
    """按 topic 汇总题数与正确率；分母是该类别的实际题数。"""
    rows = []
    topics = OrderedDict()
    for qid, row in key.items():
        topics.setdefault(row.get("topic", "未标注"), []).append(qid)
    for topic, qids in topics.items():
        for model in models:
            n_total = len(qids)
            n_correct = sum(1 for qid in qids if scores[model]["per_question"][qid]["status"] == "CORRECT")
            rows.append({
                "topic": topic,
                "model": model,
                "n_total": n_total,
                "n_correct": n_correct,
                "accuracy_percent": round(n_correct / n_total * 100, 1),
            })
    return rows


# ----------------------------------------------------------------------------
# 三、输出文件
# ----------------------------------------------------------------------------

def write_metrics(rows: list[dict], path: Path) -> None:
    """写出 results/metrics.csv。"""
    fields = ["model", "n_total", "n_correct", "n_wrong", "n_refused", "n_invalid",
              "n_error", "n_missing", "n_valid", "accuracy_percent", "coverage_percent"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})


def write_evaluation_results(key: dict, scores: dict[str, dict], models: list[str], path: Path) -> None:
    """
    写出逐题结果：编号、topic、两模型预测字母、各自状态与是否答对。

    不含标准答案与题干正文；即使如此，逐题对错仍可能反推出答案，
    因此该文件默认不进入公开仓库。
    """
    fields = ["question_id", "topic"]
    for model in models:
        fields += [f"{model}_answer", f"{model}_status", f"{model}_correct"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for qid, row in key.items():
            out = {"question_id": qid, "topic": row.get("topic", "")}
            for model in models:
                cell = scores[model]["per_question"][qid]
                out[f"{model}_answer"] = cell["letter"] or ""
                out[f"{model}_status"] = cell["status"]
                out[f"{model}_correct"] = "1" if cell["status"] == "CORRECT" else "0"
            writer.writerow(out)


def write_wrong_answers(key: dict, scores: dict[str, dict], models: list[str], path: Path) -> None:
    """写出 private/wrong_answers.csv：错误/失败题号、真实答案、预测答案与类别。"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "model", "topic", "correct_answer", "prediction", "status"])
        for qid, row in key.items():
            for model in models:
                cell = scores[model]["per_question"][qid]
                if cell["status"] == "CORRECT":
                    continue
                writer.writerow([qid, model, row.get("topic", ""), row["correct_answer"],
                                 cell["letter"] or "", cell["status"]])


def plot_accuracy(rows: list[dict], names: dict[str, str], path: Path) -> None:
    """两模型正确率对比柱状图：0～100% 纵轴，标注百分数与答对题数。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [names[r["model"]] for r in rows]
    acc = [r["accuracy_percent"] for r in rows]
    colors = ["#4C72B0", "#DD8452"][:len(rows)]

    fig, ax = plt.subplots(figsize=(7.2 if len(rows) > 1 else 6, 5), dpi=300)
    bars = ax.bar(labels, acc, color=colors, width=0.55 if len(rows) > 1 else 0.38)
    for bar, row in zip(bars, rows):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f'{row["accuracy_percent"]:.1f}%\n({row["n_correct"]}/{row["n_total"]})',
                ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_ylabel("正确率 (%)")
    if len(rows) > 1:
        ax.set_title(f'两模型在 {rows[0]["n_total"]} 道显微图像题上的正确率', fontsize=13)
    else:
        ax.set_title(f'{labels[0]} 在 {rows[0]["n_total"]} 道显微图像题上的正确率（单模型）', fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_topic(topic_rows: list[dict], names: dict[str, str], path: Path) -> None:
    """分类正确率分组柱状图，横轴标注每类样本量。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    topics = list(OrderedDict.fromkeys(r["topic"] for r in topic_rows))
    models = list(OrderedDict.fromkeys(r["model"] for r in topic_rows))
    # topic 名称较长，绘制时截断以免挤压
    short = [t if len(t) <= 28 else t[:26] + "…" for t in topics]
    n_total = {(r["topic"]): r["n_total"] for r in topic_rows}

    x = np.arange(len(topics))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(topics)), 5.6), dpi=300)
    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for i, model in enumerate(models):
        vals = [next(r["accuracy_percent"] for r in topic_rows
                     if r["topic"] == t and r["model"] == model) for t in topics]
        bars = ax.bar(x + i * width - (len(models) - 1) * width / 2, vals,
                      width, label=names[model], color=palette[i % len(palette)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                    f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(n={n_total[t]})" for s, t in zip(short, topics)],
                       rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("正确率 (%)")
    ax.set_title("各任务类别正确率（括号内为该类题数，样本少时仅作参考）", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_report(rows: list[dict], topic_rows: list[dict], names: dict[str, str],
                 model_info: str, path: Path) -> None:
    """生成 results/report.md：数据、方法、真实结果、局限（不编造错误原因）。"""
    step = 100 / rows[0]["n_total"]
    lines = [
        "# MatCha 显微图像题教学评测结果",
        "",
        "## 1. 数据与方法",
        "",
        "数据来自 MatCha（Findings of EMNLP 2025 材料表征多模态基准）的公开题库，",
        f"按固定规则（显微图像、单图、JPG/PNG、有效裁剪、固定种子 42）抽取 {rows[0]['n_total']} 道单选题，",
        "题目与答案分别存放：答题模型只看到裁剪图与题干，看不到标准答案。",
        "",
        "答题条件：同一份题目、同一版提示词、同一选项顺序；预测值取自模型的实际回答，",
        "拒答、无效与失败如实记录，未用标准答案补齐。",
        "评分按题号一对一匹配，合法单字母选项才参与对错判断。",
        "",
        "## 2. 模型信息",
        "",
        model_info.strip() or "（未填写 private/model_info.md）",
        "",
        "## 3. 总体结果",
        "",
        "| 模型 | 总题数 | 答对 | 答错 | 拒答 | 无效 | 失败 | 缺失 | 有效回答 | 正确率 | 有效回答率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {names[r['model']]} | {r['n_total']} | {r['n_correct']} | {r['n_wrong']} | "
            f"{r['n_refused']} | {r['n_invalid']} | {r['n_error']} | {r['n_missing']} | "
            f"{r['n_valid']} | {r['accuracy_percent']:.1f}% | {r['coverage_percent']:.1f}% |")
    delta_line = (f"两模型正确率差值为 {rows[0]['accuracy_percent'] - rows[1]['accuracy_percent']:+.1f} 个百分点。"
                  if len(rows) > 1 else
                  "本次只有一个模型完成答题，没有第二组数据，因此不计算模型间差值。")
    lines += [
        "",
        delta_line,
        "",
        "![Accuracy comparison](accuracy_comparison.png)",
        "",
        "## 4. 分类结果",
        "",
        "| 任务类别 | 题数 | " + " | ".join(names[r["model"]] for r in rows) + " |",
        "|---|---:|" + "---:|" * len(rows),
    ]
    models_in_rows = [r["model"] for r in rows]
    for topic in OrderedDict.fromkeys(r["topic"] for r in topic_rows):
        cells = [next(r for r in topic_rows if r["topic"] == topic and r["model"] == m)
                 for m in models_in_rows]
        lines.append(f"| {topic} | {cells[0]['n_total']} | "
                     + " | ".join(f"{c['accuracy_percent']:.0f}% ({c['n_correct']}/{c['n_total']})"
                                  for c in cells) + " |")
    lines += [
        "",
        "![Topic accuracy](topic_accuracy.png)",
        "",
        "## 5. 局限",
        "",
    ]
    if len(rows) == 1:
        lines.append("1. 本次只有一个模型完成答题，预测表另一列如实留空，未补造第二组数据，"
                     "因此不存在两模型对比，也不宜与完成双模型的作业横向排名。")
    else:
        lines.append("1. 两个模型的回答均为各自平台的首次正式回答，未做重复测量。")
    if rows[0]["n_total"] != EXPECTED_N:
        lines.append(f"2. 本次为 {rows[0]['n_total']} 题小样本，低于指导书标准的 {EXPECTED_N} 题，"
                     "结论只能写成初步观察。")
    lines += [
        f"3. 样本量只有 {rows[0]['n_total']} 题，每答对或答错一道就改变 {step:.0f} 个百分点，",
        "   分类统计中多数类别只有 1～2 题，不能据此判断模型优劣。",
        "4. 题目经过教学化筛选（显微图像、单图、清晰度与对比度阈值），与原论文完整基准不可直接比较。",
        "5. 提示词固定为“给出一个字母 + 一句理由”，与原作者默认评测提示不同。",
        "6. 平台后端版本、是否联网、是否经过图像压缩都可能影响结果，且未做重复测量。",
        "7. 选项正确不代表推理过程正确；错误原因的判定需要人工回看图像与模型解释，",
        "   本报告不根据选项字母反推原因。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def read_model_names(path: Path = MODEL_INFO) -> tuple[dict[str, str], str]:
    """
    读取 private/model_info.md：

    * 名称：只取「模型 A：」「模型 B：」这两行的值，用于图表与表格；
    * 信息块：只保留模型、日期、图像输入、联网、记忆访问、提示词版本等条目，
      不把整个文件（含标题与补充说明）塞进报告。
    """
    names = {"model_A": "模型 A", "model_B": "模型 B"}
    if not path.exists():
        return names, ""
    text = path.read_text(encoding="utf-8")

    for model, prefix in (("model_A", "模型 A："), ("model_B", "模型 B：")):
        for line in text.splitlines():
            if line.strip().startswith(prefix):
                value = line.split("：", 1)[1].strip()
                if value:
                    names[model] = value
                break

    keep_prefixes = ("模型 A：", "模型 B：", "模型 A 后端", "模型 B 后端", "测试日期",
                     "图像输入", "联网检索", "记忆或项目", "提示词版本")
    info_lines = [ln.strip() for ln in text.splitlines()
                  if ln.strip().startswith(keep_prefixes)]
    return names, "\n".join(f"- {ln}" for ln in info_lines)


# ----------------------------------------------------------------------------
# 四、主流程
# ----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MatCha 教学子集自动评分")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印指标，不写任何结果文件（预测表为空时也可查看口径）")
    args = parser.parse_args(argv)

    print("=" * 72)
    print("MatCha 教学子集自动评分")
    print("=" * 72)

    try:
        key = load_answer_key(expected_n=None)
        if len(key) != EXPECTED_N:
            print(f"[提示] 答案表为 {len(key)} 题（指导书标准 {EXPECTED_N} 题）。")
            print("       本次按实际题数评分，报告中需说明这是小样本，不可与其他人的正确率直接比较。")
        preds = load_predictions()
        check_id_consistency(key, preds)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[错误] {exc}")
        return 2

    # 预测表是否已有真实回答：全空则说明尚未开始/尚未完成答题
    filled = sum(1 for p in preds.values()
                 if (p["model_A"].strip() or p["model_B"].strip()))
    print(f"答案表：{len(key)} 题　　预测表：{len(preds)} 题，其中 {filled} 题已填写")
    if filled == 0 and not args.dry_run:
        print("[停止] 预测表还是空的。请先完成 10 题 × 2 模型的独立答题，")
        print("       把回答字母填进 private/predictions.csv，再运行本脚本。")
        print("       本程序不会替你生成任何答案，也不做模糊匹配。")
        return 3

    expected = {qid: row["correct_answer"] for qid, row in key.items()}
    valid = {qid: row["valid_list"] for qid, row in key.items()}
    # 只把"确有回答"的模型纳入评分：整列空白视为该模型未测试，
    # 不生成 0% 的假数据，也不把它当作答错。
    models = [m for m in ("model_A", "model_B")
              if any((preds.get(qid, {}).get(m) or "").strip() for qid in key)]
    if not models:
        print("[停止] 两列都没有回答内容。")
        return 3
    if len(models) == 1:
        print(f"[提示] 只有 {models[0]} 有回答，按单模型小样本评分（报告中会注明）。")

    scores = {m: score_model(expected, {qid: preds.get(qid, {}).get(m, "") for qid in key}, valid)
              for m in models}

    print("\n总体指标：")
    print(f"{'模型':<8}{'题数':>4}{'答对':>4}{'答错':>4}{'拒答':>4}{'无效':>4}"
          f"{'失败':>4}{'缺失':>4}{'有效':>4}{'正确率':>8}{'有效率':>8}")
    for m in models:
        s = scores[m]
        print(f"{m:<8}{s['n_total']:>4}{s['n_correct']:>4}{s['n_wrong']:>4}{s['n_refused']:>4}"
              f"{s['n_invalid']:>4}{s['n_error']:>4}{s['n_missing']:>4}{s['n_valid']:>4}"
              f"{s['accuracy_percent']:>7.1f}%{s['coverage_percent']:>7.1f}%")

    if args.dry_run:
        print("\n[dry-run] 未写出任何文件。")
        return 0

    RESULTS.mkdir(parents=True, exist_ok=True)
    names, model_info = read_model_names()

    metrics_rows = [{"model": m, **{k: v for k, v in scores[m].items() if k != "per_question"}}
                    for m in models]
    write_metrics(metrics_rows, RESULTS / "metrics.csv")
    write_evaluation_results(key, scores, models, RESULTS / "evaluation_results.csv")
    topic_rows = topic_breakdown(key, scores, models)
    with open(RESULTS / "topic_metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["topic", "model", "n_total", "n_correct", "accuracy_percent"])
        writer.writeheader()
        writer.writerows(topic_rows)
    write_wrong_answers(key, scores, models, PRIVATE / "wrong_answers.csv")
    plot_accuracy(metrics_rows, names, RESULTS / "accuracy_comparison.png")
    plot_topic(topic_rows, names, RESULTS / "topic_accuracy.png")
    write_report(metrics_rows, topic_rows, names, model_info, RESULTS / "report.md")

    print("\n已生成：")
    for name in ["metrics.csv", "evaluation_results.csv", "topic_metrics.csv",
                 "accuracy_comparison.png", "topic_accuracy.png", "report.md"]:
        print(f"  results/{name}")
    print("  private/wrong_answers.csv（含标准答案，不上传）")
    print("\n提示：evaluation_results.csv 与 wrong_answers.csv 会暴露逐题答案，不要提交到公开仓库。")
    return 0


if __name__ == "__main__":
    sys.exit(main())