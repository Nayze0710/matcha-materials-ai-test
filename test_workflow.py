# -*- coding: utf-8 -*-
"""
评分流程自测脚本
================

用**人造的五题算例**验证 evaluate_results.py 的评分逻辑，并额外检查
行顺序无关、大小写/空格规范化、非法选项、重复与未知编号、裁剪边界等情况。

重要：这里的数据全部是人为构造的测试数据，不是任何模型的真实回答，
      也不写入 results/ 的正式结果文件，只输出 results/test_summary.md。

运行：
    & $py test_workflow.py
"""

from __future__ import annotations

import csv
import sys
import tempfile
import traceback
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from evaluate_results import (  # noqa: E402
    check_id_consistency, load_answer_key, load_predictions, normalize_prediction, score_model,
)
from prepare_questions import crop_by_geometry  # noqa: E402
from PIL import Image  # noqa: E402

RESULTS = PROJECT_DIR / "results"

# 五题人工算例：标准答案与两模型的原始回答（含空白、REFUSED、ERROR）
CASE = [
    # qid, answer, model_A, model_B
    ("T01", "A", "A", "B"),
    ("T02", "B", "B", "B"),
    ("T03", "C", "D", "C"),
    ("T04", "D", "REFUSED", "D"),
    ("T05", "A", "", "ERROR"),
]
VALID = ["A", "B", "C", "D"]

# 期望结果：答对、答错、拒答、无效、失败、缺失、有效、正确率、有效率
EXPECT = {
    "model_A": dict(n_correct=2, n_wrong=1, n_refused=1, n_invalid=0,
                    n_error=0, n_missing=1, n_valid=3, accuracy=40.0, coverage=60.0),
    "model_B": dict(n_correct=3, n_wrong=1, n_refused=0, n_invalid=0,
                    n_error=1, n_missing=0, n_valid=4, accuracy=60.0, coverage=80.0),
}


def build_scores(rows):
    """按五题算例计算两模型指标（直接调用评分核心函数）。"""
    expected = {qid: ans for qid, ans, _, _ in rows}
    valid = {qid: VALID for qid, _, _, _ in rows}
    out = {}
    for idx, model in enumerate(("model_A", "model_B"), start=2):
        preds = {row[0]: row[idx] for row in rows}
        out[model] = score_model(expected, preds, valid)
    return out


def write_temp_csv(dirpath: Path, name: str, rows, header) -> Path:
    """在临时目录写一个 CSV，用来测试读取与校验函数。"""
    path = dirpath / name
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))

    # --- 1. 五题算例的总体指标 ---
    scores = build_scores(CASE)
    for model, exp in EXPECT.items():
        s = scores[model]
        got = dict(n_correct=s["n_correct"], n_wrong=s["n_wrong"], n_refused=s["n_refused"],
                   n_invalid=s["n_invalid"], n_error=s["n_error"], n_missing=s["n_missing"],
                   n_valid=s["n_valid"], accuracy=s["accuracy_percent"], coverage=s["coverage_percent"])
        ok = got == exp
        check(f"五题算例指标（{model}）", ok, f"实际 {got}" + ("" if ok else f" ≠ 期望 {exp}"))

    # --- 2. 打乱预测表行顺序，结果不变 ---
    shuffled = [CASE[3], CASE[0], CASE[4], CASE[2], CASE[1]]
    scores_shuf = build_scores(shuffled)
    ok = all(scores_shuf[m]["n_correct"] == scores[m]["n_correct"]
             and scores_shuf[m]["accuracy_percent"] == scores[m]["accuracy_percent"]
             for m in scores)
    check("打乱行顺序后结果不变", ok)

    # --- 3. 小写与首尾空格规范化 ---
    lowered = [(q, a, pa.lower(), f"  {pb}  ") for q, a, pa, pb in CASE]
    scores_low = build_scores(lowered)
    ok = all(scores_low[m]["accuracy_percent"] == scores[m]["accuracy_percent"]
             and scores_low[m]["n_valid"] == scores[m]["n_valid"] for m in scores)
    check("合法字母改为小写或加空格后结果不变", ok)

    # --- 4. 越界字母 Z 记 INVALID，且不会判对 ---
    z_case = [(q, a, ("Z" if q == "T01" else pa), pb) for q, a, pa, pb in CASE]
    scores_z = build_scores(z_case)
    a = scores_z["model_A"]
    ok = (a["n_invalid"] == 1 and a["n_correct"] == 1 and a["n_wrong"] == 1
          and a["n_valid"] == 2)
    check("预测改为 Z 后无效数 +1 且不判对", ok,
          f"实际 无效{a['n_invalid']} 答对{a['n_correct']} 答错{a['n_wrong']} 有效{a['n_valid']}")

    # --- 5. 多字母、自由文本一律 INVALID ---
    status_multi, _ = normalize_prediction("AB", VALID)
    status_text, _ = normalize_prediction("I think it is A", VALID)
    check("多字母与自由文本记 INVALID", status_multi == "INVALID" and status_text == "INVALID")

    # --- 6. 重复编号必须报错 ---
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        dup = tmp / "dup.csv"
        write_temp_csv(tmp, "dup.csv",
                       [(q, "A", "A", "B") for q, *_ in CASE] + [("T01", "A", "C", "D")],
                       ["question_id", "model_A", "model_B"])
        try:
            load_predictions(dup)
            check("重复 question_id 报错", False, "未抛出异常")
        except ValueError as exc:
            check("重复 question_id 报错", True, str(exc))

        # --- 7. 未知编号必须报错 ---
        key_rows = [("T01", "A"), ("T02", "B")]
        key_path = write_temp_csv(tmp, "key.csv",
                                  [(q, "src", 0, "Phase Analysis", a, "A|B|C|D", "img.jpg", "", "")
                                   for q, a in key_rows],
                                  ["question_id", "source_id", "vqa_index", "topic", "correct_answer",
                                   "valid_options", "source_image", "article_url", "license"])
        odd = write_temp_csv(tmp, "odd.csv", [("T99", "A", "B")], ["question_id", "model_A", "model_B"])
        try:
            key = load_answer_key(key_path, expected_n=None)
            check_id_consistency(key, load_predictions(odd))
            check("未知 question_id 报错", False, "未抛出异常")
        except ValueError as exc:
            check("未知 question_id 报错", True, str(exc))

        # --- 8. 答案不在有效选项内必须报错 ---
        bad_key = write_temp_csv(tmp, "bad_key.csv",
                                 [("T01", "src", 0, "Phase Analysis", "E", "A|B|C|D", "img.jpg", "", "")],
                                 ["question_id", "source_id", "vqa_index", "topic", "correct_answer",
                                  "valid_options", "source_image", "article_url", "license"])
        try:
            load_answer_key(bad_key, expected_n=None)
            check("答案越界时报错", False, "未抛出异常")
        except ValueError as exc:
            check("答案越界时报错", True, str(exc))

    # --- 9. 裁剪算例：100×80 图像裁 (10,20)-(40,50) 应为 30×30 ---
    img = Image.new("RGB", (100, 80), "white")
    crop = crop_by_geometry(img, [{"x": 10, "y": 20}, {"x": 40, "y": 50}])
    check("裁剪算例 100×80 → 30×30", crop.size == (30, 30), f"实际 {crop.size}")

    # --- 输出汇总 ---
    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    RESULTS.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 评分流程自测报告",
        "",
        "> 本报告使用的是**人为构造的五题算例**（T01–T05），不是 MatCha 的真实题目，",
        "> 也不是任何模型的真实回答。真实评测结果见 `metrics.csv` 与 `report.md`。",
        "",
        f"自测项目：{total} 项，通过 {passed} 项，失败 {total - passed} 项。",
        "",
        "| # | 检查项 | 结果 | 说明 |",
        "|---:|---|---|---|",
    ]
    for i, (name, ok, detail) in enumerate(checks, start=1):
        lines.append(f"| {i} | {name} | {'PASS' if ok else 'FAIL'} | {detail.replace('|', '/')} |")
    lines += [
        "",
        "## 五题算例的期望值",
        "",
        "| 模型 | 答对 | 答错 | 拒答 | 无效 | 失败 | 缺失 | 有效 | 正确率 | 有效回答率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| A | 2 | 1 | 1 | 0 | 0 | 1 | 3 | 40% | 60% |",
        "| B | 3 | 1 | 0 | 0 | 1 | 0 | 4 | 60% | 80% |",
        "",
        f"结论：{'全部通过' if passed == total else '存在未通过项，需检查评分逻辑'}。",
        "",
    ]
    (RESULTS / "test_summary.md").write_text("\n".join(lines), encoding="utf-8")

    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if not ok else ""))
    print(f"\n通过 {passed}/{total}，汇总写入 results/test_summary.md")
    return 0 if passed == total else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)