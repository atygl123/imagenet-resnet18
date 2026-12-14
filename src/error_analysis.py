"""错误分析：从 preds.jsonl 找出最差的类与典型错例。

前置：先用 eval.py 产出逐张预测
  python src/eval.py --ckpt runs/E01/best.pth --data F:/data/imagenet \
    --val-labels F:/data/imagenet/val_labels.txt --save-preds

用法：
  python src/error_analysis.py --preds runs/E01/preds.jsonl --worst 10
  python src/error_analysis.py --preds runs/E01/preds.jsonl --compare runs/E00/preds.jsonl

产出 report/error_analysis.md：最差类清单 + 候选错例（含文件名，可直接去 val/ 里找图）
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def load_classes(txt_path, py_path):
    """标签序号 -> (synset, 人读名字)"""
    synset = {}
    if Path(txt_path).exists():
        for ln in Path(txt_path).read_text(encoding="utf-8").strip().split("\n"):
            parts = ln.split()
            if len(parts) >= 2:
                synset[int(parts[0])] = parts[1]
    names = {}
    if Path(py_path).exists():
        s = Path(py_path).read_text(encoding="utf-8")
        for m in re.finditer(r'"(n\d{8})":\s*"([^"]+)"', s):
            names[m.group(1)] = m.group(2)
    return synset, names


def load_preds(path):
    return [json.loads(l) for l in Path(path).open(encoding="utf-8") if l.strip()]


def label_of(rec):
    return int(rec["true"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--compare", default=None, help="第二组 preds，用于找'改对变错'的样本")
    ap.add_argument("--classes-txt", default="F:/data/imagenet/classes.txt")
    ap.add_argument("--classes-py", default="assets/imagenet_classes.py")
    ap.add_argument("--worst", type=int, default=10)
    ap.add_argument("--out", default="report/error_analysis.md")
    a = ap.parse_args()

    synset, names = load_classes(a.classes_txt, a.classes_py)
    preds = load_preds(a.preds)

    def name_of(i):
        sy = synset.get(i, "?")
        return f"{sy} ({names.get(sy, '未知')[:38]})"

    # 逐类准确率
    hit, cnt = defaultdict(int), defaultdict(int)
    for r in preds:
        t = label_of(r)
        cnt[t] += 1
        if r["correct"]:
            hit[t] += 1

    acc = {c: hit[c] / cnt[c] for c in cnt if cnt[c] > 0}
    n_err = sum(1 for r in preds if not r["correct"])
    top1 = 100 * (len(preds) - n_err) / len(preds)

    print(f"样本 {len(preds)}  错分 {n_err}  Top-1 {top1:.2f}%")

    worst = sorted(acc.items(), key=lambda kv: kv[1])[:a.worst]
    print(f"\n最差的 {a.worst} 个类：")
    for c, v in worst:
        print(f"  {v*100:5.1f}%  {name_of(c)}  ({hit[c]}/{cnt[c]})")

    # 候选错例
    errs = [r for r in preds if not r["correct"]]
    lines = [f"# 错误分析 · {Path(a.preds).parent.name}", ""]
    lines += [f"- 验证样本：{len(preds)}", f"- 错分：{n_err}",
              f"- Top-1：{top1:.2f}%", ""]
    lines += [f"## 最差的 {a.worst} 个类", "",
              "| 类别 | Top-1 | 正确/总数 |", "|---|---|---|"]
    for c, v in worst:
        lines.append(f"| {name_of(c)} | {v*100:.1f}% | {hit[c]}/{cnt[c]} |")

    lines += ["", "## 候选错例（按类别准确率从低到高）", "",
              "| 文件 | 真实类别 | 模型预测 |", "|---|---|---|"]
    for c, _ in worst:
        for r in errs:
            if label_of(r) == c:
                top1pred = r["top5"][0] if r["top5"] else -1
                lines.append(f"| {r['file']} | {name_of(c)} | {name_of(top1pred)} |")
                break

    # 改对变错：compare 里对、这组里错
    if a.compare:
        other = {r["file"]: r for r in load_preds(a.compare)}
        flip = [r for r in preds
                if not r["correct"] and other.get(r["file"], {}).get("correct")]
        flip.sort(key=lambda r: r["file"])
        lines += ["", f"## 改对变错（{Path(a.compare).parent.name} 对、本组错）", "",
                  f"共 {len(flip)} 张，取前 5：", "",
                  "| 文件 | 真实类别 | 模型预测 |", "|---|---|---|"]
        for r in flip[:5]:
            t = label_of(r)
            lines.append(f"| {r['file']} | {name_of(t)} | {name_of(r['top5'][0])} |")
        print(f"\n改对变错：{len(flip)} 张（课程明确要求展示这个）")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已写 {a.out}")


if __name__ == "__main__":
    main()
