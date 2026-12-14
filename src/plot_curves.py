"""从 log.jsonl 生成报告用的曲线图。

用法：
  python src/plot_curves.py --runs runs/E00 runs/E01 --out report/figs
  python src/plot_curves.py --runs runs/E00 --single        # 只画单组的 4 联图

产出（PNG，150 dpi）：
  curves_<name>.png   单组四联图：train_loss / val_top1 / lr / 每 epoch 耗时
  compare_top1.png    多组 val_top1 对比（报告第 4 节主图）
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"]


def load(run_dir):
    p = Path(run_dir) / "log.jsonl"
    if not p.exists():
        raise SystemExit(f"找不到 {p}")
    rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    return rows


def plot_single(rows, name, out_dir):
    ep = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    axes[0, 0].plot(ep, [r["train_loss"] for r in rows], marker="o", ms=3, color=COLORS[0])
    axes[0, 0].set_title("train loss")
    axes[0, 0].set_xlabel("epoch")

    vs = [(r["epoch"], r["val_top1"]) for r in rows if "val_top1" in r]
    if vs:
        axes[0, 1].plot(*zip(*vs), marker="s", ms=4, color=COLORS[1])
        for x, y in vs:
            axes[0, 1].annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                                xytext=(0, 6), ha="center", fontsize=8)
    axes[0, 1].set_title("val Top-1 (%)")
    axes[0, 1].set_xlabel("epoch")

    axes[1, 0].plot(ep, [r["lr"] for r in rows], marker=".", color=COLORS[2])
    axes[1, 0].set_title("learning rate")
    axes[1, 0].set_xlabel("epoch")

    axes[1, 1].plot(ep, [r["epoch_sec"] / 60 for r in rows], marker=".", color=COLORS[3])
    axes[1, 1].set_title("每 epoch 耗时 (分钟)")
    axes[1, 1].set_xlabel("epoch")

    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{name} 训练曲线", fontsize=13)
    fig.tight_layout()
    dst = Path(out_dir) / f"curves_{name}.png"
    fig.savefig(dst, dpi=150)
    plt.close(fig)
    print("  已写", dst)


def plot_compare(data, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, rows) in enumerate(data.items()):
        vs = [(r["epoch"], r["val_top1"]) for r in rows if "val_top1" in r]
        if not vs:
            continue
        xs, ys = zip(*vs)
        ax.plot(xs, ys, marker="o", ms=4, label=name, color=COLORS[i % len(COLORS)])
        ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), textcoords="offset points",
                    xytext=(6, 0), fontsize=9)
    ax.set_xlabel("epoch")
    ax.set_ylabel("Top-1 (%)")
    ax.set_title("各组验证集 Top-1 对比")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    dst = Path(out_dir) / "compare_top1.png"
    fig.savefig(dst, dpi=150)
    plt.close(fig)
    print("  已写", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="report/figs")
    ap.add_argument("--single", action="store_true", help="只画单组四联图")
    a = ap.parse_args()

    Path(a.out).mkdir(parents=True, exist_ok=True)
    data = {}
    for r in a.runs:
        name = Path(r).name
        rows = load(r)
        data[name] = rows
        print(f"{name}: {len(rows)} 个 epoch")
        if a.single or len(a.runs) == 1:
            plot_single(rows, name, a.out)

    if len(data) > 1:
        plot_compare(data, a.out)

    # 顺手打印一张表，直接粘进报告
    print("\n| 组 | 最佳 Top-1 | 对应 epoch | 总耗时(h) |")
    print("|---|---|---|---|")
    for name, rows in data.items():
        vs = [(r["epoch"], r["val_top1"]) for r in rows if "val_top1" in r]
        best = max(vs, key=lambda t: t[1]) if vs else (0, 0)
        tot = sum(r["epoch_sec"] for r in rows) / 3600
        print(f"| {name} | {best[1]:.2f} | {best[0]} | {tot:.2f} |")


if __name__ == "__main__":
    main()
