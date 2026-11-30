#!/usr/bin/env python3
"""
q23_analysis.py - Q2 (Negative Sampling), Q3 (Embedding dimension) và Ablation.

Đầu vào : results/runs/<run>_q2 | _q3 | _abl* (results.json, metrics.jsonl, ranks_test.npz nếu có)
Đầu ra  : results/tables/q2_*.csv, q3_*.csv, abl_*.csv, q23_summary.md
          results/figures/q2_k.png, q2_variants.png, q3_mrr_vs_dim.png, q3_time_vs_dim.png, abl_delta.png

Chạy:   venv\\Scripts\\python.exe analysis\\q23_analysis.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CAT_THR = 1.5


# ----------------------------------------------------------------------------- tiện ích
def load_run(d):
    r = C.load_results(d)
    m = []
    p = os.path.join(d, "metrics.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            m = [json.loads(x) for x in f if x.strip()]
    r["_metrics"] = m
    r["_dir"] = d
    r["_has_ranks"] = os.path.exists(os.path.join(d, "ranks_test.npz"))
    return r


def runs_by_tag(pattern):
    out = []
    for d in sorted(glob.glob(os.path.join(C.RUNS, pattern))):
        if os.path.exists(os.path.join(d, "results.json")):
            r = load_run(d)
            if "test" in r:
                out.append(r)
    return out


def categorize(tph, hpt, thr=CAT_THR):
    mt, mh = tph >= thr, hpt >= thr
    cat = np.empty(len(tph), dtype=object)
    cat[~mt & ~mh], cat[mt & ~mh], cat[~mt & mh], cat[mt & mh] = "1-1", "1-N", "N-1", "N-N"
    return cat


def per_triple_rr(d):
    z = C.load_ranks(d)
    return 0.5 * (1.0 / z["head_rank"] + 1.0 / z["tail_rank"]), z


def cat_breakdown(z, cat):
    """MRR theo loại quan hệ, tách dự đoán head/tail."""
    c = cat[z["relation"].astype(int)]
    out = {}
    for k in C.CATS:
        m = c == k
        if m.sum() == 0:
            continue
        out[k] = (float((1 / z["head_rank"][m]).mean()), float((1 / z["tail_rank"][m]).mean()), int(m.sum()))
    return out


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("  ->", os.path.relpath(path, C.ROOT))


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": C.SURFACE, "axes.facecolor": C.SURFACE, "axes.edgecolor": C.GRID,
        "axes.labelcolor": C.INK2, "xtick.color": C.INK2, "ytick.color": C.INK2,
        "axes.grid": True, "grid.color": C.GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlecolor": C.INK, "axes.titlesize": 12, "legend.frameon": False,
    })
    return plt


def label_ends(ax, items, dy_min):
    """Nhãn cuối đường, tự tách khi chồng nhau. items: [(x, y, text, color)]."""
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _, y, _, _ in items:
        ys.append(max(y, ys[-1] + dy_min) if ys else y)
    for (x, _, t, col), y in zip(items, ys):
        ax.annotate(t, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                    color=C.INK, fontsize=9, fontweight="bold")


def variant_label(cfg):
    if cfg["neg_source"] == "type":
        return "type-constrained"
    if cfg.get("shared_neg"):
        return "shared negatives"
    if cfg["neg_side"] == "bernoulli":
        return f"Bernoulli, adv={cfg['adv_temp']:g}"
    if cfg["neg_side"] == "tail_only":
        return "tail-only"
    return f"uniform, adv={cfg['adv_temp']:g}"


# ----------------------------------------------------------------------------- Q2
def q2(cat, plt, md):
    runs = runs_by_tag("*_q2")
    if not runs:
        print("Q2: không có run *_q2")
        return
    print(f"Q2: {len(runs)} run")
    rows, cat_rows = [], []
    for r in runs:
        c, t = r["config"], r["test"]
        rows.append([c["model"], variant_label(c), c["num_neg"], c["neg_side"], c["neg_source"],
                     c["adv_temp"], int(bool(c.get("shared_neg"))), round(t["mrr"], 4),
                     round(t["mrr_head_pred"], 4), round(t["mrr_tail_pred"], 4),
                     round(t["hits@10"], 4), round(r["train_hours"], 3), r["stop_reason"]])
        if r["_has_ranks"]:
            _, z = per_triple_rr(r["_dir"])
            for k, (h, tl, n) in cat_breakdown(z, cat).items():
                cat_rows.append([c["model"], variant_label(c), c["num_neg"], k, n, round(h, 4), round(tl, 4)])
    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    write_csv(os.path.join(C.TAB, "q2_negative_sampling.csv"),
              ["model", "variant", "k", "neg_side", "neg_source", "adv_temp", "shared", "test_mrr",
               "mrr_head", "mrr_tail", "hits10", "train_hours", "stop_reason"], rows)
    if cat_rows:
        write_csv(os.path.join(C.TAB, "q2_by_category.csv"),
                  ["model", "variant", "k", "category", "n_test", "mrr_head", "mrr_tail"], cat_rows)

    # --- hình 1: MRR theo k (uniform, adv=1, không shared)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ends = []
    for m in ["TransE", "RotatE", "PairRE"]:
        pts = sorted((r["config"]["num_neg"], r["test"]["mrr"]) for r in runs
                     if r["config"]["model"] == m and r["config"]["neg_side"] == "uniform"
                     and r["config"]["neg_source"] == "uniform" and r["config"]["adv_temp"] == 1.0
                     and not r["config"].get("shared_neg"))
        if len(pts) < 2:
            continue
        x, y = zip(*pts)
        ax.plot(x, y, color=C.COLORS[m], lw=2, marker="o", ms=8, mec=C.SURFACE, mew=2, label=m)
        ends.append((x[-1], y[-1], m, C.COLORS[m]))
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256])
    ax.set_xticklabels(["16", "32", "64", "128", "256"])
    ax.set_xlabel("Số mẫu âm k (log2)")
    ax.set_ylabel("Test MRR")
    ax.set_title("Q2: MRR theo số mẫu âm (50k bước, d=100)", loc="left")
    label_ends(ax, ends, 0.012)
    ax.legend(loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "q2_k.png"), dpi=160)
    plt.close(fig)

    # --- hình 2: các biến thể tại k=128
    variants = ["uniform, adv=0", "Bernoulli, adv=0", "uniform, adv=0.5", "uniform, adv=1",
                "shared negatives", "type-constrained"]
    models = [m for m in ["TransE", "RotatE"] if any(r["config"]["model"] == m for r in runs)]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        ys = []
        for v in variants:
            hit = [r["test"]["mrr"] for r in runs if r["config"]["model"] == m
                   and r["config"]["num_neg"] == 128 and variant_label(r["config"]) == v]
            ys.append(hit[0] if hit else np.nan)
        xs = np.arange(len(variants)) + (i - (len(models) - 1) / 2) * w
        ax.bar(xs, ys, width=w - 0.04, color=C.COLORS[m], label=m, edgecolor=C.SURFACE, linewidth=2)
        for x, y in zip(xs, ys):
            if not np.isnan(y):
                ax.text(x, y + 0.006, f"{y:.3f}", ha="center", fontsize=8, color=C.INK2)
    ax.axhline(0.0136, color=C.INK2, lw=1, ls="--", label="ngẫu nhiên ≈ 0.014")
    ax.set_xticks(np.arange(len(variants)))
    ax.set_xticklabels([v.replace(", ", "\n") for v in variants], fontsize=8.5)
    ax.set_ylabel("Test MRR")
    ax.set_title("Q2: Các chiến lược lấy mẫu âm (k=128, 50k bước)", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "q2_variants.png"), dpi=160)
    plt.close(fig)

    # --- tóm tắt
    md.append("## Q2 - Negative sampling (50k bước, d=100)\n")
    md.append("| Mô hình | Biến thể | k | Test MRR | head | tail | giờ train |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for x in rows:
        md.append(f"| {x[0]} | {x[1]} | {x[2]} | {x[7]:.3f} | {x[8]:.3f} | {x[9]:.3f} | {x[11]:.2f} |")
    md.append("")
    if cat_rows:
        md.append("Bernoulli so với uniform (adv=0), theo loại quan hệ (MRR head / tail):\n")
        for m in ["TransE", "RotatE"]:
            for k in C.CATS:
                u = [x for x in cat_rows if x[0] == m and x[1] == "uniform, adv=0" and x[3] == k]
                b = [x for x in cat_rows if x[0] == m and x[1] == "Bernoulli, adv=0" and x[3] == k]
                if u and b:
                    md.append(f"- {m} {k}: head {u[0][5]:.3f} → {b[0][5]:.3f}, tail {u[0][6]:.3f} → {b[0][6]:.3f}")
        md.append("")


# ----------------------------------------------------------------------------- Q3
def q3(plt, md):
    runs = runs_by_tag("*_q3")
    if not runs:
        print("Q3: không có run *_q3")
        return
    print(f"Q3: {len(runs)} run")
    rows = []
    for r in runs:
        c, t = r["config"], r["test"]
        last = r["_metrics"][-1] if r["_metrics"] else {}
        probe = last.get("train_probe_unfiltered", {}).get("mrr", np.nan)
        val = last.get("valid_sub", {}).get("mrr", np.nan)
        rows.append([c["model"], c["dim"], round(t["mrr"], 4), round(t["mrr_head_pred"], 4),
                     round(t["mrr_tail_pred"], 4), round(t["hits@10"], 4), round(r["train_hours"], 3),
                     round(r.get("param_gb", np.nan), 3), round(r.get("peak_gpu_gb", np.nan), 2),
                     round(probe, 4), round(val, 4), round(probe - val, 4), r["stop_reason"]])
    rows.sort(key=lambda x: (x[0], x[1]))
    write_csv(os.path.join(C.TAB, "q3_dimension.csv"),
              ["model", "dim", "test_mrr", "mrr_head", "mrr_tail", "hits10", "train_hours", "param_gb",
               "peak_gpu_gb", "train_probe_mrr", "valid_sub_mrr", "gap_probe_minus_valid", "stop_reason"], rows)

    models = [m for m in C.MODELS if any(x[0] == m for x in rows)]
    # Hình MRR theo d
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ends = []
    for m in models:
        pts = [(x[1], x[2]) for x in rows if x[0] == m]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=C.COLORS[m], lw=2, marker="o", ms=8, mec=C.SURFACE, mew=2, label=m)
        ends.append((xs[-1], ys[-1], m, C.COLORS[m]))
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 100, 200])
    ax.set_xticklabels(["32", "64", "100", "200"])
    ax.set_xlabel("Số chiều embedding d (log)")
    ax.set_ylabel("Test MRR")
    ax.set_title("Q3: MRR theo số chiều (50k bước)", loc="left")
    label_ends(ax, ends, 0.015)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "q3_mrr_vs_dim.png"), dpi=160)
    plt.close(fig)

    # Hình thời gian theo d (biểu đồ riêng, không dùng trục kép)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m in models:
        pts = [(x[1], x[6] * 60) for x in rows if x[0] == m]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=C.COLORS[m], lw=2, marker="o", ms=8, mec=C.SURFACE, mew=2, label=m)
    ax.set_xlabel("Số chiều embedding d")
    ax.set_ylabel("Thời gian train 50k bước (phút)")
    ax.set_title("Q3: Chi phí theo số chiều", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "q3_time_vs_dim.png"), dpi=160)
    plt.close(fig)

    md.append("## Q3 - Số chiều embedding (50k bước)\n")
    md.append("| Mô hình | d | Test MRR | Hits@10 | phút | tham số (GB) | probe−valid |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for x in rows:
        md.append(f"| {x[0]} | {x[1]} | {x[2]:.3f} | {x[5]:.3f} | {x[6]*60:.0f} | {x[7]:.2f} | {x[11]:+.3f} |")
    md.append("")
    for m in models:
        pts = [(x[1], x[2]) for x in rows if x[0] == m]
        if len(pts) >= 2:
            gains = [f"{pts[i][0]}→{pts[i+1][0]}: {pts[i+1][1]-pts[i][1]:+.3f}" for i in range(len(pts) - 1)]
            md.append(f"- {m}: " + ", ".join(gains))
    md.append("")


# ----------------------------------------------------------------------------- Ablation
def abl_label(cfg, name):
    if name.endswith("_margin"):
        return "margin loss (thay logsigmoid)"
    if name.endswith("_nosub"):
        return "bỏ subsampling weight"
    if name.endswith("_freemod"):
        return "mô-đun r tự do (bỏ ràng buộc = 1)"
    if name.endswith("_nonorm"):
        return "bỏ chuẩn hoá h,t"
    if name.endswith("_singlerel"):
        return "r_H = r_T (một vector)"
    if cfg["neg_side"] == "tail_only":
        return "chỉ corrupt tail"
    if cfg["adv_temp"] == 0:
        return "bỏ self-adversarial (adv=0)"
    return "A0 (đầy đủ)"


def ablation(cat, plt, md):
    runs = [r for r in runs_by_tag("*_abl*")]
    if not runs:
        print("Ablation: không có run *_abl*")
        return
    print(f"Ablation: {len(runs)} run")
    rows, cat_rows, plot = [], [], {}
    for m in ["RotatE", "PairRE"]:
        mr = [r for r in runs if r["config"]["model"] == m]
        base = [r for r in mr if abl_label(r["config"], r["run_name"]) == "A0 (đầy đủ)"]
        if not base:
            continue
        b = base[0]
        b_rr, b_z = (per_triple_rr(b["_dir"]) if b["_has_ranks"] else (None, None))
        b_cat = cat_breakdown(b_z, cat) if b_z is not None else {}
        mr.sort(key=lambda r: abl_label(r["config"], r["run_name"]) != "A0 (đầy đủ)")
        for r in mr:
            lab = abl_label(r["config"], r["run_name"])
            t = r["test"]
            d = t["mrr"] - b["test"]["mrr"]
            ci = (np.nan, np.nan)
            if lab != "A0 (đầy đủ)" and b_rr is not None and r["_has_ranks"]:
                rr, z = per_triple_rr(r["_dir"])
                if len(rr) == len(b_rr) and np.array_equal(z["head"], b_z["head"]):
                    diff = rr - b_rr
                    ci = C.bootstrap_ci(diff, b=300)
                for k, (h, tl, n) in cat_breakdown(z, cat).items():
                    bh, bt, _ = b_cat[k]
                    cat_rows.append([m, lab, k, n, round(h - bh, 4), round(tl - bt, 4)])
            rows.append([m, lab, round(t["mrr"], 4), round(d, 4), round(ci[0], 4), round(ci[1], 4),
                         round(t["mrr_head_pred"], 4), round(t["mrr_tail_pred"], 4),
                         round(r["train_hours"], 3), r["stop_reason"]])
            if lab != "A0 (đầy đủ)":
                plot.setdefault(m, []).append((lab, d, ci))
    write_csv(os.path.join(C.TAB, "abl_delta.csv"),
              ["model", "variant", "test_mrr", "delta_vs_A0", "ci95_lo", "ci95_hi", "mrr_head", "mrr_tail",
               "train_hours", "stop_reason"], rows)
    if cat_rows:
        write_csv(os.path.join(C.TAB, "abl_by_category.csv"),
                  ["model", "variant", "category", "n_test", "delta_mrr_head", "delta_mrr_tail"], cat_rows)

    # Hình: thanh ngang ΔMRR, mỗi mô hình một khối
    items = [(m, lab, d, ci) for m in plot for lab, d, ci in sorted(plot[m], key=lambda t: t[1])]
    if items:
        fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(items) + 1.4))
        ys = np.arange(len(items))[::-1]
        for y, (m, lab, d, ci) in zip(ys, items):
            ax.barh(y, d, height=0.62, color=C.COLORS[m], edgecolor=C.SURFACE, linewidth=2)
            if not np.isnan(ci[0]):
                ax.plot([ci[0], ci[1]], [y, y], color=C.INK, lw=1.2)
            ax.text(d + (0.004 if d >= 0 else -0.004), y, f"{d:+.3f}", va="center",
                    ha="left" if d >= 0 else "right", fontsize=8.5, color=C.INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{m}: {lab}" for m, lab, _, _ in items], fontsize=8.5)
        ax.axvline(0, color=C.INK2, lw=1)
        lo = min(d for *_, d, _ in items)
        hi = max(d for *_, d, _ in items)
        ax.set_xlim(min(lo * 1.25, -0.02), max(hi * 1.4, 0.02))
        ax.set_xlabel("ΔTest MRR so với A0 (vạch đen: 95% CI bootstrap)")
        ax.set_title("Ablation (d=100, 50k bước)", loc="left")
        ax.grid(axis="y", visible=False)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=C.COLORS[m], label=m) for m in plot], loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(C.FIG, "abl_delta.png"), dpi=160)
        plt.close(fig)

    md.append("## Ablation (d=100, 50k bước; A0 = cấu hình đầy đủ)\n")
    md.append("| Mô hình | Biến thể | Test MRR | Δ vs A0 | 95% CI | head | tail |")
    md.append("|---|---|---:|---:|---|---:|---:|")
    for x in rows:
        ci = "" if np.isnan(x[4]) else f"[{x[4]:+.3f}, {x[5]:+.3f}]"
        md.append(f"| {x[0]} | {x[1]} | {x[2]:.3f} | {x[3]:+.3f} | {ci} | {x[6]:.3f} | {x[7]:.3f} |")
    md.append("")


# ----------------------------------------------------------------------------- main
def main():
    C.ensure_dirs()
    st = C.relation_stats()
    cat = categorize(st["tph"].astype(float), st["hpt"].astype(float))
    plt = setup_mpl()
    md = ["# Kết quả Q2 / Q3 / Ablation (tự sinh bởi analysis/q23_analysis.py)\n"]
    q2(cat, plt, md)
    q3(plt, md)
    ablation(cat, plt, md)
    out = os.path.join(C.TAB, "q23_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("  ->", os.path.relpath(out, C.ROOT))
    print("Xong. Hình trong results/figures, bảng trong results/tables.")


if __name__ == "__main__":
    main()
