#!/usr/bin/env python3
"""
q1_analysis.py - Q1: Loại quan hệ ảnh hưởng thế nào đến KGE?

Đầu vào : results/runs/<run>/ranks_test.npz, results.json, metrics.jsonl, relation_stats_train.json
Đầu ra  : results/tables/q1_*.csv, results/tables/q1_summary.md, results/figures/q1_*.png

Chạy:   venv\\Scripts\\python.exe analysis\\q1_analysis.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def categorize(tph, hpt, thr):
    many_t, many_h = tph >= thr, hpt >= thr
    cat = np.empty(len(tph), dtype=object)
    cat[~many_t & ~many_h] = "1-1"
    cat[many_t & ~many_h] = "1-N"
    cat[~many_t & many_h] = "N-1"
    cat[many_t & many_h] = "N-N"
    return cat


def rr(r):
    return 1.0 / r


def load_pid():
    import csv
    import gzip
    path = os.path.join(C.ROOT, "data", "ogbl-wikikg2", "wikikg-v2", "mapping", "reltype2relid.csv.gz")
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        return {int(a): b for a, b in rd}


def main():
    C.ensure_dirs()
    runs = C.final_runs()
    if not runs:
        sys.exit("Không thấy run nào có ranks_test.npz trong results/runs")
    order = [m for m in C.MODELS if m in runs]
    print("Run dùng cho so sánh chính:")
    for m in order:
        print(f"  {m:8s} <- {os.path.basename(runs[m])}")

    st = C.relation_stats(runs[order[0]])
    tph, hpt, ntr = st["tph"].astype(float), st["hpt"].astype(float), st["num_triples"].astype(float)
    cat = categorize(tph, hpt, 1.5)
    R = {m: C.load_ranks(runs[m]) for m in order}
    rel = R[order[0]]["relation"].astype(int)
    for m in order:  # cùng thứ tự bộ ba test
        assert np.array_equal(R[m]["relation"].astype(int), rel), m
    ct = cat[rel]
    lines = ["# Q1 – Kết quả theo loại quan hệ (test, tự sinh bởi analysis/q1_analysis.py)\n"]

    # ---- 1. Bảng tổng --------------------------------------------------------
    rows = []
    rels = np.unique(rel)
    for m in order:
        res = C.load_results(runs[m])
        t = res["test"]
        h, tl = rr(R[m]["head_rank"]), rr(R[m]["tail_rank"])
        macro = np.mean([np.concatenate([h[rel == r], tl[rel == r]]).mean() for r in rels])
        rows.append({"model": m, "steps": res["steps"], "test_mrr": t["mrr"], "mrr_head": t["mrr_head_pred"],
                     "mrr_tail": t["mrr_tail_pred"], "hits@1": t["hits@1"], "hits@3": t["hits@3"],
                     "hits@10": t["hits@10"], "macro_mrr": macro,
                     "valid_mrr": res.get("valid", {}).get("mrr", np.nan)})
    write_csv(rows, "q1_overall.csv")
    lines += ["## 1. Kết quả tổng (test)\n", md_table(rows, ["model", "steps", "test_mrr", "mrr_head", "mrr_tail",
                                                             "hits@1", "hits@10", "macro_mrr"]), ""]

    # ---- 2. Theo nhóm x hướng, có CI -----------------------------------------
    rows = []
    for c in C.CATS:
        mask = ct == c
        for m in order:
            h, tl = rr(R[m]["head_rank"][mask]), rr(R[m]["tail_rank"][mask])
            both = np.concatenate([h, tl])
            lo, hi = C.bootstrap_ci(both, b=300)
            rows.append({"category": c, "n_test": int(mask.sum()), "n_rel": int((cat == c).sum()), "model": m,
                         "mrr_head": h.mean(), "mrr_tail": tl.mean(), "mrr": both.mean(), "ci_low": lo, "ci_high": hi})
    write_csv(rows, "q1_by_category.csv")
    lines += ["## 2. MRR theo loại quan hệ (ngưỡng 1,5) và hướng dự đoán\n",
              md_table(rows, ["category", "n_test", "model", "mrr_head", "mrr_tail", "mrr", "ci_low", "ci_high"]), ""]
    plot_category(rows, order)

    # ---- 3. Độ nhạy ngưỡng ---------------------------------------------------
    rows = []
    for thr in (1.2, 1.5, 2.0):
        ct2 = categorize(tph, hpt, thr)[rel]
        for c in C.CATS:
            mask = ct2 == c
            row = {"threshold": thr, "category": c, "n_test": int(mask.sum())}
            for m in order:
                row[m] = np.concatenate([rr(R[m]["head_rank"][mask]), rr(R[m]["tail_rank"][mask])]).mean() \
                    if mask.any() else np.nan
            rows.append(row)
    write_csv(rows, "q1_threshold_sensitivity.csv")
    lines += ["## 3. Độ nhạy theo ngưỡng phân loại\n", md_table(rows, ["threshold", "category", "n_test"] + order), ""]

    # ---- 4. Hồi quy kiểm soát tần suất quan hệ -------------------------------
    rows = []
    keep = [r for r in rels if (rel == r).sum() >= 20]
    for m in order:
        y, X = [], []
        for r in keep:
            msk = rel == r
            y.append(np.concatenate([rr(R[m]["head_rank"][msk]), rr(R[m]["tail_rank"][msk])]).mean())
            X.append([1.0, cat[r] == "1-N", cat[r] == "N-1", cat[r] == "N-N", np.log10(ntr[r] + 1)])
        X, y = np.array(X, float), np.array(y)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = max(len(y) - X.shape[1], 1)
        cov = (resid @ resid / dof) * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        for name, b, s in zip(["intercept(1-1)", "1-N", "N-1", "N-N", "log10_freq"], beta, se):
            rows.append({"model": m, "term": name, "coef": b, "se": s, "t": b / s if s > 0 else np.nan,
                         "n_relations": len(y)})
    write_csv(rows, "q1_regression.csv")
    lines += ["## 4. Hồi quy MRR(quan hệ) ~ loại + log10(tần suất train)\n",
              "Mỗi điểm dữ liệu là một quan hệ có ≥ 20 bộ ba test; hệ số nhóm so với 1-1.\n",
              md_table(rows, ["model", "term", "coef", "se", "t"]), ""]

    # ---- 4b. Quan hệ có chênh lệch lớn nhất giữa các mô hình -----------------
    pid = load_pid()
    rows = []
    for r in rels:
        msk = rel == r
        if msk.sum() < 200:
            continue
        vals = {m: np.concatenate([rr(R[m]["head_rank"][msk]), rr(R[m]["tail_rank"][msk])]).mean() for m in order}
        row = {"relation": int(r), "pid": pid.get(int(r), ""), "category": cat[r], "n_test": int(msk.sum()),
               "n_train": int(ntr[r]), "spread": max(vals.values()) - min(vals.values())}
        row.update(vals)
        rows.append(row)
    rows.sort(key=lambda x: -x["spread"])
    if rows:
        write_csv(rows, "q1_relation_gaps.csv")
        lines += ["## 4b. 10 quan hệ (≥ 200 bộ ba test) có chênh lệch MRR lớn nhất giữa các mô hình\n",
                  "Tra tên quan hệ: https://www.wikidata.org/wiki/Property:<pid>\n",
                  md_table(rows[:10], ["pid", "category", "n_test", "n_train"] + order + ["spread"]), ""]

    # ---- 5. Ngân sách train: 100k vs run cuối -----------------------------
    m100 = C.runs_with_tag("_main")
    rows = []
    for m in order:
        r_final = C.load_results(runs[m])
        r100 = C.load_results(m100[m]) if m in m100 else None
        rows.append({"model": m, "test_mrr_100k": r100["test"]["mrr"] if r100 else np.nan,
                     "steps_final": r_final["steps"], "test_mrr_final": r_final["test"]["mrr"]})
    write_csv(rows, "q1_budget.csv")
    lines += ["## 5. Ảnh hưởng của số bước train\n", md_table(rows, list(rows[0].keys())), ""]
    plot_curves(runs, order)

    # ---- 6. Theo mẫu quan hệ (nếu đã chạy relation_patterns.py) ---------------
    pat_path = os.path.join(C.TAB, "relation_patterns.csv")
    if os.path.exists(pat_path):
        import csv
        pat = {int(r["relation"]): r for r in csv.DictReader(open(pat_path, encoding="utf-8-sig"))}
        rows = []
        for p in ("symmetric", "antisymmetric", "has_inverse", "other"):
            sel = np.array([pat.get(int(r), {}).get("pattern") == p for r in rel]) if p != "has_inverse" else \
                np.array([pat.get(int(r), {}).get("has_inverse") == "1" for r in rel])
            row = {"pattern": p, "n_test": int(sel.sum())}
            for m in order:
                row[m] = np.concatenate([rr(R[m]["head_rank"][sel]), rr(R[m]["tail_rank"][sel])]).mean() \
                    if sel.any() else np.nan
            rows.append(row)
        write_csv(rows, "q1_by_pattern.csv")
        lines += ["## 6. MRR theo mẫu quan hệ\n", md_table(rows, ["pattern", "n_test"] + order), ""]
    else:
        lines += ["## 6. MRR theo mẫu quan hệ\n", "_Chưa có relation_patterns.csv – chạy analysis/relation_patterns.py._\n"]

    with open(os.path.join(C.TAB, "q1_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nĐã ghi:", os.path.join(C.TAB, "q1_summary.md"))
    print("Biểu đồ:", C.FIG)


# ---------------------------------------------------------------------------
def write_csv(rows, name):
    import csv
    path = os.path.join(C.TAB, name)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def md_table(rows, cols):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:.3f}"
        return str(v)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def _style(ax):
    ax.set_facecolor(C.SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C.GRID)
    ax.tick_params(colors=C.INK2, labelsize=9)
    ax.yaxis.grid(True, color=C.GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_category(rows, order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, facecolor=C.SURFACE)
    w = 0.8 / len(order)
    x = np.arange(len(C.CATS))
    for ax, key, title in zip(axes, ("mrr_head", "mrr_tail"), ("Dự đoán head (?, r, t)", "Dự đoán tail (h, r, ?)")):
        _style(ax)
        for i, m in enumerate(order):
            vals = [next(r[key] for r in rows if r["category"] == c and r["model"] == m) for c in C.CATS]
            ax.bar(x + (i - (len(order) - 1) / 2) * w, vals, width=w * 0.9, color=C.COLORS[m], label=m,
                   edgecolor=C.SURFACE, linewidth=1)
        n = {c: next(r["n_test"] for r in rows if r["category"] == c) for c in C.CATS}
        ax.set_xticks(x, [f"{c}\n(n={n[c]:,})".replace(",", ".") for c in C.CATS])
        ax.set_title(title, color=C.INK, fontsize=11, loc="left")
    axes[0].set_ylabel("MRR (test)", color=C.INK2)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left", ncol=1)
    fig.suptitle("Q1 – MRR theo loại quan hệ và hướng dự đoán", color=C.INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "q1_mrr_by_category.png"), dpi=200)
    plt.close(fig)


def plot_curves(runs, order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=C.SURFACE)
    _style(ax)
    ends = []
    for m in order:
        recs = [json.loads(l) for l in open(os.path.join(runs[m], "metrics.jsonl"), encoding="utf-8") if l.strip()]
        xs = [r["step"] / 1000 for r in recs]
        ys = [r["valid_sub"]["mrr"] for r in recs]
        ax.plot(xs, ys, color=C.COLORS[m], linewidth=2, label=m, marker="o", markersize=3)
        ends.append([ys[-1], xs[-1], ys[-1], m])
    # tách nhãn cuối đường để không chồng nhau (khoảng cách tối thiểu theo trục y)
    ends.sort()
    gap = 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < gap:
            ends[i][0] = ends[i - 1][0] + gap
    for ylab, x, y, m in ends:
        ax.annotate(m, (x, y), xytext=(x + 4, ylab), textcoords="data", va="center", color=C.INK2, fontsize=9)
    ax.set_xlabel("Số bước train (nghìn)", color=C.INK2)
    ax.set_ylabel("MRR valid (tập con)", color=C.INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("MRR valid theo số bước train", color=C.INK, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "q1_learning_curves.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
