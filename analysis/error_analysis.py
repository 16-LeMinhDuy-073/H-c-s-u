#!/usr/bin/env python3
"""
error_analysis.py - Phân tích lỗi của KGE trên ogbl-wikikg2.

Đầu vào :
  results/runs/*_err/ranks_test.npz, topk_test.npz  (TransE, DistMult, PairRE - stage errdump)
  data/ogbl-wikikg2/wikikg-v2/split/time/train.pt    (chỉ đọc; ~0,4 GB, RAM dùng ~2-3 GB)
  data/ogbl-wikikg2/wikikg-v2/mapping/*.csv.gz       (đổi id -> QID/PID Wikidata)

Một "lỗi" = đáp án đúng KHÔNG đứng đầu (rank > 1). Ứng viên c vượt đáp án đúng nhiều nhất (top-1)
được gán MỘT nhãn chính theo thứ tự ưu tiên:
  E3 đáp án khác cũng đúng : (h, r, c) [hoặc (c, r, t)] có trong train -> mô hình không sai, là "âm giả" của OGB
  E4 thực thể hiếm         : đáp án đúng có bậc trên train <= 5
  E5 thiên vị hub          : c thuộc 1% thực thể bậc cao nhất (và đáp án đúng thì không)
  E1 sai kiểu              : c và đáp án đúng đều có P31 (instance of) nhưng không chung lớp nào
  E2 đúng kiểu, sai thực thể: c và đáp án đúng có chung ít nhất một lớp P31
  E0 không rõ kiểu         : thiếu P31 nên không kết luận được
Ngoài nhãn chính, script cũng tính tỉ lệ ĐỘC LẬP của từng tiêu chí (một lỗi có thể thỏa nhiều tiêu chí).

Đầu ra : results/tables/err_*.csv, err_samples.csv (100 ca để xem tay), err_summary.md
         results/figures/err_categories.png, err_mrr_by_degree.png

Chạy:   venv\\Scripts\\python.exe analysis\\error_analysis.py
"""
import csv
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DATA = os.path.join(C.ROOT, "data", "ogbl-wikikg2", "wikikg-v2")
ERR_MODELS = ["TransE", "DistMult", "PairRE"]
LABELS = ["E3", "E4", "E5", "E1", "E2", "E0"]
LABEL_NAME = {"E3": "E3 đáp án khác cũng đúng", "E4": "E4 thực thể hiếm (bậc ≤ 5)",
              "E5": "E5 thiên vị hub", "E1": "E1 sai kiểu (P31)",
              "E2": "E2 đúng kiểu, sai thực thể", "E0": "E0 không rõ kiểu"}
LABEL_COLOR = {"E3": "#1baf7a", "E4": "#eda100", "E5": "#e87ba4", "E1": "#eb6834",
               "E2": "#2a78d6", "E0": "#b4b2ab"}
RARE_DEG = 5
HUB_PCT = 99.0
DEG_BINS = [0, 1, 6, 21, 101, 1001, np.inf]
DEG_LABELS = ["0", "1-5", "6-20", "21-100", "101-1000", ">1000"]
N_SAMPLES = 100


# ----------------------------------------------------------------------------- dữ liệu
def load_train():
    alt = os.environ.get("KGE_TRAIN_NPZ")  # chỉ dùng khi kiểm thử
    if alt:
        z = np.load(alt)
        return z["head"].astype(np.int64), z["relation"].astype(np.int64), z["tail"].astype(np.int64)
    path = os.path.join(DATA, "split", "time", "train.pt")
    if not os.path.exists(path):
        sys.exit(f"Không thấy {path}")
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    out = (np.asarray(d["head"], dtype=np.int64), np.asarray(d["relation"], dtype=np.int64),
           np.asarray(d["tail"], dtype=np.int64))
    del d
    return out


def load_mapping(name, key_int=True):
    path = os.path.join(DATA, "mapping", name)
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        return {int(a): b for a, b in rd}


def find_err_runs():
    out = {}
    for m in ERR_MODELS:
        d = C.find_run(m, ["_err"])
        if d and os.path.exists(os.path.join(d, "topk_test.npz")):
            out[m] = d
    return out


class TripleSet:
    """Tập bộ ba train dưới dạng khóa int64 đã sắp xếp; tra cứu bằng searchsorted."""

    def __init__(self, h, r, t, n_ent, n_rel):
        self.n_ent, self.n_rel = n_ent, n_rel
        self.keys = np.unique((r * n_ent + h) * n_ent + t)

    def contains(self, h, r, t):
        k = (r.astype(np.int64) * self.n_ent + h) * self.n_ent + t
        i = np.searchsorted(self.keys, k)
        i = np.minimum(i, len(self.keys) - 1)
        return self.keys[i] == k


class TypeIndex:
    """Lớp P31 (instance of) của mỗi thực thể, dạng CSR."""

    def __init__(self, h, r, t, p31_rel, n_ent):
        m = r == p31_rel
        hh, tt = h[m], t[m]
        o = np.lexsort((tt, hh))
        hh, tt = hh[o], tt[o]
        self.ptr = np.zeros(n_ent + 1, dtype=np.int64)
        np.add.at(self.ptr, hh + 1, 1)
        self.ptr = np.cumsum(self.ptr)
        self.cls = tt
        self.has = np.diff(self.ptr) > 0

    def share(self, a, b):
        """Mảng bool: a[i] và b[i] có chung ít nhất một lớp (chỉ có nghĩa khi cả hai đều có lớp)."""
        out = np.zeros(len(a), dtype=bool)
        for i, (x, y) in enumerate(zip(a, b)):
            ca = self.cls[self.ptr[x]:self.ptr[x + 1]]
            cb = self.cls[self.ptr[y]:self.ptr[y + 1]]
            if len(ca) and len(cb):
                out[i] = np.intersect1d(ca, cb, assume_unique=True).size > 0
        return out


# ----------------------------------------------------------------------------- gán nhãn
def label_errors(side, h, r, t, rank, top1, deg, hub_thr, ts, ti):
    """Trả về (mask lỗi, nhãn chính, dict tiêu chí độc lập) cho một hướng dự đoán."""
    gold = t if side == "tail" else h
    err = rank > 1
    if side == "tail":
        alt_true = ts.contains(h, r, top1)
    else:
        alt_true = ts.contains(top1, r, t)
    rare = deg[gold] <= RARE_DEG
    hub = (deg[top1] >= hub_thr) & (deg[gold] < hub_thr)
    typed = ti.has[top1] & ti.has[gold]
    same = np.zeros(len(gold), dtype=bool)
    same[typed & err] = ti.share(top1[typed & err], gold[typed & err])
    wrong_type = typed & ~same
    lab = np.full(len(gold), "", dtype=object)
    rest = err.copy()
    for name, cond in (("E3", alt_true), ("E4", rare), ("E5", hub), ("E1", wrong_type), ("E2", typed & same)):
        sel = rest & cond
        lab[sel] = name
        rest &= ~cond
    lab[rest] = "E0"
    crit = {"E3": alt_true, "E4": rare, "E5": hub, "E1": wrong_type, "E2": typed & same, "E0": ~typed}
    return err, lab, crit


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


# ----------------------------------------------------------------------------- main
def main():
    C.ensure_dirs()
    runs = find_err_runs()
    if not runs:
        sys.exit("Không thấy run *_err có topk_test.npz. Hãy chạy giai đoạn errdump rồi tải kết quả về results/runs.")
    models = [m for m in ERR_MODELS if m in runs]
    print("Run dùng:", ", ".join(f"{m} <- {os.path.basename(runs[m])}" for m in models))

    print("Đọc train ...")
    h_tr, r_tr, t_tr = load_train()
    rel2pid = load_mapping("reltype2relid.csv.gz")
    pid2rel = {v: k for k, v in rel2pid.items()}
    R = {m: C.load_ranks(runs[m]) for m in models}
    K = {m: dict(np.load(os.path.join(runs[m], "topk_test.npz"))) for m in models}
    n_ent = int(max(h_tr.max(), t_tr.max(), *(R[m]["head"].max() for m in models),
                    *(R[m]["tail"].max() for m in models),
                    *(K[m][f"{sd}_top"].max() for m in models for sd in ("head", "tail")))) + 1
    n_rel = int(max(r_tr.max(), *(R[m]["relation"].max() for m in models))) + 1

    deg = np.bincount(h_tr, minlength=n_ent) + np.bincount(t_tr, minlength=n_ent)
    hub_thr = np.percentile(deg[deg > 0], HUB_PCT)
    print(f"  {len(h_tr):,} bộ ba, {n_ent:,} thực thể; ngưỡng hub (top 1%): bậc >= {hub_thr:.0f}")
    ts = TripleSet(h_tr, r_tr, t_tr, n_ent, n_rel)
    p31 = pid2rel.get("P31", -1)
    if p31 < 0:
        print("  ! Không tìm thấy P31 trong mapping; nhãn kiểu sẽ là E0")
    ti = TypeIndex(h_tr, r_tr, t_tr, p31, n_ent)
    print(f"  {ti.has.mean()*100:.1f}% thực thể có P31 trong train")
    del h_tr, r_tr, t_tr

    st = C.relation_stats()
    cat_of_rel = np.asarray(st["category"], dtype=object)

    # ---- kiểm tra mẫu khớp nhau giữa các mô hình
    idx = K[models[0]]["index"]
    for m in models[1:]:
        if not np.array_equal(K[m]["index"], idx):
            sys.exit(f"Mẫu topk của {m} khác {models[0]}: không so sánh chéo được")
    z0 = R[models[0]]
    h, r, t = z0["head"][idx].astype(np.int64), z0["relation"][idx].astype(np.int64), z0["tail"][idx].astype(np.int64)
    cat = cat_of_rel[r]
    n = len(idx)
    print(f"  mẫu phân tích: {n:,} bộ ba test")

    # ---- 1) MRR theo bậc của đáp án đúng (toàn bộ test)
    deg_rows = []
    deg_plot = {}
    for m in models:
        z = R[m]
        for side, gold, rk in (("head", z["head"], z["head_rank"]), ("tail", z["tail"], z["tail_rank"])):
            b = np.digitize(deg[gold], DEG_BINS[1:-1], right=False)
            for i, lab in enumerate(DEG_LABELS):
                sel = b == i
                if sel.sum() == 0:
                    continue
                mrr = float((1.0 / rk[sel]).mean())
                deg_rows.append([m, side, lab, int(sel.sum()), round(mrr, 4)])
                deg_plot.setdefault((m, side), []).append((i, mrr, int(sel.sum())))
    write_csv(os.path.join(C.TAB, "err_mrr_by_degree.csv"), ["model", "side", "gold_degree", "n", "mrr"], deg_rows)

    # ---- 2) gán nhãn lỗi
    lab_rows, crit_rows, cat_rows = [], [], []
    labels, errs, top1s = {}, {}, {}
    for m in models:
        z, k = R[m], K[m]
        for side in ("tail", "head"):
            rank = z[f"{side}_rank"][idx]
            top1 = k[f"{side}_top"][:, 0].astype(np.int64)
            err, lab, crit = label_errors(side, h, r, t, rank, top1, deg, hub_thr, ts, ti)
            labels[(m, side)], errs[(m, side)], top1s[(m, side)] = lab, err, top1
            ne = int(err.sum())
            row = [m, side, n, ne, round(ne / n, 4), int((rank > 10).sum())]
            for L in LABELS:
                row.append(round(float((lab == L).sum()) / max(ne, 1), 4))
            lab_rows.append(row)
            crit_rows.append([m, side, ne] + [round(float((crit[L] & err).sum()) / max(ne, 1), 4) for L in LABELS])
            for c in C.CATS:
                s = cat == c
                es = err & s
                if s.sum() == 0:
                    continue
                cat_rows.append([m, side, c, int(s.sum()), round(float(es.sum()) / s.sum(), 4)]
                                + [round(float((lab[es] == L).sum()) / max(es.sum(), 1), 4) for L in LABELS])
    write_csv(os.path.join(C.TAB, "err_labels.csv"),
              ["model", "side", "n", "n_err_rank_gt1", "err_rate", "n_rank_gt10"] + [f"share_{L}" for L in LABELS],
              lab_rows)
    write_csv(os.path.join(C.TAB, "err_criteria_independent.csv"),
              ["model", "side", "n_err"] + [f"rate_{L}" for L in LABELS], crit_rows)
    write_csv(os.path.join(C.TAB, "err_labels_by_category.csv"),
              ["model", "side", "category", "n", "err_rate"] + [f"share_{L}" for L in LABELS], cat_rows)

    # ---- 3) giao giữa các mô hình (lỗi Hits@10: rank > 10)
    inter_rows = []
    for side in ("tail", "head"):
        F = {m: R[m][f"{side}_rank"][idx] > 10 for m in models}
        allf = np.logical_and.reduce([F[m] for m in models])
        nonef = ~np.logical_or.reduce([F[m] for m in models])
        inter_rows.append([side, "tất cả mô hình đều trượt", int(allf.sum()), round(allf.mean(), 4)])
        inter_rows.append([side, "không mô hình nào trượt", int(nonef.sum()), round(nonef.mean(), 4)])
        for m in models:
            only = F[m] & np.logical_and.reduce([~F[o] for o in models if o != m])
            inter_rows.append([side, f"chỉ {m} trượt", int(only.sum()), round(only.mean(), 4)])
        gold = t if side == "tail" else h
        for c in C.CATS:
            s = cat == c
            if s.sum():
                inter_rows.append([side, f"tất cả trượt, quan hệ {c}", int((allf & s).sum()), round(float((allf & s).sum()) / s.sum(), 4)])
        inter_rows.append([side, "tất cả trượt, đáp án bậc <= 5", int((allf & (deg[gold] <= RARE_DEG)).sum()),
                           round(float((allf & (deg[gold] <= RARE_DEG)).sum()) / max((deg[gold] <= RARE_DEG).sum(), 1), 4)])
    write_csv(os.path.join(C.TAB, "err_model_overlap.csv"), ["side", "group", "count", "fraction_of_sample"], inter_rows)

    # ---- 4) xuất 100 ca để xem tay
    ent2q = load_mapping("nodeidx2entityid.csv.gz")
    rng = np.random.default_rng(0)
    pool = []
    for side in ("tail", "head"):
        allf = np.logical_and.reduce([R[m][f"{side}_rank"][idx] > 10 for m in models])
        pool += [(side, int(i)) for i in np.flatnonzero(allf)]
    pick = [pool[i] for i in rng.choice(len(pool), size=min(N_SAMPLES, len(pool)), replace=False)] if pool else []
    srows = []
    for side, i in sorted(pick):
        gold = int(t[i] if side == "tail" else h[i])
        row = [side, ent2q.get(int(h[i]), h[i]), rel2pid.get(int(r[i]), r[i]), ent2q.get(int(t[i]), t[i]),
               cat[i], ent2q.get(gold, gold), int(deg[gold])]
        for m in models:
            c1 = int(top1s[(m, side)][i])
            row += [ent2q.get(c1, c1), int(R[m][f"{side}_rank"][idx][i]), labels[(m, side)][i]]
        row += [f"https://www.wikidata.org/wiki/{ent2q.get(int(h[i]), '')}",
                f"https://www.wikidata.org/wiki/Property:{rel2pid.get(int(r[i]), '')}", ""]
        srows.append(row)
    hdr = ["predict", "head_QID", "relation_PID", "tail_QID", "rel_category", "gold_QID", "gold_degree"]
    for m in models:
        hdr += [f"{m}_top1_QID", f"{m}_rank", f"{m}_label"]
    hdr += ["link_head", "link_relation", "ghi_chu_xem_tay"]
    write_csv(os.path.join(C.TAB, "err_samples.csv"), hdr, srows)

    # ---- 5) hình
    plt = setup_mpl()
    # 5a. Tỉ lệ nhãn lỗi (thanh ngang 100%)
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(lab_rows) + 1.6))
    ys = np.arange(len(lab_rows))[::-1]
    for y, row in zip(ys, lab_rows):
        left = 0.0
        for j, L in enumerate(LABELS):
            v = row[6 + j]
            ax.barh(y, v, left=left, height=0.62, color=LABEL_COLOR[L], edgecolor=C.SURFACE, linewidth=2)
            if v >= 0.06:
                ax.text(left + v / 2, y, f"{v*100:.0f}%", ha="center", va="center", fontsize=8, color=C.INK)
            left += v
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r_[0]} – dự đoán {r_[1]} (lỗi {r_[4]*100:.0f}%)" for r_ in lab_rows], fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_title("Phân loại lỗi (rank > 1) theo ứng viên đứng đầu", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=LABEL_COLOR[L], label=LABEL_NAME[L]) for L in LABELS],
              loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "err_categories.png"), dpi=160)
    plt.close(fig)

    # 5b. MRR theo bậc đáp án đúng, hai biểu đồ (tail / head) cạnh nhau, cùng trục y
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, side in zip(axes, ("tail", "head")):
        for m in models:
            pts = deg_plot.get((m, side), [])
            if not pts:
                continue
            xs, ys_, _ = zip(*pts)
            ax.plot(xs, ys_, color=C.COLORS[m], lw=2, marker="o", ms=8, mec=C.SURFACE, mew=2, label=m)
        ax.set_xticks(range(len(DEG_LABELS)))
        ax.set_xticklabels(DEG_LABELS)
        ax.set_xlabel("Bậc của đáp án đúng trên train")
        ax.set_title(f"Dự đoán {side}", loc="left")
    axes[0].set_ylabel("Test MRR")
    axes[0].legend(loc="upper left")
    fig.suptitle("MRR theo độ phổ biến của thực thể cần dự đoán", x=0.01, ha="left", color=C.INK)
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "err_mrr_by_degree.png"), dpi=160)
    plt.close(fig)

    # ---- 6) tóm tắt
    md = ["# Phân tích lỗi (tự sinh bởi analysis/error_analysis.py)\n",
          f"Mẫu: {n:,} bộ ba test (cùng mẫu cho mọi mô hình). Lỗi = rank > 1. "
          f"Hub = bậc >= {hub_thr:.0f} (top 1%). Thực thể hiếm = bậc <= {RARE_DEG}. "
          f"{ti.has.mean()*100:.1f}% thực thể có P31.\n",
          "## Nhãn chính của lỗi\n",
          "| Mô hình | Hướng | Tỉ lệ lỗi | rank>10 | " + " | ".join(LABELS) + " |",
          "|---|---|---:|---:|" + "---:|" * len(LABELS)]
    for x in lab_rows:
        md.append(f"| {x[0]} | {x[1]} | {x[4]*100:.1f}% | {x[5]/x[2]*100:.1f}% | "
                  + " | ".join(f"{v*100:.1f}%" for v in x[6:]) + " |")
    md += ["", "Chú thích: " + "; ".join(LABEL_NAME[L] for L in LABELS), "",
           "## Tiêu chí độc lập (một lỗi có thể thỏa nhiều tiêu chí)\n",
           "| Mô hình | Hướng | " + " | ".join(LABELS) + " |", "|---|---|" + "---:|" * len(LABELS)]
    for x in crit_rows:
        md.append(f"| {x[0]} | {x[1]} | " + " | ".join(f"{v*100:.1f}%" for v in x[3:]) + " |")
    md += ["", "## Giao lỗi giữa các mô hình (Hits@10)\n", "| Hướng | Nhóm | Số ca | Tỉ lệ |", "|---|---|---:|---:|"]
    for x in inter_rows:
        md.append(f"| {x[0]} | {x[1]} | {x[2]:,} | {x[3]*100:.1f}% |")
    md += ["", "## MRR theo bậc đáp án đúng (toàn bộ test)\n", "| Mô hình | Hướng | Bậc | n | MRR |",
           "|---|---|---|---:|---:|"]
    for x in deg_rows:
        md.append(f"| {x[0]} | {x[1]} | {x[2]} | {x[3]:,} | {x[4]:.3f} |")
    md.append(f"\n{len(srows)} ca mọi mô hình cùng trượt Hits@10 được xuất ra results/tables/err_samples.csv "
              "để xem tay trên Wikidata (cột ghi_chu_xem_tay).")
    out = os.path.join(C.TAB, "err_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("  ->", os.path.relpath(out, C.ROOT))
    print("Xong.")


if __name__ == "__main__":
    main()
