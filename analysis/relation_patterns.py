#!/usr/bin/env python3
"""
relation_patterns.py - Phân loại 535 quan hệ theo MẪU QUAN HỆ trên tập train (cho Q1).

  * Đối xứng / phản đối xứng: tỉ lệ cặp (h, t) của r mà (t, r, h) cũng có trong train.
        sym_ratio >= 0,8 -> symmetric ; <= 0,05 -> antisymmetric ; còn lại -> other
  * Nghịch đảo: cặp (r1, r2), r1 != r2, có tỉ lệ (h, r1, t) -> (t, r2, h) >= 0,8.
    (ước lượng trên tối đa 20.000 bộ ba mỗi quan hệ để tiết kiệm RAM)

Đầu vào : data/ogbl-wikikg2/wikikg-v2/split/time/train.pt (chỉ đọc), mapping/reltype2relid.csv.gz
Đầu ra  : results/tables/relation_patterns.csv
RAM     : ~2-3 GB (an toàn với máy 8 GB). Thời gian: vài phút.

Chạy:   venv\\Scripts\\python.exe analysis\\relation_patterns.py
"""
import csv
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DATA = os.path.join(C.ROOT, "data", "ogbl-wikikg2", "wikikg-v2")
SYM_HI, SYM_LO, INV_THR, PER_REL_CAP = 0.8, 0.05, 0.8, 20000


def load_train():
    path = os.path.join(DATA, "split", "time", "train.pt")
    if not os.path.exists(path):
        sys.exit(f"Không thấy {path}")
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    return (np.asarray(d["head"], dtype=np.int64), np.asarray(d["relation"], dtype=np.int64),
            np.asarray(d["tail"], dtype=np.int64))


def load_pid():
    path = os.path.join(DATA, "mapping", "reltype2relid.csv.gz")
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        return {int(a): b for a, b in rd}


def symmetry(h, r, t, n_ent, n_rel):
    """sym_ratio[r] = #{(h,t) thuộc r: (t,h) thuộc r} / #r, tính trên cặp duy nhất."""
    fwd = np.unique((r * n_ent + h) * n_ent + t)          # khóa duy nhất (r,h,t); < 2^63 vì 535*2.5e6^2 ~ 3.3e15
    rr = fwd // (n_ent * n_ent)
    hh = (fwd // n_ent) % n_ent
    tt = fwd % n_ent
    rev = (rr * n_ent + tt) * n_ent + hh
    hit = np.isin(rev, fwd, assume_unique=False) & (hh != tt)  # bỏ vòng tự thân h == t
    tot = np.bincount(rr, minlength=n_rel)
    sym = np.bincount(rr[hit], minlength=n_rel)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, sym / np.maximum(tot, 1), np.nan), tot


def inverses(h, r, t, n_ent, n_rel, seed=0):
    """Trả về (best_partner[r1], best_ratio[r1]) với r2 != r1."""
    rng = np.random.default_rng(seed)
    # lấy mẫu tối đa PER_REL_CAP bộ ba mỗi quan hệ làm vế trái
    order = np.argsort(r, kind="stable")
    counts = np.bincount(r, minlength=n_rel)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    left = []
    for rel in range(n_rel):
        idx = order[starts[rel]:starts[rel] + counts[rel]]
        if len(idx) > PER_REL_CAP:
            idx = rng.choice(idx, PER_REL_CAP, replace=False)
        left.append(idx)
    left = np.concatenate(left)
    # vế phải: toàn bộ train, khóa theo cặp (h, t) -> danh sách quan hệ
    pair = h * n_ent + t
    o = np.argsort(pair, kind="stable")
    pair_sorted, rel_sorted = pair[o], r[o]
    q = t[left] * n_ent + h[left]                     # tìm (t, ?, h)
    lo = np.searchsorted(pair_sorted, q, side="left")
    hi = np.searchsorted(pair_sorted, q, side="right")
    n_match = hi - lo
    has = n_match > 0
    li = np.repeat(np.arange(len(left))[has], n_match[has])          # chỉ số bộ ba vế trái
    # vị trí khớp, vector hóa: lo lặp lại + độ lệch trong từng đoạn
    offs = np.arange(len(li)) - np.repeat(np.cumsum(n_match[has]) - n_match[has], n_match[has])
    pos = np.repeat(lo[has], n_match[has]) + offs
    rows_r2 = rel_sorted[pos]
    rows_r1 = r[left][li]
    keep = rows_r1 != rows_r2
    # mỗi bộ ba trái chỉ đếm 1 lần cho mỗi r2
    lp = np.unique(li[keep] * n_rel + rows_r2[keep])
    pairs = r[left][lp // n_rel] * n_rel + lp % n_rel
    uniq, cnt = np.unique(pairs, return_counts=True)
    sample_n = np.bincount(r[left], minlength=n_rel)
    best_p = np.full(n_rel, -1)
    best_v = np.zeros(n_rel)
    for u, c in zip(uniq, cnt):
        r1, r2 = divmod(int(u), n_rel)
        v = c / max(sample_n[r1], 1)
        if v > best_v[r1]:
            best_v[r1], best_p[r1] = v, r2
    return best_p, best_v


def main():
    C.ensure_dirs()
    print("Đọc train.pt ...")
    h, r, t = load_train()
    n_ent = int(max(h.max(), t.max())) + 1
    n_rel = int(r.max()) + 1
    print(f"{len(h):,} bộ ba | {n_ent:,} thực thể | {n_rel} quan hệ")
    pid = load_pid()

    print("Tính đối xứng ...")
    sym, tot = symmetry(h, r, t, n_ent, n_rel)
    print("Tính quan hệ nghịch đảo (lấy mẫu) ...")
    inv_p, inv_v = inverses(h, r, t, n_ent, n_rel)

    rows = []
    for rel in range(n_rel):
        s = sym[rel]
        pat = "symmetric" if s >= SYM_HI else ("antisymmetric" if s <= SYM_LO else "other")
        rows.append({"relation": rel, "pid": pid.get(rel, ""), "n_train": int(tot[rel]),
                     "sym_ratio": round(float(s), 4) if not np.isnan(s) else "",
                     "pattern": pat, "has_inverse": int(inv_v[rel] >= INV_THR),
                     "inverse_of": int(inv_p[rel]) if inv_v[rel] >= INV_THR else "",
                     "inverse_pid": pid.get(int(inv_p[rel]), "") if inv_v[rel] >= INV_THR else "",
                     "inverse_ratio": round(float(inv_v[rel]), 4)})
    path = os.path.join(C.TAB, "relation_patterns.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print("Mẫu:", dict(Counter(x["pattern"] for x in rows)), "| có nghịch đảo:", sum(x["has_inverse"] for x in rows))
    print("Ví dụ đối xứng:", [x["pid"] for x in rows if x["pattern"] == "symmetric"][:10])
    print("Ví dụ nghịch đảo:", [(x["pid"], x["inverse_pid"]) for x in rows if x["has_inverse"]][:10])
    print("Đã ghi:", path)


if __name__ == "__main__":
    main()
