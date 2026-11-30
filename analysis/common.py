"""Hàm dùng chung cho các script phân tích (chạy trên máy cá nhân, chỉ cần numpy/pandas/matplotlib)."""
import glob
import json
import os

import numpy as np

ROOT = os.environ.get("KGE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Màu cố định theo mô hình (thứ tự categorical của bảng màu tham chiếu; đã kiểm tra CVD)
COLORS = {"TransE": "#2a78d6", "DistMult": "#eb6834", "ComplEx": "#1baf7a",
          "RotatE": "#eda100", "PairRE": "#e87ba4"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
RUNS = os.path.join(ROOT, "results", "runs")
FIG = os.path.join(ROOT, "results", "figures")
TAB = os.path.join(ROOT, "results", "tables")
MODELS = ["TransE", "DistMult", "ComplEx", "RotatE", "PairRE"]
CATS = ["1-1", "1-N", "N-1", "N-N"]

# Run "cuối cùng" dùng cho so sánh chính (Q1, phân tích lỗi): ưu tiên theo thứ tự trong danh sách.
FINAL_TAGS = {
    "TransE": ["_main300", "_main"],
    "DistMult": ["_long", "_main"],
    "ComplEx": ["_long", "_main"],
    "RotatE": ["_g6_main300", "_main"],
    "PairRE": ["_main300", "_main"],
}


def ensure_dirs():
    for d in (FIG, TAB):
        os.makedirs(d, exist_ok=True)


def load_results(run_dir):
    with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as f:
        return json.load(f)


def find_run(model, suffixes):
    for suf in suffixes:
        cands = sorted(d for d in glob.glob(os.path.join(RUNS, f"{model}_*{suf}"))
                       if os.path.exists(os.path.join(d, "ranks_test.npz")) and d.endswith(suf))
        if cands:
            return cands[-1]
    return None


def final_runs():
    out = {}
    for m in MODELS:
        d = find_run(m, FINAL_TAGS[m])
        if d:
            out[m] = d
    return out


def runs_with_tag(suffix):
    out = {}
    for m in MODELS:
        d = find_run(m, [suffix])
        if d:
            out[m] = d
    return out


def load_ranks(run_dir, split="test"):
    z = np.load(os.path.join(run_dir, f"ranks_{split}.npz"))
    return {k: z[k] for k in z.files}


def relation_stats(any_run_dir=None):
    """Thống kê quan hệ trên train (giống nhau ở mọi run). Lấy từ run được chỉ định hoặc run bất kỳ có file."""
    path = os.path.join(any_run_dir, "relation_stats_train.json") if any_run_dir else ""
    if not os.path.exists(path):
        cands = sorted(glob.glob(os.path.join(RUNS, "*", "relation_stats_train.json")))
        if not cands:
            raise FileNotFoundError("Không thấy relation_stats_train.json trong results/runs")
        path = cands[0]
    with open(path, encoding="utf-8") as f:
        st = json.load(f)
    return {k: np.array(v) for k, v in st.items()}


def bootstrap_ci(x, b=500, seed=0):
    """95% CI của trung bình bằng bootstrap (lấy mẫu lại theo bộ ba)."""
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.empty(b)
    for i in range(b):
        means[i] = x[rng.integers(0, n, n)].mean()
    return tuple(np.percentile(means, [2.5, 97.5]))


def paired_bootstrap_p(a, b_, b=2000, seed=0):
    """Kiểm định cặp: P(mean(a - b) <= 0) theo bootstrap. a, b cùng thứ tự bộ ba."""
    d = a - b_
    rng = np.random.default_rng(seed)
    n = len(d)
    cnt = 0
    for _ in range(b):
        if d[rng.integers(0, n, n)].mean() <= 0:
            cnt += 1
    return cnt / b
