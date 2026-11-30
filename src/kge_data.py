"""
kge_data.py - Đọc dữ liệu ogbl-wikikg2 và tính thống kê quan hệ (chỉ dùng numpy).

Module này KHÔNG ghi gì vào thư mục dữ liệu; mọi hàm chỉ đọc.
Tách riêng khỏi phần PyTorch để có thể kiểm thử độc lập.
"""
import gc
import os

import numpy as np

SUBSAMPLING_START = 4  # giống code OGB/RotatE: bộ đếm khởi tạo = 4


# ---------------------------------------------------------------------------
# Đọc file split
# ---------------------------------------------------------------------------
def split_path(data_dir, name):
    return os.path.join(data_dir, "split", "time", f"{name}.pt")


def load_split(data_dir, name):
    """Đọc train/valid/test.pt (dict numpy do OGB tạo). Chỉ đọc, không sửa file."""
    import torch  # import muộn để module này vẫn dùng được khi không có torch

    path = split_path(data_dir, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không thấy {path}. Kiểm tra lại --data_dir.")
    return torch.load(path, map_location="cpu", weights_only=False)


def subset_eval_split(d, n, seed):
    """Lấy n bộ ba cố định (theo seed) từ valid/test, sao chép ra mảng nhỏ
    rồi để dict lớn được giải phóng. n <= 0 nghĩa là lấy toàn bộ."""
    total = len(d["head"])
    if n is None or n <= 0 or n >= total:
        idx = np.arange(total)
    else:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(total, size=n, replace=False))
    out = {
        "head": np.ascontiguousarray(d["head"][idx]),
        "relation": np.ascontiguousarray(d["relation"][idx]),
        "tail": np.ascontiguousarray(d["tail"][idx]),
        "head_neg": np.ascontiguousarray(d["head_neg"][idx]),
        "tail_neg": np.ascontiguousarray(d["tail_neg"][idx]),
        "index": idx,
    }
    return out


def free(obj_dict):
    """Xóa tham chiếu tới dict lớn và gọi GC (giải phóng RAM)."""
    obj_dict.clear()
    gc.collect()


# ---------------------------------------------------------------------------
# Thống kê quan hệ trên tập train
# ---------------------------------------------------------------------------
def subsampling_weights(h, r, t, num_rel):
    """Trọng số subsampling như code RotatE/OGB:
    w = 1 / sqrt(count(h, r) + count(t, -r-1)), mỗi bộ đếm bắt đầu từ 4."""
    h = h.astype(np.int64)
    r = r.astype(np.int64)
    t = t.astype(np.int64)
    key_hr = h * num_rel + r
    _, inv, cnt = np.unique(key_hr, return_inverse=True, return_counts=True)
    c_hr = cnt[inv]
    del key_hr, inv, cnt
    key_tr = t * num_rel + r
    _, inv, cnt = np.unique(key_tr, return_inverse=True, return_counts=True)
    c_tr = cnt[inv]
    del key_tr, inv, cnt
    total = c_hr + c_tr + 2 * SUBSAMPLING_START
    return (1.0 / np.sqrt(total.astype(np.float64))).astype(np.float32)


def relation_candidates(r, e, num_ent, num_rel):
    """Danh sách thực thể duy nhất xuất hiện ở một vị trí (head hoặc tail)
    của mỗi quan hệ, dạng CSR: (cands, offsets, counts).
    Dùng cho type-constrained negative sampling và thống kê bản số."""
    key = np.unique(r.astype(np.int64) * num_ent + e.astype(np.int64))
    rel_of_key = key // num_ent
    cands = (key % num_ent).astype(np.int64)
    counts = np.bincount(rel_of_key, minlength=num_rel).astype(np.int64)
    offsets = np.zeros(num_rel, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)[:-1]
    return cands, offsets, counts


def relation_stats(h, r, t, num_ent, num_rel, threshold=1.5):
    """tph, hpt, xác suất Bernoulli thay head, và nhãn 1-1/1-N/N-1/N-N.
    tph = số tail trung bình trên mỗi head; hpt = số head trung bình trên mỗi tail."""
    n_r = np.bincount(r, minlength=num_rel).astype(np.float64)
    _, _, uh = relation_candidates(r, h, num_ent, num_rel)
    _, _, ut = relation_candidates(r, t, num_ent, num_rel)
    with np.errstate(divide="ignore", invalid="ignore"):
        tph = np.where(uh > 0, n_r / np.maximum(uh, 1), 1.0)
        hpt = np.where(ut > 0, n_r / np.maximum(ut, 1), 1.0)
    # Bernoulli (Wang et al. 2014): thay head với xác suất tph / (tph + hpt)
    p_head = tph / (tph + hpt)
    cat = np.empty(num_rel, dtype=object)
    many_t = tph >= threshold
    many_h = hpt >= threshold
    cat[~many_t & ~many_h] = "1-1"
    cat[many_t & ~many_h] = "1-N"
    cat[~many_t & many_h] = "N-1"
    cat[many_t & many_h] = "N-N"
    return {
        "num_triples": n_r.astype(np.int64),
        "unique_heads": uh,
        "unique_tails": ut,
        "tph": tph,
        "hpt": hpt,
        "p_head": p_head.astype(np.float32),
        "category": cat,
    }


def random_rank_mrr(num_neg=500):
    """MRR kỳ vọng nếu xếp hạng ngẫu nhiên giữa 1 đáp án đúng và num_neg ứng viên âm."""
    k = np.arange(1, num_neg + 2, dtype=np.float64)
    return float(np.mean(1.0 / k))
