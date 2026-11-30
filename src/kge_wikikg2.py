#!/usr/bin/env python3
"""
kge_wikikg2.py - Huấn luyện từ đầu và đánh giá KGE trên ogbl-wikikg2.

Mô hình: TransE, DistMult, ComplEx, RotatE, PairRE (khởi tạo ngẫu nhiên, không pre-train).
Một lần chạy = một cấu hình. Kết quả lưu trong <out_dir>/<run_name>/.

Các nguyên tắc an toàn đã cài sẵn:
  * Chỉ ĐỌC thư mục dữ liệu; từ chối ghi nếu out_dir nằm trong data_dir hoặc /kaggle/input.
  * Không xóa bất kỳ file nào (kể cả checkpoint của chính nó), trừ file tạm *.tmp do nó tạo.
  * Ghi file kiểu nguyên tử (ghi .tmp rồi đổi tên) để không làm hỏng checkpoint cũ khi lỗi.
  * Kiểm tra dung lượng đĩa trống trước khi lưu; thiếu thì bỏ qua lần lưu, không ghi đè.
  * Giới hạn luồng CPU, giới hạn tỉ lệ bộ nhớ GPU, giới hạn thời gian chạy (tự lưu và dừng).
  * Dừng sớm nếu loss bị NaN, hoặc nếu MRR không vượt mức ngẫu nhiên (bắt lỗi kiểu loss ngược dấu).

Chạy thử nhanh (1-2 phút):
  python kge_wikikg2.py --data_dir <...> --out_dir /kaggle/working/runs --model TransE --smoke
"""
import os

# Giới hạn luồng CPU trước khi import torch/numpy.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import gc
import json
import logging
import math
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kge_data as kd  # noqa: E402

MODELS = ("TransE", "DistMult", "ComplEx", "RotatE", "PairRE")
DISTANCE_MODELS = ("TransE", "RotatE", "PairRE")

# Điểm khởi đầu cho siêu tham số (theo tinh thần code OGB/RotatE).
# Đây KHÔNG phải giá trị tối ưu: cần dò lại theo kế hoạch (wikikg2-mini / valid).
PRESETS = {
    "TransE": dict(gamma=30.0, lr=5e-4, reg=0.0),
    "DistMult": dict(gamma=0.0, lr=1e-3, reg=1e-4),
    "ComplEx": dict(gamma=0.0, lr=1e-3, reg=1e-4),
    "RotatE": dict(gamma=12.0, lr=5e-4, reg=0.0),
    "PairRE": dict(gamma=8.0, lr=1e-3, reg=0.0),
}

log = logging.getLogger("kge")


# ---------------------------------------------------------------------------
# Tiện ích an toàn
# ---------------------------------------------------------------------------
def is_inside(child, parent):
    child = os.path.realpath(child)
    parent = os.path.realpath(parent)
    return child == parent or child.startswith(parent + os.sep)


def check_output_location(out_dir, data_dir):
    if is_inside(out_dir, data_dir):
        sys.exit(f"[DỪNG] out_dir ({out_dir}) nằm trong data_dir. Không ghi vào thư mục dữ liệu.")
    if os.path.exists("/kaggle/input") and is_inside(out_dir, "/kaggle/input"):
        sys.exit("[DỪNG] Không được ghi vào /kaggle/input. Dùng /kaggle/working/...")


def disk_free_bytes(path):
    return shutil.disk_usage(path).free


def safe_save(obj, path, est_bytes, reserve_gb):
    """Lưu nguyên tử nếu đủ đĩa. Trả về True nếu lưu thành công."""
    free = disk_free_bytes(os.path.dirname(path))
    need = int(est_bytes * 1.1) + int(reserve_gb * 1024**3)
    if free < need:
        log.error(
            "Không đủ đĩa để lưu %s (trống %.2f GB, cần ~%.2f GB). Bỏ qua lần lưu này; "
            "file cũ (nếu có) được giữ nguyên.",
            os.path.basename(path), free / 1024**3, need / 1024**3,
        )
        return False
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
        return True
    except Exception as e:  # noqa: BLE001
        log.error("Lỗi khi lưu %s: %s. File cũ được giữ nguyên.", path, e)
        if os.path.exists(tmp):
            os.remove(tmp)  # chỉ xóa file tạm do chính script tạo
        return False


def write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)
    os.replace(tmp, path)


def ram_available_gb():
    try:
        import psutil

        return psutil.virtual_memory().available / 1024**3
    except ImportError:
        return None


def gpu_mem_str():
    if not torch.cuda.is_available():
        return "cpu"
    return (f"GPU alloc {torch.cuda.memory_allocated() / 1024**3:.2f} GB, "
            f"peak {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


# ---------------------------------------------------------------------------
# Mô hình
# ---------------------------------------------------------------------------
class KGEModel(nn.Module):
    """dim = số số thực trên mỗi thực thể (ComplEx/RotatE: dim/2 chiều phức)."""

    def __init__(self, name, num_ent, num_rel, dim, gamma, init_range=None, sparse=False,
                 rotate_free_modulus=False, pairre_no_norm=False, pairre_single_rel=False,
                 bilinear_rel_init="identity"):
        super().__init__()
        if name not in MODELS:
            raise ValueError(f"Mô hình không hỗ trợ: {name}")
        if name in ("ComplEx", "RotatE") and dim % 2:
            raise ValueError("ComplEx/RotatE cần dim chẵn (phần thực + phần ảo).")
        self.name = name
        self.dim = dim
        self.gamma = float(gamma)
        self.rotate_free_modulus = rotate_free_modulus
        self.pairre_no_norm = pairre_no_norm
        self.pairre_single_rel = pairre_single_rel

        hidden = dim // 2 if name in ("ComplEx", "RotatE") else dim
        # Như code RotatE: embedding_range = (gamma + epsilon) / hidden_dim
        self.emb_range = (self.gamma + 2.0) / hidden

        if name == "RotatE":
            rel_dim = dim if rotate_free_modulus else dim // 2
        elif name == "PairRE":
            rel_dim = dim if pairre_single_rel else 2 * dim
        else:
            rel_dim = dim

        self.bilinear_rel_init = bilinear_rel_init
        if init_range is None:
            if name in DISTANCE_MODELS:
                init_range = self.emb_range  # như code RotatE
            elif bilinear_rel_init == "identity":
                # r ~ 1 => điểm ban đầu ~ <h,t>; chọn a để std(<h,t>) = sqrt(dim)*a^2/3 = 1
                init_range = math.sqrt(3.0 / math.sqrt(dim))
            else:
                # r ngẫu nhiên: std(sum h r t) = sqrt(dim)*(a/sqrt(3))^3 = 1
                init_range = math.sqrt(3.0) * dim ** (-1.0 / 6.0)
        self.init_range = float(init_range)

        self.ent = nn.Embedding(num_ent, dim, sparse=sparse)
        self.rel = nn.Embedding(num_rel, rel_dim)
        nn.init.uniform_(self.ent.weight, -self.init_range, self.init_range)
        if name == "RotatE" and rotate_free_modulus:
            nn.init.uniform_(self.rel.weight, -1.0, 1.0)
        elif name in ("RotatE", "PairRE"):
            # RotatE: pha được ánh xạ từ [-emb_range, emb_range] sang [-pi, pi]
            nn.init.uniform_(self.rel.weight, -self.emb_range, self.emb_range)
        elif bilinear_rel_init == "identity":
            # Khởi tạo quan hệ gần "đơn vị": tránh sập r -> 0 (đã gặp ở pilot: loss kẹt ~ln2, MRR = ngẫu nhiên).
            # DistMult: r = 1 + nhiễu; ComplEx: phần thực = 1 + nhiễu, phần ảo = nhiễu nhỏ.
            with torch.no_grad():
                nn.init.uniform_(self.rel.weight, -0.1, 0.1)
                if name == "DistMult":
                    self.rel.weight += 1.0
                else:
                    self.rel.weight[:, : rel_dim // 2] += 1.0
        else:
            nn.init.uniform_(self.rel.weight, -self.init_range, self.init_range)

    def score(self, h, r, t):
        """h, r, t có thể broadcast với nhau, chiều cuối là embedding. Điểm cao = đúng hơn."""
        n = self.name
        if n == "TransE":
            return self.gamma - (h + r - t).abs().sum(-1)
        if n == "DistMult":
            return (h * r * t).sum(-1)
        if n == "ComplEx":
            hr, hi = h.chunk(2, -1)
            rr, ri = r.chunk(2, -1)
            tr, ti = t.chunk(2, -1)
            # Re(<h, r, conj(t)>)
            return (hr * rr * tr + hr * ri * ti + hi * rr * ti - hi * ri * tr).sum(-1)
        if n == "RotatE":
            hr, hi = h.chunk(2, -1)
            tr, ti = t.chunk(2, -1)
            if self.rotate_free_modulus:   # ablation A3: quan hệ phức tự do (không ràng buộc |r|=1)
                cr, ci = r.chunk(2, -1)
            else:
                phase = r / (self.emb_range / math.pi)
                cr, ci = torch.cos(phase), torch.sin(phase)
            re = hr * cr - hi * ci - tr
            im = hr * ci + hi * cr - ti
            return self.gamma - torch.sqrt(re * re + im * im + 1e-12).sum(-1)
        # PairRE
        if not self.pairre_no_norm:        # ablation A4 bỏ chuẩn hóa
            h = F.normalize(h, p=2, dim=-1)
            t = F.normalize(t, p=2, dim=-1)
        if self.pairre_single_rel:         # ablation A5: r_H = r_T
            return self.gamma - ((h - t) * r).abs().sum(-1)
        rh, rt = r.chunk(2, -1)
        return self.gamma - (h * rh - t * rt).abs().sum(-1)


# ---------------------------------------------------------------------------
# Negative sampling
# ---------------------------------------------------------------------------
class NegativeSampler:
    """Sinh ứng viên âm cho một batch.

    neg_side   : uniform  - thay head hoặc tail với xác suất 1/2
                 bernoulli - thay head với xác suất tph/(tph+hpt) của quan hệ
                 tail_only - chỉ thay tail (ablation A6)
    neg_source : uniform  - thực thể ngẫu nhiên đều trên toàn bộ 2,5 triệu
                 type     - thực thể từng xuất hiện ở đúng vị trí đó của quan hệ trong train
    shared     : True -> cả batch dùng chung K thực thể âm (tiết kiệm bộ nhớ, chỉ với uniform)
    """

    def __init__(self, num_ent, k, neg_side, neg_source, shared, device,
                 p_head=None, head_csr=None, tail_csr=None):
        if shared and neg_source == "type":
            raise ValueError("--shared_neg không dùng cùng --neg_source type.")
        self.num_ent, self.k = num_ent, k
        self.neg_side, self.neg_source, self.shared = neg_side, neg_source, shared
        self.device = device
        self.p_head = torch.as_tensor(p_head, device=device) if p_head is not None else None
        if neg_source == "type":
            self.h_cands, self.h_off, self.h_cnt = (torch.as_tensor(a, device=device) for a in head_csr)
            self.t_cands, self.t_off, self.t_cnt = (torch.as_tensor(a, device=device) for a in tail_csr)

    def corrupt_head_mask(self, r):
        b = r.shape[0]
        if self.neg_side == "tail_only":
            return torch.zeros(b, dtype=torch.bool, device=self.device)
        if self.neg_side == "bernoulli":
            return torch.rand(b, device=self.device) < self.p_head[r]
        return torch.rand(b, device=self.device) < 0.5

    def _type_sample(self, r, cands, off, cnt):
        b = r.shape[0]
        c = cnt[r].clamp(min=1)
        pos = (torch.rand(b, self.k, device=self.device) * c.unsqueeze(1)).long()
        pos = torch.minimum(pos, (c - 1).unsqueeze(1))
        return cands[off[r].unsqueeze(1) + pos]

    def sample(self, r, corrupt_head):
        b = r.shape[0]
        if self.neg_source == "uniform":
            if self.shared:
                return torch.randint(0, self.num_ent, (1, self.k), device=self.device)
            return torch.randint(0, self.num_ent, (b, self.k), device=self.device)
        nh = self._type_sample(r, self.h_cands, self.h_off, self.h_cnt)
        nt = self._type_sample(r, self.t_cands, self.t_off, self.t_cnt)
        return torch.where(corrupt_head.unsqueeze(1), nh, nt)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def compute_loss(model, h, r, t, neg, corrupt_head, args, sub_w=None):
    H = model.ent(h).unsqueeze(1)          # (B,1,d)
    R = model.rel(r).unsqueeze(1)          # (B,1,dr)
    T = model.ent(t).unsqueeze(1)          # (B,1,d)
    N = model.ent(neg)                     # (B,K,d) hoặc (1,K,d)

    pos = model.score(H, R, T).squeeze(1)  # (B,)
    m = corrupt_head.view(-1, 1, 1)
    Hn = torch.where(m, N, H)              # (B,K,d)
    Tn = torch.where(m, T, N)
    neg_s = model.score(Hn, R, Tn)         # (B,K)

    if args.loss == "margin":              # ablation A7: margin ranking (score cao = đúng)
        per = F.relu(args.margin - pos.unsqueeze(1) + neg_s).mean(1)
        loss = per.mean() if sub_w is None else (sub_w * per).sum() / sub_w.sum()
    else:
        pos_l = F.logsigmoid(pos)
        if args.adv_temp > 0:              # self-adversarial (Sun et al., 2019)
            w = F.softmax(neg_s * args.adv_temp, dim=1).detach()
            neg_l = (w * F.logsigmoid(-neg_s)).sum(1)
        else:
            neg_l = F.logsigmoid(-neg_s).mean(1)
        if sub_w is None:
            loss = -(pos_l.mean() + neg_l.mean()) / 2
        else:
            loss = -((sub_w * pos_l).sum() + (sub_w * neg_l).sum()) / (2 * sub_w.sum())

    if args.reg > 0:                       # N3 trên các embedding của batch
        reg = (H.abs().pow(3).sum(-1) + R.abs().pow(3).sum(-1) + T.abs().pow(3).sum(-1)).mean()
        loss = loss + args.reg * reg
    return loss, pos.detach(), neg_s.detach()


# ---------------------------------------------------------------------------
# Đánh giá (cùng công thức xếp hạng với OGB Evaluator cho ogbl-wikikg2)
# ---------------------------------------------------------------------------
def ogb_rank(pos, neg):
    """pos: (B,), neg: (B,K). rank = 0.5*(lạc quan + bi quan) + 1, như OGB."""
    p = pos.unsqueeze(1)
    opt = (neg > p).sum(1)
    pes = (neg >= p).sum(1)
    return 0.5 * (opt + pes).float() + 1.0


@torch.no_grad()
def evaluate(model, d, device, batch_size, evaluator=None):
    """d: dict numpy head/relation/tail/head_neg/tail_neg. Trả về metrics + rank từng bộ ba."""
    was_training = model.training
    model.eval()
    n = len(d["head"])
    head_rank = np.empty(n, dtype=np.float32)
    tail_rank = np.empty(n, dtype=np.float32)
    ogb_mrr = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        h = torch.as_tensor(d["head"][s:e], device=device).long()
        r = torch.as_tensor(d["relation"][s:e], device=device).long()
        t = torch.as_tensor(d["tail"][s:e], device=device).long()
        hn = torch.as_tensor(d["head_neg"][s:e], device=device).long()
        tn = torch.as_tensor(d["tail_neg"][s:e], device=device).long()
        H = model.ent(h).unsqueeze(1)
        R = model.rel(r).unsqueeze(1)
        T = model.ent(t).unsqueeze(1)
        pos = model.score(H, R, T).squeeze(1)
        neg_h = model.score(model.ent(hn), R, T)
        neg_t = model.score(H, R, model.ent(tn))
        head_rank[s:e] = ogb_rank(pos, neg_h).cpu().numpy()
        tail_rank[s:e] = ogb_rank(pos, neg_t).cpu().numpy()
        if evaluator is not None:
            for neg in (neg_h, neg_t):
                res = evaluator.eval({"y_pred_pos": pos.cpu(), "y_pred_neg": neg.cpu()})
                ogb_mrr.append(res["mrr_list"].numpy())
    if was_training:
        model.train()
    ranks = np.concatenate([head_rank, tail_rank])
    m = {
        "mrr": float(np.mean(1.0 / ranks)),
        "mrr_head_pred": float(np.mean(1.0 / head_rank)),
        "mrr_tail_pred": float(np.mean(1.0 / tail_rank)),
        "hits@1": float(np.mean(ranks <= 1)),
        "hits@3": float(np.mean(ranks <= 3)),
        "hits@10": float(np.mean(ranks <= 10)),
        "n": int(n),
    }
    if ogb_mrr:
        m["mrr_ogb_evaluator"] = float(np.mean(np.concatenate(ogb_mrr)))
    return m, head_rank, tail_rank


@torch.no_grad()
def dump_topk(model, d, idx, device, batch_size, k=10):
    """Với các bộ ba d[idx]: lưu top-k ỨNG VIÊN ÂM (id thực thể) có điểm cao nhất ở mỗi hướng,
    cùng điểm của chúng và điểm của đáp án đúng. Dùng cho phân tích lỗi (đáp án đúng bị vượt bởi ai)."""
    model.eval()
    out = {"index": idx, "head_top": [], "tail_top": [], "head_top_score": [], "tail_top_score": [], "pos_score": []}
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        h = torch.as_tensor(d["head"][b], device=device).long()
        r = torch.as_tensor(d["relation"][b], device=device).long()
        t = torch.as_tensor(d["tail"][b], device=device).long()
        hn = torch.as_tensor(d["head_neg"][b], device=device).long()
        tn = torch.as_tensor(d["tail_neg"][b], device=device).long()
        H, R, T = model.ent(h).unsqueeze(1), model.rel(r).unsqueeze(1), model.ent(t).unsqueeze(1)
        out["pos_score"].append(model.score(H, R, T).squeeze(1).cpu().numpy())
        for neg_ids, side in ((hn, "head"), (tn, "tail")):
            sc = model.score(model.ent(neg_ids), R, T) if side == "head" else model.score(H, R, model.ent(neg_ids))
            v, i = sc.topk(k, dim=1)
            out[f"{side}_top"].append(torch.gather(neg_ids, 1, i).cpu().numpy())
            out[f"{side}_top_score"].append(v.cpu().numpy().astype(np.float32))
    return {key: (np.concatenate(v) if isinstance(v, list) else v) for key, v in out.items()}


def make_train_probe(train, n, num_ent, num_neg, seed):
    """Tập con train với ứng viên âm ngẫu nhiên đều (KHÔNG lọc) - để đo khoảng cách train-valid (Q3)."""
    rng = np.random.default_rng(seed + 7)
    idx = rng.choice(len(train["head"]), size=n, replace=False)
    return {
        "head": train["head"][idx].copy(),
        "relation": train["relation"][idx].copy(),
        "tail": train["tail"][idx].copy(),
        "head_neg": rng.integers(0, num_ent, size=(n, num_neg), dtype=np.int64),
        "tail_neg": rng.integers(0, num_ent, size=(n, num_neg), dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# Tham số dòng lệnh
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="KGE trên ogbl-wikikg2 (train từ đầu)")
    g = p.add_argument_group("Đường dẫn")
    g.add_argument("--data_dir", required=True, help="Thư mục chứa split/time/*.pt (chỉ đọc)")
    g.add_argument("--out_dir", required=True, help="Nơi ghi kết quả, vd /kaggle/working/runs")
    g.add_argument("--run_name", default=None)
    g.add_argument("--tag", default="", help="Hậu tố thêm vào run_name")

    g = p.add_argument_group("Mô hình")
    g.add_argument("--model", required=True, choices=MODELS)
    g.add_argument("--dim", type=int, default=100, help="Số số thực / thực thể")
    g.add_argument("--gamma", type=float, default=None)
    g.add_argument("--init_range", type=float, default=None)
    g.add_argument("--rotate_free_modulus", action="store_true", help="Ablation A3")
    g.add_argument("--pairre_no_norm", action="store_true", help="Ablation A4")
    g.add_argument("--pairre_single_rel", action="store_true", help="Ablation A5")
    g.add_argument("--bilinear_rel_init", default="identity", choices=["identity", "uniform"],
                   help="DistMult/ComplEx: khởi tạo quan hệ gần đơn vị (mặc định) hoặc ngẫu nhiên đều")

    g = p.add_argument_group("Huấn luyện")
    g.add_argument("--batch_size", type=int, default=512)
    g.add_argument("--num_neg", type=int, default=128)
    g.add_argument("--neg_side", default="uniform", choices=["uniform", "bernoulli", "tail_only"])
    g.add_argument("--neg_source", default="uniform", choices=["uniform", "type"])
    g.add_argument("--shared_neg", action="store_true")
    g.add_argument("--adv_temp", type=float, default=1.0, help="0 = tắt self-adversarial")
    g.add_argument("--no_subsampling", action="store_true", help="Ablation A2")
    g.add_argument("--loss", default="logsigmoid", choices=["logsigmoid", "margin"])
    g.add_argument("--margin", type=float, default=1.0)
    g.add_argument("--reg", type=float, default=None, help="Hệ số N3")
    g.add_argument("--lr", type=float, default=None)
    g.add_argument("--optimizer", default="adam", choices=["adam", "sparse_adam"])
    g.add_argument("--max_steps", type=int, default=100_000)
    g.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("Đánh giá")
    g.add_argument("--eval_every", type=int, default=10_000)
    g.add_argument("--valid_subset", type=int, default=20_000, help="Số bộ ba valid dùng khi train")
    g.add_argument("--train_probe", type=int, default=20_000, help="0 = tắt đo MRR trên train")
    g.add_argument("--eval_batch_size", type=int, default=128)
    g.add_argument("--patience", type=int, default=3, help="Số lần eval không cải thiện thì dừng")
    g.add_argument("--no_final_valid", action="store_true")
    g.add_argument("--no_test", action="store_true")
    g.add_argument("--dump_topk_sample", type=int, default=0,
                   help="Lưu top-10 ứng viên cho N bộ ba test (phân tích lỗi); 0 = tắt")
    g.add_argument("--sanity_step", type=int, default=3_000)
    g.add_argument("--no_sanity", action="store_true")

    g = p.add_argument_group("An toàn tài nguyên")
    g.add_argument("--threads", type=int, default=4)
    g.add_argument("--gpu_fraction", type=float, default=0.9)
    g.add_argument("--max_hours", type=float, default=11.0, help="Tự lưu và dừng trước giới hạn phiên")
    g.add_argument("--disk_reserve_gb", type=float, default=2.0)
    g.add_argument("--min_ram_gb_for_test", type=float, default=8.0)
    g.add_argument("--resume", action="store_true", help="Tiếp tục từ last.pt của run này")
    g.add_argument("--no_checkpoint", action="store_true",
                   help="Không ghi best.pt/last.pt (run pilot ngắn, tiết kiệm đĩa); vẫn ghi metrics/results")
    g.add_argument("--smoke", action="store_true", help="Chạy thử: 300 bước, eval nhỏ, không test")
    g.add_argument("--log_every", type=int, default=1_000)
    args = p.parse_args(argv)

    preset = PRESETS[args.model]
    for k in ("gamma", "lr", "reg"):
        if getattr(args, k) is None:
            setattr(args, k, preset[k])
    if args.smoke:
        args.no_checkpoint = True
        args.max_steps, args.eval_every, args.log_every = 300, 300, 50
        args.valid_subset, args.train_probe = 1_000, 1_000
        args.no_final_valid, args.no_test = True, True
        args.sanity_step = 10**9
        args.tag = (args.tag + "_smoke").lstrip("_")
    if args.run_name is None:
        parts = [args.model, f"d{args.dim}", args.neg_side, args.neg_source,
                 f"k{args.num_neg}", f"adv{args.adv_temp:g}", f"lr{args.lr:g}", f"s{args.seed}"]
        if args.model in DISTANCE_MODELS and args.gamma != preset["gamma"]:
            parts.append(f"g{args.gamma:g}")  # gamma khác mặc định -> tên run khác, tránh trùng run cũ
        if args.shared_neg:
            parts.append("shared")
        if args.tag:
            parts.append(args.tag)
        args.run_name = "_".join(parts)
    return args


# ---------------------------------------------------------------------------
# Chương trình chính
# ---------------------------------------------------------------------------
def setup_logging(run_dir):
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for hnd in (logging.StreamHandler(sys.stdout),
                logging.FileHandler(os.path.join(run_dir, "log.txt"), encoding="utf-8")):
        hnd.setFormatter(fmt)
        log.addHandler(hnd)


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    deadline = t_start + args.max_hours * 3600

    check_output_location(args.out_dir, args.data_dir)
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    setup_logging(run_dir)
    last_path = os.path.join(run_dir, "last.pt")
    best_path = os.path.join(run_dir, "best.pt")
    if args.no_checkpoint and not (args.no_final_valid and args.no_test):
        sys.exit("[DỪNG] --no_checkpoint cần kèm --no_final_valid --no_test "
                 "(đánh giá cuối cần best.pt).")
    if not args.resume and not args.smoke:
        existing = [f for f in ("last.pt", "best.pt", "results.json", "metrics.jsonl")
                    if os.path.exists(os.path.join(run_dir, f))]
        if existing:
            sys.exit(f"[DỪNG] {run_dir} đã có {existing}. Thêm --resume để chạy tiếp, "
                     "hoặc đổi --tag để tạo run mới (script không ghi đè kết quả cũ).")

    # --- giới hạn tài nguyên ---
    torch.set_num_threads(args.threads)
    try:
        os.nice(5)
    except (AttributeError, OSError):
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    log.info("Run: %s | device: %s", args.run_name, device)
    log.info("Cấu hình: %s", json.dumps(vars(args), ensure_ascii=False))
    write_json(vars(args), os.path.join(run_dir, "config.json"))

    # --- dữ liệu train ---
    train = kd.load_split(args.data_dir, "train")
    num_ent = int(max(train["head"].max(), train["tail"].max())) + 1
    num_rel = int(train["relation"].max()) + 1
    num_ent = max(num_ent, 2_500_604)  # số thực thể chính thức của ogbl-wikikg2
    n_train = len(train["head"])
    log.info("Train: %d bộ ba | %d thực thể | %d quan hệ", n_train, num_ent, num_rel)

    stats = kd.relation_stats(train["head"], train["relation"], train["tail"], num_ent, num_rel)
    sub_w = None if args.no_subsampling else torch.as_tensor(
        kd.subsampling_weights(train["head"], train["relation"], train["tail"], num_rel), device=device)
    head_csr = tail_csr = None
    if args.neg_source == "type":
        head_csr = kd.relation_candidates(train["relation"], train["head"], num_ent, num_rel)
        tail_csr = kd.relation_candidates(train["relation"], train["tail"], num_ent, num_rel)
    probe = make_train_probe(train, args.train_probe, num_ent, 500, args.seed) if args.train_probe > 0 else None

    tr_h = torch.as_tensor(train["head"], device=device).long()
    tr_r = torch.as_tensor(train["relation"], device=device).long()
    tr_t = torch.as_tensor(train["tail"], device=device).long()
    kd.free(train)

    # --- valid con dùng trong khi train ---
    valid_full = kd.load_split(args.data_dir, "valid")
    valid_sub = kd.subset_eval_split(valid_full, args.valid_subset, args.seed)
    kd.free(valid_full)  # ~3,6 GB: giải phóng ngay, đọc lại ở bước đánh giá cuối
    log.info("Valid con: %d bộ ba | RAM trống: %s GB", len(valid_sub["head"]), ram_available_gb())

    evaluator = None
    try:
        from ogb.linkproppred import Evaluator
        evaluator = Evaluator(name="ogbl-wikikg2")
    except Exception:  # noqa: BLE001
        log.info("Không có gói ogb: dùng công thức xếp hạng tương đương của OGB.")

    # --- mô hình + optimizer ---
    model = KGEModel(args.model, num_ent, num_rel, args.dim, args.gamma, args.init_range,
                     sparse=(args.optimizer == "sparse_adam"),
                     rotate_free_modulus=args.rotate_free_modulus,
                     pairre_no_norm=args.pairre_no_norm,
                     pairre_single_rel=args.pairre_single_rel,
                     bilinear_rel_init=args.bilinear_rel_init).to(device)
    if args.optimizer == "sparse_adam":
        optims = [torch.optim.SparseAdam(list(model.ent.parameters()), lr=args.lr),
                  torch.optim.Adam(list(model.rel.parameters()), lr=args.lr)]
    else:
        optims = [torch.optim.Adam(model.parameters(), lr=args.lr)]
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    log.info("Tham số: %.1f triệu (%.2f GB) | %s", param_bytes / 4 / 1e6, param_bytes / 1024**3, gpu_mem_str())

    sampler = NegativeSampler(num_ent, args.num_neg, args.neg_side, args.neg_source, args.shared_neg,
                              device, p_head=stats["p_head"], head_csr=head_csr, tail_csr=tail_csr)

    step, best_mrr, bad_evals = 0, -1.0, 0
    history = []
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        for o, s in zip(optims, ck["optim"]):
            o.load_state_dict(s)
        step, best_mrr, bad_evals = ck["step"], ck["best_mrr"], ck["bad_evals"]
        history = ck.get("history", [])
        torch.manual_seed(args.seed + step)
        log.info("Tiếp tục từ bước %d (best valid-sub MRR %.4f)", step, best_mrr)

    def save_last():
        if args.no_checkpoint:
            return False  # chạy thử / pilot: không ghi checkpoint nặng
        obj = {"model": model.state_dict(), "optim": [o.state_dict() for o in optims],
               "step": step, "best_mrr": best_mrr, "bad_evals": bad_evals,
               "history": history, "config": vars(args)}
        return safe_save(obj, last_path, param_bytes * 3, args.disk_reserve_gb)

    def run_eval(tag):
        nonlocal best_mrr, bad_evals
        m, _, _ = evaluate(model, valid_sub, device, args.eval_batch_size)
        rec = {"step": step, "valid_sub": m, "elapsed_h": (time.time() - t_start) / 3600}
        if probe is not None:
            pm, _, _ = evaluate(model, probe, device, args.eval_batch_size)
            rec["train_probe_unfiltered"] = pm
        history.append(rec)
        with open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        msg = f"[{tag}] bước {step}: valid-sub MRR {m['mrr']:.4f} (head {m['mrr_head_pred']:.4f}, tail {m['mrr_tail_pred']:.4f}), H@10 {m['hits@10']:.4f}"
        if probe is not None:
            msg += f" | train-probe MRR {rec['train_probe_unfiltered']['mrr']:.4f}"
        log.info(msg)
        if m["mrr"] > best_mrr:
            best_mrr, bad_evals = m["mrr"], 0
            if not args.no_checkpoint:
                safe_save({"model": model.state_dict(), "step": step, "valid_sub_mrr": best_mrr,
                           "config": vars(args)}, best_path, param_bytes, args.disk_reserve_gb)
        else:
            bad_evals += 1
        return m

    # --- vòng lặp huấn luyện ---
    rand_mrr = kd.random_rank_mrr(500)
    model.train()
    perm = torch.randperm(n_train, device=device)
    ptr, t_log, loss_acc, n_acc = 0, time.time(), 0.0, 0
    stop_reason = "max_steps"
    while step < args.max_steps:
        if ptr + args.batch_size > n_train:
            perm = torch.randperm(n_train, device=device)
            ptr = 0
        idx = perm[ptr:ptr + args.batch_size]
        ptr += args.batch_size
        h, r, t = tr_h[idx], tr_r[idx], tr_t[idx]
        ch = sampler.corrupt_head_mask(r)
        neg = sampler.sample(r, ch)

        for o in optims:
            o.zero_grad(set_to_none=True)
        loss, _, _ = compute_loss(model, h, r, t, neg, ch, args,
                                  None if sub_w is None else sub_w[idx])
        loss.backward()
        for o in optims:
            o.step()
        step += 1

        lv = loss.item() if step % 50 == 0 or step == 1 else None
        if lv is not None:
            if not math.isfinite(lv):
                log.error("Loss = %s ở bước %d. Dừng (không lưu checkpoint hỏng). Thử giảm --lr.", lv, step)
                stop_reason = "nan_loss"
                break
            loss_acc, n_acc = loss_acc + lv, n_acc + 1

        if step % args.log_every == 0:
            dt = time.time() - t_log
            log.info("bước %d | loss %.4f | %.1f bước/s | %s", step, loss_acc / max(n_acc, 1),
                     args.log_every / dt, gpu_mem_str())
            t_log, loss_acc, n_acc = time.time(), 0.0, 0

        if not args.no_sanity and step == args.sanity_step:
            m, _, _ = evaluate(model, {k: v[:2000] for k, v in valid_sub.items() if k != "index"},
                               device, args.eval_batch_size)
            log.info("Kiểm tra nhanh ở bước %d: MRR %.4f (ngẫu nhiên ≈ %.4f)", step, m["mrr"], rand_mrr)
            if m["mrr"] <= rand_mrr:
                log.error("MRR không vượt mức ngẫu nhiên: có thể loss sai chiều hoặc lr không hợp lý. "
                          "Dừng để khỏi tốn GPU. (Bỏ kiểm tra bằng --no_sanity nếu chắc chắn.)")
                stop_reason = "failed_sanity"
                break

        if step % args.eval_every == 0 or step == args.max_steps:
            run_eval("eval")
            save_last()
            if bad_evals >= args.patience:
                stop_reason = "early_stopping"
                log.info("Dừng sớm: %d lần eval không cải thiện.", bad_evals)
                break

        if time.time() > deadline:
            stop_reason = "time_limit"
            log.info("Hết thời gian cho phép (--max_hours %.1f). Lưu last.pt để chạy tiếp bằng --resume.",
                     args.max_hours)
            save_last()
            break

    train_hours = (time.time() - t_start) / 3600
    log.info("Kết thúc huấn luyện: %s sau %d bước, %.2f giờ. %s", stop_reason, step, train_hours, gpu_mem_str())

    result = {"run_name": args.run_name, "stop_reason": stop_reason, "steps": step,
              "train_hours": train_hours, "best_valid_sub_mrr": best_mrr,
              "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else None,
              "param_gb": param_bytes / 1024**3, "random_mrr": rand_mrr, "config": vars(args)}

    finished = stop_reason in ("max_steps", "early_stopping")
    if finished and os.path.exists(best_path):
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        log.info("Nạp best.pt (bước %d) để đánh giá cuối.", ck["step"])

        rel_info = {"category": stats["category"].tolist(), "tph": stats["tph"].tolist(),
                    "hpt": stats["hpt"].tolist(), "num_triples": stats["num_triples"].tolist()}
        write_json(rel_info, os.path.join(run_dir, "relation_stats_train.json"))

        if not args.no_final_valid:
            valid_full = kd.load_split(args.data_dir, "valid")
            vfull = kd.subset_eval_split(valid_full, 0, args.seed)
            kd.free(valid_full)
            m, hr, trk = evaluate(model, vfull, device, args.eval_batch_size, evaluator)
            result["valid"] = m
            np.savez_compressed(os.path.join(run_dir, "ranks_valid.npz"), head_rank=hr, tail_rank=trk,
                                relation=vfull["relation"].astype(np.int16),
                                head=vfull["head"], tail=vfull["tail"])
            log.info("VALID đầy đủ: %s", json.dumps(m))
            del vfull
            gc.collect()

        if not args.no_test:
            ram = ram_available_gb()
            if ram is not None and ram < args.min_ram_gb_for_test:
                log.error("RAM trống %.1f GB < %.1f GB: bỏ qua test để tránh tràn RAM.", ram, args.min_ram_gb_for_test)
            else:
                test_full = kd.load_split(args.data_dir, "test")
                tfull = kd.subset_eval_split(test_full, 0, args.seed)
                kd.free(test_full)
                m, hr, trk = evaluate(model, tfull, device, args.eval_batch_size, evaluator)
                result["test"] = m
                np.savez_compressed(os.path.join(run_dir, "ranks_test.npz"), head_rank=hr, tail_rank=trk,
                                    relation=tfull["relation"].astype(np.int16),
                                    head=tfull["head"], tail=tfull["tail"])
                log.info("TEST: %s", json.dumps(m))
                if args.dump_topk_sample > 0:
                    rng = np.random.default_rng(args.seed + 99)
                    n = min(args.dump_topk_sample, len(tfull["head"]))
                    idx = np.sort(rng.choice(len(tfull["head"]), size=n, replace=False))
                    dump = dump_topk(model, tfull, idx, device, args.eval_batch_size, k=10)
                    np.savez_compressed(os.path.join(run_dir, "topk_test.npz"), **dump)
                    log.info("Đã lưu top-10 ứng viên cho %d bộ ba test -> topk_test.npz", n)
                del tfull
                gc.collect()

    write_json(result, os.path.join(run_dir, "results.json"))
    log.info("Đã ghi %s", os.path.join(run_dir, "results.json"))
    if os.path.exists(last_path) and finished:
        log.info("Lưu ý: %s (~%.1f GB) chỉ cần cho --resume. Khi đã tải kết quả về, bạn có thể tự xóa "
                 "để giải phóng đĩa. Script không tự xóa.", last_path, os.path.getsize(last_path) / 1024**3)
    return result


if __name__ == "__main__":
    main()
