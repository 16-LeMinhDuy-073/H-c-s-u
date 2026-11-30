#!/usr/bin/env python3
"""
run_queue.py - Chạy một danh sách run của kge_wikikg2.py trên các GPU có sẵn,
an toàn qua nhiều phiên Kaggle.

Hành vi với từng job (xác định bằng run_name):
  * ĐÃ XONG (có results.json, dừng vì max_steps/early_stopping/failed_sanity/nan_loss) -> bỏ qua.
  * DỞ DANG có last.pt                                    -> chạy tiếp với --resume.
  * DỞ DANG không có last.pt (vd run pilot bị ngắt)       -> đổi tên thư mục cũ thành
    <run>__incomplete_<thời gian> (không xóa) rồi chạy lại từ đầu.
  * CHƯA CÓ                                               -> chạy mới.

An toàn tài nguyên:
  * Mỗi GPU tối đa 1 job (CUDA_VISIBLE_DEVICES riêng); job khởi động cách nhau --stagger giây.
  * Chỉ khởi động khi RAM trống >= min_ram_gb.
  * Ngân sách thời gian cho cả phiên (budget_hours): không khởi động job mới khi còn ít hơn
    min_job_minutes; mỗi job nhận --max_hours = thời gian còn lại, nên kịp lưu last.pt trước khi phiên hết.
  * Dọn checkpoint SAU KHI run đã xong và đã ghi results.json:
      - luôn xóa last.pt (chỉ dùng để resume, ~3 GB);
      - xóa best.pt trừ khi keep_best(run_name) trả về True (mặc định: giữ cho run "main" seed 42).
    Các file kết quả (results.json, metrics.jsonl, ranks_*.npz, log) KHÔNG bao giờ bị xóa.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DONE_REASONS = {"max_steps", "early_stopping", "failed_sanity", "nan_loss"}
SMALL_FILES = ("results.json", "metrics.jsonl", "config.json", "log.txt",
               "ranks_valid.npz", "ranks_test.npz", "relation_stats_train.json", "topk_test.npz")


# ---------------------------------------------------------------------------
def _gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return max(1, len([l for l in out.splitlines() if l.startswith("GPU")]))
    except FileNotFoundError:
        return 1


def _ram_free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1024**3
    except ImportError:
        return None


def _parse(job_args, data_dir, out_dir):
    sys.path.insert(0, HERE)
    from kge_wikikg2 import parse_args  # dùng đúng quy tắc đặt tên của script
    return parse_args(["--data_dir", data_dir, "--out_dir", out_dir] + list(job_args))


def default_keep_best(run_name):
    return "_main" in run_name and "_s42" in run_name


def run_status(run_dir):
    """'done' | 'resume' | 'incomplete' | 'new'"""
    if not os.path.isdir(run_dir):
        return "new"
    rpath = os.path.join(run_dir, "results.json")
    if os.path.exists(rpath):
        try:
            reason = json.load(open(rpath, encoding="utf-8")).get("stop_reason")
        except (json.JSONDecodeError, OSError):
            reason = None
        if reason in DONE_REASONS:
            return "done"
    if os.path.exists(os.path.join(run_dir, "last.pt")):
        return "resume"
    if any(os.path.exists(os.path.join(run_dir, f)) for f in ("metrics.jsonl", "best.pt", "results.json")):
        return "incomplete"
    return "new"


def cleanup_finished(run_dir, keep_best):
    """Xóa .pt của một run ĐÃ XONG. Trả về số GB đã giải phóng."""
    if run_status(run_dir) != "done":
        return 0.0
    freed = 0.0
    name = os.path.basename(run_dir.rstrip("/"))
    targets = ["last.pt"] + ([] if keep_best(name) else ["best.pt"])
    for f in targets:
        p = os.path.join(run_dir, f)
        if os.path.exists(p):
            freed += os.path.getsize(p) / 1024**3
            os.remove(p)
    return freed


# ---------------------------------------------------------------------------
def import_previous(out_dir, search_glob="/kaggle/input/**/runs/*/config.json"):
    """Chép các run từ output phiên trước (đã thêm làm Input) vào out_dir.
    - run đã xong: chỉ chép file nhỏ (+ best.pt nếu có)
    - run dở dang có last.pt: chép cả thư mục để --resume
    Không ghi đè run đã có trong out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    out_real = os.path.realpath(out_dir)
    copied, skipped = [], []
    for cfg in sorted(glob.glob(search_glob, recursive=True)):
        src = os.path.dirname(cfg)
        if os.path.realpath(src).startswith(out_real):
            continue
        name = os.path.basename(src)
        dst = os.path.join(out_dir, name)
        st_src = run_status(src)
        st_dst = run_status(dst)
        if st_dst == "done" or (st_dst == "resume" and st_src != "done"):
            skipped.append(name)
            continue
        if st_src in ("done", "resume"):
            if os.path.isdir(dst):  # bản trong out_dir kém hơn -> giữ lại dưới tên khác, không xóa
                shutil.move(dst, f"{dst}__older_{time.strftime('%Y%m%d_%H%M%S')}")
            os.makedirs(dst)
            for f in os.listdir(src):
                if st_src == "done" and f == "last.pt":
                    continue
                if os.path.isfile(os.path.join(src, f)):
                    shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
            copied.append(f"{name} [{st_src}]")
    print(f"Nhập từ phiên trước: {len(copied)} run; bỏ qua {len(skipped)} run đã có.")
    for c in copied:
        print("  +", c)
    return copied


# ---------------------------------------------------------------------------
def summarize(out_dir, run_name):
    run_dir = os.path.join(out_dir, run_name)
    mpath = os.path.join(run_dir, "metrics.jsonl")
    rpath = os.path.join(run_dir, "results.json")
    parts = []
    if os.path.exists(mpath):
        recs = [json.loads(l) for l in open(mpath, encoding="utf-8") if l.strip()]
        if recs:
            traj = " -> ".join(f"{r['valid_sub']['mrr']:.4f}" for r in recs)
            last = recs[-1]["valid_sub"]
            parts.append(f"  valid-sub MRR theo eval: {traj}")
            parts.append(f"  cuối: head {last['mrr_head_pred']:.4f} | tail {last['mrr_tail_pred']:.4f} "
                         f"| H@10 {last['hits@10']:.4f}")
            if "train_probe_unfiltered" in recs[-1]:
                parts.append(f"  train-probe MRR {recs[-1]['train_probe_unfiltered']['mrr']:.4f}")
    if os.path.exists(rpath):
        r = json.load(open(rpath, encoding="utf-8"))
        parts.append(f"  dừng: {r.get('stop_reason')} | {r.get('steps')} bước | "
                     f"{(r.get('train_hours') or 0) * 60:.1f} phút | peak GPU {r.get('peak_gpu_gb') or 0:.2f} GB")
        for split in ("valid", "test"):
            if split in r:
                m = r[split]
                parts.append(f"  {split.upper()}: MRR {m['mrr']:.4f} (head {m['mrr_head_pred']:.4f}, "
                             f"tail {m['mrr_tail_pred']:.4f}) H@1 {m['hits@1']:.4f} H@10 {m['hits@10']:.4f}")
    return "\n".join(parts) if parts else "  (chưa có kết quả)"


def run_jobs(jobs, data_dir, out_dir, max_gpus=None, stagger=90, min_ram_gb=10.0, threads=2,
             budget_hours=11.0, min_job_minutes=25, keep_best=default_keep_best, cleanup=True):
    t0 = time.time()
    deadline = t0 + budget_hours * 3600
    n_gpu = min(_gpu_count(), max_gpus or 99)
    log_dir = os.path.join(out_dir, "_logs")
    os.makedirs(log_dir, exist_ok=True)

    # Lọc job theo trạng thái
    pending, seen = [], set()
    for job in jobs:
        name = _parse(job, data_dir, out_dir).run_name
        if name in seen:
            continue
        seen.add(name)
        run_dir = os.path.join(out_dir, name)
        st = run_status(run_dir)
        if st == "done":
            print(f"BỎ QUA (đã xong): {name}")
            if cleanup:
                cleanup_finished(run_dir, keep_best)
            continue
        if st == "incomplete":
            bak = f"{run_dir}__incomplete_{time.strftime('%Y%m%d_%H%M%S')}"
            shutil.move(run_dir, bak)
            print(f"Run dở dang không có last.pt -> giữ lại ở {os.path.basename(bak)}, chạy lại: {name}")
        extra = ["--resume"] if st == "resume" else []
        pending.append((name, list(job) + extra, st))
    print(f"\n{len(pending)} job cần chạy, {n_gpu} GPU (mỗi GPU 1 job), ngân sách {budget_hours:.1f} giờ.\n",
          flush=True)

    running, last_start, stopped_for_budget = {}, 0.0, False
    while pending or running:
        for gpu in list(running):
            proc, name, fh, ts = running[gpu]
            if proc.poll() is None:
                continue
            fh.close()
            print(f"\n===== XONG [GPU {gpu}] {name} | exit {proc.returncode} | {(time.time() - ts) / 60:.1f} phút",
                  flush=True)
            if proc.returncode != 0:
                tail = open(os.path.join(log_dir, name + ".log"), encoding="utf-8").read().splitlines()[-20:]
                print("  LỖI - 20 dòng cuối log:\n  " + "\n  ".join(tail), flush=True)
            print(summarize(out_dir, name), flush=True)
            if cleanup:
                freed = cleanup_finished(os.path.join(out_dir, name), keep_best)
                if freed:
                    print(f"  (đã xóa checkpoint không còn cần, giải phóng {freed:.1f} GB)", flush=True)
            del running[gpu]

        remaining_h = (deadline - time.time()) / 3600
        free_gpus = [g for g in range(n_gpu) if g not in running]
        if pending and free_gpus and remaining_h * 60 < min_job_minutes:
            if not stopped_for_budget:
                print(f"\nCòn {remaining_h * 60:.0f} phút < {min_job_minutes} phút: không khởi động job mới. "
                      f"{len(pending)} job để phiên sau.", flush=True)
                stopped_for_budget = True
            pending = [] if not running else pending
            if not running:
                break
        elif pending and free_gpus and time.time() - last_start >= (stagger if running else 0):
            ram = _ram_free_gb()
            if ram is not None and ram < min_ram_gb:
                time.sleep(15)
                continue
            gpu = free_gpus[0]
            name, args, st = pending.pop(0)
            cmd = [sys.executable, os.path.join(HERE, "kge_wikikg2.py"), "--data_dir", data_dir,
                   "--out_dir", out_dir, "--threads", str(threads),
                   "--max_hours", f"{max(remaining_h - 0.15, 0.2):.2f}"] + args
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(threads))
            fh = open(os.path.join(log_dir, name + ".log"), "a", encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=HERE)
            running[gpu] = (proc, name, fh, time.time())
            last_start = time.time()
            print(f"BẮT ĐẦU [GPU {gpu}] {name}{' (resume)' if st == 'resume' else ''} | còn chờ {len(pending)}",
                  flush=True)
        time.sleep(5)
    print(f"\nKết thúc hàng đợi sau {(time.time() - t0) / 3600:.2f} giờ.", flush=True)


# ---------------------------------------------------------------------------
def collect_results(out_dir):
    """Bảng tổng hợp mọi run có results.json (dùng pandas nếu có)."""
    rows = []
    for rpath in sorted(glob.glob(os.path.join(out_dir, "*", "results.json"))):
        r = json.load(open(rpath, encoding="utf-8"))
        c = r.get("config", {})
        row = {"run": r.get("run_name"), "model": c.get("model"), "tag": c.get("tag"), "dim": c.get("dim"),
               "neg_side": c.get("neg_side"), "neg_source": c.get("neg_source"), "k": c.get("num_neg"),
               "adv": c.get("adv_temp"), "lr": c.get("lr"), "seed": c.get("seed"),
               "stop": r.get("stop_reason"), "steps": r.get("steps"),
               "minutes": round((r.get("train_hours") or 0) * 60, 1),
               "best_valid_sub": round(r.get("best_valid_sub_mrr", float("nan")), 4)}
        for split in ("valid", "test"):
            if split in r:
                row[f"{split}_mrr"] = round(r[split]["mrr"], 4)
                row[f"{split}_head"] = round(r[split]["mrr_head_pred"], 4)
                row[f"{split}_tail"] = round(r[split]["mrr_tail_pred"], 4)
                row[f"{split}_h10"] = round(r[split]["hits@10"], 4)
        rows.append(row)
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


def pack_small_results(out_dir, zip_path, only_done=True):
    """Nén file kết quả nhỏ (không có .pt) của các run, đường dẫn trong zip: runs/<run>/<file>."""
    import zipfile
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for run_dir in sorted(glob.glob(os.path.join(out_dir, "*"))):
            base = os.path.basename(run_dir)
            if not os.path.isdir(run_dir) or "__" in base or base.startswith("_"):
                continue
            if only_done and run_status(run_dir) != "done":
                continue
            for f in SMALL_FILES:
                p = os.path.join(run_dir, f)
                if os.path.exists(p):
                    z.write(p, f"runs/{base}/{f}")
                    n += 1
    print(f"Đã nén {n} file vào {zip_path} ({os.path.getsize(zip_path) / 1024**2:.1f} MB)")


def import_zips(out_dir, pattern="/kaggle/input/**/results_small*.zip", tmp="/tmp/_kge_prev"):
    """Nếu Kaggle không tự giải nén results_small.zip trong Input: giải nén ra tmp rồi nhập như thường."""
    import zipfile
    zips = sorted(glob.glob(pattern, recursive=True))
    for i, zp in enumerate(zips):
        dst = os.path.join(tmp, str(i))
        os.makedirs(dst, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(dst)
    if zips:
        print(f"Giải nén {len(zips)} file zip kết quả cũ.")
        import_previous(out_dir, search_glob=os.path.join(tmp, "**", "runs", "*", "config.json"))
