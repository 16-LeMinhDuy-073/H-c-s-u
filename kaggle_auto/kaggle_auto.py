#!/usr/bin/env python3
"""
kaggle_auto.py - Tự động hóa Kaggle từ máy cá nhân (Windows) bằng Kaggle CLI.

Lệnh:
  check                 kiểm tra kết nối Kaggle, liệt kê dataset của bạn
  code                  tạo version mới cho dataset kge-code từ thư mục src/ (3 file .py)
  push <giai đoạn...>   đẩy notebook lên Kaggle và chạy nền bằng GPU (vd: push smoke | push main q2)
  status                trạng thái lần chạy gần nhất
  wait                  chờ đến khi notebook chạy xong (kiểm tra mỗi 5 phút)
  fetch                 tải output về, gộp run đã xong vào results\\runs, cập nhật dataset kge-results

An toàn:
  * Mọi dataset/notebook tạo ra đều ở chế độ RIÊNG TƯ.
  * Không xóa file nào trên máy. Output mỗi lần tải nằm trong thư mục riêng có dấu thời gian.
  * Không bao giờ đọc hay in nội dung kaggle.json.
"""
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # thư mục gốc của dự án
AUTO = os.path.join(ROOT, "kaggle_auto")
CFG_PATH = os.path.join(AUTO, "config.json")
SRC = os.path.join(ROOT, "src")
NB_SRC = os.path.join(ROOT, "notebooks", "kge_train.ipynb")
RESULTS = os.path.join(ROOT, "results", "runs")
CODE_FILES = ("kge_wikikg2.py", "kge_data.py", "run_queue.py")
SMALL_FILES = ("results.json", "metrics.jsonl", "config.json", "log.txt",
               "ranks_valid.npz", "ranks_test.npz", "relation_stats_train.json", "topk_test.npz")
DONE_REASONS = {"max_steps", "early_stopping", "failed_sanity", "nan_loss"}


def load_cfg():
    with open(CFG_PATH, encoding="utf-8") as f:
        return json.load(f)


def kaggle_cmd():
    exe_dir = os.path.dirname(sys.executable)
    for name in ("kaggle.exe", "kaggle"):
        p = os.path.join(exe_dir, name)
        if os.path.exists(p):
            return [p]
    return [sys.executable, "-m", "kaggle.cli"]


def run(args, check=True, capture=False):
    cmd = kaggle_cmd() + args
    print(">", "kaggle", " ".join(args), flush=True)
    # Bật UTF-8 mode cho Kaggle CLI: notebook có tiếng Việt, mặc định Windows đọc bằng cp1252 sẽ lỗi.
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run(cmd, capture_output=capture, text=True, encoding="utf-8", errors="replace", env=env)
    if capture:
        out = (r.stdout or "") + (r.stderr or "")
        print(out.strip(), flush=True)
    else:
        out = ""
    if check and r.returncode != 0:
        sys.exit(f"[LỖI] Lệnh Kaggle thất bại (exit {r.returncode}). Xem thông báo ở trên.")
    return r.returncode, out


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def dataset_exists(ref):
    rc, out = run(["datasets", "status", ref], check=False, capture=True)
    return rc == 0 and "ready" in out.lower()


def dataset_accessible(ref):
    """Đọc được dataset không (kể cả dataset người khác chia sẻ): thử liệt kê file."""
    rc, out = run(["datasets", "files", ref, "--page-size", "5"], check=False, capture=True)
    err = re.search(r"\b40[134] client error|not found|forbidden|unauthorized", out.lower())
    return rc == 0 and err is None


def wait_dataset_ready(ref, minutes=15):
    t0 = time.time()
    while time.time() - t0 < minutes * 60:
        rc, out = run(["datasets", "status", ref], check=False, capture=True)
        if "ready" in out.lower():
            return True
        if "error" in out.lower():
            sys.exit(f"[LỖI] Dataset {ref} xử lý lỗi trên Kaggle.")
        time.sleep(20)
    print(f"[CẢNH BÁO] {ref} chưa sẵn sàng sau {minutes} phút; thử lại sau.")
    return False


# ---------------------------------------------------------------------------
def token_username():
    """Chỉ lấy trường 'username' trong kaggle.json để so khớp tài khoản. KHÔNG đọc/in trường 'key'."""
    kj = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    try:
        with open(kj, encoding="utf-8") as f:
            return json.load(f).get("username")
    except (OSError, json.JSONDecodeError):
        return None


def cmd_check(cfg):
    kj = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    print("kaggle.json:", "CÓ" if os.path.exists(kj) else "KHÔNG THẤY", "(chỉ đọc tên tài khoản, không đọc khóa)")
    user = token_username()
    print("Token thuộc tài khoản:", user)
    if user and user != cfg["username"]:
        print(f"[CẢNH BÁO] Token là của '{user}' nhưng cấu hình dùng '{cfg['username']}'. "
              "Hãy tạo token từ đúng tài khoản trong config.json.")
    run(["--version"], check=False, capture=True)
    print("\nKiểm tra từng dataset theo tên:")
    for ref in (cfg["data_dataset"], cfg["code_dataset"], cfg["results_dataset"]):
        state = "SẴN SÀNG" if dataset_accessible(ref) else "CHƯA CÓ / KHÔNG TRUY CẬP ĐƯỢC"
        print(f"  => {ref}: {state}\n")
    print("Notebook của bạn trên Kaggle:")
    run(["kernels", "list", "--mine", "--page-size", "20"], check=False, capture=True)
    print("\nKernel sẽ dùng:", cfg["kernel_id"])
    print("(kge-results CHƯA CÓ là bình thường: sẽ được tạo ở lần tải kết quả đầu tiên.)")


def cmd_code(cfg):
    stage = os.path.join(AUTO, "_code_upload")
    os.makedirs(stage, exist_ok=True)
    for f in CODE_FILES:
        shutil.copy2(os.path.join(SRC, f), os.path.join(stage, f))
    ref = cfg["code_dataset"]
    write_json({"id": ref, "title": ref.split("/")[1], "licenses": [{"name": "CC0-1.0"}]},
               os.path.join(stage, "dataset-metadata.json"))
    if dataset_exists(ref):
        msg = "update " + dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        run(["datasets", "version", "-p", stage, "-m", msg])
    else:
        print(f"{ref} chưa có trên tài khoản này -> tạo mới (riêng tư).")
        run(["datasets", "create", "-p", stage])
    wait_dataset_ready(ref)
    print("Đã cập nhật", ref)


def cmd_data(cfg):
    """Upload dữ liệu ogbl-wikikg2 (~9,7 GB) từ kaggle_dataset/ogbl-wikikg2 lên tài khoản hiện tại (riêng tư).
    Không sửa thư mục gốc: chỉ ghi dataset-metadata.json mới (file cũ được lưu .bak)."""
    src = os.path.join(ROOT, "kaggle_dataset", "ogbl-wikikg2")
    need = [os.path.join(src, "split", "time", f) for f in ("train.pt", "valid.pt", "test.pt")]
    if not all(os.path.exists(p) for p in need):
        sys.exit(f"[LỖI] Không thấy đủ split/time/*.pt trong {src}")
    user = token_username()
    ref = f"{user}/ogbl-wikikg2"
    if dataset_exists(ref):
        print(f"{ref} đã có sẵn - không cần upload.")
    else:
        meta = os.path.join(src, "dataset-metadata.json")
        if os.path.exists(meta) and not os.path.exists(meta + ".bak"):
            shutil.copy2(meta, meta + ".bak")
        write_json({"id": ref, "title": "ogbl-wikikg2", "licenses": [{"name": "CC0-1.0"}]}, meta)
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(src) for f in fs) / 1024**3
        print(f"Upload {size:.1f} GB lên {ref} (riêng tư). Có thể mất 1-3 giờ tùy mạng; đừng tắt máy/cửa sổ.")
        run(["datasets", "create", "-p", src, "--dir-mode", "zip"])
        wait_dataset_ready(ref, minutes=120)
    cfg["data_dataset"] = ref
    write_json(cfg, CFG_PATH)
    print("Đã đặt data_dataset =", ref, "trong config.json")


def patch_notebook(stages, cfg):
    nb = json.load(open(NB_SRC, encoding="utf-8"))
    repl = {
        "RUN_STAGES": json.dumps(stages),
        "LR": json.dumps(cfg["LR"]),
        "MAIN_STEPS": str(cfg["MAIN_STEPS"]),
        "SHORT_STEPS": str(cfg["SHORT_STEPS"]),
        "BUDGET_HOURS": str(cfg["BUDGET_HOURS"]),
        "KEEP_MAIN_BEST": "True" if cfg.get("KEEP_MAIN_BEST") else "False",
    }
    hit = set()
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        new = []
        for line in c["source"]:
            m = re.match(r"^([A-Z_]+)\s*=", line)
            if m and m.group(1) in repl and m.group(1) not in hit:
                line = f"{m.group(1)} = {repl[m.group(1)]}\n"
                hit.add(m.group(1))
            new.append(line)
        c["source"] = new
    missing = set(repl) - hit
    if missing:
        sys.exit(f"[LỖI] Notebook thiếu dòng cấu hình: {missing}")
    return nb


def cmd_push(cfg, stages):
    valid = {"smoke", "pilot", "pilot2", "pilot3", "rotate_fix", "long", "main300", "errdump", "main", "seeds", "q2", "q3", "ablation"}
    bad = [s for s in stages if s not in valid]
    if not stages or bad:
        sys.exit(f"[LỖI] Giai đoạn không hợp lệ {bad}. Chọn trong: {sorted(valid)}")
    rc, out = run(["kernels", "status", cfg["kernel_id"]], check=False, capture=True)
    if re.search(r"running|queued", out.lower()):
        sys.exit("[DỪNG] Notebook đang chạy trên Kaggle. Chờ xong (lệnh wait) rồi hãy đẩy lần mới.")
    stage_dir = os.path.join(AUTO, "_kernel_push")
    os.makedirs(stage_dir, exist_ok=True)
    nb = patch_notebook(stages, cfg)
    write_json(nb, os.path.join(stage_dir, "kge_train.ipynb"))
    for ref in (cfg["data_dataset"], cfg["code_dataset"]):
        if not dataset_accessible(ref):
            sys.exit(f"[DỪNG] Tài khoản hiện tại chưa đọc được {ref}. Chạy lệnh check để kiểm tra; "
                     "nếu là kge-code thì chạy lệnh code trước.")
    sources = [cfg["data_dataset"], cfg["code_dataset"]]
    if dataset_accessible(cfg["results_dataset"]):
        sources.append(cfg["results_dataset"])
    meta = {"id": cfg["kernel_id"], "title": cfg["kernel_id"].split("/")[1], "code_file": "kge_train.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": sources, "kernel_sources": [], "competition_sources": []}
    write_json(meta, os.path.join(stage_dir, "kernel-metadata.json"))
    print("Giai đoạn:", stages, "| Input:", sources)
    rc, out = run(["kernels", "push", "-p", stage_dir], check=False, capture=True)
    if rc != 0 or "error" in out.lower() or "successfully pushed" not in out.lower():
        sys.exit("[LỖI] Đẩy notebook thất bại. Xem thông báo ở trên.")
    log_event({"event": "push", "stages": stages, "sources": sources})
    print(f"\nĐã đẩy. Theo dõi tại https://www.kaggle.com/code/{cfg['kernel_id']}")


def cmd_status(cfg):
    run(["kernels", "status", cfg["kernel_id"]], check=False, capture=True)


def cmd_wait(cfg, every_min=5):
    print("Đang chờ notebook chạy xong (Ctrl+C để thoát; notebook vẫn chạy tiếp trên Kaggle)...")
    while True:
        rc, out = run(["kernels", "status", cfg["kernel_id"]], check=False, capture=True)
        low = out.lower()
        if "complete" in low:
            print("XONG. Chạy lệnh fetch để tải kết quả.")
            return
        if "error" in low or "cancel" in low:
            print("Notebook kết thúc với lỗi/hủy. Chạy fetch để tải log xem lỗi.")
            return
        time.sleep(every_min * 60)


def _run_done(run_dir):
    p = os.path.join(run_dir, "results.json")
    if not os.path.exists(p):
        return False
    try:
        return json.load(open(p, encoding="utf-8")).get("stop_reason") in DONE_REASONS
    except (json.JSONDecodeError, OSError):
        return False


def cmd_fetch(cfg):
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = os.path.join(AUTO, "outputs", stamp)
    os.makedirs(dst, exist_ok=True)
    run(["kernels", "output", cfg["kernel_id"], "-p", dst])
    # gộp run đã xong vào results\runs (không ghi đè run đã có)
    os.makedirs(RESULTS, exist_ok=True)
    added, skipped = [], []
    for rj in glob.glob(os.path.join(dst, "**", "runs", "*", "results.json"), recursive=True):
        rd = os.path.dirname(rj)
        name = os.path.basename(rd)
        if "__" in name or not _run_done(rd):
            continue
        target = os.path.join(RESULTS, name)
        if _run_done(target):
            skipped.append(name)
            continue
        os.makedirs(target, exist_ok=True)
        for f in SMALL_FILES:
            if os.path.exists(os.path.join(rd, f)):
                shutil.copy2(os.path.join(rd, f), os.path.join(target, f))
        added.append(name)
    print(f"\nĐã tải về: {dst}")
    print(f"Gộp vào results\\runs: thêm {len(added)} run, đã có sẵn {len(skipped)} run.")
    for n in added:
        print("  +", n)
    logs = glob.glob(os.path.join(dst, "*.log"))
    if logs:
        print("Log notebook:", logs[0])
    log_event({"event": "fetch", "dir": dst, "added": added})
    upload_results(cfg)


def upload_results(cfg):
    """Nén mọi run đã xong trong results\\runs và lưu lên dataset kge-results (riêng tư)."""
    runs = [d for d in glob.glob(os.path.join(RESULTS, "*")) if os.path.isdir(d) and _run_done(d)]
    if not runs:
        print("Chưa có run nào đã xong để lưu lên Kaggle.")
        return
    stage = os.path.join(AUTO, "_results_upload")
    os.makedirs(stage, exist_ok=True)
    zp = os.path.join(stage, "results_small.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for d in sorted(runs):
            for f in SMALL_FILES:
                p = os.path.join(d, f)
                if os.path.exists(p):
                    z.write(p, f"runs/{os.path.basename(d)}/{f}")
    ref = cfg["results_dataset"]
    write_json({"id": ref, "title": ref.split("/")[1], "licenses": [{"name": "CC0-1.0"}]},
               os.path.join(stage, "dataset-metadata.json"))
    print(f"\nLưu {len(runs)} run lên dataset {ref} ({os.path.getsize(zp) / 1024**2:.1f} MB)...")
    if dataset_exists(ref):
        run(["datasets", "version", "-p", stage, "-m", "results " + dt.datetime.now().strftime("%Y-%m-%d %H:%M")])
    else:
        run(["datasets", "create", "-p", stage])  # mặc định riêng tư
    wait_dataset_ready(ref)


def log_event(obj):
    obj["time"] = dt.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(AUTO, "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cfg = load_cfg()
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "check":
        cmd_check(cfg)
    elif cmd == "code":
        cmd_code(cfg)
    elif cmd == "data":
        cmd_data(cfg)
    elif cmd == "push":
        cmd_push(cfg, rest)
    elif cmd == "status":
        cmd_status(cfg)
    elif cmd == "wait":
        cmd_wait(cfg)
    elif cmd == "fetch":
        cmd_fetch(cfg)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
