#!/usr/bin/env python3
"""
fetch_wikidata_labels.py - Tra tên + mô tả + lớp P31 (instance of) trên Wikidata cho các ca lỗi.

Đầu vào : results/tables/err_samples.csv
Đầu ra  : results/tables/err_samples_named.csv  (thêm tên/mô tả cho head, tail, đáp án, ứng viên của 3 mô hình)
Mạng    : gọi API công khai của Wikidata, gom 50 mã/lần, nghỉ 1 giây giữa các lần (~10-15 lần gọi, < 1 phút).

Chạy:   venv\\Scripts\\python.exe analysis\\fetch_wikidata_labels.py
"""
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

API = "https://www.wikidata.org/w/api.php"
UA = {"User-Agent": "KGE-course-project/1.0 (student coursework; error analysis)"}
QCOLS = ["head_QID", "tail_QID", "gold_QID", "TransE_top1_QID", "DistMult_top1_QID", "PairRE_top1_QID"]


def fetch(ids, with_claims):
    import requests
    out = {}
    ids = [i for i in ids if i]
    for s in range(0, len(ids), 50):
        batch = ids[s:s + 50]
        params = {"action": "wbgetentities", "ids": "|".join(batch), "format": "json",
                  "props": "labels|descriptions" + ("|claims" if with_claims else ""), "languages": "en|vi"}
        for attempt in range(3):
            try:
                r = requests.get(API, params=params, headers=UA, timeout=30)
                r.raise_for_status()
                ents = r.json().get("entities", {})
                break
            except Exception as e:  # noqa: BLE001
                print(f"  lỗi mạng ({e}); thử lại sau 5 giây")
                time.sleep(5)
        else:
            sys.exit("Không kết nối được Wikidata. Kiểm tra mạng rồi chạy lại.")
        for k, v in ents.items():
            lab = v.get("labels", {})
            des = v.get("descriptions", {})
            p31 = []
            if with_claims:
                for c in v.get("claims", {}).get("P31", []):
                    dv = c.get("mainsnak", {}).get("datavalue", {}).get("value", {})
                    if isinstance(dv, dict) and "id" in dv:
                        p31.append(dv["id"])
            out[k] = {"label": (lab.get("en") or lab.get("vi") or {}).get("value", ""),
                      "desc": (des.get("en") or des.get("vi") or {}).get("value", ""),
                      "p31": p31[:3]}
        print(f"  đã tra {min(s + 50, len(ids))}/{len(ids)}")
        time.sleep(1)
    return out


def main():
    src = os.path.join(C.TAB, "err_samples.csv")
    if not os.path.exists(src):
        sys.exit("Chưa có results/tables/err_samples.csv - hãy chạy analysis/error_analysis.py trước.")
    with open(src, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    qids = sorted({r[c] for r in rows for c in QCOLS if r.get(c, "").startswith("Q")})
    pids = sorted({r["relation_PID"] for r in rows if r["relation_PID"].startswith("P")})
    print(f"Tra {len(qids)} thực thể và {len(pids)} quan hệ trên Wikidata ...")
    ent = fetch(qids, with_claims=True)
    rel = fetch(pids, with_claims=False)
    classes = sorted({c for v in ent.values() for c in v["p31"]} - set(ent))
    print(f"Tra tên {len(classes)} lớp P31 ...")
    cls = fetch(classes, with_claims=False)
    cls.update(ent)

    def name(q):
        e = ent.get(q, {})
        return e.get("label", "")

    def desc(q):
        e = ent.get(q, {})
        return e.get("desc", "")

    def types(q):
        return "; ".join(cls.get(c, {}).get("label", c) for c in ent.get(q, {}).get("p31", []))

    out_rows = []
    for r in rows:
        o = dict(r)
        o["relation_name"] = rel.get(r["relation_PID"], {}).get("label", "")
        for c in QCOLS:
            base = c.replace("_QID", "")
            o[f"{base}_name"] = name(r[c])
            o[f"{base}_desc"] = desc(r[c])
            o[f"{base}_type"] = types(r[c])
        out_rows.append(o)
    dst = os.path.join(C.TAB, "err_samples_named.csv")
    with open(dst, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("  ->", os.path.relpath(dst, C.ROOT))
    print("Xong. Báo Claude để Claude đọc và viết nhận xét.")


if __name__ == "__main__":
    main()
