#!/usr/bin/env python3
"""annotate_errors.py - Gán nhận xét định tính cho các ca lỗi đã có tên Wikidata (err_samples_named.csv).
Quy tắc + nhận xét tay của Claude cho các ca đặc biệt. Đầu ra: err_samples_annotated.csv, err_qualitative.md"""
import csv, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

MODELS = ["TransE", "DistMult", "PairRE"]
# quốc tịch/ngôn ngữ -> các từ trong mô tả Wikidata cho thấy ứng viên rất có thể cũng thỏa
NAT = {"German": ["German", "Swiss", "Austrian", "Wuerttemberg", "Prussian", "Bavarian"],
       "French": ["French", "Belgian", "Swiss", "Québec", "Quebec"],
       "English": ["American", "British", "English", "Australian", "Canadian", "Irish", "Scottish", "New Zealand"],
       "United States": ["American", "US "], "Russia": ["Russian", "Soviet"], "Czech": ["Czech"],
       "Middle High German": []}
LANG_RELS = {"languages spoken, written or signed", "native language", "country of citizenship"}
MANUAL = {  # nhận xét riêng cho các ca đáng chú ý (chỉ số dòng trong err_samples.csv)
    0: "DistMult chọn khái niệm 'comics artist' (một nghề) - nhầm loại thực thể, thiên vị nút phổ biến.",
    2: "Câu hỏi cầu thủ rugby của Bristol Bears: PairRE chọn cầu thủ rugby xứ Wales - đúng môn, sai người.",
    28: "Cả DistMult và PairRE chọn So Taguchi (cầu thủ bóng chày Nhật) - đúng môn bóng chày nhưng không thuộc Red Sox.",
    42: "PairRE chọn 'Malaysia' (một quốc gia) cho câu hỏi 'ai nói tiếng Anh' - thiên vị hub, sai kiểu.",
    45: "Câu hỏi 1-1 về giải thưởng: cả 3 mô hình đều chọn sai loại (danh sách tiểu hành tinh, lịch sử Drenthe, cầu thủ).",
    50: "Hỏi mẹ của Bamie Roosevelt: TransE chọn 'skin disease', DistMult chọn một họ nấm - sai kiểu hoàn toàn.",
    65: "Cả 3 mô hình cùng chọn Hervé Garel (vận động viên xe đạp) - một thực thể 'hút' điểm, gợi ý hub cục bộ.",
    18: "Cả 3 mô hình cùng chọn Carl Wagner (nhà hoá học Đức) cho 'ai có bằng tiến sĩ' - rất có thể cũng đúng ngoài đời.",
    86: "Hỏi Göring bị kết tội gì: đáp án (tội ác chống nhân loại) rất hiếm trong train; mô hình chọn địa danh Đức.",
    87: "Hỏi cha của Columbus: PairRE chọn một tử tước thời trung cổ - đúng kiểu và gần đúng thời đại.",
    88: "Hỏi Alpena County giáp gì: đáp án là hồ Huron; mô hình chọn người/ngày/làng - quan hệ giáp ranh khó.",
    90: "Hỏi cầu Koekjesbrug thuộc quận nào: PairRE/DistMult chọn sông Amstel - đúng vùng Amsterdam nhưng sai kiểu (sông thay vì quận). Lỗi 'gần đúng'.",
    92: "Bleak House (phim) dựa trên Bleak House (tiểu thuyết): hai thực thể trùng tên, mô hình không phân biệt được.",
    93: "Hỏi người sáng lập Daewoo: TransE/DistMult chọn doanh nhân/học giả - đúng kiểu người; PairRE chọn 'barn'.",
    22: "Quan hệ không còn tên trên Wikidata (thuộc tính đã bị xoá/đổi) - dữ liệu OGB 2015 có quan hệ lỗi thời.",
    94: "Quan hệ không còn tên trên Wikidata (thuộc tính đã bị xoá/đổi) - dữ liệu OGB 2015 có quan hệ lỗi thời.",
    19: "Hỏi chi nấm thuộc Pezizomycotina: đáp án chỉ có 2 cạnh; TransE và DistMult cùng chọn 'Battle of Schellenberg' - đoán gần như ngẫu nhiên.",
    23: "Chi nấm bậc 2: PairRE chọn họ rắn (đúng nhóm 'taxon' nhưng sai giới) - tốt hơn TransE/DistMult chọn người.",
}


def plausibly_true(r, m):
    """Ứng viên top-1 của m có khả năng thực ra cũng đúng (KG thiếu dữ kiện)?"""
    if r["predict"] != "head" or r["relation_name"] not in LANG_RELS:
        return False
    if "human" not in r[f"{m}_top1_type"] or "human" not in r["gold_type"]:
        return False
    keys = NAT.get(r["tail_name"], [])
    d = r[f"{m}_top1_desc"]
    return any(k in d for k in keys)


def code(r, m):
    if plausibly_true(r, m):
        return "E*"  # có thể đúng ngoài đời
    lab = r[f"{m}_label"]
    return {"E2": "A", "E1": "B", "E4": "C", "E5": "D", "E0": "B"}.get(lab, "F")


def note(i, r):
    q = (f"(?, {r['relation_name'] or r['relation_PID']}, {r['tail_name'] or r['tail_QID']})" if r["predict"] == "head"
         else f"({r['head_name'] or r['head_QID']}, {r['relation_name'] or r['relation_PID']}, ?)")
    gold = f"{r['gold_name'] or r['gold_QID']} ({r['gold_desc'] or r['gold_type']}, bậc {r['gold_degree']})"
    parts = []
    for m in MODELS:
        c = code(r, m)
        nm = r[f"{m}_top1_name"] or r[f"{m}_top1_desc"] or r[f"{m}_top1_QID"]
        tag = {"E*": "có thể cũng đúng", "A": "đúng kiểu, sai người", "B": "sai kiểu",
               "C": "đáp án hiếm", "D": "thực thể phổ biến"}[c]
        parts.append(f"{m}: {nm} [{tag}]")
    base = f"Câu hỏi {q}; đáp án {gold}. " + "; ".join(parts) + "."
    return (MANUAL[i] + " | " + base) if i in MANUAL else base


def main():
    src = os.path.join(C.TAB, "err_samples_named.csv")
    with open(src, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cnt = {m: Counter() for m in MODELS}
    for i, r in enumerate(rows):
        r["ghi_chu_xem_tay"] = note(i, r)
        for m in MODELS:
            r[f"{m}_code"] = code(r, m)
            cnt[m][r[f"{m}_code"]] += 1
    dst = os.path.join(C.TAB, "err_samples_annotated.csv")
    with open(dst, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    n = len(rows)
    md = ["# Phân tích định tính 100 ca cả 3 mô hình cùng trượt Hits@10\n",
          f"Nguồn: err_samples_named.csv (tên/mô tả/lớp P31 tra trên Wikidata). {n} ca: "
          f"{sum(r['predict']=='head' for r in rows)} dự đoán head, {sum(r['predict']=='tail' for r in rows)} dự đoán tail.\n",
          "| Mã | Ý nghĩa | " + " | ".join(MODELS) + " |", "|---|---|" + "---:|" * 3]
    for c, t in [("E*", "ứng viên top-1 có thể cũng đúng ngoài đời (KG thiếu dữ kiện)"), ("A", "đúng kiểu, sai thực thể"),
                 ("B", "sai kiểu (phim, tiểu hành tinh, địa danh... thay cho người)"), ("C", "đáp án hiếm (bậc ≤ 5)"),
                 ("D", "chọn thực thể phổ biến (hub)")]:
        md.append(f"| {c} | {t} | " + " | ".join(str(cnt[m][c]) for m in MODELS) + " |")
    md.append("\nCa tiêu biểu:\n")
    for i in sorted(MANUAL):
        md.append(f"- #{i}: {MANUAL[i]}")
    with open(os.path.join(C.TAB, "err_qualitative.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
