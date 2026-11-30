# Phân tích lỗi (tự sinh bởi analysis/error_analysis.py)

Mẫu: 20,000 bộ ba test (cùng mẫu cho mọi mô hình). Lỗi = rank > 1. Hub = bậc >= 48 (top 1%). Thực thể hiếm = bậc <= 5. 98.4% thực thể có P31.

## Nhãn chính của lỗi

| Mô hình | Hướng | Tỉ lệ lỗi | rank>10 | E3 | E4 | E5 | E1 | E2 | E0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TransE | tail | 23.0% | 12.8% | 0.0% | 14.5% | 10.7% | 47.8% | 17.9% | 9.2% |
| TransE | head | 91.4% | 78.0% | 0.0% | 21.2% | 1.8% | 12.9% | 63.4% | 0.7% |
| DistMult | tail | 46.9% | 29.9% | 0.0% | 6.4% | 1.6% | 71.2% | 6.4% | 14.4% |
| DistMult | head | 83.2% | 59.7% | 0.0% | 21.5% | 4.3% | 23.5% | 49.2% | 1.4% |
| PairRE | tail | 19.0% | 11.0% | 0.0% | 14.2% | 4.3% | 45.9% | 29.9% | 5.7% |
| PairRE | head | 90.4% | 73.9% | 0.0% | 21.3% | 3.4% | 11.2% | 63.1% | 1.0% |

Chú thích: E3 đáp án khác cũng đúng; E4 thực thể hiếm (bậc ≤ 5); E5 thiên vị hub; E1 sai kiểu (P31); E2 đúng kiểu, sai thực thể; E0 không rõ kiểu

## Tiêu chí độc lập (một lỗi có thể thỏa nhiều tiêu chí)

| Mô hình | Hướng | E3 | E4 | E5 | E1 | E2 | E0 |
|---|---|---:|---:|---:|---:|---:|---:|
| TransE | tail | 0.0% | 14.5% | 13.2% | 64.1% | 22.4% | 13.5% |
| TransE | head | 0.0% | 21.2% | 2.3% | 18.7% | 79.9% | 1.4% |
| DistMult | tail | 0.0% | 6.4% | 2.0% | 76.3% | 7.6% | 16.1% |
| DistMult | head | 0.0% | 21.5% | 5.3% | 34.8% | 62.6% | 2.6% |
| PairRE | tail | 0.0% | 14.2% | 5.9% | 56.4% | 35.3% | 8.3% |
| PairRE | head | 0.0% | 21.3% | 4.0% | 17.1% | 81.1% | 1.8% |

## Giao lỗi giữa các mô hình (Hits@10)

| Hướng | Nhóm | Số ca | Tỉ lệ |
|---|---|---:|---:|
| tail | tất cả mô hình đều trượt | 1,097 | 5.5% |
| tail | không mô hình nào trượt | 12,828 | 64.1% |
| tail | chỉ TransE trượt | 372 | 1.9% |
| tail | chỉ DistMult trượt | 4,003 | 20.0% |
| tail | chỉ PairRE trượt | 338 | 1.7% |
| tail | tất cả trượt, quan hệ 1-1 | 264 | 30.2% |
| tail | tất cả trượt, quan hệ 1-N | 101 | 34.2% |
| tail | tất cả trượt, quan hệ N-1 | 469 | 2.8% |
| tail | tất cả trượt, quan hệ N-N | 263 | 12.6% |
| tail | tất cả trượt, đáp án bậc <= 5 | 253 | 31.2% |
| head | tất cả mô hình đều trượt | 9,580 | 47.9% |
| head | không mô hình nào trượt | 2,254 | 11.3% |
| head | chỉ TransE trượt | 1,318 | 6.6% |
| head | chỉ DistMult trượt | 319 | 1.6% |
| head | chỉ PairRE trượt | 1,113 | 5.6% |
| head | tất cả trượt, quan hệ 1-1 | 276 | 31.6% |
| head | tất cả trượt, quan hệ 1-N | 97 | 32.9% |
| head | tất cả trượt, quan hệ N-1 | 8,626 | 51.5% |
| head | tất cả trượt, quan hệ N-N | 581 | 27.8% |
| head | tất cả trượt, đáp án bậc <= 5 | 2,581 | 63.6% |

## MRR theo bậc đáp án đúng (toàn bộ test)

| Mô hình | Hướng | Bậc | n | MRR |
|---|---|---|---:|---:|
| TransE | head | 1-5 | 120,423 | 0.072 |
| TransE | head | 6-20 | 429,576 | 0.122 |
| TransE | head | 21-100 | 42,942 | 0.336 |
| TransE | head | 101-1000 | 4,332 | 0.403 |
| TransE | head | >1000 | 1,270 | 0.772 |
| TransE | tail | 1-5 | 23,641 | 0.240 |
| TransE | tail | 6-20 | 90,158 | 0.335 |
| TransE | tail | 21-100 | 61,716 | 0.645 |
| TransE | tail | 101-1000 | 117,962 | 0.889 |
| TransE | tail | >1000 | 305,066 | 0.989 |
| DistMult | head | 1-5 | 120,423 | 0.181 |
| DistMult | head | 6-20 | 429,576 | 0.239 |
| DistMult | head | 21-100 | 42,942 | 0.421 |
| DistMult | head | 101-1000 | 4,332 | 0.443 |
| DistMult | head | >1000 | 1,270 | 0.671 |
| DistMult | tail | 1-5 | 23,641 | 0.292 |
| DistMult | tail | 6-20 | 90,158 | 0.389 |
| DistMult | tail | 21-100 | 61,716 | 0.456 |
| DistMult | tail | 101-1000 | 117,962 | 0.349 |
| DistMult | tail | >1000 | 305,066 | 0.784 |
| PairRE | head | 1-5 | 120,423 | 0.084 |
| PairRE | head | 6-20 | 429,576 | 0.141 |
| PairRE | head | 21-100 | 42,942 | 0.363 |
| PairRE | head | 101-1000 | 4,332 | 0.467 |
| PairRE | head | >1000 | 1,270 | 0.755 |
| PairRE | tail | 1-5 | 23,641 | 0.406 |
| PairRE | tail | 6-20 | 90,158 | 0.460 |
| PairRE | tail | 21-100 | 61,716 | 0.709 |
| PairRE | tail | 101-1000 | 117,962 | 0.908 |
| PairRE | tail | >1000 | 305,066 | 0.980 |

100 ca mọi mô hình cùng trượt Hits@10 được xuất ra results/tables/err_samples.csv để xem tay trên Wikidata (cột ghi_chu_xem_tay).
