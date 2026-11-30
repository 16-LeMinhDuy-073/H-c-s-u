# Mô hình hóa các kiểu quan hệ của KGE trong bài toán KGC trên ogbl-wikikg2

Bài tập lớn học phần Học sâu, Chủ đề 10, Trường Đại học Kinh tế – Kỹ thuật Công nghiệp.

- Giảng viên hướng dẫn: Trần Quốc Hưng
- Nhóm trưởng: Nguyễn Đình Trọng
- Thành viên: Tạ Xuân Trường, Lê Minh Duy

Repo chứa mã nguồn huấn luyện, notebook chạy trên Kaggle, các script phân tích và toàn bộ bảng, hình dùng trong báo cáo. Năm mô hình TransE, DistMult (hai baseline), ComplEx, RotatE và PairRE được cài đặt trong cùng một chương trình và huấn luyện từ đầu, không dùng mô hình huấn luyện sẵn.

## Câu hỏi nghiên cứu

1. Q1: Các mô hình KGE mô hình hóa các loại quan hệ (1-1, 1-N, N-1, N-N; đối xứng, phản đối xứng, nghịch đảo) tốt đến mức nào?
2. Q2: Chiến lược lấy mẫu âm ảnh hưởng thế nào đến kết quả?
3. Q3: Số chiều embedding có phải càng lớn càng tốt?

## Kết quả chính (tập test, d = 100)

| Mô hình | Số bước | MRR | MRR head | MRR tail | Hits@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PairRE | 300k | **0,493** | 0,149 | **0,837** | **0,573** |
| TransE (baseline) | 300k | 0,468 | 0,131 | 0,806 | 0,543 |
| DistMult (baseline) | 300k | 0,414 | **0,243** | 0,586 | 0,549 |
| ComplEx | 300k | 0,398 | 0,225 | 0,571 | 0,536 |
| RotatE | 80k (dừng sớm) | 0,280 | 0,021 | 0,538 | 0,376 |

Chi tiết từng câu hỏi nằm trong `results/tables/` (file `q1_summary.md`, `q23_summary.md`, `err_summary.md`, `err_qualitative.md`) và `results/figures/`. Danh sách đầy đủ 89 lần huấn luyện ở `results/runs_summary.csv`.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
| --- | --- |
| `src/kge_wikikg2.py` | Mô hình, lấy mẫu âm, hàm mất mát, vòng huấn luyện, đánh giá theo chuẩn OGB |
| `src/kge_data.py` | Đọc dữ liệu OGB, thống kê và phân loại quan hệ |
| `src/run_queue.py` | Chạy hàng đợi nhiều cấu hình trên 1–2 GPU, bỏ qua run đã xong, giới hạn thời gian |
| `notebooks/kge_train.ipynb` | Notebook chạy trên Kaggle; ô đầu tiên chọn giai đoạn thí nghiệm |
| `kaggle_auto/` | Đẩy code, chạy notebook và tải kết quả qua Kaggle CLI |
| `analysis/` | Script phân tích: Q1, Q2/Q3/ablation, phân tích lỗi, tra tên trên Wikidata |
| `results/tables/`, `results/figures/` | Bảng và hình trong báo cáo |

## Cách chạy lại

### 1. Cài đặt

```bash
pip install -r requirements.txt
```

Dữ liệu ogbl-wikikg2 (khoảng 9,7 GB) không có trong repo. Có thể tải bằng thư viện `ogb` hoặc tại https://ogb.stanford.edu/docs/linkprop/#ogbl-wikikg2. Tham số `--data_dir` là thư mục chứa `split/time/train.pt`, `valid.pt`, `test.pt`.

### 2. Huấn luyện một mô hình

```bash
python src/kge_wikikg2.py --data_dir data/ogbl-wikikg2/wikikg-v2 --out_dir runs --model PairRE --dim 100 --max_steps 300000 --optimizer sparse_adam
```

Chạy `python src/kge_wikikg2.py --help` để xem toàn bộ tham số (lấy mẫu âm, self-adversarial, số chiều, các cờ ablation…). Mỗi lần huấn luyện tạo một thư mục trong `runs/` gồm `results.json`, `metrics.jsonl`, `ranks_test.npz`.

### 3. Chạy trên Kaggle

Nhóm chạy toàn bộ thí nghiệm trên GPU T4 của Kaggle bằng `notebooks/kge_train.ipynb`. Trong ô đầu tiên, đặt `RUN_STAGES` là một trong các giai đoạn `main300`, `long`, `q2`, `q3`, `ablation`, `errdump`. Có thể điều khiển từ máy cá nhân bằng `python kaggle_auto/kaggle_auto.py code` (đẩy code), `push <giai đoạn>` (chạy notebook), `status` và `fetch` (tải kết quả); cần file `kaggle.json` của tài khoản Kaggle trong thư mục `.kaggle` của người dùng.

### 4. Phân tích kết quả

Đặt các thư mục run vào `results/runs/`, rồi chạy:

```bash
python analysis/relation_patterns.py   # quan hệ đối xứng, nghịch đảo
python analysis/q1_analysis.py         # Q1
python analysis/q23_analysis.py        # Q2, Q3, ablation
python analysis/error_analysis.py      # phân tích lỗi (cần các run *_err)
python analysis/fetch_wikidata_labels.py && python analysis/annotate_errors.py
```

## Lưu ý an toàn khi chạy

Chương trình giới hạn số luồng CPU, dùng tối đa 90% bộ nhớ GPU, tự dừng khi hết thời gian cho phép, kiểm tra ổ đĩa và RAM trước khi ghi file lớn, không ghi vào thư mục dữ liệu và xóa checkpoint sau khi dùng xong.
