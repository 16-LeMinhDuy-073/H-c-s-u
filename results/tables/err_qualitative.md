# Phân tích định tính 100 ca cả 3 mô hình cùng trượt Hits@10

Nguồn: err_samples_named.csv (tên/mô tả/lớp P31 tra trên Wikidata). 100 ca: 86 dự đoán head, 14 dự đoán tail.

| Mã | Ý nghĩa | TransE | DistMult | PairRE |
|---|---|---:|---:|---:|
| E* | ứng viên top-1 có thể cũng đúng ngoài đời (KG thiếu dữ kiện) | 6 | 15 | 5 |
| A | đúng kiểu, sai thực thể | 53 | 34 | 52 |
| B | sai kiểu (phim, tiểu hành tinh, địa danh... thay cho người) | 12 | 22 | 12 |
| C | đáp án hiếm (bậc ≤ 5) | 28 | 28 | 28 |
| D | chọn thực thể phổ biến (hub) | 1 | 1 | 3 |

Ca tiêu biểu:

- #0: DistMult chọn khái niệm 'comics artist' (một nghề) - nhầm loại thực thể, thiên vị nút phổ biến.
- #2: Câu hỏi cầu thủ rugby của Bristol Bears: PairRE chọn cầu thủ rugby xứ Wales - đúng môn, sai người.
- #18: Cả 3 mô hình cùng chọn Carl Wagner (nhà hoá học Đức) cho 'ai có bằng tiến sĩ' - rất có thể cũng đúng ngoài đời.
- #19: Hỏi chi nấm thuộc Pezizomycotina: đáp án chỉ có 2 cạnh; TransE và DistMult cùng chọn 'Battle of Schellenberg' - đoán gần như ngẫu nhiên.
- #22: Quan hệ không còn tên trên Wikidata (thuộc tính đã bị xoá/đổi) - dữ liệu OGB 2015 có quan hệ lỗi thời.
- #23: Chi nấm bậc 2: PairRE chọn họ rắn (đúng nhóm 'taxon' nhưng sai giới) - tốt hơn TransE/DistMult chọn người.
- #28: Cả DistMult và PairRE chọn So Taguchi (cầu thủ bóng chày Nhật) - đúng môn bóng chày nhưng không thuộc Red Sox.
- #42: PairRE chọn 'Malaysia' (một quốc gia) cho câu hỏi 'ai nói tiếng Anh' - thiên vị hub, sai kiểu.
- #45: Câu hỏi 1-1 về giải thưởng: cả 3 mô hình đều chọn sai loại (danh sách tiểu hành tinh, lịch sử Drenthe, cầu thủ).
- #50: Hỏi mẹ của Bamie Roosevelt: TransE chọn 'skin disease', DistMult chọn một họ nấm - sai kiểu hoàn toàn.
- #65: Cả 3 mô hình cùng chọn Hervé Garel (vận động viên xe đạp) - một thực thể 'hút' điểm, gợi ý hub cục bộ.
- #86: Hỏi Göring bị kết tội gì: đáp án (tội ác chống nhân loại) rất hiếm trong train; mô hình chọn địa danh Đức.
- #87: Hỏi cha của Columbus: PairRE chọn một tử tước thời trung cổ - đúng kiểu và gần đúng thời đại.
- #88: Hỏi Alpena County giáp gì: đáp án là hồ Huron; mô hình chọn người/ngày/làng - quan hệ giáp ranh khó.
- #90: Hỏi cầu Koekjesbrug thuộc quận nào: PairRE/DistMult chọn sông Amstel - đúng vùng Amsterdam nhưng sai kiểu (sông thay vì quận). Lỗi 'gần đúng'.
- #92: Bleak House (phim) dựa trên Bleak House (tiểu thuyết): hai thực thể trùng tên, mô hình không phân biệt được.
- #93: Hỏi người sáng lập Daewoo: TransE/DistMult chọn doanh nhân/học giả - đúng kiểu người; PairRE chọn 'barn'.
- #94: Quan hệ không còn tên trên Wikidata (thuộc tính đã bị xoá/đổi) - dữ liệu OGB 2015 có quan hệ lỗi thời.
