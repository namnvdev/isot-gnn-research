# ISOT GNN Research — GĐ2 (v0.6.0)

**Nghiên cứu:** Tổng quan mạng nơ-ron đồ thị và phương pháp biểu diễn dữ liệu tin tức trên ISOT Fake News. 
**Tác giả nghiên cứu:** ThS. Nguyễn Văn Nam — BM Hệ thống thông tin, Khoa CNTT, Trường Đại học Thủy Lợi.

Project thực thi xây dựng đồ thị và đánh giá cấu trúc, không huấn luyện/phân loại GNN. Đầu vào thống nhất: True.csv và Fake.csv của ISOT. Các đầu ra để thực hiện GĐ3 (GCN, GraphSAGE, GAT, R-GCN, HAN, HGT, TextGCN) và báo cáo V9.

## Mới trong v0.6.0 — PCA có thể kiểm chứng từng phép tính

Dùng lại các graph v0.5.0; không cần CSV gốc để phân tích kết quả đã có.
Sau khi cài môi trường (mục 1), chạy:

```powershell
python -m isot_gnn.analysis.pca_trace --run-dir outputs/jerusalem_balanced --output outputs/my-pca-balanced
python -m isot_gnn.analysis.pca_trace --run-dir outputs/jerusalem_all --output outputs/my-pca-all
```

- Xuất ma trận đặc trưng theo từng nhóm, tên từng cột, ma trận Gram, trị riêng, vector riêng,
  các tọa độ PC1/PC2 và tỷ lệ phương sai.
- Xuất từng số hạng đóng góp vào tọa độ của các bài minh họa để kiểm chứng bằng phép cộng.
- Hình theo từng nhóm liên kết đồ thị con, đặc trưng bài thực và vị trí trên PCA.
- Tùy chỉnh `configs/pca_trace.vi.json` và `configs/visualization.vi.json`.
- Hướng dẫn phép tính, luồng xử lý, các file đầu ra: **[docs/PCA_V06.md](docs/PCA_V06.md)**.
- Kết quả không phải Accuracy hay embedding học được của GNN.

## Mới trong v0.4.0 — khảo sát Jerusalem mở rộng

Giữ nguyên các graph, cấu hình, dữ liệu đầu ra và lệnh v0.3.0. Bổ sung:
- `configs/jerusalem_all.json`: tất cả 484 bài Jerusalem sau làm sạch (423 True, 61 Fake).
- `configs/jerusalem_balanced.json`: 122 bài (61 mỗi nhãn), undersample cố định seed 2026.
- `outputs/jerusalem_all`, `outputs/jerusalem_balanced`: kết quả đã dựng thật từ hai tệp ISOT gốc.
- `outputs/analysis-v10`: so sánh cả bốn nhóm, có tỷ lệ cùng nhãn theo từng lớp, mức bao phủ, đường cơ sở ngẫu nhiên và macro-agreement; không phải Accuracy/Recall/F1 GNN.

**Chạy ngay từ output đã có** (không cần CSV gốc):

```powershell
.venv\Scripts\python.exe -m isot_gnn.analysis --jerusalem-all outputs/jerusalem_all --jerusalem-balanced outputs/jerusalem_balanced --output outputs/analysis-topic-custom
```

**Dựng lại graph từ file gốc** (đặt True.csv và Fake.csv hoặc ZIP vào data/):

```powershell
.venv\Scripts\python.exe -m isot_gnn --config configs/jerusalem_all.json --data-dir data --output outputs/run-jerusalem-all
.venv\Scripts\python.exe -m isot_gnn --config configs/jerusalem_balanced.json --data-dir data --output outputs/run-jerusalem-balanced
.venv\Scripts\python.exe -m isot_gnn.analysis --jerusalem-all outputs/run-jerusalem-all --jerusalem-balanced outputs/run-jerusalem-balanced --output outputs/analysis-topic-rerun
```

macOS/Linux: thay đường dẫn Python bằng `.venv/bin/python`. Xem [docs/ANALYSIS_V10.md](docs/ANALYSIS_V10.md) để đọc quy trình lựa chọn, ý nghĩa chỉ số, kết quả và tùy chỉnh hình.

## Mới trong v0.3.0 — tái tạo Hình 7, 8, 9 của báo cáo V9

Không cần xây graph lại: gói có sẵn hai bộ output Jerusalem và Pilot. Sau khi cài project (mục 1), chạy từ thư mục project:

```powershell
.venv\Scripts\python.exe -m isot_gnn.analysis --jerusalem outputs/jerusalem --pilot outputs/pilot --config configs/analysis.vi.json --output outputs/analysis-v9-custom
```

- Hình 7: `V9_heatmaps.png/svg`; Hình 8: `V9_label_agreement.png/svg`; Hình 9: `V9_pca.png/svg`.
- Tùy chỉnh tiêu đề, màu sắc, font, hiển thị nhãn, DPI, số lẻ, kích thước và điểm PCA qua `configs/analysis.vi.json`. Chép config ra tên khác và chọn output mới mỗi lần chạy.
- Xuất ma trận cosine, danh sách bài gần nhất, PCA coordinates, bảng chỉ số, config và checksum đầu vào. Xem **[docs/ANALYSIS_V9.md](docs/ANALYSIS_V9.md)** để hiểu từng phép tính và luồng code.
- Giữ nguyên kết quả khảo sát V9. Không dùng nhãn để dựng đặc trưng, không huấn luyện GNN, không gọi chỉ số cùng nhãn là Accuracy.

## Mới trong v0.2.0

- Visualization tiếng Việt mặc định; tùy chỉnh nội dung, font, màu, nhãn, vị trí, kích thước, định dạng qua `configs/visualization.vi.json`.
- Hỗ trợ mẫu tiếng Anh `configs/visualization.en.json`; xuất PNG 300 DPI và SVG vector.
- Vẽ lại từ graph đã xuất (kể cả kết quả v0.1.0), không chạy lại ISOT:

```powershell
.venv\Scripts\python.exe -m isot_gnn.visualize --run-dir outputs/jerusalem --visual-config configs/visualization.vi.json --output outputs/figures-vi
```

Chi tiết xem `docs/VISUALIZATION.md`. Số liệu xây graph v0.1.0 giữ nguyên; hình minh họa được sinh lại.

## 1. Khởi động

Cần Python 3.10+ (đã kiểm thử Python 3.12.16), pip; không cần GPU/CUDA. Đặt **True.csv.zip** và **Fake.csv.zip** nguyên gốc vào `data/` (hoặc hai CSV đã giải nén). Không đính kèm lại dữ liệu gốc trong ZIP để tránh sao chép dung lượng lớn. Dataset do ISOT Research Lab công bố: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/

**Windows (PowerShell, không cần activate venv):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m isot_gnn --config configs/jerusalem.json --data-dir data --output outputs/run-jerusalem
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**macOS / Linux:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m isot_gnn --config configs/jerusalem.json --data-dir data --output outputs/run-jerusalem
.venv/bin/python -m unittest discover -s tests -v
```

Các lệnh sau dùng Python trong venv tương ứng (thay `python` bằng đường dẫn venv hoặc kích hoạt venv):

```bash
# Thử nghiệm pilot: 150 True + 150 Fake, lấy mẫu sau làm sạch
python -m isot_gnn --config configs/pilot.json --data-dir data --output outputs/run-pilot
# Toàn bộ dữ liệu sau làm sạch, chạy một graph trước
python -m isot_gnn --config configs/full.json --data-dir data --output outputs/run-full-g02 --graphs G02
# Toàn bộ 5 graph; có thể mất đáng kể thời gian và dung lượng
python -m isot_gnn --config configs/full.json --data-dir data --output outputs/run-full --skip-plots
```

Thư mục đích phải chưa tồn tại hoặc rỗng (không ghi đè kết quả). `--graphs G01 G02 ...` chỉ chạy các module chỉ định; `--skip-plots` bỏ bước vẽ. G02 vẫn tính k-NN chính xác theo batch, độ phức tạp tăng mạnh theo số bài; nên chạy lần lượt từng graph và kiểm tra RAM/dung lượng. G05 dùng ma trận thưa cửa sổ–từ theo batch, nhưng tích ma trận từ–từ có thể tăng bộ nhớ. Full chưa được chạy đến hoàn tất trong bản phát hành này. Có thể giảm max_vocab, tăng pmi_stride, tăng pmi_min_count trong bản sao config; ghi rõ thay đổi khi đối chiếu. Không trộn số liệu giữa các profile như thể cùng tham số.

## 2. Luồng xử lý

```text
True/Fake CSV → data.py (audit, chọn mẫu, xử lý văn bản)
             → features.py (TF, TF-IDF làm trơn/L2, TF-IDF gốc)
             ├─ G01 word.py
             ├─ G02 similarity.py
             ├─ G03 entities.py
             ├─ G04 heterogeneous.py
             └─ G05 textgcn.py
             → export.py / visualize.py
             → nodes, edges, provenance, stats, preview, comparison
```

| Graph | Nút | Cạnh | Trọng số |
|---|---|---|---|
| G01 Word co-occurrence | Từ riêng trong từng bài | Từ đồng xuất hiện trong cửa sổ | Số lần đồng xuất hiện |
| G02 Document similarity | Bài báo | k-NN cosine hợp hai chiều | Cosine TF-IDF làm trơn; thêm ma trận GCN nhị phân chuẩn hóa |
| G03 Entity graph / KG candidate | Thực thể | Đồng nhắc và ứng viên quan hệ từ tiêu đề | Số bài đồng nhắc hoặc số lần mẫu quan hệ xuất hiện |
| G04 Heterogeneous graph | Bài, từ, thực thể | contains, mentions và cạnh đảo | Nhị phân |
| G05 TextGCN | Bài và từ toàn nhóm | TF-IDF, PPMI, tự nối | TF-IDF không làm trơn, PPMI dương, tự nối 1 |

G03 là **đồ thị thực thể và ứng viên quan hệ theo luật**, không phải KG tri thức đã được xác minh, không dùng nhãn để trích xuất. Jerusalem dùng 5 alias đúng V7. Pilot/full dùng từ điển tên rộng hơn (49 mục, vẫn thủ công, chưa NER/linking tổng quát). Cùng chủ đề, nhiều bài có thể cùng nhắc thực thể nhưng không cùng quan điểm hoặc độ tin cậy.

## 3. Kết quả đã sinh thật

Trong gói ZIP có hai thư mục output đã chạy trên dữ liệu anh cung cấp:
- `outputs/jerusalem/`: sáu bài thực tế, 3 True + 3 Fake, toàn bộ 5 graph, hình PNG, CSV/GZIP và NPZ.
- `outputs/pilot/`: 300 bài sau làm sạch, lấy mẫu cố định seed=2026, đủ 5 graph.

Mỗi output có `comparison.csv` / `comparison.json`, `data_audit.json`, `run_manifest.json`, `config_used.json`, `entity_rules_used.json`; mỗi graph có `nodes.csv.gz`, `edges.csv.gz`, `stats.json`, `preview.png`. Số liệu mô tả không phải Accuracy/Precision/Recall/F1.

Xem `docs/VALIDATION.md` để đọc bảng số, `docs/DATA_CONTRACTS.md` để nắm cấu trúc, `docs/ARCHITECTURE.md` để chuẩn bị GĐ3.

## 4. Cảnh báo khoa học

- Nhãn của ISOT kế thừa từ tệp; không phải kiểm chứng từng phát biểu. Không dùng nhãn/subject/date cho đặc trưng và xây cạnh.
- Lấy mẫu Jerusalem theo chủ đích, không đại diện cho toàn bộ ISOT. Pilot là thăm dò, khác tham số so với mẫu Jerusalem.
- GĐ2 tính TF-IDF/PMI trên tập đang mô tả; **không dùng trực tiếp đặc trưng toàn tập để đánh giá quy nạp GĐ3**. Chưa chia train/validation/test. GĐ3 cần thiết lập split trước, chống trùng/nguồn, fit từ vựng trên train nếu quy nạp; TextGCN truyền dẫn phải báo cáo riêng.
- Đồ thị G01 gồm các đồ thị con theo bài, nên số nút không so trực tiếp với G05 (từ dùng chung). G03/G04 có cạnh hướng; không gộp bậc/mật độ một cách thiếu điều kiện. Không có xếp hạng hiệu quả phân loại.

## v0.5.0 — Hình minh họa tập trung chủ đề và báo cáo V11

Không thay đổi cách dựng đặc trưng, tham số khảo sát hoặc nhãn. Các CSV kết quả
so sánh của v0.5.0 và v0.4.0 trùng khớp từng byte. Phiên bản mới thay cách chọn
nút/cạnh cho hình minh họa, giữ trọng số gốc và bổ sung bảng giải thích PMI.

Ví dụ vẽ lại từ kết quả đã có (không cần hai tệp dữ liệu gốc):
```powershell
python -m isot_gnn.visualize --run-dir outputs/jerusalem --output outputs/custom-topic
python -m isot_gnn.visualize --run-dir outputs/jerusalem_all --output outputs/custom-topic-all
python -m isot_gnn.visualize --run-dir outputs/jerusalem_balanced --output outputs/custom-topic-balanced
python -m isot_gnn.analysis.profile_plot --input outputs/analysis-v11/all_profiles_comparison.csv --output outputs/custom-comparison
```

Để tính lại PMI từ dữ liệu gốc:
```powershell
python -m isot_gnn.pmi_example --data-dir data --words jerusalem embassy --output outputs/my-pmi.json
```

Tùy chỉnh trong `configs/visualization.vi.json` (hoặc bản en):
- `topic_view.enabled`: bật/tắt lựa chọn theo chủ đề.
- `topic_view.keyword`, `words`, `entities`: từ khóa, danh sách từ và thực thể ưu tiên.
- `article_ids_by_profile`: ID bài minh họa ghim sẵn cho hai nhóm Jerusalem lớn;
  xóa mục này nếu đổi từ khóa/bộ dữ liệu để tự chọn theo tiêu đề.
- `per_class`: số bài mỗi nhãn khi chọn tự động; `word_neighbors`: số từ lân cận G01.
- `groups.Gxx.selected_nodes`, `node_labels`, `positions`, màu và nhãn cạnh vẫn tùy chỉnh.
  Danh sách selected_nodes ghi đè lựa chọn theo chủ đề.
- `configs/profile_plot.vi.json`: biểu đồ so sánh tổng thể và trung bình hai lớp.

Mỗi hình mới có `article_mapping.csv`, `displayed_edges.csv` và
`visualization_used.json`. G01 chỉ vẽ lân cận từ khóa của một bài; G02 vẽ các bài
được chọn, kể cả bài không có cạnh trong đồ thị con; G03 chỉ vẽ thực thể/quan hệ
có bằng chứng trong nhóm chọn, trọng số vẫn là của toàn profile; G04 và G05
hiển thị một phần lân cận của ba bài trong cùng nhóm. G05 ghi trọng số TF-IDF
của bài đầu và các cạnh PMI để tránh chồng chữ; CSV chứa mọi trọng số hiển thị.
Các danh sách ưu tiên là lựa chọn minh họa, không phải dữ liệu học được.

Kết quả cuối: `outputs/topic-v05-jerusalem*`, `outputs/analysis-v11`,
`outputs/pmi-jerusalem-all.json`, `outputs/report-v11`. Các output đời cũ là
bằng chứng lịch sử; dùng thư mục mới để đưa hình vào V11.

Tạo bộ hình ghép cho Word với cấu hình thu gọn (các giá trị cạnh giống bản đầy đủ):
```powershell
python -m isot_gnn.visualize --run-dir outputs/jerusalem --visual-config configs/report_figures.vi.json --output outputs/custom-report-panels
python -m isot_gnn.report_panels --input outputs/custom-report-panels --output outputs/custom-report
```

**Gói phát hành:** ZIP source v0.6.0 chứa toàn bộ graph đã xuất của v0.5 và truy vết chi tiết 122 bài. Gói kết quả PCA 484 bài tải riêng để giảm dung lượng từng tệp; giải nén vào thư mục cha của `isot-gnn-research` để bổ sung `outputs/pca-v06-jerusalem_all`, hoặc chạy lệnh trên để tái tạo. Không cần tải lại hai CSV khi phân tích các graph kèm theo.
