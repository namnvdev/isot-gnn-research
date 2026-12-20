# Phân tích và hình so sánh báo cáo V9

## 1. Chạy ngay mà không cần chạy lại graph

Từ root project đã cài `pip install -e .`, chạy:

```powershell
.venv\Scripts\python.exe -m isot_gnn.analysis --output outputs/analysis-v9-custom
```

macOS/Linux: dùng `.venv/bin/python` thay cho đường dẫn Windows. Mặc định đọc `outputs/jerusalem` (6 bài) và `outputs/pilot` (300 bài), hai thư mục kết quả thực tế đã đóng gói. Có thể truyền `--jerusalem`, `--pilot`, `--config` để dùng run mới. Nếu dùng hai file ISOT gốc, xem README để chạy bước dựng graph trước. Output mới phải chưa tồn tại hoặc rỗng để không ghi đè bằng chứng.

## 2. Tùy chỉnh mà không sửa thuật toán

Copy `configs/analysis.vi.json` thành `configs/analysis.my.json` và thay các trường JSON:

| Trường | Ý nghĩa |
|---|---|
| font_family / font_size | Font có hỗ trợ tiếng Việt (DejaVu Sans đi kèm Matplotlib) |
| title_font_size / panel_title_font_size | Cỡ chữ tiêu đề chính và tiêu đề từng graph |
| dpi / formats | DPI khi xuất PNG; định dạng png, svg, pdf |
| graph_names / bar_names | Tên từng cách biểu diễn G01–G05 |
| label_names / label_colors | Nhãn và màu True/Fake |
| heatmap.title / figsize / cmap | Tiêu đề, kích thước inch và bảng màu |
| heatmap.show_values / decimals / cell_font_size | Hiện số, số chữ số thập phân, cỡ chữ |
| heatmap.show_labels / article_ids | Hiện nhãn gốc; null = tất cả bài; hoặc list ID cần khảo sát (tối đa 20) |
| agreement.bar_height / bar_colors (cấp gốc) | Dáng và màu cột |
| agreement.show_values / show_coverage / show_random_baseline | Hiện tỷ lệ, mức bao phủ, đường cơ sở |
| pca.point_size / alpha / show_variance / show_grid / show_legend | Dáng điểm, độ trong, tỷ lệ phương sai, lưới, chú giải |
| *.note / *.title | Chú thích, tiêu đề; ký hiệu {n} thay bằng số bài thực tế ở title |

```powershell
.venv\Scripts\python.exe -m isot_gnn.analysis --config configs/analysis.my.json --output outputs/analysis-my-style
```

Thay đổi hình không đổi số liệu. SVG để chỉnh sửa bằng Inkscape hoặc Illustrator. Khi đổi dữ liệu/profile, cập nhật tiêu đề và chú thích cho phù hợp; không gọi kết quả là Jerusalem nếu đầu vào không phải nhóm đó.

## 3. Flow đọc source

```text
isot_gnn/__main__.py               [đã có] xây năm đồ thị
  -> outputs/{jerusalem,pilot}/     [đã có] nodes, edges, đặc trưng, chứng cứ
isot_gnn/analysis/__main__.py       [mới] điều phối CLI
  -> representations.load_profile
     -> g01/g02/g03/g04/g05         mỗi graph một vectơ cho mỗi bài
     -> cosine_matrix              chuẩn hóa L2, tính ma trận tương đồng
  -> metrics.nearest_label_agreement
  -> metrics.pca_from_cosine
  -> plots.heatmaps / agreement / pca_plots
  -> output CSV, JSON, PNG/SVG
```

### Bước A — biểu diễn cấp bài báo (representations.py)

- **G01:** mỗi bài một vectơ số lần xuất hiện các cặp từ không hướng. Từ khóa là cặp từ, không phải node ID riêng của mỗi bài.
- **G02:** đọc ma trận TF-IDF làm trơn tại features/tfidf_smooth_l2.npz; sắp xếp theo article_index.csv. Dùng cosine trước lọc k-NN, không dùng adjacency nhị phân.
- **G03:** một vectơ nhị phân thực thể + quan hệ ứng viên theo nguồn bài trong mentions/evidence. G03 gốc không có node bài, nên đây là phép gom chứng cứ theo bài, không phải embedding từ GNN.
- **G04:** vectơ nhị phân của các láng giềng từ và thực thể qua cạnh contains/mentions. Không đếm cạnh ngược lần nữa.
- **G05:** xây ma trận B (bài × từ, TF-IDF) và P (từ × từ, PPMI dương). Q = chuẩn hóa tổng hàng của (P + I); X = BQ. Đây là một bước lan truyền cố định, không phải TextGCN đã huấn luyện.

Tất cả vectơ được chuẩn hóa L2. S = XXᵀ sau chuẩn hóa, giá trị cosine 0–1 vì đặc trưng không âm. Vectơ rỗng có độ tương đồng 0. Nhãn Fake/True không tham gia bước A.

### Bước B — Hình 7: ma trận tương đồng

Hàng/cột đều là cùng mã bài, mỗi ô S[i,j] là độ tương đồng. Trong output Jerusalem, G03 cho D3–D6 = 1.0 vì vectơ đặc trưng cùng hướng; không hàm ý nội dung giống hệt hay cùng độ tin cậy.

### Bước C — Hình 8: tỷ lệ cùng nhãn

Với mỗi bài i, bỏ chính i, tìm tất cả ứng viên có cosine dương và bằng cực đại (sai số số học 1e-12). Điểm bài i = tỷ lệ ứng viên cùng nhãn trong tập hòa điểm. P1 = trung bình điểm các bài có ứng viên. Coverage = số bài đủ điều kiện / tổng số bài. Nếu không có ứng viên, không tính điểm bài đó (không coi là phân loại sai).

Đường cơ sở chọn bài khác ngẫu nhiên = sum_c n_c(n_c-1)/(N(N-1)), với Pilot 150 True + 150 Fake là 149/299 = 49,83%.

### Bước D — Hình 9: PCA

K = S - trung bình hàng - trung bình cột + trung bình toàn ma trận. Phân rã riêng K, lấy 2 trị riêng λ lớn nhất và các vectơ riêng v tương ứng; tọa độ = v sqrt(max(λ,0)). Phần phương sai = λ / tổng trị riêng dương. Đây là PCA trên các đặc trưng đã chuẩn hóa L2, không sử dụng nhãn. Màu chỉ dùng để hiển thị. Dấu trục PCA có thể đảo giữa môi trường LAPACK mà không đổi ý nghĩa; điểm trùng nhau có thể che khuất.

## 4. Đầu ra để kiểm tra và đưa vào bài

```text
outputs/analysis-v9-custom/
  V9_heatmaps.png/.svg         Hình 7
  V9_label_agreement.png/.svg  Hình 8
  V9_pca.png/.svg              Hình 9
  results.json                chỉ số tổng hợp
  analysis_config_used.json   cấu hình hình đã sử dụng
  analysis_manifest.json      hashes đầu vào, thư viện, phạm vi
  jerusalem/ và pilot/
    G01_cosine.csv             ... đến G05
    G01_pca.csv                ... đến G05 (article_id, label, PC1, PC2)
    comparison.csv             P1, coverage, phương sai PCA
    nearest_neighbors.csv      theo từng graph và bài, danh sách ID hòa điểm
```

### Kết quả đối chiếu bản V9 (Pilot)

| Graph | P1 | Coverage |
|---|---:|---:|
| G01 | 81,3333% | 300/300 |
| G02 | 73,0000% | 300/300 |
| G03 | 67,9491% | 252/300 |
| G04 | 84,0000% | 300/300 |
| G05 | 78,6667% | 300/300 |

Đây là kết quả tính trên mẫu thăm dò cùng nguồn, **không phải Accuracy, F1, hoặc phân loại trên tập test**. Không quy kết G04 là mô hình tốt nhất. G03 chỉ đạt bao phủ 252/300 nên P1 có điều kiện không hoàn toàn tương đương các phương pháp còn lại. Mẫu 300 bài và bộ thực thể có thiên lệch. Phép tính ma trận dense và PCA tăng nhanh theo số bài; CLI mặc định giới hạn 1000 bài; không chạy toàn bộ 44.898 bài bằng module này.

## 5. Kiểm thử

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Test mới kiểm chứng zero vector, loại chính bài đang xét, hòa điểm, baseline, PCA và các số thực tế của V9 từ hai output. Các test cũ kiểm tra graph vẫn giữ nguyên.
