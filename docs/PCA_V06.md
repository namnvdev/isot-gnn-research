# v0.6.0 — theo dõi từng phép tính PCA trên ISOT

## Chạy lại từ đồ thị đã xuất

Từ thư mục dự án, dùng Python của môi trường ảo đã cài `pip install -e .`.
Không cần GPU hay hai CSV gốc nếu dùng các thư mục output đi kèm.

```powershell
python -m isot_gnn.analysis.pca_trace --run-dir outputs/jerusalem_balanced --output outputs/my-pca-balanced
python -m isot_gnn.analysis.pca_trace --run-dir outputs/jerusalem_all --output outputs/my-pca-all
```

Để dựng lại từ dữ liệu gốc, đặt True.csv và Fake.csv (hoặc ZIP) vào data/,
dùng lệnh dựng graph trong README rồi truyền đường dẫn đầu ra đó vào --run-dir.
Không ghi đè thư mục kết quả cũ. Mặc định tối đa 1000 bài do ma trận n×n và phân rã trị riêng.
Không huấn luyện GNN.

## 1. Đặc trưng của từng biểu diễn

| Nhóm | Đặc trưng thứ j của bài i | File nguồn |
|---|---|---|
| G01 | Số lần cặp từ không thứ tự đồng xuất hiện trong bài | G01/edges.csv.gz |
| G02 | TF-IDF làm trơn của từ trước lọc k-NN | features/tfidf_smooth_l2.npz, vocabulary.csv |
| G03 | Thực thể hoặc quan hệ ứng viên có bằng chứng trong bài (0/1) | G03/mentions.csv.gz, evidence.csv.gz |
| G04 | Từ hoặc thực thể kề trực tiếp bài báo (0/1) | G04/edges.csv.gz, cạnh thuận |
| G05 | TF-IDF sau 1 bước lan truyền PPMI cố định: B Q | G05/nodes.csv.gz, edges.csv.gz |

G05: B là ma trận TF-IDF bài–từ; Q là ma trận PPMI từ–từ cộng ma trận đơn vị,
chuẩn hóa tổng theo hàng. Không phải embedding học bởi TextGCN. G03 không xác minh sự thật.
G01, G03 và G04 có từ điển đặc trưng khác G02 và G05. Năm PCA độc lập nhưng cùng các bài.

## 2. Từ ma trận đặc trưng đến tọa độ

- X ∈ R^(n×d): ma trận đặc trưng, n bài, d đặc trưng.
- Z[i,:] = X[i,:]/||X[i,:]||₂ (dòng vector 0 được giữ nguyên).
- K = ZZᵀ: ma trận Gram; K[i,j] là cosine của hai vector khác 0, bằng 0 nếu một vector bằng 0.
- H = I − 11ᵀ/n: ma trận đưa về trung tâm. Kc = HKH.
- Kc u_k = λ_k u_k với λ giảm dần. u_k là vector riêng đơn vị của Kc, λ_k là trị riêng.
- PC1_i = √λ₁ u_i1; PC2_i = √λ₂ u_i2. Tọa độ có thể âm.
- EVR_k = 100 λ_k / Σ_j λ_j. Dùng phần không âm (loại nhiễu số âm rất nhỏ).
  Nếu tổng phương sai bằng 0, phần mềm quy ước tỷ lệ bằng 0.
- μ = trung bình các hàng Z. V_k = (Z − 1μᵀ)ᵀ u_k / √λ_k là vector loading
  trong không gian đặc trưng với λ_k > 0.
- PCk_i = Σ_j (Z_ij − μ_j) V_jk. CSV đóng góp ghi từng số hạng để cộng lại ra tọa độ.
- Trị riêng của covariance thông thường là λ_k/(n−1), nên tỷ lệ phương sai không đổi.
- Vector riêng có thể đảo dấu hoặc xoay trong không gian trị riêng bằng nhau khi thay môi trường;
  hình có thể phản chiếu, không thay đổi ý nghĩa phương sai hoặc khoảng cách trong cùng không gian.

Nhãn chỉ dùng tô màu và chọn nhóm bài minh họa; không dùng để tính X hoặc tìm trục PCA.
Độ tách cụm nhìn bằng mắt không phải độ chính xác phân loại.

## 3. Theo dõi dữ liệu từng bước

Mỗi thư mục G01..G05 có:
- graph/preview.png, graph/preview.svg: đồ thị con của nhóm bài minh họa, lấy cạnh/trọng số xuất từ graph thật.
- graph/article_mapping.csv, displayed_edges.csv: truy vết ID, tiêu đề, cạnh hiển thị.
- features_raw.npz và features_l2.npz: ma trận thưa X và Z (scipy.sparse.load_npz).
- feature_dictionary.csv: cột, tên đặc trưng, μ, hệ số loading PC1/PC2.
- pca_matrices.npz: Gram, Gram đã đưa về trung tâm, trị riêng, vector riêng, tọa độ.
- eigenvalues.csv: λ, tỷ lệ và tỷ lệ cộng dồn.
- pca_coordinates.csv: ID, nhãn, tiêu đề, PC1, PC2, u1, u2; cờ thuộc nhóm minh họa và xuất hiện trong graph.
- coordinate_contributions.csv.gz: mọi đóng góp (kể cả giá trị âm do trừ trung bình)
  của mỗi đặc trưng cho tọa độ PC1/PC2 đối với các bài minh họa. Mở bằng Python hoặc giải nén CSV.
- calculation.json: ví dụ số và sai số tái dựng tọa độ.
- pca_annotated.png/svg: hình PCA gắn ID các bài minh họa.
- representation_to_pca.png/svg: hình ghép đồ thị con, biểu đồ đặc trưng của một bài và PCA toàn nhóm.
  Màu cam trên biểu đồ thanh là một số đặc trưng chứa từ khóa, xanh là các đặc trưng còn lại có trọng số lớn;
  không thay thế toàn bộ ma trận. Bản SVG ghép chứa ảnh graph raster, riêng graph và PCA có SVG độc lập.

Thư mục gốc có articles.csv (ID, nhãn, tiêu đề gốc, dòng nguồn), pca_summary.csv,
pca_comparison.png/svg và manifest.json (hash các đầu vào, cấu hình).
Các hình nhóm lấy cùng cohort trong cấu hình topic Jerusalem; G01 chỉ hiển thị một bài,
G04/G05 chỉ hiển thị một số bài, G03 là thực thể và bằng chứng theo nhóm. Vòng tròn PCA
đánh dấu toàn bộ cohort tham chiếu, không ngụ ý tất cả đã xuất hiện dưới dạng nút trong graph.

## 4. Thay đổi hình ảnh

- `configs/pca_trace.vi.json`: tên nhóm, mô tả, tiêu đề, font, màu, kích cỡ, số đặc trưng, DPI, PNG/SVG/PDF.
- `configs/visualization.vi.json`: đồ thị, từ khóa, ID minh họa, từ/thực thể ưu tiên.
  Khi đổi chủ đề, điều chỉnh profile/keyword/words/entities và bỏ ID ghim của chủ đề cũ.
  Đồ thị phải được dựng từ dataset đã lọc theo chủ đề tương ứng. Hình generic có thể chỉ
  dùng nhóm bài tham chiếu nếu không có ánh xạ bài trong đồ thị.
- Đầu ra cũ của v0.5 giữ nguyên; v0.6 thêm khả năng giải thích, không thay đổi thuật toán biểu diễn.

## 5. Đọc một tọa độ từ dữ liệu thật

```python
import pandas as pd
p = "outputs/pca-v06-jerusalem_balanced/G02/"
c = pd.read_csv(p + "coordinate_contributions.csv.gz")
a = c[c.article_id == "T001362"]
print(a[["contribution_PC1", "contribution_PC2"]].sum())
print(pd.read_csv(p + "pca_coordinates.csv").query("article_id == 'T001362'"))
```

Hai số phải trùng với tọa độ xuất, sai khác do làm tròn số thực.
