# Khảo sát Jerusalem mở rộng — v0.4.0

## Phạm vi

Giữ 6 bài D1–D6 để minh họa báo cáo V9/V10. Hai cấu hình mới bổ sung mặt khảo sát định lượng, **không thay thế 6 bài trong công thức và hình minh họa**.

| Nhóm | True | Fake | Tổng |
|---|---:|---:|---:|
| Bản ghi gốc có Jerusalem trong title hoặc text | 429 | 94 | 523 |
| Jerusalem-All | 423 | 61 | 484 |
| Jerusalem-Balanced | 61 | 61 | 122 |
| Pilot nhiều chủ đề | 150 | 150 | 300 |

Từ Jerusalem xuất hiện tổng cộng 1.695 lần ở True và 378 lần ở Fake khi cộng title + text (không phải số bài). Quy trình đếm và lọc: không phân biệt hoa thường, khớp nguyên từ, title OR text. Làm sạch toàn tập bằng quy tắc v0.3.0 (bỏ body trống, chuẩn hóa và khử trùng body, bỏ nhóm xung đột nhãn), sau đó lọc chủ đề trên dòng đại diện còn lại và bỏ bài không có token. Đây là quy tắc tìm từ khóa, không phải bộ phân loại chủ đề. Balanced lấy toàn bộ 61 Fake và chọn 61 True không hoàn lại bằng seed 2026. Hai nhóm có giao nhau và không độc lập.

Cả hai config mới dùng cùng tham số xây graph với Pilot: min_df=2, max_vocab=4000, max_words_per_doc=100, k=5, ngưỡng cosine 0,15, PMI cửa sổ 20, stride 5, ngưỡng đồng xuất hiện 3; cùng danh mục thực thể. Vẫn xây TF-IDF/vocab riêng theo từng ngữ liệu nên không quy kết khác biệt chỉ do kích thước. File config_used.json, data_audit.json và articles.csv.gz lưu tham số và ID/dòng nguồn.

## Chạy và tùy chỉnh

Xem lệnh ở README. Lệnh analysis cũ vẫn chạy theo chế độ V9 (hai nhóm), thêm hai tham số --jerusalem-all và --jerusalem-balanced để phân tích bốn nhóm. Không ghi đè output cũ. Tùy chỉnh config JSON như docs/ANALYSIS_V9.md; tiêu đề biểu đồ có {n}, thay tự động theo số bài. Có thể đổi topic_keyword trong cấu hình mới (nhưng phải đổi tên hiển thị/đường dẫn đầu ra tương ứng). Vẽ lại graph bằng module isot_gnn.visualize như v0.3.0.

## Chỉ số bổ sung để xử lý mất cân bằng

P1 trong V9 được giữ nguyên: đối với mỗi bài có ít nhất một ứng viên khác có cosine dương, tính tỷ lệ cùng nhãn trong tất cả ứng viên gần nhất hòa điểm; lấy trung bình trên các bài đủ điều kiện.

- Agreement theo True hoặc Fake: cùng phép tính nhưng trung bình theo từng lớp nhãn của bài đang xét. Không gọi là recall.
- Coverage theo lớp: số bài đủ điều kiện / số bài từng lớp.
- Macro-agreement = trung bình không trọng số của hai tỷ lệ theo lớp (chỉ khi cả hai lớp có điểm xác định).
- Đường cơ sở ngẫu nhiên toàn tập = sum_c n_c(n_c-1)/(N(N-1)).
- Covered random baseline: trung bình (n_y-1)/(N-1) theo các bài đủ điều kiện; phù hợp hơn khi coverage giữa các lớp khác nhau.
- Agreement minus covered baseline: chênh lệch so với đường cơ sở tương ứng, không phải cải thiện Accuracy.

Đồ thị G03 có thể bỏ sót thực thể; luôn báo cáo coverage. PCA là biểu diễn 2 chiều để quan sát, không dùng màu hoặc nhãn để xây đặc trưng. Không huấn luyện GNN, không có train/test, không có Accuracy/F1; không kết luận kiến trúc GNN nào tốt nhất.

## Đầu ra

`outputs/analysis-v10/all_profiles_comparison.csv` tổng hợp bốn nhóm, mỗi graph một dòng; `results.json` có thêm chi tiết từng lớp. Mỗi thư mục nhóm có G01..G05_cosine.csv, G01..G05_pca.csv, nearest_neighbors.csv, comparison.csv và agreement_by_class.csv. Hai thư mục Jerusalem mới có biểu đồ V9_label_agreement, V9_pca và V10_label_agreement_by_class (PNG/SVG). Ma trận tương đồng toàn bộ tập lưu CSV, không in từng ô 484×484 lên hình. Hình heatmap 6 bài vẫn ở đầu ra chung.

Chú ý: JSON/CSV tỷ lệ viết dưới dạng phân số 0–1, trừ PC1/PC2 variance là phần trăm. Khi trích vào báo cáo cần nhân tỷ lệ với 100.
