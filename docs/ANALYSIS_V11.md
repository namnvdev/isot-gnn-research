# v0.5.0 – Tái lập hình và số liệu V11

- Không huấn luyện GNN; không thay đổi số liệu v0.4.0.
- D1–D6 có tiêu đề trong output articles.csv.gz; hai nhóm lớn dùng chung 6 ID từ
  nhóm cân bằng, ưu tiên Jerusalem ở tiêu đề (cấu hình ghim ID).
- G01 là đồ thị từ riêng từng bài, không nối các từ giữa các bài.
- G02 giữ cạnh k-NN gốc, không tự tạo cạnh nếu hai bài trùng chủ đề.
- G03 cạnh đồng nhắc và quan hệ ứng viên khác nhau; quan hệ ứng viên không xác minh sự kiện.
- G04/G05 chọn một số nút phù hợp với kích thước hình; dữ liệu đầy đủ vẫn có trong export.
- PPMI: trên 484 bài, 22.143 đoạn 20 từ, mỗi đoạn bắt đầu muộn hơn 5 từ; 5.133
  chứa Jerusalem, 1.373 chứa embassy, 954 chứa cả hai; kỳ vọng 318,277; PMI 1,0977414.
- PCA chỉ giảm chiều để trực quan hóa; không sử dụng nhãn trong phép chiếu, không xếp hạng GNN.
- Tỷ lệ cùng nhãn tổng thể và trung bình hai lớp là chỉ số mô tả, không phải Accuracy.
- So sánh CSV cả bốn nhóm v0.4–v0.5 trùng từng byte; 25 kiểm thử đạt.
- Báo cáo dùng hình G01–G05 từ profile 6 bài, heatmap 6 bài, biểu đồ ba nhóm mở rộng
  và PCA 122 bài. PCA 484/300 bài nằm trong mã nguồn.
