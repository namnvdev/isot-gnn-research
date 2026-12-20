# Kiểm chứng v0.6.0
- 28/28 unittest đạt, gồm đối chiếu phân rã SVD trực tiếp, trường hợp vector 0 và so sánh từng bộ dựng đặc trưng với v0.5.
- Chạy thực tế trên output ISOT Jerusalem 122 và 484 bài; năm ma trận đặc trưng và tọa độ cho mỗi nhóm.
- Đối chiếu 10 bảng tọa độ PCA với output analysis-v11: trùng trong sai số số thực, cho phép đổi dấu vector riêng.
- Sai số tái dựng tọa độ từ toàn bộ loading dưới 2×10^-15 trên hai nhóm.
- Cộng từng số hạng trong coordinate_contributions.csv.gz cho các bài minh họa: sai số dưới 10^-10.
- Hình đồ thị con vẫn lấy trọng số từ graph v0.5; biểu đồ thanh là các đặc trưng thật, không phải hệ số chú ý.
- Không có thực nghiệm huấn luyện GNN. Không tái đọc hai CSV gốc trong lần phân tích này: sử dụng graph và metadata đã được xuất từ ISOT trong v0.5.
