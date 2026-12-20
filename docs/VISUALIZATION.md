# Tùy chỉnh hình minh họa cho bài báo tiếng Việt — v0.2.0

Mặc định dùng `configs/visualization.vi.json` (UTF-8). Đây là lớp trình bày, độc lập với thuật toán xây dựng đồ thị. Từ tiếng Anh gốc và ID nút được giữ nguyên trong CSV/NPZ. Khi dịch nhãn hiển thị, không thay đổi văn bản nguồn, trọng số hay ID.

## Vẽ lại không chạy đồ thị

Tại thư mục gốc project (sử dụng môi trường Python đã cài ở v0.1):

```powershell
.venv\Scripts\python.exe -m isot_gnn.visualize --run-dir outputs/run-jerusalem --visual-config configs/visualization.vi.json --output outputs/figures-vi
```

Nếu muốn dùng kết quả có sẵn trong gói, đổi `--run-dir` thành `outputs/jerusalem`. Lệnh cũng dùng được cho output tạo bằng v0.1.0. Chỉ vẽ một nhóm thêm `--graphs G01` (hoặc nhiều nhóm `--graphs G01 G02`). Thư mục output phải mới/rỗng; graph nguồn không bị sửa. Mỗi nhóm xuất `preview.png`, `preview.svg`, và `visualization_used.json` (cấu hình thực tế, ID nút, số nhóm cạnh). Định dạng SVG giữ text dạng vector, phụ thuộc font máy mở; PNG 300 DPI dễ chèn Word.

## Tùy chỉnh cấu hình

Mở JSON trong VS Code và lưu UTF-8. Mọi giá trị chung có thể ghi đè riêng trong `groups.G01`, `groups.G02`, ...; dictionary lồng được merge theo key. Ví dụ thay nội dung của G01 trong mục groups (giữ các group khác):

```json
"G01": {
  "title": "Hình 1. Đồ thị đồng xuất hiện từ",
  "subtitle": "Bài D1 — chủ đề Jerusalem",
  "notes": "Cạnh biểu diễn số lần đồng xuất hiện.",
  "node_colors": {"word": "#136f63"},
  "node_labels": {"capital": "capital (thủ đô)", "warns": "warns (cảnh báo)"},
  "show_legend": false,
  "dpi": 400,
  "formats": ["png", "svg", "pdf"],
  "weight_format": ".2f"
}
```

| Trường | Mục đích |
|---|---|
| title, subtitle, notes | Nội dung tiêu đề, phụ đề, ghi chú; hỗ trợ placeholder `{code}`, `{graph_name}`, `{profile}`, `{profile_label}`, `{nodes}`, `{edges}` |
| show_title, show_subtitle, show_notes, show_legend | Bật/tắt thành phần |
| graph_names, profile_labels, type_labels, relation_labels | Tên Group, profile, loại nút, tên quan hệ hiển thị |
| node_labels | Ánh xạ ID nút hoặc nhãn gốc sang chữ hiển thị, không dịch dữ liệu nguồn |
| font_family, *_fontsize, *_color | Font, cỡ chữ, màu; dùng font hỗ trợ dấu tiếng Việt (mặc định DejaVu Sans) |
| node_colors, relation_colors | Màu theo loại nút/quan hệ |
| background, node_box, edge_width, arrow_size, edge_shrink | Nền, hình hộp nút, cạnh, mũi tên, khoảng cách đầu mút |
| figsize, dpi, formats, filename, tight_crop | Kích thước inch, độ phân giải, PNG/SVG/PDF, tên file, cắt vùng trống |
| layout | circle hoặc by_type; aspect auto hoặc equal |
| margin, max_auto_nodes, max_label_length | Khoảng trống, giới hạn nút tự chọn và độ dài nhãn |
| selected_nodes | Danh sách ID thật cần hiển thị (null: tự động); xem nodes.csv.gz |
| positions | Ghi đè vị trí từng ID, ví dụ {"D1":[0,1],"D3":[-1,0],"D6":[1,0]} |
| edge_label_mode | auto, weight, relation, both, none |
| weight_format, decimal_separator | Định dạng số Python (ví dụ ".3f"), dấu thập phân |
| edge_label_offsets | Dịch nhãn cạnh theo tọa độ, ví dụ {"D1|D3":[0.05,0.1]} (theo source/target trong CSV) |
| max_edge_labels | Ẩn nhãn khi hình quá nhiều nhóm cạnh |
| hide_self_loops, hide_inverse_edges, collapse_co_mentions | Tùy chọn lọc cạnh hiển thị; không xóa dữ liệu |

Một số nhóm có cạnh cắt nhau vì đây là đồ thị con thật; dùng `positions`, `edge_label_offsets`, `selected_nodes` để chỉnh bố cục. Các ghi chú tùy chỉnh phải mô tả đúng quan hệ, không viết trọng số giả.

## Đổi sang tiếng Anh

`--visual-config configs/visualization.en.json` (cùng cấu trúc). Có thể sao chép tệp JSON để tạo mẫu mới cho bài báo. Trong lệnh xây graph `python -m isot_gnn`, tham số `--visual-config` cũng dùng được, hoặc đổi `visualization_file` trong config dataset.
