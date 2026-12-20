import pandas as pd
import re

# 1. Đọc dữ liệu và gắn nhãn (0 = Tin giả, 1 = Tin thật)
df_fake = pd.read_csv("./data/Fake.csv")
df_true = pd.read_csv("./data/True.csv")

df_fake["label"] = 0
df_true["label"] = 1

# Gộp thành một bảng duy nhất
df = pd.concat([df_fake, df_true], ignore_index=True)

print(f"Tổng số dòng ban đầu: {len(df)}")
print("\n--- Số lượng giá trị thiếu (NaN) ---")
print(df.isnull().sum())

# 2. Làm sạch khoảng trắng thừa ở các cột văn bản
for col in ["title", "text", "subject", "date"]:
    df[col] = df[col].astype(str).str.strip()

# Kiểm tra các dòng có text rỗng (chỉ chứa khoảng trắng)
empty_text = (df["text"] == "") | (df["text"].str.lower() == "nan")
print(f"\nSố dòng có nội dung (text) bị rỗng: {empty_text.sum()}")

# Loại bỏ các dòng text rỗng và bài viết trùng lặp
df = df[~empty_text].copy()
df = df.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)

# 3. Chuẩn hóa cột ngày tháng (date)
# Một vài dòng trong bộ dữ liệu này bị lỗi định dạng ngày hoặc dính link URL
df["date_clean"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
print(f"Số dòng bị lỗi định dạng ngày: {df['date_clean'].isnull().sum()}")

# 4. (Tùy chọn cho bài toán Machine Learning) Xóa tiền tố nguồn "CITY (Reuters) - "
# Rất nhiều bài trong True.csv bắt đầu bằng tên thành phố + (Reuters) -
# Nếu không xóa, mô hình AI sẽ học vẹt theo chữ "Reuters" thay vì nội dung thật.
def remove_reuters_prefix(text):
    return re.sub(r"^.*?\(Reuters\)\s*-\s*", "", text)

df["text_clean"] = df["text"].apply(remove_reuters_prefix)

# 5. Thống kê nhanh sau khi làm sạch
print(f"\nTổng số dòng sau khi làm sạch: {len(df)}")
print("\n--- Phân bổ nhãn (0: Fake, 1: True) ---")
print(df["label"].value_counts())

print("\n--- Phân bổ theo chủ đề (subject) và nhãn ---")
print(pd.crosstab(df["subject"], df["label"]))

# 6. Lưu file đã làm sạch (nếu cần)
# df.to_csv("/output/news_cleaned.csv", index=False)