import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# BÀI 8 (Chương 3 - Trang 114): Phân tích PCA dữ liệu 31 truyện "Cinderella"
# ==============================================================================

# 1. Đọc dữ liệu từ file cinderellastories.csv
df = pd.read_csv(r"C:\Users\lehuy\PycharmProjects\PythonProject1\excel data\cinderellastories.csv")
df_traits = df.set_index(df.columns[0])
X_df = df_traits.T
story_names = X_df.index.tolist()
X = X_df.values.astype(float)
m, n = X.shape
print(f"Kích thước ma trận dữ liệu X: {m} truyện x {n} đặc điểm\n")

# Phân loại khu vực địa lý dựa trên tên quốc gia trong từng truyện để tô màu
def get_region(story_title):
    t = story_title.lower()
    if any(k in t for k in ["egypt", "nigeria", "angola"]):
        return "Châu Phi (Africa)"
    elif any(k in t for k in ["china", "japan", "india", "phillipines", "iran"]):
        return "Châu Á & Trung Đông (Asia & Middle East)"
    elif any(k in t for k in ["chile"]):
        return "Châu Mỹ (Americas)"
    elif any(k in t for k in ["france", "england", "scotland", "ireland", "germany", "denmark", "sweden", "norway", "iceland", "finland"]):
        return "Tây & Bắc Âu (Western & Northern Europe)"
    else:
        return "Nam & Đông Âu (Southern & Eastern Europe)"

regions = [get_region(name) for name in story_names]

# ------------------------------------------------------------------------------
# 2. TÍNH VÀ IN MA TRẬN QUY TÂM (Zero-centered matrix)
# ------------------------------------------------------------------------------
mean_vec = np.mean(X, axis=0)
X_centered = X - mean_vec

np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("=" * 70)
print("1. MA TRẬN QUY TÂM (B = X - mean):")
print("=" * 70)
print(X_centered)
print()

# ------------------------------------------------------------------------------
# 3. TÍNH VÀ IN MA TRẬN PHƯƠNG SAI - HIỆP PHƯƠNG SAI (Covariance Matrix)
# ------------------------------------------------------------------------------
cov_matrix = np.cov(X_centered, rowvar=False)

print("=" * 70)
print("2. MA TRẬN PHƯƠNG SAI - HIỆP PHƯƠNG SAI (Cov):")
print("=" * 70)
print(cov_matrix)
print()

# ------------------------------------------------------------------------------
# 4. TÍNH VÀ IN MA TRẬN GỒM TRỊ RIÊNG (Diagonal Eigenvalue Matrix)
# ------------------------------------------------------------------------------
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

eigenvalue_matrix = np.diag(eigenvalues)

print("=" * 70)
print("3. MA TRẬN ĐƯỜNG CHÉO GỒM CÁC TRỊ RIÊNG (Lambda):")
print("=" * 70)
print(eigenvalue_matrix)
print("\nDanh sách các trị riêng (giảm dần):")
print(eigenvalues)
print()

# ------------------------------------------------------------------------------
# 5. IN VECTOR RIÊNG u1 VÀ u2
# ------------------------------------------------------------------------------
u1 = eigenvectors[:, 0]
u2 = eigenvectors[:, 1]

print("=" * 70)
print("4. HAI VECTOR RIÊNG CHÍNH u1 VÀ u2:")
print("=" * 70)
print("Vector riêng u1 (ứng với trị riêng lớn nhất lambda_1 = {:.4f}):".format(eigenvalues[0]))
print(u1)
print("\nVector riêng u2 (ứng với trị riêng lớn thứ hai lambda_2 = {:.4f}):".format(eigenvalues[1]))
print(u2)
print()

# ------------------------------------------------------------------------------
# 6. CHIẾU DỮ LIỆU VÀ VẼ ĐỒ THỊ PHÂN MÀU THEO KHU VỰC ĐỊA LÝ
# ------------------------------------------------------------------------------
U_reduced = np.column_stack((u1, u2))
Z_reduced = X_centered @ U_reduced  # Tọa độ mới trong không gian R^2 (31 x 2)

region_palette = {
    "Tây & Bắc Âu (Western & Northern Europe)": "#1f77b4",
    "Nam & Đông Âu (Southern & Eastern Europe)": "#2ca02c",
    "Châu Á & Trung Đông (Asia & Middle East)": "#d62728",
    "Châu Phi (Africa)": "#ff7f0e",
    "Châu Mỹ (Americas)": "#9467bd"
}

plt.figure(figsize=(13, 8))

for reg_name, color_hex in region_palette.items():
    mask = [r == reg_name for r in regions]
    plt.scatter(Z_reduced[mask, 0], Z_reduced[mask, 1],
                color=color_hex, label=reg_name,
                alpha=0.88, edgecolors='k', s=75, zorder=3)

for i, name in enumerate(story_names):
    label_text = f"{i+1}. {name}"
    plt.annotate(label_text, (Z_reduced[i, 0], Z_reduced[i, 1]),
                 fontsize=8, alpha=0.9, xytext=(4, 4), textcoords='offset points')

plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
plt.title("Bài 8: Trực quan hóa 31 truyện 'Cinderella' sau khi rút gọn chiều bằng PCA ($R^2$)", fontsize=13)
plt.xlabel(f"Thành phần chính 1 - PC1 ($\\lambda_1 = {eigenvalues[0]:.2f}$)", fontsize=11)
plt.ylabel(f"Thành phần chính 2 - PC2 ($\\lambda_2 = {eigenvalues[1]:.2f}$)", fontsize=11)
plt.legend(title="Khu vực địa lý", loc="best", frameon=True, fontsize=9)
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig("bai8_pca_cinderella_colored.png", dpi=200)
plt.show()