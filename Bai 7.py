import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# BÀI 7 (Chương 3 - Trang 114): Phân tích PCA dữ liệu 86 truyện "Star Husband"
# ==============================================================================

# 1. Đọc dữ liệu
local_file = r"C:\Users\lehuy\PycharmProjects\PythonProject1\excel data\starhusbandbook.csv"
github_url = "https://raw.githubusercontent.com/ccoles1/LinearAlgebra_datasets/master/starhusbandbook.csv"
if os.path.exists(local_file):
    df = pd.read_csv(local_file)
else:
    print(f"Không tìm thấy '{local_file}' tại thư mục hiện tại, đang tải từ GitHub...")
    df = pd.read_csv(github_url)

# Đặt cột đặc điểm làm index và chuyển vị để mỗi hàng là 1 truyện (m = 86)
if df.columns[0].startswith("Unnamed") or df.iloc[:, 0].dtype == object:
    df_features = df.set_index(df.columns[0])
else:
    df_features = df

if df_features.shape[1] == 86:
    X_df = df_features.T
else:
    X_df = df_features

story_names = X_df.index.tolist()

# Tách cột ký hiệu vùng (nếu có chữ cái như 'E', 'P',...) để tô màu từng vùng
region_labels = None
region_cols = [c for c in X_df.columns if X_df[c].dtype == object]
if region_cols:
    region_col = region_cols[0]
    region_labels = X_df[region_col].fillna("Khác").astype(str).tolist()
    X_numeric_df = X_df.drop(columns=region_cols).apply(pd.to_numeric, errors='coerce').fillna(0)
else:
    X_numeric_df = X_df.apply(pd.to_numeric, errors='coerce').fillna(0)

X = X_numeric_df.values.astype(float)
m, n = X.shape
print(f"Kích thước ma trận dữ liệu X: {m} truyện x {n} đặc điểm\n")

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
# 6. CHIẾU DỮ LIỆU VÀ VẼ ĐỒ THỊ PHÂN MÀU THEO VÙNG
# ------------------------------------------------------------------------------
U_reduced = np.column_stack((u1, u2))
Z_reduced = X_centered @ U_reduced  # Tọa độ mới trong không gian R^2 (86 x 2)

plt.figure(figsize=(12.5, 8))

if region_labels is not None:
    unique_regions = sorted(list(set(region_labels)))
    cmap = plt.get_cmap("tab10")
    for idx_r, reg in enumerate(unique_regions):
        mask = [r == reg for r in region_labels]
        plt.scatter(Z_reduced[mask, 0], Z_reduced[mask, 1],
                    color=cmap(idx_r % 10), label=f"Vùng: {reg}",
                    alpha=0.85, edgecolors='k', s=65)
    plt.legend(title="Phân nhóm theo vùng", loc="best", frameon=True, fontsize=9)
else:
    quadrants = [
        "Nhóm 1 (PC1 >= 0, PC2 >= 0)" if (x >= 0 and y >= 0) else
        "Nhóm 2 (PC1 < 0, PC2 >= 0)" if (x < 0 and y >= 0) else
        "Nhóm 3 (PC1 < 0, PC2 < 0)" if (x < 0 and y < 0) else
        "Nhóm 4 (PC1 >= 0, PC2 < 0)"
        for x, y in Z_reduced
    ]
    colors_map = {
        "Nhóm 1 (PC1 >= 0, PC2 >= 0)": "#e41a1c",
        "Nhóm 2 (PC1 < 0, PC2 >= 0)": "#377eb8",
        "Nhóm 3 (PC1 < 0, PC2 < 0)": "#4daf4a",
        "Nhóm 4 (PC1 >= 0, PC2 < 0)": "#984ea3",
    }
    for grp, col in colors_map.items():
        mask = [q == grp for q in quadrants]
        plt.scatter(Z_reduced[mask, 0], Z_reduced[mask, 1],
                    color=col, label=grp, alpha=0.85, edgecolors='k', s=65)
    plt.legend(title="Phân vùng tọa độ PCA", loc="best", frameon=True, fontsize=9)

for i, name in enumerate(story_names):
    plt.annotate(str(name), (Z_reduced[i, 0], Z_reduced[i, 1]),
                 fontsize=7, alpha=0.85, xytext=(3, 3), textcoords='offset points')

plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
plt.title("Bài 7: Trực quan hóa 86 truyện 'Star Husband' sau khi rút gọn chiều bằng PCA ($R^2$)", fontsize=13)
plt.xlabel(f"Thành phần chính 1 - PC1 ($\\lambda_1 = {eigenvalues[0]:.2f}$)", fontsize=11)
plt.ylabel(f"Thành phần chính 2 - PC2 ($\\lambda_2 = {eigenvalues[1]:.2f}$)", fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig("bai7_pca_star_husband_colored.png", dpi=200)
plt.show()
