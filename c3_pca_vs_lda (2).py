import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

# 1. Load dataset and filter digits 0, 1, 2
digits = load_digits()
classes = [0, 1, 2]
mask = np.isin(digits.target, classes)

X = digits.data[mask]
y = digits.target[mask]

# 70% Train / 30% Test split with fixed random seed for reproducibility
rng = np.random.default_rng(42)
idx = rng.permutation(len(X))
split = int(0.7 * len(X))

X_train, y_train = X[idx[:split]], y[idx[:split]]
X_test, y_test = X[idx[split:]], y[idx[split:]]

# 2. Unsupervised Dimension Reduction: PCA (64D -> 2D)
mean_train = np.mean(X_train, axis=0, keepdims=True)
X_train_c = X_train - mean_train
X_test_c = X_test - mean_train

U, S, Vt = np.linalg.svd(X_train_c, full_matrices=False)
var_ratio = (S**2) / np.sum(S**2)

W_pca = Vt[:2].T
Z_pca_train = X_train_c @ W_pca
Z_pca_test = X_test_c @ W_pca

# 3. Supervised Dimension Reduction: PCA (64D -> 30D) + LDA (30D -> 2D)
k = 30
W_pca_30 = Vt[:k].T
X_tr_30 = X_train_c @ W_pca_30
X_te_30 = X_test_c @ W_pca_30

overall_mean = np.mean(X_tr_30, axis=0)
Sw = np.zeros((k, k))
Sb = np.zeros((k, k))

for c in classes:
    Xc = X_tr_30[y_train == c]
    Nc = len(Xc)
    mean_c = np.mean(Xc, axis=0)

    diff_w = Xc - mean_c
    Sw += diff_w.T @ diff_w

    diff_b = (mean_c - overall_mean).reshape(-1, 1)
    Sb += Nc * (diff_b @ diff_b.T)

eigvals, eigvecs = np.linalg.eig(np.linalg.inv(Sw) @ Sb)
top2_idx = np.argsort(eigvals.real)[::-1][:2]
W_lda = eigvecs[:, top2_idx].real
W_lda /= np.linalg.norm(W_lda, axis=0, keepdims=True)

Z_lda_train = X_tr_30 @ W_lda
Z_lda_test = X_te_30 @ W_lda


# 4. Nearest-Mean Classifier Evaluation
def predict_nearest_mean(Z_tr, y_tr, Z_te):
    centroids = {c: np.mean(Z_tr[y_tr == c], axis=0) for c in classes}
    preds = []
    for point in Z_te:
        closest_c = min(
            classes, key=lambda c: np.linalg.norm(point - centroids[c])
        )
        preds.append(closest_c)
    return np.array(preds), centroids


pred_pca, cent_pca = predict_nearest_mean(Z_pca_train, y_train, Z_pca_test)
pred_lda, cent_lda = predict_nearest_mean(Z_lda_train, y_train, Z_lda_test)

acc_pca = np.mean(pred_pca == y_test) * 100
acc_lda = np.mean(pred_lda == y_test) * 100

print(
    f'PCA 2D Test Accuracy: {acc_pca:.2f}%'
    f' ({np.sum(pred_pca == y_test)}/{len(y_test)})'
)
print(
    f'PCA + LDA 2D Test Accuracy: {acc_lda:.2f}%'
    f' ({np.sum(pred_lda == y_test)}/{len(y_test)})'
)

# 5. Visualization
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

plots = [
    (
        axes[0],
        Z_pca_train,
        Z_pca_test,
        cent_pca,
        f'PCA 2D Projection (Test Accuracy: {acc_pca:.2f}%)',
        f'PC1 ({var_ratio[0]*100:.2f}% variance)',
        f'PC2 ({var_ratio[1]*100:.2f}% variance)',
    ),
    (
        axes[1],
        Z_lda_train,
        Z_lda_test,
        cent_lda,
        f'PCA + LDA 2D Projection (Test Accuracy: {acc_lda:.2f}%)',
        'LD1 (First Discriminant Axis)',
        'LD2 (Second Discriminant Axis)',
    ),
]

for ax, Z_tr, Z_te, cents, title, xlabel, ylabel in plots:
    for c, color in zip(classes, colors):
        ax.scatter(
            Z_tr[y_train == c, 0],
            Z_tr[y_train == c, 1],
            c=color,
            alpha=0.25,
            s=30,
            label=f'Digit {c} (Train)',
        )
        ax.scatter(
            Z_te[y_test == c, 0],
            Z_te[y_test == c, 1],
            c=color,
            edgecolors='k',
            linewidths=0.6,
            s=45,
            label=f'Digit {c} (Test)',
        )
        ax.scatter(
            cents[c][0],
            cents[c][1],
            c=color,
            marker='X',
            s=180,
            edgecolors='black',
            linewidths=1.2,
            zorder=5,
        )
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.4)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc='lower center',
    ncol=6,
    frameon=True,
    fontsize=8.5,
    bbox_to_anchor=(0.5, -0.04),
)
plt.tight_layout()
plt.subplots_adjust(bottom=0.18)
plt.savefig('c3_pca_vs_lda.png', bbox_inches='tight')
plt.show()