import numpy as np
import matplotlib.pyplot as plt
import os

data_path = "full_dataset.npy"
output_dir = "rbc_rl_data"
os.makedirs(output_dir, exist_ok=True)

U_all = np.load(data_path)  # shape: (T, D)
Nx = 96
Ny = 64

U_train = U_all[:80000:10]
U_test = U_all[-3000:]

modes_path = f"{output_dir}/modes_pod.npy"
eigvals_path = f"{output_dir}/eigvals_pod.npy"
mean_path = f"{output_dir}/mean_pod.npy"
   
if os.path.exists(modes_path) and os.path.exists(mean_path) and os.path.exists(eigvals_path):
    print("📂 Loading saved POD modes, eigenvalues, and mean...")
    modes = np.load(modes_path)
    eigvals = np.load(eigvals_path)
    mean = np.load(mean_path).reshape(1, -1)
else:
    print("📦 Performing fast snapshot POD on training set...")
    X = U_train
    mean = X.mean(axis=0, keepdims=True)
    X_fluct = (X - mean).T

    C = (X_fluct.T @ X_fluct) / (X.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(C)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    modes = X_fluct @ eigvecs
    modes /= np.linalg.norm(modes, axis=0)

    np.save(modes_path, modes)
    np.save(eigvals_path, eigvals)
    np.save(mean_path, mean.ravel())
    print("Saved full POD modes, eigenvalues, and mean.")

plt.figure()
plt.plot(eigvals)
plt.xlabel("Mode Index")
plt.ylabel("Eigenvalue")
plt.title("Eigenvalue Spectrum")
plt.tight_layout()
plt.savefig(f"{output_dir}/eigvals_spectrum.png", dpi=300)

total_e = np.sum(eigvals)
cumulative_e = np.cumsum(eigvals)
r = np.searchsorted(cumulative_e / total_e, 0.9995) + 1
print(f"Truncating to r = {r} modes (≥99.95% energy)")
modes_r = modes[:, :r]

del U_train
X_test = U_test
X_test_fluct = (X_test - mean).T
a_test = modes_r.T @ X_test_fluct
X_test_recon = modes_r @ a_test + mean.T
X_test = X_test.T

X_all = U_all[:]
X_all_fluct = (X_all - mean).T
a_all = modes_r.T @ X_all_fluct
np.save(f"{output_dir}/a_pod.npy", a_all.T)
