import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

torch.manual_seed(0)
np.random.seed(0)

class Autoencoder(nn.Module):
    def __init__(self, trunc, a_dim):
        super().__init__()
        self.encoder_net = nn.Sequential(
            nn.Linear(a_dim, 800), nn.GELU(),
            nn.Linear(800, 800), nn.GELU(),
            nn.Linear(800, 800), nn.GELU(),
            nn.Linear(800, trunc),
        )
        self.decoder_net = nn.Sequential(
            nn.Linear(trunc, 800), nn.GELU(),
            nn.Linear(800, 800), nn.GELU(),
            nn.Linear(800, 800), nn.GELU(),
            nn.Linear(800, a_dim),
        )

    def forward(self, x):
        h = self.encoder_net(x)
        a_hat = self.decoder_net(h)
        return a_hat, h

def train_model(a_train, a_test, trunc, model_path, fig_path,
                batch_size=256, patience=100, iters=500, lr=1e-3):
    a_dim = a_train.shape[1]
    model = Autoencoder(trunc, a_dim).double().to(device)

    train_tensor = torch.tensor(a_train, dtype=torch.float64)
    test_tensor  = torch.tensor(a_test,  dtype=torch.float64).to(device)
    train_loader = DataLoader(train_tensor, batch_size=batch_size, shuffle=True)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, iters // 4), gamma=0.5)

    train_loss_history, val_loss_history = [], []
    best_loss = float('inf'); best_state = None
    patience_counter = 0

    for itr in range(1, iters + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred_a, _ = model(batch)
            loss = torch.mean((pred_a - batch) ** 2)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        with torch.no_grad():
            val_pred, _ = model(test_tensor)
            val_loss = torch.mean((val_pred - test_tensor) ** 2).item()

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)
        scheduler.step()

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if itr % 10 == 0:
            print(f'[trunc={trunc:3d}] Iter {itr:04d} | Train {train_loss:.3e} | Val {val_loss:.3e}')
            plt.figure(figsize=(7,4))
            plt.semilogy(train_loss_history, label='Train')
            plt.semilogy(val_loss_history, label='Validation')
            plt.legend(); plt.grid(True, alpha=0.3)
            plt.xlabel('Iteration'); plt.ylabel('MSE')
            os.makedirs(os.path.dirname(fig_path), exist_ok=True)
            plt.savefig(fig_path, dpi=150); plt.close()

        if patience_counter >= patience:
            print(f"[trunc={trunc}] Early stopping at iter {itr}. Best val={best_loss:.3e}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(model.state_dict(), model_path)
    return model, best_loss

def evaluate_on_test(model, a_test_norm, a_mean, a_std):
    model.eval()
    with torch.no_grad():
        A = torch.tensor(a_test_norm, dtype=torch.float64, device=device)
        A_hat, _ = model(A)
        mse_norm = torch.mean((A_hat - A) ** 2).item()

        A_den   = A.cpu().numpy() * (a_std + 1e-8) + a_mean
        Ahat_den= A_hat.cpu().numpy() * (a_std + 1e-8) + a_mean

        num = np.linalg.norm(A_den - Ahat_den, axis=1)
        den = np.linalg.norm(A_den,           axis=1) + 1e-12
        rel_l2_each = num / den
        rel_l2_denorm = float(np.mean(rel_l2_each))

    return mse_norm, rel_l2_denorm

def load_pod_data():
    a = np.load("rbc_rl_data/a_pod.npy")             
    r = a.shape[1]
    a_mean = np.mean(a, axis=0)
    a_std  = np.max(np.std(a, axis=0))
    np.save("rbc_rl_data/a_mean.npy", a_mean)
    np.save("rbc_rl_data/a_std.npy",  a_std)
    Phi = np.load("rbc_rl_data/modes_pod.npy")[:, :r] 

    a_norm = (a - a_mean) / (a_std + 1e-8)
    np.random.shuffle(a_norm)
    split = int(len(a_norm) * 0.8)
    a_train, a_test = a_norm[:split], a_norm[split:]
    print("Data shapes:", a.shape, Phi.shape)
    return a_train, a_test, a_mean, a_std, Phi

if __name__ == '__main__':
    print("\n=== Training Autoencoders for multiple latent dimensions ===")
    a_train, a_test, a_mean, a_std, Phi = load_pod_data()

    #trunc_list = [16, 24, 32, 40, 48, 56, 64, 72]
    trunc_list = [16, 40, 88]

    mse_list = []
    rel_list = []

    for trunc in trunc_list:
        model_path = f'rbc_rl_data/ae_pod_trunc{trunc}.pt'
        fig_path   = f'rbc_rl_data/ae_pod_loss_trunc{trunc}.png'

        model, best_val = train_model(
            a_train=a_train, a_test=a_test,
            trunc=trunc, model_path=model_path, fig_path=fig_path,
            batch_size=128, patience=100, iters=500, lr=1e-3
        )

        mse_norm, rel_l2_denorm = evaluate_on_test(model, a_test, a_mean, a_std)
        mse_list.append(mse_norm)
        rel_list.append(rel_l2_denorm)
        print(f"[trunc={trunc}] Test MSE (norm) = {mse_norm:.3e} | Rel L2 (denorm) = {rel_l2_denorm:.3e}")

    results = {
        "trunc_list": np.array(trunc_list, dtype=int),
        "mse_norm":   np.array(mse_list, dtype=float),
        "rel_l2_denorm": np.array(rel_list, dtype=float),
    }
    os.makedirs("rbc_rl_data", exist_ok=True)
    out_npy = "rbc_rl_data/ae_test_errors.npy"
    np.save(out_npy, results)
    print(f"Saved test errors for all trunc to {out_npy}")
