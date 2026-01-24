import os
import sys
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchdiffeq import odeint
import argparse
import time

parser = argparse.ArgumentParser('ODE demo')
parser.add_argument('--data_size', type=int, default=100)
parser.add_argument('--step', type=float, default=1)
parser.add_argument('--batch_time', type=int, default=1)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--method', type=str, choices=['dopri5', 'adams'], default='dopri5')
parser.add_argument('--niters', type=int, default=50000)
parser.add_argument('--gpu', type=int, default=0)
args = parser.parse_args()

args.batch_time += 1
device = torch.device('cuda:' + str(args.gpu) if torch.cuda.is_available() else 'cpu')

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

class ODEFunc(nn.Module):
    def __init__(self, trunc, control_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(trunc + control_dim, 600), nn.GELU(),
            nn.Linear(600, 600), nn.GELU(),
            nn.Linear(600, 600), nn.GELU(),
            nn.Linear(600, trunc),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, t, y):
        h, control = y
        x = torch.cat([h, control], dim=-1)
        return self.net(x), torch.zeros_like(control)

def get_batch(t, true_y, control, segment_len=400):
    num_ic = true_y.shape[0] // segment_len
    latent_dim = true_y.shape[1]
    control_dim = control.shape[1]

    # 随机选 batch_size 个 IC
    ic_indices = np.random.choice(num_ic, size=args.batch_size, replace=True)

    # 在每个 IC 内部选择一个起始点
    start_indices = np.random.randint(
        0, segment_len - args.batch_time,
        size=args.batch_size
    )

    batch_y = []
    batch_c = []
    for i in range(args.batch_size):
        ic = ic_indices[i]
        start = start_indices[i]
        global_start = ic * segment_len + start
        segment_y = true_y[global_start : global_start + args.batch_time]
        segment_c = control[global_start : global_start + args.batch_time]
        batch_y.append(segment_y)
        batch_c.append(segment_c)

    batch_y = torch.stack(batch_y, dim=1) 
    batch_c = torch.stack(batch_c, dim=1)  
    batch_y0 = batch_y[0]
    batch_c0 = batch_c[0]
    batch_t = t[:args.batch_time]

    return batch_y0.to(device), batch_c0.to(device), batch_t.to(device), batch_y.to(device), batch_c.to(device)

if __name__ == '__main__':
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("test_predictions", exist_ok=True)

    a_pod = np.load("rbc_rl_data/a_pod.npy")
    control = np.load('all_controls.npy') 
    a_mean = np.mean(a_pod, axis=0)
    a_std = np.max(np.std(a_pod, axis=0))
    a_norm = (a_pod - a_mean) / (a_std + 1e-8)

    M = a_norm.shape[0]
    frac = 0.8
    train_size = int(M * frac)

    dh = 88
    ae = Autoencoder(dh, a_norm.shape[1]).double().to(device)
    ae.load_state_dict(torch.load("rbc_rl_data/ae_pod_trunc88.pt", map_location=device))
    ae.eval()

    with torch.no_grad():
        a_tensor = torch.tensor(a_norm, dtype=torch.float64).to(device)
        h_all = ae.encoder_net(a_tensor).cpu().numpy()

    h_mean = np.mean(h_all, axis=0)
    h_std = np.max(np.std(h_all, axis=0))
    h_norm = (h_all - h_mean) / h_std
    np.save('rbc_rl_data/h_mean.npy',h_mean)
    np.save('rbc_rl_data/h_std.npy',h_std)

    h_train = torch.tensor(h_norm[:train_size], dtype=torch.float64)
    h_test = torch.tensor(h_norm[train_size:], dtype=torch.float64)
    control_tensor = torch.tensor(control[:train_size], dtype=torch.float64)

    true_y = h_train.unsqueeze(1)
    control_y = control_tensor.unsqueeze(1)
    t = torch.arange(train_size, dtype=torch.float64) * 0.5
    args.data_size = train_size

    func = ODEFunc(dh, control.shape[1]).double().to(device)
    optimizer = optim.Adam(func.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.niters)
    err_total = []

    for itr in range(1, args.niters + 1):
        optimizer.zero_grad()
        batch_y0, batch_c0, batch_t, batch_y, batch_c = get_batch(t, true_y, control_y)
        pred_y, _ = odeint(func, (batch_y0, batch_c0), batch_t, rtol=1e-6, atol=1e-8, method=args.method)
        loss = torch.mean((pred_y - batch_y) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()
        err_total.append(loss.item())

        if itr % 100 == 0:
            print(f"Iter {itr}, Loss {loss.item():.6f}")
            with torch.no_grad():
                plt.figure(figsize=(12, 8))
                plt.semilogy(err_total, label='Loss')
                plt.xlabel('Iteration')
                plt.ylabel('Loss')
                plt.title(f'Training Loss')
                plt.grid(True)
                plt.legend()
                plt.savefig(f'test_predictions/loss.png', dpi=150, bbox_inches='tight')
                plt.close()

            with torch.no_grad():
                func.eval()
                ae.eval()

                steps_ahead = 25  # predict 50 steps ahead
                h_init = h_test[0:1].to(device)  # shape (1, latent_dim)
                control_seq = torch.tensor(control[train_size:train_size+steps_ahead], dtype=torch.float64).to(device)

                pred_h_list = [h_init]  
                h = h_init

                for j in range(steps_ahead):
                    c = control_seq[j].unsqueeze(0)  
                    t_span = torch.tensor([0.0, 0.5], dtype=torch.float64).to(device)
                    y0 = torch.cat([h, c], dim=-1)
                    y_pred, _ = odeint(func, (h, c), t_span, rtol=1e-6, atol=1e-8, method=args.method)
                    h = y_pred[1]  # (1, latent_dim)
                    pred_h_list.append(h)

                pred_h_all = torch.cat(pred_h_list[1:], dim=0)  # shape: (50, latent_dim)
                true_h_all = h_test[1:steps_ahead+1].to(device)

                rel_errors = torch.norm(pred_h_all - true_h_all, dim=1) / (torch.norm(true_h_all, dim=1) + 1e-8)
                print(f"Average relative error over {steps_ahead} rollout steps: {rel_errors.mean().item():.4e}")

                for i in range(min(10, steps_ahead)):
                    plt.figure(figsize=(8, 4))
                    plt.plot(true_h_all[i].cpu(), 'k-', label='True h')
                    plt.plot(pred_h_all[i].cpu(), 'r--', label='Predicted h')
                    plt.xlabel('Latent index')
                    plt.ylabel('Value')
                    plt.title(f'Timestep {i+1} | Relative Error = {rel_errors[i].item():.4e}')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(f'test_predictions/rollout_compare_{i}.png', dpi=150)
                    plt.close()

                    torch.save(func.state_dict(), f'checkpoints/model_NODE_full_{itr}.pt')