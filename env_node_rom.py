import gymnasium as gym
from gymnasium import spaces
import torch
import numpy as np
from torchdiffeq import odeint
import matplotlib.pyplot as plt

class NodeROMEnv(gym.Env):
    def __init__(self, ae, func, h_all, u_all, control_dim, max_steps=100, action_noise=None):
        super(NodeROMEnv, self).__init__()
        torch.set_num_threads(1)
        self.current_step = 0
        self.ae = ae
        self.func = func
        self.h_all = h_all
        self.u_all = u_all
        self.control_dim = control_dim
        self.dh = h_all.shape[1]
        self.max_steps = max_steps
        self.action_noise = action_noise
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dt = 0.1
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.dh,), dtype=np.float32)
        half = control_dim // 2
        low = np.array([-0.75] * half + [0.25] * (control_dim - half), dtype=np.float32)
        high = np.array([0.75] * half + [1.75] * (control_dim - half), dtype=np.float32)
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.Nx = 96
        self.Ny = 64
        self.dx = np.pi / self.Nx
        self.y = np.load('grid_z.npy')

        self.a_std = np.load('rbc_rl_data/a_std.npy')
        self.a_mean = np.load('rbc_rl_data/a_mean.npy')
        self.h_std = np.load('rbc_rl_data/h_std.npy')
        self.h_mean = np.load('rbc_rl_data/h_mean.npy')
        self.mean_field = np.load('rbc_rl_data/mean_pod.npy')
        self.modes = np.load("rbc_rl_data/modes_pod.npy")[:, :618]


        self.n_IC = 200               
        self.segment_len = 400       

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.step_count = 0

        ic_index = np.random.randint(0, self.n_IC)
        self.index = ic_index * self.segment_len

        self.h = self.h_all[self.index].clone().to(self.device)
        self.u_true = self.u_all[self.index].clone().to(self.device)

        self.prev_Nu = None  
        obs = self.h.cpu().numpy().astype(np.float32)
        return obs, {}

    def compute_volume_Nu(self, uy, T, Ra=1e6):
        Ra_sqrt = np.sqrt(Ra)
        dz = self.y[1] - self.y[0]

        dTdy = np.zeros_like(T)
        dTdy[:, 1:-1] = (T[:, 2:] - T[:, :-2]) / (2 * dz)
        dTdy[:, 0] = (T[:, 1] - T[:, 0]) / dz
        dTdy[:, -1] = (T[:, -1] - T[:, -2]) / dz

        uyT_avg = (uy * T)[0, :]
        gradT_avg = dTdy[0, :]

        Nu_vol = np.mean(Ra_sqrt * uyT_avg - gradT_avg)
        return Nu_vol

    def decode_to_fields(self, a_pred):
        a_pred_np = a_pred.detach().cpu().numpy()
        a_pred_np = a_pred_np * self.a_std + self.a_mean
        field_flat = self.modes @ a_pred_np + self.mean_field

        total = self.Nx * self.Ny
        ux = field_flat[:total].reshape(self.Ny, self.Nx).T
        uy = field_flat[total:2*total].reshape(self.Ny, self.Nx).T
        T  = field_flat[2*total:].reshape(self.Ny, self.Nx).T

        return ux, uy, T

    def step(self, action):
        action = torch.tensor(action, dtype=torch.float64, device=self.device)

        t = torch.tensor([0.0, self.dt], dtype=torch.float64).to(self.device)
        h_input = self.h.unsqueeze(0)
        a_input = action.unsqueeze(0)

        h_next, _ = odeint(self.func, (h_input, a_input), t, rtol=1e-6, atol=1e-8)
        self.h = h_next[1, 0]
        self.h_denorm = torch.tensor(self.h.detach().cpu().numpy() * self.h_std + self.h_mean, device=self.device)

        with torch.no_grad():
            a_pred = self.ae.decoder_net(self.h_denorm).squeeze()

        self.index += 1
        self.step_count += 1
        self.current_step += 1
        done = self.index >= len(self.h_all) - 1 or self.step_count >= self.max_steps
        self.u_true = self.u_all[self.index].clone().to(self.device)

        _, uy, T = self.decode_to_fields(a_pred)
        Nu_now = self.compute_volume_Nu(uy, T, Ra=1e6)
        half = action.shape[0] // 2
        action_penalty = (
            torch.sum(torch.abs(action[:half] - 0)) +
            torch.sum(torch.abs(action[half:] - 1))
        ).item()


        if self.prev_Nu is None:
            reward = 0.0  
        else:
            reward = - Nu_now - 2.5*action_penalty**2

        print(f"Step {self.step_count}, Nu_t = {Nu_now:.4f}, action = {action_penalty:.4f}, Reward = {reward:.4f}")
        print(action)
        self.prev_Nu = Nu_now

        obs = self.h.detach().cpu().numpy().astype(np.float32)
        return obs, reward, done, False, {}
