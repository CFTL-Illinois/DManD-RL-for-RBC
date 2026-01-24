import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import TD3
import torch.nn as nn
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CallbackList
from env_node_rom import NodeROMEnv
from node_rom_model import load_models
from stable_baselines3.common.noise import NormalActionNoise


def cosine_lr_schedule(progress):
    base_lr = 2.5e-4
    return base_lr * 0.5 * (1 + math.cos(math.pi * (1 - progress)))

dh = 88
control_dim = 8
max_steps = 25
total_timesteps = 1000000
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Nx, Ny = 96, 64
u = np.load("full_dataset.npy").reshape(-1, Nx * Ny)
control = np.load("all_controls.npy")
a = np.load('rbc_rl_data/a_pod.npy')

a_mean = np.mean(a, axis=0)
a_std = np.max(np.std(a, axis=0))
a_norm = (a - a_mean) / (a_std + 1e-8)
a_tensor = torch.tensor(a_norm, dtype=torch.float64).to(device)

ae, node_func = load_models("rbc_rl_data/ae_pod_trunc88.pt", "checkpoints_dh_88/model_NODE_full_30000.pt", dh, control_dim)
ae.eval()
node_func.eval()
action_noise = NormalActionNoise(mean=np.zeros(control_dim), sigma=0*np.ones(control_dim))

with torch.no_grad():
    h_all = ae.encoder_net(a_tensor).cpu().numpy()
h_mean = np.mean(h_all, axis=0)
h_std = np.max(np.std(h_all, axis=0))
h_norm = (h_all - h_mean) / h_std
h_tensor = torch.tensor(h_norm, dtype=torch.float64).to(device)

class RewardLoggerCallback(BaseCallback):
    def __init__(self, save_path: str, save_freq: int = 5000, verbose=1):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq
        os.makedirs(save_path, exist_ok=True)
        self.episode_rewards = []

    def _on_step(self) -> bool:
        if self.locals.get("dones") is not None:
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    reward = info.get("episode", {}).get("r", None)
                    if reward is not None:
                        self.episode_rewards.append(reward)

        if self.n_calls % 1000 == 0 and len(self.episode_rewards) > 0:
            np.save(os.path.join(self.save_path, "reward_log.npy"), self.episode_rewards)
            plt.figure()
            plt.plot(np.array(self.episode_rewards))
            plt.xlabel("Episode")
            plt.ylabel("Reward")
            plt.title("Episode Reward Curve")
            plt.savefig(os.path.join(self.save_path, "reward_curve.png"))
            plt.close()

        if self.n_calls % self.save_freq == 0:
            self.model.save(os.path.join(self.save_path, "latest_model"))
            if self.verbose > 0:
                print(f"[✓] Saved latest model at step {self.n_calls}")

        return True

env = NodeROMEnv(ae, node_func, h_tensor, torch.tensor(control), control_dim, max_steps)
check_env(env)
eval_env = NodeROMEnv(ae, node_func, h_tensor, torch.tensor(control), control_dim, max_steps)

reward_logger = RewardLoggerCallback(save_path="./logs/", verbose=1)
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./logs/",
    log_path="./logs/",
    eval_freq=5000,
    deterministic=True,
    render=False,
    verbose=1
)
callback = CallbackList([reward_logger, eval_callback])

model = TD3("MlpPolicy", env,
            learning_rate=cosine_lr_schedule,
            policy_kwargs=dict(
                net_arch=[256, 256, 256, 256, 256, 256, 256, 256],
                activation_fn=nn.ReLU
            ),
            verbose=1,
            action_noise=action_noise,
            buffer_size=1000000,
            learning_starts=1000,
            train_freq=(1, "episode"),
            gradient_steps=10,
            batch_size=64,
            gamma=0.99)

model.learn(total_timesteps=total_timesteps, callback=callback)
model.save("td3_node_rom")
print("TD3 training complete. Best and latest models saved in ./logs/")
