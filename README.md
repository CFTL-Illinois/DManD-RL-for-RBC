# DManD-RL for Rayleigh–Bénard Convection (RBC)

This repository contains the implementation of the numerical experiments in our paper **Stabilizing Rayleigh–Bénard convection with reinforcement learning trained on a reduced-order model**, where **data-driven manifold dynamics (DManD)** and **reinforcement learning (RL)** are combined to actively control **Rayleigh–Bénard convection (RBC)**.

The workflow integrates:

* High-fidelity **Dedalus** simulations of RBC
* **POD + Autoencoder** for nonlinear manifold learning
* **Neural ODE (NODE)** for reduced-order latent dynamics
* **TD3 reinforcement learning** for boundary control
  
---

## Problem Setup

We consider **2D Rayleigh–Bénard convection** with:

* Periodic boundary in the horizontal direction
* Dirichlet temperature boundary conditions at top and bottom
* **Segmented wall temperature control** as the actuation

The goal is to **reduce Nusselt number** using **low-dimensional latent dynamics** learned from DNS data to accelerate RL training.

---

## Overall Pipeline

```
DNS (We did not upload DNS data due to the limitation of memory) 
   ↓
POD coefficients a(t)
   ↓
Autoencoder → latent state h(t)
   ↓
Neural ODE (NODE): dh/dt = f(h, u)
   ↓
Gym Environment
   ↓
TD3 Reinforcement Learning
   ↓
Apply the RL policy in DNS
```
---

## 📂 Repository Structure

```
.
├── POD.py                     # POD generation from DNS snapshots
├── Autoencoder.py             # POD → latent manifold training
├── NODE.py                    # Neural ODE for latent dynamics
├── env_node_rom.py             # Gym environment for NODE-ROM
├── train_td3.py                # TD3 training on NODE-ROM
├── RL-multi-IC-sim.py          # Dedalus RBC simulation 
├── RL-multi-IC-run.py          # Batch runs over multiple initial conditions
```
---

## Step-by-Step Usage

### 1. Generate POD data from DNS

```bash
python POD.py
```

Outputs:

* `a_pod.npy`
* `modes_pod.npy`
* `mean_pod.npy`

---

### 2. Train Autoencoder (POD → latent)

```bash
python Autoencoder.py
```

Produces:

* `ae_pod_truncXX.pt`
* latent normalization statistics

---

### 3. Train Neural ODE (latent dynamics)

```bash
python NODE.py
```

This learns:
[
\dot{h} = f_\theta(h, a)
]

P.S. The random action **a** used in training data generation is **required**.

---

### 4. Train RL agent on NODE-ROM

```bash
python train_td3.py
```

* Algorithm: **TD3**
* Environment: `NodeROMEnv`
* Action: segmented wall temperature control
* Observation: latent state `h`

---

### 6. Run controlled RBC simulations (Dedalus)

Batch runs:

```bash
python RL-multi-IC-run.py
```
