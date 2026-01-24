import os
import argparse
import logging
import numpy as np
import torch
import dedalus.public as d3
from stable_baselines3 import TD3

from Autoencoder import Autoencoder


# -------------------- CLI --------------------
ap = argparse.ArgumentParser()
ap.add_argument("--mode", type=str, default="no_perturb",
                choices=["no_perturb", "rl_control", "random_perturb"])
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--stop_time", type=float, default=525.0)
ap.add_argument("--save_dt", type=float, default=0.5)
ap.add_argument("--ctrl_dt", type=float, default=0.5)
ap.add_argument("--nx", type=int, default=96)
ap.add_argument("--nz", type=int, default=64)
ap.add_argument("--lx", type=float, default=np.pi)
ap.add_argument("--lz", type=float, default=1.0)
ap.add_argument("--ra", type=float, default=1e6)
ap.add_argument("--pr", type=float, default=1.0)
ap.add_argument("--segments", type=int, default=4)
ap.add_argument("--eps", type=float, default=0.75)        
ap.add_argument("--max_dt", type=float, default=0.05)    

ap.add_argument("--meas_noise_std", type=float, default=0.0,
                help="Gaussian measurement noise std (absolute). 0 disables.")
ap.add_argument("--meas_noise_rel", type=float, default=0.01,
                help="Gaussian measurement noise std as fraction of RMS of each field. 0 disables.")

args = ap.parse_args()

mode = args.mode
seed_ic = int(args.seed)
run_id = f"{mode}_s{seed_ic:02d}"

os.makedirs(f"snapshots/{run_id}", exist_ok=True)
os.makedirs(f"controls/{run_id}", exist_ok=True)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
logger.info(f"Run: {run_id}  |  mode={mode}")

Lx, Lz = args.lx, args.lz
Nx, Nz = args.nx, args.nz
Rayleigh, Prandtl = float(args.ra), float(args.pr)
dealias = 3/2
dtype = np.float64

coords = d3.CartesianCoordinates('x', 'z')
dist   = d3.Distributor(coords, dtype=dtype)
xbasis = d3.RealFourier(coords['x'], size=Nx, bounds=(0, Lx), dealias=dealias)
zbasis = d3.ChebyshevT(coords['z'], size=Nz, bounds=(0, Lz), dealias=dealias)

p = dist.Field(name='p', bases=(xbasis, zbasis))
b = dist.Field(name='b', bases=(xbasis, zbasis))
u = dist.VectorField(coords, name='u', bases=(xbasis, zbasis))

tau_p  = dist.Field(name='tau_p')
tau_b1 = dist.Field(name='tau_b1', bases=xbasis)
tau_b2 = dist.Field(name='tau_b2', bases=xbasis)
tau_u1 = dist.VectorField(coords, name='tau_u1', bases=xbasis)
tau_u2 = dist.VectorField(coords, name='tau_u2', bases=xbasis)

bc_b0 = dist.Field(name='bc_b0', bases=xbasis)   
bc_b1 = dist.Field(name='bc_b1', bases=xbasis)  

kappa = (Rayleigh * Prandtl)**(-0.5)
nu    = (Rayleigh / Prandtl)**(-0.5)

x, z = dist.local_grids(xbasis, zbasis)
ex, ez = coords.unit_vector_fields(dist)

lift   = lambda A: d3.Lift(A, zbasis.derivative_basis(1), -1)
grad_u = d3.grad(u) + ez * lift(tau_u1)
grad_b = d3.grad(b) + ez * lift(tau_b1)

problem = d3.IVP([p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2], namespace=locals())
problem.add_equation("trace(grad_u) + tau_p = 0")
problem.add_equation("dt(b) - kappa*div(grad_b) + lift(tau_b2) = - u@grad(b)")
problem.add_equation("dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift(tau_u2) = - u@grad(u)")
problem.add_equation("b(z=0) = bc_b0")
problem.add_equation("dot(u, ex)(z=0) = 0")
problem.add_equation("dot(u, ez)(z=0) = 0")
problem.add_equation("b(z=Lz) = bc_b1")
problem.add_equation("dot(u, ex)(z=Lz) = 0")
problem.add_equation("dot(u, ez)(z=Lz) = 0")
problem.add_equation("integ(p) = 0")

solver = problem.build_solver(d3.RK222)
solver.stop_sim_time = float(args.stop_time)

rng = np.random.default_rng(seed_ic)

meas_rng = np.random.default_rng(seed_ic + 12345)

b.fill_random('g', seed=seed_ic, distribution='normal', scale=5e-2)
b['g'] *= z * (Lz - z)
b['g'] += Lz - z
u['g']  = 0.0
p['g']  = 0.0

# snapshots
snapshots = solver.evaluator.add_file_handler(f'snapshots/{run_id}', max_writes=20000)
snapshots.add_task(b, name='buoyancy')
snapshots.add_task(p, name='pressure')
snapshots.add_task(u, name='velocity')
snapshots.add_task(bc_b0, name='bc_b0')
snapshots.add_task(bc_b1, name='bc_b1')

vT = u @ ez * b
conv_flux = d3.Integrate(d3.Integrate(vT, coords['x']), coords['z']) / (Lx * Lz)
dTdz = d3.Differentiate(b, coords['z'])
cond_flux = d3.Integrate(d3.Integrate(dTdz, coords['x']), coords['z']) / (Lx * Lz)
Nu_inst = np.sqrt(Rayleigh) * conv_flux - cond_flux
snapshots.add_task(Nu_inst, name='Nu_inst')

Ek_inst = 0.5 * d3.Integrate(d3.Integrate(u@u, coords['x']), coords['z']) / (Lx * Lz)
snapshots.add_task(Ek_inst, name='Ek_inst')

CFL = d3.CFL(
    solver, initial_dt=args.max_dt, cadence=10, safety=0.5,
    threshold=0.05, max_change=1.0, min_change=0.5, max_dt=args.max_dt
)
CFL.add_velocity(u)

flow = d3.GlobalFlowProperty(solver, cadence=10)
flow.add_property(np.sqrt(u@u)/nu, name='Re')
flow.add_property(Nu_inst,          name='Nu_inst')

n_segments        = int(args.segments)
x_vals            = x[:, 0]
segment_edges     = np.linspace(0, Lx, n_segments + 1)
control_update_dt = float(args.ctrl_dt)
save_dt           = float(args.save_dt)

control_start_time = 25.0

next_save_time = save_dt
next_control_time = control_start_time if mode in ("rl_control", "random_perturb") else np.inf

current_bc_values = np.zeros(2 * n_segments)

def apply_piecewise_bc(values):
    top_vals = values[:n_segments]
    bot_vals = values[n_segments:]

    prof_top = np.zeros_like(x_vals)
    prof_bot = np.zeros_like(x_vals)

    for i in range(n_segments):
        x0, x1 = segment_edges[i], segment_edges[i+1]
        m = (x_vals >= x0) & (x_vals < x1)
        prof_top[m] = top_vals[i]
        prof_bot[m] = bot_vals[i]

    bc_b1['g'] = prof_top[:, None]   # top
    bc_b0['g'] = prof_bot[:, None]   # bottom

def add_meas_noise(arr, abs_std=0.0, rel_std=0.0):
    if abs_std <= 0.0 and rel_std <= 0.0:
        return arr

    rms = np.sqrt(np.mean(arr**2)) + 1e-12
    sigma = float(abs_std) + float(rel_std) * rms
    return arr + meas_rng.normal(loc=0.0, scale=sigma, size=arr.shape)

if mode == "rl_control":
    logger.info("Loading RL components ...")
    rl_model = TD3.load("logs/best_model-2.zip")
    mean_snap = np.load("rbc_rl_data/mean_pod.npy")
    pod_modes = np.load("rbc_rl_data/modes_pod.npy")[:, :618]
    a_mean    = np.load("rbc_rl_data/a_mean.npy")
    a_std     = np.load("rbc_rl_data/a_std.npy")
    h_mean    = np.load("rbc_rl_data/h_mean.npy")
    h_std     = np.load("rbc_rl_data/h_std.npy")
    ae        = Autoencoder(trunc=88, a_dim=618)
    ae.load_state_dict(torch.load("rbc_rl_data/ae_pod_trunc88.pt", map_location="cpu"))
    ae.eval()
    logger.info("RL components loaded.")

def choose_action(solver_time):
    if mode == "random_perturb":
        eps = float(args.eps)
        vals = np.zeros(2 * n_segments)
        vals[:n_segments] = np.random.uniform(0.0 - eps, 0.0 + eps,  size=n_segments)  # top
        vals[n_segments:] = np.random.uniform(1.0 - eps, 1.0 + eps,  size=n_segments)  # bottom
        return vals

    if mode == "rl_control":
        u.change_scales(1); b.change_scales(1)
        ux = (u @ ex).evaluate(); uz = (u @ ez).evaluate()
        ux.change_scales(1); uz.change_scales(1)
        uxg = ux['g']; uzg = uz['g']; Tg = b.evaluate()['g']

        abs_std = float(args.meas_noise_std)
        rel_std = float(args.meas_noise_rel)
        uxg = add_meas_noise(uxg, abs_std=abs_std, rel_std=rel_std)
        uzg = add_meas_noise(uzg, abs_std=abs_std, rel_std=rel_std)
        Tg  = add_meas_noise(Tg,  abs_std=abs_std, rel_std=rel_std)

        snapshot = np.concatenate([uxg.flatten(order='F'),
                                   uzg.flatten(order='F'),
                                   Tg.flatten(order='F')])
        a = pod_modes.T @ (snapshot - mean_snap)
        a_norm = (a - a_mean) / (a_std + 1e-12)
        h = ae.encoder_net(torch.tensor(a_norm, dtype=torch.float32)
                           .unsqueeze(0)).squeeze(0).detach().numpy()
        h_norm = (h - h_mean) / (h_std + 1e-12)
        action = rl_model.predict(h_norm.astype(np.float32), deterministic=True)[0]
        return action[:2 * n_segments]

    raise RuntimeError("choose_action() should not be called for no_perturb")

if mode == "no_perturb":
    base_vals = np.zeros(2 * n_segments)
    base_vals[:n_segments] = 0.0  # top
    base_vals[n_segments:] = 1.0  # bottom
    apply_piecewise_bc(base_vals)
else:
    base_vals = np.zeros(2 * n_segments)
    base_vals[:n_segments] = 0.0
    base_vals[n_segments:] = 1.0
    apply_piecewise_bc(base_vals)

control_buf, time_buf = [], []
chunk_size = 1000
chunk_idx  = 0

save_dt        = float(args.save_dt)
next_save_time = save_dt

logger.info("Starting main loop ...")
try:
    while solver.proceed:
        if mode in ("rl_control", "random_perturb"):
            if solver.sim_time >= next_control_time:
                current_bc_values = choose_action(solver.sim_time)
                apply_piecewise_bc(current_bc_values)
                next_control_time += control_update_dt

        if solver.sim_time >= next_save_time:
            solver.evaluator.evaluate_handlers([snapshots], iteration=solver.iteration)

            control_buf.append(current_bc_values.copy())
            time_buf.append(float(solver.sim_time))
            if len(control_buf) >= chunk_size:
                np.save(f"controls/{run_id}/control_{chunk_idx:03d}.npy",
                        {"control": np.array(control_buf), "time": np.array(time_buf)},
                        allow_pickle=True)
                chunk_idx += 1
                control_buf.clear(); time_buf.clear()

            print(f"[save] t = {next_save_time:.2f}")
            next_save_time += save_dt

        dt = d3.CFL.compute_timestep(CFL)
        solver.step(dt)

        if (solver.iteration - 1) % 20 == 0:
            try:
                Rev = flow.max('Re')
                Nuv = flow.max('Nu_inst')
            except Exception:
                Rev, Nuv = np.nan, np.nan
            logger.info(f"it={solver.iteration:6d}  t={solver.sim_time:8.2f}  dt={dt:7.3e}  Re={Rev:7.2f}  Nu={Nuv:7.3f}")

except Exception:
    logger.exception("Simulation crashed.")
    raise
finally:
    if len(control_buf) > 0:
        np.save(f"controls/{run_id}/control_{chunk_idx:03d}.npy",
                {"control": np.array(control_buf), "time": np.array(time_buf)},
                allow_pickle=True)
    try:
        solver.log_stats()
    except Exception:
        pass
