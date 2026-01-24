import subprocess as sp

N_SEEDS = 5

def run(mode):
    for s in range(1, N_SEEDS + 1):
        cmd = ["python", "RL-multi-IC-sim-obs.py", "--mode", mode, "--seed", str(s)]
        print(">>", " ".join(cmd))
        sp.run(cmd, check=True)

if __name__ == "__main__":
    run("no_perturb")
    run("rl_control")
