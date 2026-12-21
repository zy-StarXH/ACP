"""CPU-only check of Stage 1 configuration. Does not build a simulation."""
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES="", HOME=str(root/"tmp/home"),
                  ACP_DATASET=str(root/"datasets/raw/unitree_g1_parkour_94201b8e"))
from instinct_mj.scripts.acp.eval_tracker import load_env_cfg, load_instinct_rl_cfg

task = "Instinct-ACP-Track-G1-v1"
cfg = load_env_cfg(task)
agent_cfg = load_instinct_rl_cfg(task)
agent = agent_cfg.to_dict()
keys = """seed max_iterations lr pi_lr_scale warmup_steps wm_only_iters buffer_steps
replay_ratio wm_batch wm_batches wm_window horizon pi_batch policy_updates_per_iter
critic_hidden critic_epochs critic_minibatches gamma lam save_interval log_interval
num_steps_per_env compile compile_policy cuda_graph_wm cuda_graph_policy skip_env_critic_obs""".split()
def active():
    return sorted(k for k,v in cfg.terminations.items() if v is not None)

before = active()
# Match the paper branch of eval_tracker.main before instantiating the env.
cfg.disable_randomization()
for actuator in cfg.scene.entities["robot"].articulation.actuators:
    actuator.delay_max_lag = 0
cfg.events["reset_robot"].params["randomize_velocity_range"] = {}
data = dict(task=task, envs=cfg.scene.num_envs, rows=cfg.scene.terrain.terrain_generator.num_rows,
            step=cfg.sim.mujoco.timestep, decimation=cfg.decimation, episode_s=cfg.episode_length_s,
            absent_in_dict=[k for k in keys if k not in agent],
            agent={key:getattr(agent_cfg,key) for key in keys}, terminations=before, paper_terminations=active())
print(json.dumps(data, indent=2))
(root/"artifacts/phase0_supplement/defaults.json").write_text(json.dumps(data,indent=2)+"\n")
