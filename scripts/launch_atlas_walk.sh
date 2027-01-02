#!/usr/bin/env bash
# Atlas ASE from scratch on walking, standing and getting up, all with flat,
# grounded feet and no self-overlap in Isaac Sim: 118 walking and standing clips
# (GMR's retarget_smooth.py, then convert_gmr_pkl_to_proto.py, clear_arm_overlap.py,
# finish_atlas_walk.py) and 50 get-ups (clear_getup_overlap.py) at 4.3% of samples,
# the share get-ups had in v17.
#
# Training setup copied from atlas_v17_physx, the from-scratch run that worked:
# - Get-up: 10% of episodes start from a settled fallen pose, with 90 steps in
#   which nothing can end the episode. No tip-over limit.
# - gamma 0.95, style reward weight 1.0, entropy 0.01, self-collision on. The
#   current defaults are 0.99, 0.5, 0.005 and off.
# - Varied foot grip and slight motor noise; no pushes, no added weight.
#
#   [GPU=1] scripts/launch_atlas_walk.sh [experiment-name] [extra train_agent args...]
#
# RESUME=1 continues that run from its last checkpoint with its saved settings.
# Runs in the background until stopped; log in results/<name>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:-atlas_v20_walk_getup}; shift || true
CORPUS=${CORPUS:-data/atlas_v20_walk_getup.pt}
[ -f "$CORPUS" ] || { echo "missing $CORPUS"; exit 1; }
if [ -e "results/$NAME" ] && [ -z "${RESUME:-}" ]; then
  echo "results/$NAME exists; pick another name, or RESUME=1 to continue it"; exit 1
fi
source scripts/isaaclab_env.sh
# Default: the card that is not driving the display.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${GPU:-$(nvidia-smi --query-gpu=index,display_active --format=csv,noheader | awk -F', ' '$2=="Disabled"{print $1; exit}')}
[ -n "$GPU" ] || { echo "no display-free GPU; set GPU=<index>"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup python protomotions/train_agent.py \
  --robot-name atlas --simulator isaaclab --headless \
  --motion-file "$CORPUS" \
  --experiment-path "${EXPERIMENT:-examples/experiments/ase/mlp_template_tuned.py}" \
  --num-envs "${NUM_ENVS:-4096}" --batch-size "${BATCH:-8192}" \
  --training-max-steps "${MAX_STEPS:-10000000000000}" \
  --experiment-name "$NAME" \
  --sim-dr \
  --disc-term-threshold 0.02 --disc-term-decay-epochs 500 \
  "$@" \
  --overrides env.fall_init_prob=0.1 env.recovery_steps=90 agent.gamma=0.95 \
  agent.entropy_coef=0.01 agent.amp_parameters.discriminator_reward_w=1.0 \
  robot.asset.self_collisions=True \
  >> "results/$NAME.log" 2>&1 < /dev/null &
echo "started pid $! on GPU $GPU, log results/$NAME.log"
