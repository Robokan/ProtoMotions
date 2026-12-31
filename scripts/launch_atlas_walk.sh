#!/usr/bin/env bash
# Atlas ASE from scratch on walking and standing only: 118 clips with flat,
# grounded feet and no self-overlap in Isaac Sim (GMR's retarget_smooth.py, then
# convert_gmr_pkl_to_proto.py, clear_arm_overlap.py, finish_atlas_walk.py).
#
# No get-up: episodes never start fallen, and tipping past 60 degrees ends the
# episode (the clips stay under 40). The robot is shoved and its chest weight
# varies, so it learns to recover its balance.
#
#   [GPU=1] scripts/launch_atlas_walk.sh [experiment-name] [extra train_agent args...]
#
# RESUME=1 continues that run from its last checkpoint with its saved settings.
# Runs in the background until stopped; log in results/<name>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:-atlas_v19_walk}; shift || true
CORPUS=${CORPUS:-data/atlas_v19_walk.pt}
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
  --sim-dr --push-velocity 0.5 --payload-body Chest --payload-mass-range 19 30 \
  --disc-term-threshold 0.02 --disc-term-decay-epochs 500 \
  --roll-term-deg 60 "$@" \
  >> "results/$NAME.log" 2>&1 < /dev/null &
echo "started pid $! on GPU $GPU, log results/$NAME.log"
