#!/usr/bin/env bash
# Helper for provisioning and running JAX K-FAC LLM training on GCP TPU v5e.
#
# Defaults match your project (arcis-481613) where 16 chips of v5e quota are
# approved (both Spot and on-demand).
#
# Usage:
#   bash scripts/tpu_launch.sh enable-api
#   bash scripts/tpu_launch.sh create              # Spot v5litepod-8 (~$3.02/hr)
#   ACCEL=v5litepod-4 bash scripts/tpu_launch.sh create  # Spot 4-chip (~$1.51/hr)
#   bash scripts/tpu_launch.sh setup               # sync repo & install jax[tpu]
#   bash scripts/tpu_launch.sh prep-tinystories    # ~470M BPE tokens (~2 min)
#   bash scripts/tpu_launch.sh prep-fineweb2p5b    # 2.5B BPE tokens (~10 min)
#   bash scripts/tpu_launch.sh train-tiny30m       # Tier-0 proof point (~25 min on v5e-8)
#   bash scripts/tpu_launch.sh train-gpt124m       # Tier-1 base LLM (~1 hr on v5e-8)
#   bash scripts/tpu_launch.sh delete              # tear down VM when done!

set -euo pipefail

PROJECT="${PROJECT:-arcis-481613}"
ZONE="${ZONE:-us-south1-a}"
TPU_NAME="${TPU_NAME:-zgng-v5e}"
ACCEL="${ACCEL:-v5litepod-4}"
RUNTIME="${RUNTIME:-v2-alpha-tpuv5-lite}"
SPOT="${SPOT:-1}"
GCS_DIR="${GCS_DIR:-}"

cmd="${1:-help}"

case "$cmd" in
  enable-api)
    gcloud services enable tpu.googleapis.com --project="$PROJECT"
    ;;

  create)
    extra=()
    if [[ "$SPOT" == "1" ]]; then
      extra+=(--spot)
    fi
    gcloud compute tpus tpu-vm create "$TPU_NAME" \
      --project="$PROJECT" \
      --zone="$ZONE" \
      --accelerator-type="$ACCEL" \
      --version="$RUNTIME" \
      "${extra[@]}"
    ;;

  setup)
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command='mkdir -p ~/zeta-fisher'
    gcloud compute tpus tpu-vm scp --recurse \
      --project="$PROJECT" --zone="$ZONE" \
      pyproject.toml src scripts "$TPU_NAME:~/zeta-fisher/"
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command='
        set -euo pipefail
        cd ~/zeta-fisher
        python3 -m pip install -U pip
        python3 -m pip install "jax[tpu]==0.6.2" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
        python3 -m pip install "scipy>=1.13,<2" "tiktoken>=0.8,<0.15" "regex<2026.12" "datasets>=3,<6" "numpy>=1.26,<2.2"
        python3 -m pip install --no-deps -e .
        python3 -c "import jax; print(jax.devices())"
      '
    ;;

  prep-tinystories)
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command='
        cd ~/zeta-fisher
        python3 -m zgng.jax_fsz.data --dataset tinystories --out_dir data/tinystories
      '
    ;;

  prep-fineweb2p5b)
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command='
        cd ~/zeta-fisher
        python3 -m zgng.jax_fsz.data --dataset fineweb_edu --out_dir data/fineweb_2p5b --max_tokens 2500000000
      '
    ;;

  train-tiny30m)
    gcs_flag=""
    [[ -n "$GCS_DIR" ]] && gcs_flag="--gcs_dir $GCS_DIR/tiny30m"
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command="
        cd ~/zeta-fisher
        python3 -m zgng.jax_fsz.train \
          --preset tiny30m \
          --data_dir data/tinystories \
          --out_dir results/tiny30m_kfac \
          --optimizer kfac_s050 \
          --batch_size 64 --grad_accum 2 --seq_len 512 \
          --steps 7500 --lr 1e-3 --warmup 200 \
          --eig_freq 100 --cov_freq 1 --eig_device device --eig_dtype float32 \
          --log_every 25 --eval_every 500 --ckpt_every 1000 --in_memory_data \
          --resume $gcs_flag
      "
    ;;

  train-gpt124m)
    gcs_flag=""
    [[ -n "$GCS_DIR" ]] && gcs_flag="--gcs_dir $GCS_DIR/gpt124m"
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command="
        cd ~/zeta-fisher
        python3 -m zgng.jax_fsz.train \
          --preset gpt124m \
          --data_dir data/fineweb_2p5b \
          --out_dir results/gpt124m_kfac \
          --optimizer kfac_s050 \
          --batch_size 32 --grad_accum 4 --seq_len 1024 \
          --steps 19100 --lr 6e-4 --warmup 300 \
          --eig_freq 100 --cov_freq 1 --eig_device device --eig_dtype float32 \
          --log_every 25 --eval_every 500 --ckpt_every 1000 --in_memory_data \
          --resume $gcs_flag
      "
    ;;

  train-dllm124m-pilot)
    gcs_flag=""
    [[ -n "$GCS_DIR" ]] && gcs_flag="--gcs_dir $GCS_DIR/dllm124m_pilot_${OPT:-kfac_s050}"
    opt="${OPT:-kfac_s050}"
    lr="${LR:-6e-4}"
    steps="${STEPS:-3820}"
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command="
        cd ~/zeta-fisher
        python3 -m zgng.jax_fsz.train \
          --preset gpt124m --objective dllm \
          --data_dir data/fineweb_2p5b \
          --out_dir results/dllm124m_pilot_${opt} \
          --optimizer ${opt} \
          --batch_size 32 --grad_accum 4 --seq_len 1024 \
          --steps ${steps} --lr ${lr} --warmup 200 \
          --eig_freq 100 --cov_freq 1 --eig_device device --eig_dtype float32 --inv_mode auto \
          --log_every 25 --eval_every 500 --ckpt_every 1000 --in_memory_data \
          --resume $gcs_flag
      "
    ;;

  prep-fineweb3b)
    gcs_data="${GCS_DATA_DIR:-gs://arcis-481613-zgng-runs/data/fineweb_3b}"
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command="
        cd ~/zeta-fisher
        if gsutil -q stat '${gcs_data}/train.bin' 2>/dev/null; then
          echo 'Restoring cached fineweb_3b from ${gcs_data}...'
          mkdir -p data/fineweb_3b
          gsutil -q -m cp '${gcs_data}/*' data/fineweb_3b/
        else
          python3 -m zgng.jax_fsz.data --dataset fineweb_edu --out_dir data/fineweb_3b --max_tokens 3000000000
          gsutil -q -m cp data/fineweb_3b/train.bin data/fineweb_3b/val.bin '${gcs_data}/'
        fi
      "
    ;;

  train-dllm305m)
    gcs_flag=""
    [[ -n "$GCS_DIR" ]] && gcs_flag="--gcs_dir $GCS_DIR/dllm305m_3b_${OPT:-kfac_s050}"
    opt="${OPT:-kfac_s050}"
    lr="${LR:-4.5e-4}"
    steps="${STEPS:-22900}"
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" \
      --project="$PROJECT" --zone="$ZONE" --command="
        cd ~/zeta-fisher
        python3 -u -m zgng.jax_fsz.train \
          --preset gpt305m --objective dllm \
          --data_dir data/fineweb_3b \
          --out_dir results/dllm305m_3b_${opt} \
          --optimizer ${opt} \
          --batch_size 16 --grad_accum 8 --seq_len 1024 \
          --steps ${steps} --lr ${lr} --warmup 400 \
          --eig_freq 100 --cov_freq 1 --eig_device device --eig_dtype float32 --inv_mode auto \
          --log_every 50 --eval_every 1000 --ckpt_every 1000 --in_memory_data \
          --sample_prompt 'The history of science shows that' \
          --resume $gcs_flag
      "
    ;;

  ssh)
    gcloud compute tpus tpu-vm ssh "$TPU_NAME" --project="$PROJECT" --zone="$ZONE"
    ;;

  delete)
    gcloud compute tpus tpu-vm delete "$TPU_NAME" --project="$PROJECT" --zone="$ZONE"
    ;;

  *)
    echo "Commands: enable-api | create | setup | prep-tinystories | prep-fineweb2p5b | train-tiny30m | train-gpt124m | ssh | delete"
    ;;
esac
