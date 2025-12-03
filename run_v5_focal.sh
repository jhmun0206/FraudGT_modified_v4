#!/bin/bash
#SBATCH -J ellipticpp_txwallet_hgt_v5_focal   # <-- 수정 1: Job 이름 변경 (로그 파일명에 자동 반영됨)
#SBATCH -p batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=24G
#SBATCH --time=23:59:00
#SBATCH -o logs/%x-%j.out          # %x가 위에서 설정한 Job 이름으로 자동 치환됩니다.
#SBATCH -e logs/%x-%j.err

set -euo pipefail
set -x  # 디버깅용

# 현재 스크립트가 제출된 디렉토리(= 레포 루트)로 이동
ROOT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$ROOT_DIR"

# 로그 디렉토리 보장
mkdir -p logs

# Conda 활성화
if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate fraudgt
else
    echo "conda 명령을 찾을 수 없습니다." >&2
fi

# 환경 정보 찍기
nvidia-smi || true
python -V
which python

# wandb 및 버퍼 설정
export WANDB_DISABLED=true
export PYTHONUNBUFFERED=1

echo "[`date`] Start v5 (Focal Loss) Elliptic++ Tx+Wallet Training"

# <-- 수정 2: Config 파일 경로를 v5용으로 변경
python -m fraudGT.main --cfg configs/ellipticpp-txwallet-hgt-v5.yaml

echo "[`date`] Training completed."