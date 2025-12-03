# v4 Hetero-FraudGT 실행 가이드

## 📋 사전 준비사항

### 1. 데이터셋 확인
```bash
# 데이터셋 디렉토리 확인
ls -la /data/jhmun0206/datasets/ellipticpp/raw/
# 다음 파일들이 있어야 합니다:
# - txs_features.csv
# - txs_classes.csv
# - txs_edgelist.csv
# - wallets_features.csv
# - wallets_classes.csv
# - TxAddr_edgelist.csv
# - AddrTx_edgelist.csv
# - AddrAddr_edgelist.csv
```

### 2. Conda 환경 활성화
```bash
conda activate fraudgt
```

### 3. Config 파일 확인
```bash
# Config 파일 경로 확인
cat configs/ellipticpp-txwallet-hgt.yaml
```

---

## 🚀 실행 방법

### 방법 1: 로컬 실행 (GPU 필요)

```bash
# 프로젝트 루트 디렉토리에서 실행
cd /Users/jeonghwan/Desktop/Personal_projects/my_sftp_project

# 기본 실행
python -m fraudGT.main --cfg configs/ellipticpp-txwallet-hgt.yaml

# 특정 GPU 지정
python -m fraudGT.main --cfg configs/ellipticpp-txwallet-hgt.yaml --gpu 0

# Config 오버라이드 (예: FocalLoss 사용)
python -m fraudGT.main --cfg configs/ellipticpp-txwallet-hgt.yaml \
    model.loss_fun focal_loss \
    model.focal_alpha 0.25 \
    model.focal_gamma 2.0
```

### 방법 2: Slurm 배치 실행 (서버)

```bash
# Slurm 스크립트 실행
sbatch run_ellipticpp_txwallet.sh

# 작업 상태 확인
squeue -u $USER

# 로그 확인
tail -f logs/ellipticpp_txwallet_hgt-<JOB_ID>.out
tail -f logs/ellipticpp_txwallet_hgt-<JOB_ID>.err
```

### 방법 3: 데이터셋 로딩 테스트 (권장)

학습 전에 데이터셋이 정상적으로 로드되는지 확인:

```bash
python test_dataset_loading.py --cfg configs/ellipticpp-txwallet-hgt.yaml
```

**예상 출력:**
```
[INFO] 데이터셋 로딩 완료
[INFO] 노드 타입: ['tx', 'wallet']
[INFO] 엣지 타입: [('tx', 'fwd', 'tx'), ('tx', 'rev', 'tx'), ...]
[INFO] 로딩 시간: < 60초
```

---

## ⚙️ Config 설정 변경

### FocalLoss 사용하기

`configs/ellipticpp-txwallet-hgt.yaml` 파일 수정:

```yaml
model:
  loss_fun: focal_loss  # 'cross_entropy' → 'focal_loss'로 변경
  focal_alpha: 0.25    # (optional) 기본값 0.25
  focal_gamma: 2.0      # (optional) 기본값 2.0
```

### 다른 설정 변경

```yaml
# 학습 설정
train:
  batch_size: 1024        # 배치 크기 조정
  neighbor_sizes: [20, 15, 10]  # 이웃 샘플 수 조정
  
# 모델 설정
gnn:
  use_hetero_fraudgt: True  # HeteroFraudGTConv 사용 여부
  dim_inner: 128            # Hidden dimension
  layers_mp: 3              # GNN 레이어 수
  
# 데이터셋 설정
dataset:
  add_ports: True           # Port Numbering 활성화
  wallet_edge_sample_ratio: 1.0  # Wallet 엣지 샘플링 비율
```

---

## 📊 실행 결과 확인

### 출력 디렉토리
```bash
# 결과 확인
ls -la /data/jhmun0206/results/fraudgt/ellipticpp_tx_wallet/

# 주요 파일:
# - cfg.yaml: 사용된 설정 파일
# - train.log: 학습 로그
# - best.pt: 최고 성능 모델 체크포인트
# - results.csv: 메트릭 결과
```

### 로그 확인
```bash
# 실시간 로그 확인 (Slurm)
tail -f logs/ellipticpp_txwallet_hgt-*.out

# 학습 진행 상황 확인
grep "Epoch" logs/ellipticpp_txwallet_hgt-*.out
grep "f1" logs/ellipticpp_txwallet_hgt-*.out
```

---

## 🔧 문제 해결

### 1. 데이터셋 로딩 실패
```bash
# Processed 파일 삭제 후 재생성
rm -rf /data/jhmun0206/datasets/ellipticpp/processed/
python test_dataset_loading.py --cfg configs/ellipticpp-txwallet-hgt.yaml
```

### 2. GPU 메모리 부족
```yaml
# configs/ellipticpp-txwallet-hgt.yaml 수정
train:
  batch_size: 512  # 1024 → 512로 감소
  neighbor_sizes: [15, 10, 5]  # 샘플 수 감소
```

### 3. Import 에러
```bash
# 프로젝트 루트에서 실행 확인
pwd
# 출력: /Users/jeonghwan/Desktop/Personal_projects/my_sftp_project

# Python path 확인
python -c "import fraudGT; print(fraudGT.__file__)"
```

### 4. Config KeyError
```bash
# Config 파일이 최신인지 확인
python test_config.py --cfg configs/ellipticpp-txwallet-hgt.yaml
```

---

## 📝 실행 예시

### 전체 학습 실행 (Slurm)
```bash
# 1. 데이터셋 테스트
python test_dataset_loading.py --cfg configs/ellipticpp-txwallet-hgt.yaml

# 2. Slurm 작업 제출
sbatch run_ellipticpp_txwallet.sh

# 3. 작업 모니터링
watch -n 5 'squeue -u $USER'

# 4. 로그 확인
tail -f logs/ellipticpp_txwallet_hgt-*.out
```

### 빠른 테스트 실행 (2 에폭)
```bash
python -m fraudGT.main --cfg configs/ellipticpp-txwallet-hgt.yaml \
    optim.max_epoch 2 \
    train.eval_period 1
```

---

## 🎯 주요 실행 명령어 요약

```bash
# 1. 데이터셋 테스트
python test_dataset_loading.py --cfg configs/ellipticpp-txwallet-hgt.yaml

# 2. 로컬 실행
python -m fraudGT.main --cfg configs/ellipticpp-txwallet-hgt.yaml

# 3. Slurm 배치 실행
sbatch run_ellipticpp_txwallet.sh

# 4. Config 테스트
python test_config.py --cfg configs/ellipticpp-txwallet-hgt.yaml
```

---

## 📌 참고사항

1. **처음 실행 시**: 데이터셋 처리에 시간이 걸릴 수 있습니다 (약 10-30분)
2. **메모리 사용량**: 약 20-30GB GPU 메모리 필요
3. **학습 시간**: 100 에폭 기준 약 2-4시간 (GPU에 따라 다름)
4. **체크포인트**: `enable_ckpt: True` 설정 시 자동 저장
5. **최고 모델**: `ckpt_best: True` 설정 시 F1 점수 기준 최고 모델 저장

