## Elliptic++ Tx+Wallet Heterogeneous-FraudGT (v4) Repro Repo

이 레포는 **FraudGT 위에서 Elliptic++ Tx+Wallet 이종 그래프를 학습하는 Heterogeneous-FraudGT v4 모델**을
다른 사람이 그대로 재현할 수 있도록, 필요한 모든 코드/설정/스크립트를 **통째로** 모아둔 버전입니다.

v3(바닐라 HGT) 대비, **엣지 특징(edge_attr)을 메시지 패싱에 통합**하고, **구조적 특징(Ego-ID, Port Numbering)** 및
**Focal Loss**를 추가하여 성능 개선을 목표로 합니다.

---

### 1. 환경 설정

```bash
conda create -n fraudgt_v4 python=3.10 -y
conda activate fraudgt_v4

conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
conda install pyg -c pyg
pip install -r requirements.txt
```

---

### 2. 데이터 준비 (Elliptic++)

- Elliptic++ 원본 CSV 파일들을 한 디렉토리에 모은 뒤,
- `configs/ellipticpp-txwallet-hgt.yaml` (또는 `ellipticpp-txwallet-hgt-v5.yaml`) 의 `dataset.dir` 를 해당 경로로 수정합니다.

```yaml
dataset:
  dir: /path/to/ellipticpp   # 여기만 자신의 환경에 맞게 수정
```

- 필요한 CSV 파일 이름은 `fraudGT/datasets/ellipticpp_tx_wallet_pyg.py` 의 `raw_file_names` 에 명시되어 있습니다.

---

### 3. 학습 실행 방법

#### 3.1 Slurm + v4 기본 설정 (Cross-Entropy Loss)

```bash
git clone https://github.com/jhmun0206/FraudGT_modified_v4.git
cd FraudGT_modified_v4

sbatch run_ellipticpp_txwallet.sh
```

- 사용되는 기본 설정 파일: `configs/ellipticpp-txwallet-hgt.yaml`
- 로그는 레포 안 `logs/` 디렉토리에 저장됩니다.

#### 3.2 Slurm + v4 + Focal Loss (v5 설정)

클래스 불균형을 더 강하게 다루고 싶다면 Focal Loss 버전 설정을 사용할 수 있습니다.

```bash
sbatch run_v5_focal.sh
```

- 사용되는 설정 파일: `configs/ellipticpp-txwallet-hgt-v5.yaml`
- 이 설정에서는 `model.loss_fun: focal_loss`, `model.focal_alpha`, `model.focal_gamma` 등을 통해 Focal Loss를 활성화합니다.

#### 3.3 로컬에서 직접 실행

```bash
python run_ellipticpp.py --cfg configs/ellipticpp-txwallet-hgt.yaml
```

---

### 4. v3 → v4: 어떤 파일을 어떻게 수정했는가?

v4는 **엣지 특징 통합 + 구조적 특징 주입 + Focal Loss**를 중심으로, 아래 파일들을 수정/추가하여 구현되었습니다.
자세한 기술 설명은 `V3_TO_V4_TECHNICAL_REPORT.md` 를 참고하세요.

#### 4.1 모델/레이어 관련

- **`fraudGT/graphgym/models/hetero_fraud_gt.py` (신규)**
  - `HeteroFraudGTConv` 레이어 구현
  - **Edge Gate**: \(G_{ij} = \sigma(W_G E_{ij})\) 를 계산하여 Value \(V\) 에 요소곱
  - **Attention Bias**: \(b_{ij} = W_b E_{ij}\) 를 계산하여 \(QK^T\) 어텐션 스코어에 편향으로 추가
  - `edge_attr_dict` 를 입력으로 받아, 엣지별 gate/bias를 계산하도록 PyG `MessagePassing` 확장

- **`fraudGT/graphgym/models/hgt.py` (수정)**
  - `HGTNet` 에서 `cfg.gnn.use_hetero_fraudgt` 플래그에 따라
    - 기존 `HGTConv` vs `HeteroFraudGTConv` 중 선택 가능하게 수정
  - `edge_attr_dict` 를 레이어에 전달하여 v4에서 엣지 특징을 활용하도록 변경
  - **입력 차원 동적 조정**:
    - `cfg.train.add_ego_id: True` 인 경우, 타겟 노드 타입(feature)에 +1 차원 추가
    - `cfg.dataset.add_ports: True` 인 경우, Port Numbering 차원을 동적으로 계산/추가

- **`fraudGT/graphgym/models/port_numbering.py` (신규)**
  - 이종 그래프에 대해 **Port Numbering** 특징을 계산하는 유틸 함수 구현
  - 각 노드 타입별로 (src_type, rel_type) 조합을 포트로 간주하고 one-hot로 인코딩
  - `compute_port_numbering_hetero`, `add_port_numbering_to_data` 제공

---

#### 4.2 데이터셋 & 로더 관련

- **`fraudGT/datasets/ellipticpp_tx_wallet_pyg.py` (수정)**
  - `process()` 내부에서 CSV를 읽을 때, ID 컬럼을 제외한 **숫자형 컬럼을 자동으로 탐지**하여 `edge_attr` 로 사용
  - NaN 처리 후 **Z-score 정규화** 적용
  - 각 엣지 타입별로 `data[edge_type].edge_attr` 에 정렬된 형태로 저장하여,
    v4 HGT 레이어(`HeteroFraudGTConv`)에 그대로 전달 가능하도록 구성

- **`fraudGT/graphgym/loader.py` (수정)**
  - **Ego-ID 주입**:
    - `AddEgoIdHetero` transform 구현
    - NeighborLoader로 뽑힌 서브그래프에서 중심 노드(ego)에 1, 그 외 노드에 0을 부여하는 이진 feature를 타겟 노드 타입에 concat
  - **Port Numbering 주입**:
    - 데이터셋 로딩 시 `add_port_numbering_to_data` 호출하여, 각 노드에 Port Numbering feature를 concat
  - **효율적 샘플링(Data-Efficient / Top-k)**:
    - NeighborLoader 초기화 전에, 중요도가 높은 엣지(예: amount 기준)를 우선적으로 선택하도록 엣지를 정렬하는 로직 추가

- **`fraudGT/loader/master_loader.py` & `fraudGT/sampler/custom_sampler.py` (보완)**
  - Heterogeneous NeighborLoader 설정 및 TemporalDataset 타입 처리 보강

- **`fraudGT/datasets/__init__.py` & `fraudGT/datasets/temporal_dataset.py` (신규/보완)**
  - `TemporalDataset` 플레이스홀더 클래스를 추가하여,
    기존 FraudGT 코드가 기대하는 모듈 구조를 유지하고 `ModuleNotFoundError` 방지

---

#### 4.3 손실 함수 및 Config

- **`fraudGT/loss/focal_loss.py` (신규)**
  - `@register_loss('focal_loss')` 데코레이터로 등록
  - `cfg.model.loss_fun == 'focal_loss'` 인 경우에만 동작
  - **멀티클래스(3-class)** 및 **이진 분류** 모두 지원:
    - 멀티클래스: softmax + one-hot 기반 Focal Loss
    - 이진: `binary_cross_entropy_with_logits` 기반 Focal Loss
  - 하이퍼파라미터:
    - `cfg.model.focal_alpha` (기본 0.25)
    - `cfg.model.focal_gamma` (기본 2.0)

- **`fraudGT/graphgym/config.py` (수정)**
  - `cfg.model.focal_alpha`, `cfg.model.focal_gamma` 기본값 등록
  - `cfg.gnn.use_hetero_fraudgt` 플래그 추가 (기본 False, v4 실험에서 True로 설정)

- **`configs/ellipticpp-txwallet-hgt.yaml` (수정)**
  - v4에서 필요한 옵션 활성화:
    - `dataset.add_ports: True`
    - `train.add_ego_id: True`
    - `gnn.use_hetero_fraudgt: True`
  - `model.loss_fun` 을 `cross_entropy` 로 사용 (기본 v4 설정)

- **`configs/ellipticpp-txwallet-hgt-v5.yaml` (신규)**
  - v4 아키텍처는 유지하면서, **Focal Loss** 를 사용하는 설정 파일
  - 예시:
    - `model.loss_fun: focal_loss`
    - `model.focal_alpha: 0.25`
    - `model.focal_gamma: 2.0`

---

### 5. v3 vs v4 차이점 요약

- **v3 (Vanilla HGT)**:
  - `HGTConv` 사용
  - `edge_attr` 미사용 (엣지 특징이 메시지 패싱/어텐션에 직접 반영되지 않음)
  - 추가 구조적 특징(Ego-ID, Port Numbering) 미사용
  - 표준 Cross-Entropy Loss만 사용

- **v4 (Heterogeneous-FraudGT)**:
  - `HeteroFraudGTConv` 사용
  - Edge Gate + Attention Bias를 통해 **엣지 특징을 어텐션과 메시지에 직접 통합**
  - Ego-ID, Port Numbering을 통해 **서브그래프 중심성과 연결 패턴**을 노드 특징에 주입
  - Focal Loss 옵션을 통해 **심각한 클래스 불균형**을 대비

자세한 수식, 구현 코드 레벨 설명, ablation 아이디어 등은
`V3_TO_V4_TECHNICAL_REPORT.md`와 `FRAUDGT_VS_PURE_HGT_ANALYSIS.md` 에 정리되어 있습니다.
