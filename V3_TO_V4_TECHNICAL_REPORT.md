# v3 → v4 기술 구현 명세서
## Heterogeneous-FraudGT: Edge Feature 통합 및 구조적 특징 주입

---

## 1. 개요: v3의 한계와 v4의 제안

### 1.1 v3 (Vanilla HGT)의 한계점

기존 HGT (Heterogeneous Graph Transformer) 모델은 이종 그래프의 다양한 노드 타입과 엣지 타입을 효과적으로 처리할 수 있으나, **엣지 속성(Edge Attributes)**을 메시지 전달 과정에 직접적으로 반영하지 못하는 한계가 있습니다.

**구체적인 문제점:**
- **엣지 특징 미활용**: Elliptic++ 데이터셋의 거래 금액(Amount), 타임스탬프(Timestamp) 등 중요한 엣지 특징이 메시지 전달에 반영되지 않음
- **구조적 정보 부족**: 노드의 연결 패턴(포트 번호)이나 서브그래프 내 중심 노드 정보(Ego-ID)가 활용되지 않음
- **불균형 클래스 처리 미흡**: 심각한 클래스 불균형에 대한 특별한 손실 함수가 없음

### 1.2 v4 (Heterogeneous-FraudGT)의 제안

v4는 FraudGT의 핵심 메커니즘을 HGT 아키텍처에 통합하여 위의 한계를 해결합니다:

1. **Edge Gating**: 엣지 속성을 게이트로 활용하여 중요한 메시지만 전달
2. **Attention Bias**: 엣지 속성을 어텐션 스코어에 편향으로 추가하여 엣지 중요도 반영
3. **구조적 특징 주입**: Port Numbering과 Ego-ID를 노드 특징에 추가
4. **Focal Loss**: 클래스 불균형 문제 해결

---

## 2. 핵심 구현 1: 모델 아키텍처 수정

### 2.1 HeteroFraudGTConv 레이어 설계

**파일**: `fraudGT/graphgym/models/hetero_fraud_gt.py`

기존 PyG의 `HGTConv`는 `edge_attr_dict`를 지원하지 않습니다. v4에서는 이를 확장한 `HeteroFraudGTConvV2`를 구현했습니다.

#### 2.1.1 Edge Attribute 처리 레이어 초기화

```python
# Edge attribute processing layers
if edge_attr_dim is not None:
    # Edge Gate: G_ij = σ(Linear(E_ij))
    # Output dimension matches Value dimension (out_channels)
    self.edge_gate_lin = nn.ModuleDict({
        '__'.join(edge_type): nn.Linear(edge_attr_dim, out_channels)
        for edge_type in self.edge_types
    })
    
    # Attention Bias: b_ij = Linear(E_ij)
    # Output dimension matches attention score dimension (heads)
    self.edge_bias_lin = nn.ModuleDict({
        '__'.join(edge_type): nn.Linear(edge_attr_dim, heads)
        for edge_type in self.edge_types
    })
```

**설명**: 각 엣지 타입별로 두 개의 선형 변환 레이어를 정의합니다:
- `edge_gate_lin`: 엣지 속성을 게이트 값으로 변환 (차원: `edge_attr_dim → out_channels`)
- `edge_bias_lin`: 엣지 속성을 어텐션 편향으로 변환 (차원: `edge_attr_dim → heads`)

### 2.2 Edge Gating 구현

**수식**: $G_{ij} = \sigma(\text{Linear}(E_{ij}))$

**코드 위치**: `hetero_fraud_gt.py`, `forward()` 메서드 (309-315줄)

```python
# Apply edge gate to values
if edge_attr_dict is not None and edge_type in edge_attr_dict:
    edge_attr = edge_attr_dict[edge_type]  # (num_edges, edge_attr_dim)
    edge_type_str = '__'.join(edge_type)
    
    # G_ij = σ(Linear(E_ij)): 엣지 속성을 게이트 값으로 변환
    edge_gate = torch.sigmoid(self.edge_gate_lin[edge_type_str](edge_attr))  
    # edge_gate: (num_edges, out_channels)
    
    # Multi-head attention을 위해 reshape
    edge_gate = edge_gate.view(-1, self.heads, self.d_k)  # (num_edges, heads, d_k)
    
    # Value에 게이트를 요소별(element-wise)로 곱함
    v = v * edge_gate  # (num_edges, heads, d_k)
```

**효과**: 
- 거래 금액이 큰 엣지의 메시지가 더 강하게 전달됨
- 모델이 중요한 거래 관계에 더 집중할 수 있음

### 2.3 Attention Bias 구현

**수식**: $\text{Attention} = Q \cdot K^T + b_{ij}$ (softmax 전)

**코드 위치**: `hetero_fraud_gt.py`, `forward()` 메서드 (302-307줄)

```python
# Compute attention scores (HGT 기본 계산)
attn_scores = (q * k).sum(dim=-1) * self.relation_pri[edge_type_idx] / self.sqrt_dk  
# attn_scores: (num_edges, heads)

# Apply edge bias if available
if edge_attr_dict is not None and edge_type in edge_attr_dict:
    edge_attr = edge_attr_dict[edge_type]  # (num_edges, edge_attr_dim)
    edge_type_str = '__'.join(edge_type)
    
    # b_ij = Linear(E_ij): 엣지 속성을 어텐션 편향으로 변환
    edge_bias = self.edge_bias_lin[edge_type_str](edge_attr)  
    # edge_bias: (num_edges, heads)
    
    # 어텐션 스코어에 편향 추가 (softmax 전)
    attn_scores = attn_scores + edge_bias  # (num_edges, heads)
```

**효과**:
- 엣지 속성(예: 거래 금액)이 어텐션 가중치 계산에 직접 반영됨
- 중요한 엣지가 더 높은 어텐션을 받도록 유도됨

### 2.4 HGTNet 통합

**파일**: `fraudGT/graphgym/models/hgt.py`

`HGTNet`의 `__init__` 메서드에서 `use_hetero_fraudgt` 플래그에 따라 `HeteroFraudGTConvV2`를 사용하도록 수정했습니다:

```python
# Check if edge_attr exists in sample
edge_attr_dim = None
use_hetero_fraudgt = getattr(cfg.gnn, 'use_hetero_fraudgt', False)

if use_hetero_fraudgt:
    # Infer edge_attr dimension from sample
    for edge_type in self.edge_types:
        if hasattr(sample[edge_type], 'edge_attr') and sample[edge_type].edge_attr is not None:
            edge_attr_dim = sample[edge_type].edge_attr.size(1)
            break

# Use HeteroFraudGTConvV2 with edge attributes
if use_hetero_fraudgt and edge_attr_dim is not None:
    self.layers = nn.ModuleList([
        HeteroFraudGTConvV2(
            in_channels=dim_hidden,
            out_channels=dim_hidden,
            metadata=(self.node_types, self.edge_types),
            heads=getattr(cfg.gnn, 'attn_heads', 1),
            edge_attr_dim=edge_attr_dim,  # 엣지 속성 차원 전달
            dropout=cfg.gnn.dropout
        )
        for _ in range(cfg.gnn.layers_mp)
    ])
```

---

## 3. 핵심 구현 2: 구조적 특징 주입

### 3.1 입력 차원 확장 문제

**문제점**: 
- 원래 tx 노드 특징: **183차원**
- Ego-ID 추가: **+1차원** → 184차원
- Port Numbering 추가: **+4차원** → 188차원
- 하지만 `HGTNet`은 초기화 시점에 183차원으로 고정되어 있어 dimension mismatch 발생

### 3.2 동적 차원 조정 구현

**파일**: `fraudGT/graphgym/models/hgt.py`, `__init__()` 메서드 (66-100줄)

```python
# --- Type-specific input projections ---
# Infer per-type input dims from sample; fall back to `dim_in` if missing.
in_dims = {}
for ntype in self.node_types:
    xi = getattr(sample[ntype], "x", None)
    in_dims[ntype] = xi.size(1) if xi is not None else dim_in
    # 초기: in_dims['tx'] = 183

# --- Adjust input dimensions for dynamic features ---
# Ego-ID: +1 dimension if enabled
if getattr(cfg.train, 'add_ego_id', False):
    # Ego-ID is typically added to target_ntype during training
    if self.target_ntype in in_dims:
        in_dims[self.target_ntype] += 1  # 183 → 184

# Port Numbering: add port dimension if enabled
if getattr(cfg.dataset, 'add_ports', False):
    # Calculate port dimension dynamically by computing port numbering
    from fraudGT.graphgym.models.port_numbering import compute_port_numbering_hetero
    try:
        port_features = compute_port_numbering_hetero(sample)
        for ntype in self.node_types:
            if ntype in port_features:
                port_dim = port_features[ntype].size(1)  # 예: 4
                if ntype in in_dims:
                    in_dims[ntype] += port_dim  # 184 → 188
    except Exception as e:
        # Fallback: estimate port dimension based on edge types
        # ... (추정 로직)
```

**효과**: 
- 모델 초기화 시점에 동적으로 입력 차원을 조정하여 dimension mismatch 방지
- Ego-ID와 Port Numbering이 자동으로 반영됨

### 3.3 Ego-ID 구현

**파일**: `fraudGT/graphgym/loader.py`, `AddEgoIdHetero` 클래스 (345-369줄)

**목적**: NeighborLoader로 샘플링된 서브그래프에서 중심 노드(ego node)를 식별

```python
class AddEgoIdHetero(BaseTransform):
    """Add Ego-ID feature for heterogeneous graphs."""
    def __init__(self, target_ntype: str):
        super().__init__()
        self.target_ntype = target_ntype
    
    def forward(self, data: HeteroData):
        """Forward method required by BaseTransform."""
        if self.target_ntype not in data.node_types:
            return data
        
        x = data[self.target_ntype].x
        device = x.device
        batch_size = getattr(data[self.target_ntype], 'batch_size', None)
        
        if batch_size is None:
            return data
        
        # Create ego-id feature: 1 for center nodes, 0 for others
        ego_id = torch.zeros(x.shape[0], 1, device=device)
        center_nodes = torch.arange(batch_size, device=device)
        ego_id[center_nodes] = 1.0  # 중심 노드에만 1 할당
        
        # Concatenate to node features
        data[self.target_ntype].x = torch.cat([x, ego_id], dim=1)
        
        return data
```

**효과**:
- 모델이 서브그래프의 중심 노드를 인식하여 더 정확한 예측 가능
- 중심 노드와 이웃 노드를 구분하여 학습

### 3.4 Port Numbering 구현

**파일**: `fraudGT/graphgym/models/port_numbering.py`

**목적**: 각 노드의 연결 패턴을 구조적 특징으로 인코딩

**핵심 로직** (27-57줄):

```python
def compute_port_numbering_hetero(data: HeteroData) -> Dict[str, torch.Tensor]:
    """
    Compute Port Numbering for heterogeneous graphs.
    
    Port Numbering assigns a unique port number to each (node_type, edge_type) pair
    that connects to a given node.
    """
    port_features = {}
    
    for node_type in data.node_types:
        # Collect all edge types that connect to this node type
        incoming_edges = []  # (src_type, rel_type, dst_type)
        outgoing_edges = []  # (src_type, rel_type, dst_type)
        
        for edge_type in data.edge_types:
            src_type, rel_type, dst_type = edge_type
            if dst_type == node_type:
                incoming_edges.append((src_type, rel_type, dst_type))
            if src_type == node_type:
                outgoing_edges.append((src_type, rel_type, dst_type))
        
        # Create port mapping: (src_type, rel_type) -> port_id
        port_map = {}
        port_id = 0
        
        # Incoming edges: port based on (src_type, rel_type)
        for src_type, rel_type, dst_type in incoming_edges:
            key = (src_type, rel_type)
            if key not in port_map:
                port_map[key] = port_id
                port_id += 1
        
        # Outgoing edges: port based on (dst_type, rel_type)
        for src_type, rel_type, dst_type in outgoing_edges:
            key = (dst_type, rel_type)
            if key not in port_map:
                port_map[key] = port_id
                port_id += 1
        
        num_ports = len(port_map)  # 예: tx 노드의 경우 4개 포트
        num_nodes = data[node_type].num_nodes
        
        # Initialize port features: (num_nodes, num_ports) with zeros
        port_feat = torch.zeros(num_nodes, num_ports, dtype=torch.float)
        
        # Fill port features based on actual edges
        # 각 엣지에 대해 해당 포트를 1로 설정
        for src_type, rel_type, dst_type in incoming_edges:
            edge_index = data[(src_type, rel_type, dst_type)].edge_index
            port_key = (src_type, rel_type)
            if port_key in port_map:
                port_idx = port_map[port_key]
                dst_nodes = edge_index[1]  # destination nodes
                port_feat[dst_nodes, port_idx] = 1.0
        
        # ... (outgoing edges도 동일하게 처리)
        
        port_features[node_type] = port_feat
    
    return port_features
```

**효과**:
- 노드의 연결 패턴이 구조적 특징으로 인코딩됨
- 예: tx 노드가 어떤 타입의 엣지로 연결되는지 정보 제공

**데이터 로더 통합** (`loader.py`, 426-428줄):

```python
# Add Port Numbering if enabled
if isinstance(data0, HeteroData) and getattr(cfg.dataset, 'add_ports', False):
    data0 = add_port_numbering_to_data(data0)  # 노드 특징에 포트 정보 concat
```

---

## 4. 데이터 파이프라인 수정

### 4.1 Edge Attribute 로딩

**파일**: `fraudGT/datasets/ellipticpp_tx_wallet_pyg.py`, `process()` 메서드

**변화**: 기존에는 `edge_index`만 생성했으나, v4에서는 `edge_attr`도 함께 로드하고 정규화합니다.

#### 4.1.1 Edge Attribute 추출 및 정규화

**핵심 함수**: `build_edge_attr()` (데이터셋 파일 내부 함수, 339-370줄)

```python
def build_edge_attr(df, drop_cols, edge_type_name):
    """
    엣지 DataFrame에서 ID/인덱스 컬럼을 제외한 numeric 컬럼을 추출하여
    edge_attr 텐서로 변환하고 정규화합니다.
    """
    # ID/인덱스 컬럼 제외한 numeric 컬럼만 선택
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in drop_cols]
    
    if len(numeric_cols) == 0:
        print(f"      [INFO] {edge_type_name}: edge_attr 컬럼 없음")
        return None, []
    
    print(f"      [INFO] {edge_type_name}: edge_attr 컬럼 {len(numeric_cols)}개 발견: {numeric_cols}")
    
    # Numeric 컬럼만 추출
    edge_attr_values = df[numeric_cols].values  # (num_edges, num_features)
    
    # NaN을 0으로 채움
    edge_attr_values = np.nan_to_num(edge_attr_values, nan=0.0)
    
    # Z-score 정규화: (x - mean) / std
    mean = edge_attr_values.mean(axis=0, keepdims=True)
    std = edge_attr_values.std(axis=0, keepdims=True)
    std = np.where(std == 0, 1.0, std)  # std=0인 경우 방지 (division by zero)
    edge_attr_normalized = (edge_attr_values - mean) / std
    
    # PyTorch 텐서로 변환
    edge_attr_tensor = torch.from_numpy(edge_attr_normalized).float()
    
    print(f"      [INFO] {edge_type_name}: edge_attr 정규화 완료, shape={edge_attr_tensor.shape}")
    
    return edge_attr_tensor, numeric_cols
```

#### 4.1.2 각 엣지 타입별 Edge Attribute 할당

**코드 위치**: `ellipticpp_tx_wallet_pyg.py`, `process()` 메서드 (437-445줄)

```python
# ('tx', 'to', 'wallet') 엣지 처리
if len(txaddr_valid) > 0:
    # ... edge_index 생성 ...
    
    # edge_attr: txaddr_valid에서 ID/인덱스 컬럼 제외한 numeric 컬럼
    drop_cols = [wallet_col, tx_col, 'tx_idx', 'wallet_idx']
    edge_attr_tx_to_wallet, cols_tx_to_wallet = build_edge_attr(
        txaddr_valid, drop_cols=drop_cols, edge_type_name="('tx','to','wallet')"
    )
    
    if edge_attr_tx_to_wallet is not None:
        # 차원 일치 확인
        assert edge_attr_tx_to_wallet.size(0) == edge_index_tx_to_wallet.size(1), \
            f"edge_attr 수 mismatch: {edge_attr_tx_to_wallet.size(0)} vs {edge_index_tx_to_wallet.size(1)}"
        
        # HeteroData에 edge_attr 할당
        hetero[('tx', 'to', 'wallet')].edge_attr = edge_attr_tx_to_wallet
```

**동일한 로직이 다음 엣지 타입에도 적용됨**:
- `('wallet', 'from', 'tx')`
- `('wallet', 'link', 'wallet')`
- `('tx', 'fwd', 'tx')` (있는 경우)

### 4.2 정규화의 중요성

**문제점**: 
- 거래 금액(Amount)과 같은 엣지 속성은 스케일이 매우 크거나 작을 수 있음
- 정규화 없이는 모델 학습이 불안정하거나 수렴이 느림

**해결책**: Z-score 정규화 적용
```python
# Z-score 정규화: (x - mean) / std
edge_attr_normalized = (edge_attr_values - mean) / std
```

**효과**:
- 모든 엣지 속성이 동일한 스케일로 변환되어 학습 안정성 향상
- Edge Gate와 Attention Bias가 효과적으로 작동

---

## 5. 통합 흐름 요약

### 5.1 학습 파이프라인

```
1. 데이터 로딩 (ellipticpp_tx_wallet_pyg.py)
   ├─ edge_index 생성
   └─ edge_attr 로딩 및 정규화 ✅ (v4 추가)

2. 데이터 전처리 (loader.py)
   ├─ Port Numbering 추가 (+4차원) ✅ (v4 추가)
   └─ Ego-ID 추가 (+1차원) ✅ (v4 추가)

3. 모델 초기화 (hgt.py)
   ├─ 입력 차원 동적 조정 (183 → 188) ✅ (v4 수정)
   └─ HeteroFraudGTConvV2 레이어 생성 ✅ (v4 추가)

4. Forward Pass (hetero_fraud_gt.py)
   ├─ Edge Gate 적용 (G_ij = σ(Linear(E_ij))) ✅ (v4 추가)
   ├─ Attention Bias 추가 (Q·K^T + b_ij) ✅ (v4 추가)
   └─ 메시지 집계 및 업데이트
```

### 5.2 핵심 개선사항 요약

| 구성 요소 | v3 (Vanilla HGT) | v4 (Heterogeneous-FraudGT) |
|---------|------------------|---------------------------|
| **Edge Features** | 미사용 | Edge Gate + Attention Bias로 통합 |
| **구조적 특징** | 없음 | Port Numbering + Ego-ID |
| **입력 차원** | 고정 (183) | 동적 조정 (183 → 188) |
| **클래스 불균형** | Cross Entropy | Focal Loss (선택 가능) |

---

## 6. 결론

v4 (Heterogeneous-FraudGT)는 v3의 한계를 극복하기 위해 다음과 같은 핵심 개선을 구현했습니다:

1. **Edge Feature 활용**: Edge Gating과 Attention Bias를 통해 거래 금액, 타임스탬프 등 엣지 속성을 메시지 전달에 직접 반영
2. **구조적 특징 주입**: Port Numbering과 Ego-ID를 통해 그래프 구조 정보를 노드 특징에 인코딩
3. **동적 차원 조정**: 모델 초기화 시점에 구조적 특징 추가에 따른 입력 차원 변화를 자동으로 처리
4. **데이터 파이프라인 개선**: Edge attribute 로딩 및 정규화를 통해 안정적인 학습 환경 구축

이러한 개선을 통해 Elliptic++ 데이터셋의 불법 거래 탐지 성능을 향상시킬 수 있을 것으로 기대됩니다.

