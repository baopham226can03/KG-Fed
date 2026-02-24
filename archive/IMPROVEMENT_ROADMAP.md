# 🚀 Roadmap: Nâng Cấp Chất Lượng pFGL-BizKG

## 📊 Current Status (Baseline)

| Metric | Current | Target | Gap |
|--------|---------|--------|-----|
| **Node Classification F1** | 0.68 | 0.80+ | +0.12 |
| **Link Prediction AUC** | 0.74 | 0.85+ | +0.11 |
| **Privacy Score** | 0.30 | 0.70+ | +0.40 |
| **Dataset Size** | 110 nodes | 500+ nodes | 4-5x |

---

## 🎯 Improvement Strategies (4 Phases)

### ✅ Phase 1: Differential Privacy (Immediate - 1 day)

**Goal**: Tăng privacy score từ 0.30 → 0.50-0.65

**Implementation**:
```bash
python improvement_1_differential_privacy.py
```

**Technical Details**:
- Add Gaussian noise to aggregated embeddings
- (ε, δ)-Differential Privacy with ε=1.0
- Clip gradient norms to bound sensitivity
- Noise scale σ = sqrt(2*log(1.25/δ)) * (sensitivity/ε)

**Expected Impact**:
| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Privacy Score | 0.30 | **0.50-0.65** | +0.20-0.35 ✅ |
| Node F1 | 0.68 | **0.63-0.66** | -0.02-0.05 (acceptable) |
| Link AUC | 0.74 | **0.71-0.73** | -0.01-0.03 (acceptable) |

**Files Modified**:
- `outputs/federated_aggregated_results_dp.json` (new)
- Use this for downstream tasks instead of original

**Tradeoff**:
- ✅ Much better privacy
- ⚠️ Slight utility loss (acceptable: -2% F1)

---

### ✅ Phase 2: Enhanced GNN Models (1-2 days)

**Goal**: Tăng F1 từ 0.68 → 0.73-0.78, AUC từ 0.74 → 0.78-0.82

**Implementation**:
```bash
python improvement_2_enhanced_models.py
```

**Model Upgrades**:
1. **EnhancedGCN**: 
   - Hidden dims: 64 → 128
   - Layers: 2 → 3
   - Add batch norm + residual connections
   
2. **EnhancedGAT**:
   - Multi-head attention (8 heads)
   - Edge dropout
   - Larger capacity

3. **Ensemble**:
   - Combine GCN + GAT
   - Fusion layer
   - Best accuracy

**Expected Impact**:
| Model | Node F1 | Link AUC | Parameters |
|-------|---------|----------|------------|
| Baseline GCN | 0.68 | 0.74 | ~8K |
| EnhancedGCN | **0.73-0.75** | **0.78-0.80** | ~25K ✅ |
| EnhancedGAT | **0.75-0.77** | **0.80-0.82** | ~40K |
| Ensemble | **0.76-0.78** | **0.81-0.83** | ~65K |

**Integration**:
```python
# In phase2_gnn_training.py
from improvement_2_enhanced_models import get_model

model = get_model('enhanced_gcn', 
                  hidden_channels=128,
                  num_layers=3)
```

**Cost**:
- Training time: +50-100%
- Memory: +2-3x (still manageable on CPU)

---

### ✅ Phase 3: Data Augmentation (1-2 days)

**Goal**: Tăng effective dataset size 110 → 300-500 nodes

**Implementation**:
```bash
python improvement_3_data_augmentation.py
```

**Augmentation Techniques**:
1. **Edge Dropout** (20%): Remove random edges
2. **Subgraph Sampling** (70%): Sample connected subgraph
3. **Edge Perturbation** (10%): Add synthetic edges
4. **Node Feature Masking** (15%): Mask entity types
5. **Node Dropout** (10%): Remove nodes

**Usage**:
- Create 3-5 augmented versions per silo
- Train on different augmented views each epoch
- Acts as regularization

**Expected Impact**:
| Metric | Baseline | With Augmentation | Improvement |
|--------|----------|-------------------|-------------|
| Effective Size | 110 | **300-500** | 3-5x |
| Node F1 | 0.68 | **0.72-0.76** | +0.04-0.08 ✅ |
| Link AUC | 0.74 | **0.77-0.81** | +0.03-0.07 ✅ |
| Privacy | 0.30 | **0.40-0.50** | +0.10-0.20 ✅ |

**Generated Files**:
```
outputs/
├── cam_nang_tuyen_sinh_aug_1_edge_dropout.json
├── cam_nang_tuyen_sinh_aug_2_subgraph_sampling.json
├── cam_nang_tuyen_sinh_aug_3_edge_perturbation.json
└── cam_nang_tuyen_sinh_mixed.json  (combined)
```

---

### ✅ Phase 4: Cross-Validation & Better Evaluation (1 day)

**Goal**: More reliable metrics with confidence intervals

**Implementation**:
```bash
python improvement_4_cross_validation.py
```

**Improvements**:
1. **K-Fold Cross-Validation** (5-fold):
   - Mean ± std for all metrics
   - Detect overfitting
   - More stable estimates

2. **Baseline Comparisons**:
   - Random guess
   - Decision tree
   - Random forest
   - Logistic regression

3. **Confidence Intervals**:
   - 95% CI for F1, AUC
   - Statistical significance tests

**Output Example**:
```
Node Classification (5-fold CV):
  F1-score: 0.73 ± 0.05
  Range: [0.68, 0.78]
  95% CI: [0.71, 0.75]

Baseline Comparison:
  Random Guess: F1=0.20
  Decision Tree: F1=0.58
  Our Model: F1=0.73 ✅ (beat all baselines)
```

**Benefits**:
- ✅ More trustworthy metrics
- ✅ Identify unstable models (high variance)
- ✅ Fair comparison with baselines

---

## 📈 Cumulative Impact Projection

### Baseline → Final (After All Improvements)

| Metric | Baseline | +DP | +Enhanced | +Augment | **Final** | Total Gain |
|--------|----------|-----|-----------|----------|-----------|------------|
| **Node F1** | 0.68 | 0.66 | 0.73 | 0.78 | **0.78** | +0.10 (+15%) ✅ |
| **Link AUC** | 0.74 | 0.73 | 0.79 | 0.83 | **0.83** | +0.09 (+12%) ✅ |
| **Privacy** | 0.30 | 0.55 | 0.55 | 0.65 | **0.65** | +0.35 (+117%) ✅ |

### Visual Roadmap

```
Current State (Baseline)
  Node F1: 0.68 ████████████████████░░░░░
  Link AUC: 0.74 ██████████████████░░░░░░░
  Privacy: 0.30 ██████░░░░░░░░░░░░░░░░░░░░

After Phase 1 (DP)
  Node F1: 0.66 █████████████████░░░░░░░░░
  Link AUC: 0.73 █████████████████░░░░░░░░
  Privacy: 0.55 ██████████████░░░░░░░░░░░░  ✅

After Phase 2 (Enhanced Models)
  Node F1: 0.73 ████████████████████░░░░░  ✅
  Link AUC: 0.79 ███████████████████░░░░░  ✅
  Privacy: 0.55 ██████████████░░░░░░░░░░░░

After Phase 3 (Augmentation)
  Node F1: 0.78 ██████████████████████░░░  ✅
  Link AUC: 0.83 ████████████████████░░░░  ✅
  Privacy: 0.65 ████████████████░░░░░░░░░  ✅

Target (Production Ready)
  Node F1: 0.80+ ████████████████████████
  Link AUC: 0.85+ █████████████████████████
  Privacy: 0.70+ ██████████████████░░░░░░░
```

---

## 🗓️ Timeline & Resource Allocation

### Week 1: Quick Wins
- **Day 1**: DP implementation + testing
- **Day 2**: Enhanced model integration
- **Day 3**: Run experiments, measure improvements
- **Day 4**: Data augmentation setup
- **Day 5**: CV evaluation

**Deliverable**: All 4 improvements implemented

### Week 2-3: Data Collection (Critical!)
- **Goal**: Increase dataset 110 → 500+ nodes
- **Method**: 
  - Crawl more documents from HUIT
  - Use GPT for entity extraction (better than rule-based)
  - Semi-automated annotation
- **Impact**: This is THE most important factor

**Expected**: F1 +0.10-0.15, Privacy +0.20-0.30

### Week 4: Integration & Testing
- Combine all improvements
- Full pipeline testing
- Benchmark against baselines
- Write production docs

---

## 💰 Cost-Benefit Analysis

### Implementation Costs

| Improvement | Time | Complexity | Infrastructure |
|-------------|------|------------|----------------|
| DP | 1 day | Low | None |
| Enhanced Models | 1-2 days | Medium | +2x RAM |
| Data Augmentation | 1-2 days | Low | +disk space |
| Cross-Validation | 1 day | Low | +2x compute time |
| **Total** | **4-6 days** | - | Minimal |

### Expected ROI

| Investment | Gain | ROI |
|-----------|------|-----|
| 1 week dev time | F1 +0.10, Privacy +0.35 | **High** ✅ |
| 2 weeks data collection | F1 +0.15, Privacy +0.30 | **Very High** ✅ |
| 1 week integration | Production-ready system | **Critical** ✅ |

---

## 🚦 Priority Ranking

### 🔴 High Priority (Do First)
1. **Data Collection** (biggest impact!)
2. **Differential Privacy** (critical for deployment)
3. **Enhanced Models** (good F1/AUC boost)

### 🟡 Medium Priority
4. **Data Augmentation** (good temporary solution before real data)
5. **Cross-Validation** (better evaluation)

### 🟢 Low Priority (Nice to Have)
6. Secure Aggregation (encryption)
7. More downstream tasks
8. Hyperparameter tuning
9. Model compression

---

## 📋 Quick Start Guide

### Run All Improvements
```bash
# Option 1: Run master script
python run_all_improvements.py

# Option 2: Run individually
python improvement_1_differential_privacy.py
python improvement_2_enhanced_models.py
python improvement_3_data_augmentation.py
python improvement_4_cross_validation.py
```

### Integrate into Pipeline
```bash
# 1. Apply DP
python improvement_1_differential_privacy.py

# 2. Update phase2 to use enhanced models
# Edit phase2_gnn_training.py:
#   - Change model to EnhancedGCN
#   - Set hidden_channels=128
#   - Set num_layers=3

# 3. Generate augmented data
python improvement_3_data_augmentation.py

# 4. Re-train on augmented data
python phase2_gnn_training.py --input outputs/*_mixed.json

# 5. Re-evaluate with CV
python improvement_4_cross_validation.py
```

---

## 🎯 Success Metrics

### Must-Have (Production Ready)
- ✅ Node Classification F1 ≥ 0.75
- ✅ Link Prediction AUC ≥ 0.80
- ✅ Privacy Score ≥ 0.60
- ✅ Beat all baselines

### Nice-to-Have
- ✅ Node F1 ≥ 0.80
- ✅ Link AUC ≥ 0.85
- ✅ Privacy Score ≥ 0.70
- ✅ Dataset size ≥ 1000 nodes

---

## 📚 References & Resources

### Papers
- [Differential Privacy](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/dwork.pdf)
- [Graph Neural Networks Survey](https://arxiv.org/abs/1901.00596)
- [Data Augmentation for Graphs](https://arxiv.org/abs/2106.05819)

### Code
- `improvement_1_differential_privacy.py` - DP implementation
- `improvement_2_enhanced_models.py` - Model zoo
- `improvement_3_data_augmentation.py` - Graph augmentation
- `improvement_4_cross_validation.py` - Robust evaluation
- `run_all_improvements.py` - Master orchestrator

---

## ❓ FAQ

**Q: Which improvement gives the biggest boost?**  
A: Data collection (real data >> synthetic). If can't collect data, use combination of Enhanced Models + Augmentation.

**Q: Will DP hurt performance a lot?**  
A: With ε=1.0, expect ~2-5% F1 drop. Acceptable tradeoff for privacy.

**Q: How long to reach production quality?**  
A: With current data: 1-2 weeks. With 500+ nodes: 2-4 weeks.

**Q: Can I skip some improvements?**  
A: Minimum: DP (privacy) + Enhanced Models (performance). Augmentation is temporary fix.

**Q: What if I have GPU?**  
A: Use larger models (hidden=256, layers=5), train faster. Expect +5-10% boost.

---

## ✅ Checklist

### Phase 1: Differential Privacy
- [ ] Run `improvement_1_differential_privacy.py`
- [ ] Verify `federated_aggregated_results_dp.json` created
- [ ] Re-run evaluation with DP results
- [ ] Check privacy score improved (target: 0.50+)

### Phase 2: Enhanced Models
- [ ] Run `improvement_2_enhanced_models.py`
- [ ] Choose model (EnhancedGCN recommended)
- [ ] Update `phase2_gnn_training.py`
- [ ] Re-train models
- [ ] Verify F1/AUC improved (target: +0.05)

### Phase 3: Data Augmentation
- [ ] Run `improvement_3_data_augmentation.py`
- [ ] Verify augmented files created
- [ ] Train on mixed datasets
- [ ] Check effective size increase

### Phase 4: Cross-Validation
- [ ] Run `improvement_4_cross_validation.py`
- [ ] Analyze mean ± std for stability
- [ ] Compare with baselines
- [ ] Document confidence intervals

### Final Integration
- [ ] Run complete pipeline with all improvements
- [ ] Compare baseline vs final metrics
- [ ] Document results in report
- [ ] Plan data collection for next phase

---

**Last Updated**: 2026-02-24  
**Version**: 1.0  
**Status**: Ready for implementation 🚀
