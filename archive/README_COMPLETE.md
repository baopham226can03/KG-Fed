# pFGL-BizKG: Privacy-Preserving Federated Learning on Knowledge Graphs

## 🎯 Project Overview

**Secure Knowledge Graph Federation** với Federated Learning bảo toàn privacy. Hệ thống xây dựng và học từ nhiều Knowledge Graphs phân tán (multi-silo) mà **không chia sẻ dữ liệu thô**.

### Key Features
- ✅ **Multi-Silo KG Construction**: Xây dựng KG từ nhiều nguồn dữ liệu riêng biệt
- ✅ **Privacy-Preserving**: Không chia sẻ raw edges/nodes, chỉ chia sẻ mathematical abstractions
- ✅ **Federated GNN Training**: Train Graph Neural Networks cục bộ, aggregate toàn cục
- ✅ **Distribution Alignment**: FedVN với virtual nodes để align heterogeneous distributions
- ✅ **Comprehensive Evaluation**: Node classification, Link prediction, Privacy testing

---

## 📊 Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    PHASE 1: KG CONSTRUCTION                         │
│  Data Sources → [NER] → [RE] → [Assembly] → [Filtering] → KG       │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│               PHASE 2: LOCAL GNN TRAINING                           │
│  KG → [GCN/GAT] → Node Embeddings → Spectral Summaries             │
│                                  → Structure Proxies                │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│          PHASE 3: FEDERATED AGGREGATION (NO RAW DATA!)              │
│  [FedSSP] Aggregate Spectral Summaries (eigenpairs)                │
│  [FedSpray] Aggregate Structure Proxies (class-wise embeddings)    │
│  [FedVN] Create Virtual Nodes (distribution alignment)             │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│                 PHASE 4: EVALUATION                                 │
│  • Node Classification (entity type prediction)                    │
│  • Link Prediction (edge existence)                                │
│  • Membership Inference Attack (privacy testing)                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install networkx scipy numpy scikit-learn matplotlib
pip install underthesea  # Vietnamese NLP (optional)
```

### Run Complete Pipeline
```bash
# Set UTF-8 encoding for emoji support (Windows)
$env:PYTHONIOENCODING="utf-8"

# Run all 4 phases
python run_complete_pipeline.py
```

### Run Individual Phases
```bash
# Phase 1: Build multi-silo KGs
python run_multi_silo.py

# Phase 2: Train GNN locally
python phase2_gnn_training.py

# Phase 3.1: Federated aggregation
python phase3_federated_aggregation.py

# Phase 3.2: Virtual nodes
python phase3_fedvn.py

# Phase 4: Evaluation
python phase4_evaluation.py
```

---

## 📁 Project Structure

```
KG-Fed/
├── run_complete_pipeline.py       # Master pipeline script
├── run_multi_silo.py               # Phase 1: Multi-silo KG construction
├── phase2_gnn_training.py          # Phase 2: Local GNN training
├── phase3_federated_aggregation.py # Phase 3.1: FedSSP + FedSpray
├── phase3_fedvn.py                 # Phase 3.2: FedVN (Virtual Nodes)
├── phase4_evaluation.py            # Phase 4: Downstream tasks
│
├── component_a_ner.py              # Named Entity Recognition (rule-based)
├── component_b_re.py               # Relation Extraction (rule-based)
├── component_c_kg_assembly.py      # KG construction with entity linking
├── filter_kg.py                    # Noise removal & graph filtering
│
├── test_NER.py                     # Test Vietnamese NER (underthesea)
├── test_RE.py                      # Test RE with GPT-4o-mini
│
├── data_HUIT/                      # Input data (JSON documents)
│   ├── cam_nang_tuyen_sinh_2.json  # Silo 1: 386 documents
│   └── so_tay_sinh_vien_2.json     # Silo 2: 444 documents
│
└── outputs/                        # All outputs saved here
    ├── *_kg.json                   # Knowledge graphs
    ├── *_kg.graphml                # Graph visualizations (Gephi/Cytoscape)
    ├── *_local_results.json        # Local GNN training results
    ├── federated_aggregated_results.json  # FedSSP + FedSpray
    ├── fedvn_results.json          # Virtual nodes
    ├── evaluation_results.json     # Downstream task metrics
    └── pipeline_results.json       # Pipeline execution summary
```

---

## 📊 Results (Latest Run)

### Pipeline Execution Time
```
✅ Phase 1: Multi-Silo KG Construction                  0.83s
✅ Phase 2: Local GNN Training                          4.76s
✅ Phase 3.1: Federated Aggregation (FedSSP + FedSpray) 0.12s
✅ Phase 3.2: FedVN (Virtual Nodes)                     3.31s
✅ Phase 4: Evaluation                                  2.26s
───────────────────────────────────────────────────────────
Total time: 13.80s
```

### Knowledge Graph Statistics
| Silo                   | Nodes | Edges | Entity Types | Relation Types |
|------------------------|-------|-------|--------------|----------------|
| cam_nang_tuyen_sinh    | 29    | 67    | 5            | 6              |
| so_tay_sinh_vien       | 81    | 175   | 5            | 6              |
| **Total**              | **110** | **242** | **6**      | **6**          |

### Federated Learning Metrics
```
📊 Global Knowledge:
   • Algebraic Connectivity: 0.0421
   • Virtual Nodes Created: 21 (across 6 entity types)
   • Mean Alignment Loss: 0.0000 (perfect alignment!)
   • Privacy Preserved: ✅ NO raw data shared
```

### Downstream Task Performance
| Task                    | Metric         | Score  | Interpretation |
|-------------------------|----------------|--------|----------------|
| Node Classification     | F1-score       | 0.6786 | Moderate       |
| Link Prediction         | AUC-ROC        | 0.7438 | Good           |
| Privacy (MIA Defense)   | Privacy Score  | 0.3022 | Moderate       |

**Interpretation:**
- **Node Classification (F1=0.68)**: Reasonable entity type separation from embeddings
- **Link Prediction (AUC=0.74)**: Good structure learning, better than random
- **Privacy (0.30)**: Moderate privacy leakage - needs Differential Privacy

---

## 🔬 Technical Details

### Phase 1: KG Construction
- **NER**: Rule-based với regex (7 entity types: ORG, POLICY, LOC, ADDRESS, PHONE, EMAIL, WEBSITE)
- **RE**: Rule-based với distance + keyword matching (6 relation types)
- **Assembly**: NetworkX MultiDiGraph với entity linking & canonicalization
- **Filtering**: Noise removal, degree filtering (min_degree=2), component analysis

### Phase 2: Local GNN Training
- **Models**: GCN (Graph Convolutional Network), GAT (Graph Attention Network)
- **Training**: Unsupervised link prediction (positive/negative sampling)
- **Outputs**:
  - **Spectral Summaries**: Top-k Laplacian eigenpairs (λ, v)
  - **Structure Proxies**: Class-wise embedding statistics (mean, std per entity type)

### Phase 3: Federated Aggregation
- **FedSSP** (Spectral Summary Propagation):
  - Aggregate eigenpairs weighted by graph size
  - Computes global algebraic connectivity
  
- **FedSpray** (Structure Proxy Aggregation):
  - FedAvg on class-wise embeddings
  - Preserves entity type distributions
  
- **FedVN** (Virtual Nodes):
  - K-means clustering on embeddings → virtual anchor points
  - Minimize distribution shift between silos

### Phase 4: Evaluation
- **Node Classification**: Logistic Regression on embeddings → predict entity type
- **Link Prediction**: Concatenate node pairs → predict edge existence
- **Membership Inference Attack**: Test privacy by inferring if node was in training data

---

## 🔒 Privacy Mechanism

### What is Shared?
✅ **Spectral summaries** (eigenvalues + eigenvectors)  
✅ **Structure proxies** (class-wise mean/std embeddings)  
✅ **Virtual node centers** (K-means cluster centers)

### What is NOT Shared?
❌ Raw graph edges  
❌ Raw graph nodes  
❌ Original embeddings  
❌ Training data

### Privacy Metrics
- **Membership Inference Attack Accuracy**: 0.66 (lower = better privacy)
- **Privacy Score**: 0.30 (scale 0-1, higher = better)

**Next Steps for Privacy**:
1. Add **Differential Privacy**: Gaussian noise on aggregated values
2. Implement **Secure Aggregation**: Encrypted uploads
3. Increase **K** (number of silos) to dilute individual contributions

---

## 📈 Visualization

### Export to Gephi/Cytoscape
```python
# GraphML files are saved automatically
# Open in Gephi: File → Open → outputs/*_kg.graphml
```

### View Graph Statistics
```python
import json
with open('outputs/cam_nang_tuyen_sinh_kg.json') as f:
    kg = json.load(f)
    print(f"Nodes: {len(kg['nodes'])}")
    print(f"Edges: {len(kg['edges'])}")
```

---

## 🎓 Next Steps & Extensions

### Immediate Improvements
1. **Differential Privacy**: Add Gaussian noise to spectral summaries/structure proxies
2. **More GNN Models**: Add GraphSAGE, GIN
3. **Cross-Silo Evaluation**: Test trained model on other silos' data
4. **Baseline Comparisons**: Centralized training vs. Local-only vs. Federated

### Advanced Features
5. **Dynamic Graphs**: Handle temporal KGs (edge timestamps)
6. **Heterogeneous Graphs**: Multiple node/edge types with different embeddings
7. **Active Learning**: Select most informative nodes for labeling
8. **Entity Linking**: Link entities across silos (with privacy constraints)

### Real-World Deployment
9. **API Server**: Flask/FastAPI server for federated aggregation
10. **Client Libraries**: Python/JavaScript clients for silos
11. **Monitoring**: Track convergence, detect stragglers
12. **Security**: TLS encryption, authentication, authorization

---

## 📖 References

### Papers
- **FedVN**: Virtual Nodes for Distribution Alignment in Federated Graph Learning
- **FedSSP**: Spectral Summary Propagation for Federated Graphs
- **pFGL**: Privacy-Preserving Federated Graph Learning

### Libraries
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
- [NetworkX](https://networkx.org/)
- [underthesea](https://github.com/undertheseanlp/underthesea) (Vietnamese NLP)

---

## 🐛 Troubleshooting

### Windows Encoding Issues
```powershell
# Set UTF-8 encoding before running
$env:PYTHONIOENCODING="utf-8"
```

### PyTorch Geometric Installation
```bash
# CPU-only version (recommended for small graphs)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.5.0+cpu.html
```

### Stratification Errors (Small Classes)
- Fixed in `phase4_evaluation.py` (checks `min_count >= 2` before stratifying)

---

## 📝 License

MIT License - Free to use for research and commercial purposes.

---

## 👥 Contributors

- Project: pFGL-BizKG (Privacy-Preserving Federated Learning on Business Knowledge Graphs)
- Implementation: Python 3.11 + PyTorch + PyTorch Geometric

---

## 📞 Contact

For questions about implementation or collaboration, open an issue on GitHub.

---

**Last Updated**: February 24, 2026  
**Version**: 1.0.0  
**Status**: ✅ All phases implemented and tested
