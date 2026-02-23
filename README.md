# 🎓 HUIT Knowledge Graph Pipeline

**Federated Learning on Multi-Silo Knowledge Graphs (pFGL-BizKG)**

Pipeline xây dựng Knowledge Graph từ văn bản tiếng Việt, sẵn sàng cho Federated Learning.

---

## 🚀 Quick Start

### Chạy Pipeline Đầy Đủ

```bash
# Chạy toàn bộ: NER → RE → KG → Filter → Visualize
python run.py
```

### Output

Pipeline sẽ tạo ra:
- `outputs/kg_filtered.json` - Knowledge Graph đã lọc (JSON)
- `outputs/kg_filtered.graphml` - KG cho Gephi/Cytoscape
- `outputs/kg_filtered_visualization.png` - Hình ảnh visualization đẹp
- `outputs/ner_results.json` - Entities đã trích xuất
- `outputs/re_results.json` - Relations đã trích xuất

---

## 📊 Kết Quả

### Input
- **830 documents** từ dữ liệu HUIT (Cam nang tuyen sinh + So tay sinh vien)

### Output (Filtered)
- **104 nodes** (entities có ý nghĩa)
- **229 edges** (relations)
- **3 connected components**
- **Density**: 0.021
- **Processing time**: ~1 phút

### Top Entities
1. **HUIT** (35 connections) - Hub chính
2. **THPT** (17) - Trường THPT
3. **TPHCM** (14) - TP.HCM
4. **Khoa Ngoại ngữ** (10)
5. **ĐGNL** (9) - Đánh giá năng lực

---

## 📁 Project Structure

```
KG-Fed/
├── component_a_ner.py          # NER - Trích xuất entities
├── component_b_re.py           # RE - Trích xuất relations
├── component_c_kg_assembly.py  # KG Assembly - Xây graph
├── filter_kg.py                # Filter noise entities
├── visualize_filtered.py       # Visualize KG đẹp
├── pipeline.py                 # Pipeline từng bước
├── run.py                      # ⭐ Chạy toàn bộ (RECOMMENDED)
│
├── data_HUIT/                  # Dữ liệu input
│   ├── cam_nang_tuyen_sinh_2.json
│   └── so_tay_sinh_vien_2.json
│
├── outputs/                    # 📊 Kết quả
│   ├── kg_filtered.json        # ⭐ KG cuối cùng
│   ├── kg_filtered.graphml
│   └── kg_filtered_visualization.png
│
├── docs/                       # 📚 Documentation
│   ├── README_old.md
│   └── PROJECT_SUMMARY.md
│
└── scripts/                    # 🛠️ Utility scripts
    ├── demo.py                 # Test với văn bản tùy ý
    └── read_pdf.py             # Đọc PDF
```

---

## 🔧 Components

### 1. Component A - NER (Named Entity Recognition)
Trích xuất 7 loại entities:
- **ORG**: Tổ chức (Trường, Khoa, CLB...)
- **POLICY**: Chính sách, học bổng
- **LOC**: Địa điểm
- **ADDRESS**: Địa chỉ đầy đủ
- **PHONE**: Số điện thoại
- **EMAIL**: Email
- **WEBSITE**: Website

**Approach**: Rule-based pattern matching + keyword detection

### 2. Component B - RE (Relation Extraction)
Trích xuất 6 loại quan hệ:
- **part_of**: Thuộc về (CLB → Trường)
- **located_at**: Tại địa điểm
- **has_contact**: Có liên lạc (Phone/Email/Website)
- **offers**: Cung cấp (Trường → Học bổng)
- **supports**: Hỗ trợ
- **affiliated_with**: Liên kết với

**Approach**: Distance + keyword matching

### 3. Component C - KG Assembly
Xây dựng Knowledge Graph:
- Entity linking & canonicalization
- Deduplication
- Multi-relation support
- Export JSON, GraphML

**Library**: NetworkX

### 4. Filter
Loại bỏ noise entities:
- Acronym vô nghĩa (TẠO, ĐÀO, SINH...)
- Entities độc lập (degree < 2)
- Giữ lại largest components

### 5. Visualization
Vẽ graph đẹp với:
- Layout tối ưu (Kamada-Kawai)
- Màu sắc theo entity type
- Size theo degree
- Edge colors theo relation type

---

## 💻 Requirements

```bash
Python 3.8+
torch>=2.5.1
transformers
networkx>=3.5
matplotlib
numpy
```

**Hardware**:
- CPU: 4+ cores
- RAM: 8GB+ 
- GPU (optional): GTX 1650Ti hoặc cao hơn

---

## 📖 Usage Examples

### 1. Chạy Pipeline Đầy Đủ (Khuyên dùng)

```bash
python run.py
```

### 2. Chạy Từng Bước

```bash
# Step 1: NER
python component_a_ner.py

# Step 2: RE
python component_b_re.py

# Step 3: KG Assembly
python component_c_kg_assembly.py

# Step 4: Filter
python filter_kg.py

# Step 5: Visualize
python visualize_filtered.py
```

### 3. Demo với Văn Bản Tùy Ý

```bash
cd scripts
python demo.py
```

### 4. Trong Python

```python
from run import run_full_pipeline

# Chạy pipeline
results = run_full_pipeline(
    data_files=['data_HUIT/cam_nang_tuyen_sinh_2.json',
                'data_HUIT/so_tay_sinh_vien_2.json']
)

# Access results
kg = results['kg_filtered']
print(f"Nodes: {kg.number_of_nodes()}")
print(f"Edges: {kg.number_of_edges()}")
```

---

## 🎨 Visualization

Xem Knowledge Graph:

1. **Python PNG**: `outputs/kg_filtered_visualization.png`
2. **Gephi**: Mở `outputs/kg_filtered.graphml` trong Gephi
3. **Cytoscape**: Mở `outputs/kg_filtered.graphml` trong Cytoscape

---

## 🔄 Multi-Silo Setup (Federated Learning)

Để mô phỏng multi-silo:

```python
from run import run_full_pipeline

# Silo 1: Cam nang tuyen sinh
results_1 = run_full_pipeline(
    data_files=['data_HUIT/cam_nang_tuyen_sinh_2.json'],
    output_prefix='silo1'
)

# Silo 2: So tay sinh vien
results_2 = run_full_pipeline(
    data_files=['data_HUIT/so_tay_sinh_vien_2.json'],
    output_prefix='silo2'
)

# Mỗi silo có KG riêng → Ready for Federated Learning!
```

---

## 📈 Performance

**Trên laptop GTX 1650Ti (4GB VRAM):**

| Stage | Time | Output |
|-------|------|--------|
| NER | ~0.2s | 3,177 entities |
| RE | ~0.2s | 1,611 relations |
| KG Assembly | ~0.1s | 1,665 nodes |
| Filter | ~0.05s | 104 nodes (clean) |
| Visualize | ~2s | PNG image |
| **Total** | **~3s** | |

---

## 🎯 Next Steps: Phase 2 - Federated Learning

Pipeline KG đã hoàn thành (**Phase 1**). Các bước tiếp theo:

### Phase 2: Local GNN Training
- [ ] Implement GNN models (GCN, GAT) với PyTorch Geometric
- [ ] Node classification task
- [ ] Link prediction task

### Phase 3: Federated Aggregation
- [ ] FedSSP: Spectral summaries
- [ ] FedSpray: Structure proxies
- [ ] FedVN: Virtual nodes

### Phase 4: Privacy & Evaluation
- [ ] Differential Privacy
- [ ] Secure Aggregation
- [ ] Membership Inference testing
- [ ] Utility/Fairness/Privacy metrics

---

## 📚 Documentation

Chi tiết xem trong folder `docs/`:
- `docs/PROJECT_SUMMARY.md` - Tổng kết đầy đủ
- `docs/README_old.md` - README phiên bản đầy đủ

---

## 🐛 Troubleshooting

### Graph visualization bị lỗi encoding
```bash
# Set encoding trước khi chạy
$env:PYTHONIOENCODING="utf-8"
python run.py
```

### Out of memory
```bash
# Giảm batch size hoặc filter nhiều hơn
# Edit filter_kg.py: tăng min_degree từ 2 lên 3
```

### Muốn xem graph interactive
```bash
# Mở GraphML trong Gephi (free software)
# Download: https://gephi.org/
```

---

## 📝 License

MIT License - Free for research and education

---

## 👥 Contributors

Knowledge Graph Pipeline for pFGL-BizKG Project

**Phase 1** (KG Construction) - ✅ **COMPLETED**

---

## 🙏 Acknowledgments

- **PhoBERT**: NLP model cho tiếng Việt
- **NetworkX**: Graph library
- **HUIT**: Dữ liệu trường Đại học Công Thương TP.HCM

---

**Version**: 1.0.0 (Final)  
**Last Updated**: February 2026  
**Status**: Ready for Phase 2 (GNN Training)
