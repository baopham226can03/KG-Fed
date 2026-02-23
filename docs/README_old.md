# Knowledge Graph Construction Pipeline

Pipeline xây dựng Knowledge Graph từ văn bản tiếng Việt cho dự án pFGL-BizKG (Federated Learning on Multi-Silo Knowledge Graphs).

## 📋 Tổng quan

Pipeline gồm 3 components chính:

1. **Component A - NER** (Named Entity Recognition): Trích xuất entities từ văn bản
2. **Component B - RE** (Relation Extraction): Trích xuất quan hệ giữa entities
3. **Component C - KG Assembly**: Xây dựng Knowledge Graph với entity linking

## 🔧 Cài đặt

### Yêu cầu
- Python 3.8+
- GPU (khuyến nghị: GTX 1650Ti 4GB hoặc cao hơn) hoặc CPU

### Thư viện

```bash
# Core libraries (đã cài)
pip install torch torchvision torchaudio
pip install transformers networkx numpy matplotlib
```

## 🚀 Sử dụng

### 1. Chạy từng component riêng lẻ

```bash
# Step 1: NER - Trích xuất entities
python component_a_ner.py

# Step 2: RE - Trích xuất relations
python component_b_re.py

# Step 3: KG Assembly - Xây dựng Knowledge Graph
python component_c_kg_assembly.py

# Bonus: Visualize KG
python visualize_kg.py
```

### 2. Chạy pipeline đầy đủ (End-to-End)

```bash
python pipeline.py
```

## 📊 Kết quả trên dữ liệu HUIT

### Dataset
- **cam_nang_tuyen_sinh_2.json**: 386 documents, 2324 dòng
- **so_tay_sinh_vien_2.json**: 444 documents, 2865 dòng
- **Tổng**: 830 documents

### Thống kê

#### NER Results
- **Entities extracted**: 4,519
- **Entity types**: 
  - ORG: 3,606 (tổ chức: trường, CLB, phòng ban...)
  - EMAIL: 313
  - POLICY: 249 (chính sách, học bổng...)
  - PHONE: 141
  - WEBSITE: 77
  - LOC: 84 (địa điểm)
  - ADDRESS: 49

#### RE Results
- **Relations extracted**: 4,792
- **Relation types**:
  - part_of: 4,018 (quan hệ thuộc về)
  - offers: 208 (cung cấp)
  - affiliated_with: 184 (liên kết với)
  - has_contact: 177 (có liên hệ)
  - supports: 110 (hỗ trợ)
  - located_at: 95 (tại địa điểm)

#### Knowledge Graph
- **Nodes**: 1,735 (entities sau entity linking)
- **Edges**: 4,792 (relations)
- **Connected components**: 1,040
- **Graph density**: 0.001593
- **Avg degree**: 2.76

## 📁 Output Files

Pipeline tạo ra các files sau:

```
output_ner_results.json      # Kết quả NER
output_re_results.json       # Kết quả RE
output_kg.json               # Knowledge Graph (JSON format)
output_kg.graphml            # Knowledge Graph (GraphML format - dùng cho Gephi)
output_entity_mapping.json   # Mapping entities → canonical IDs
kg_visualization.png         # Visualization của KG
```

## 🎯 Entity Types

| Type | Mô tả | Ví dụ |
|------|-------|-------|
| ORG | Tổ chức | Trường Đại học Công Thương TP.HCM, HUIT, CLB Kỹ năng |
| POLICY | Chính sách, chương trình | Học bổng khuyến khích học tập, Chính sách hỗ trợ |
| LOC | Địa điểm | Quận Tân Phú, Thành phố Hồ Chí Minh |
| ADDRESS | Địa chỉ đầy đủ | Số 140 Lê Trọng Tấn, Phường Tây Thạnh... |
| PHONE | Số điện thoại | 096 205 1080, 028 6270 6275 |
| EMAIL | Email | ts@huit.edu.vn |
| WEBSITE | Website | https://huit.edu.vn |

## 🔗 Relation Types

| Relation | Head → Tail | Ví dụ |
|----------|-------------|-------|
| located_at | ORG → LOC/ADDRESS | Trường → Số 140 Lê Trọng Tấn |
| has_contact | ORG → PHONE/EMAIL/WEBSITE | Trường → 096 205 1080 |
| offers | ORG → POLICY | Trường → Học bổng |
| part_of | ORG → ORG | CLB → Trường |
| affiliated_with | POLICY → ORG | Học bổng → Trường |
| supports | ORG → POLICY | Trường → Chính sách hỗ trợ |

## 🎨 Visualization

Xem Knowledge Graph:

1. **Python visualization**: `python visualize_kg.py` → tạo `kg_visualization.png`
2. **Gephi/Cytoscape**: Mở file `output_kg.graphml`

## 📈 Performance

Trên laptop GTX 1650Ti (4GB VRAM):
- **NER**: ~10-15s (830 docs)
- **RE**: ~20-30s (830 docs, 4519 entities)
- **KG Assembly**: ~5-10s (4792 relations)
- **Total**: ~40-60s

## 🔄 Next Steps: Federated Learning

Pipeline này là **Phase 1** của pFGL-BizKG. Các bước tiếp theo:

### Phase 2: GNN Training (Local)
- Xây dựng GNN model (GCN/GAT) với PyTorch Geometric
- Training trên local KG trong mỗi silo

### Phase 3: Federated Aggregation
- Implement FedSSP (spectral summaries)
- Implement FedSpray (structure proxies)
- Implement FedVN (virtual nodes)

### Phase 4: Privacy & Evaluation
- Differential Privacy
- Membership Inference testing
- Utility/Fairness metrics

## 📖 Components Chi tiết

### Component A - NER

**Approach**: Rule-based pattern matching + keyword detection

**Features**:
- Pattern matching cho PHONE, EMAIL, WEBSITE, ADDRESS
- Keyword-based extraction cho ORG, LOC, POLICY
- Entity normalization

### Component B - RE

**Approach**: Rule-based với distance + keyword matching

**Features**:
- Co-occurrence detection (entities gần nhau)
- Keyword matching giữa entities
- Confidence scoring

### Component C - KG Assembly

**Approach**: NetworkX MultiDiGraph

**Features**:
- Entity linking & canonicalization
- Fuzzy matching cho duplicate entities
- Multi-relation support
- Export JSON, GraphML

## 🐛 Known Issues & Improvements

### Current Limitations
1. NER pattern quá loose → bắt nhiều từ đơn lẻ (VD: "HCM", "TẠO", "ĐÀO")
2. RE chủ yếu rule-based → có thể miss complex relations
3. Entity linking đơn giản → chưa xử lý tốt abbreviations

### Suggested Improvements
1. **NER**: Thêm min word count filter cho ORG (≥ 2 words)
2. **NER**: Dùng PhoBERT-based NER model cho accuracy cao hơn
3. **RE**: Thêm dependency parsing cho sentence-level RE
4. **Entity Linking**: Dùng embedding-based similarity
5. **Validation**: Thêm manual evaluation set

## 📚 References

- **pFGL-BizKG**: Federated Learning cho Knowledge Graph đa-silo
- **PhoBERT**: Pre-trained language model cho tiếng Việt
- **NetworkX**: Python graph library
- **PyTorch Geometric**: GNN framework

## 👥 Usage for Multi-Silo Setup

Để mô phỏng multi-silo:

```python
# Chia data thành nhiều silos
silo_1_data = ['data_HUIT/cam_nang_tuyen_sinh_2.json']
silo_2_data = ['data_HUIT/so_tay_sinh_vien_2.json']

# Chạy pipeline riêng cho mỗi silo
results_silo_1 = run_pipeline(silo_1_data, output_prefix="silo1")
results_silo_2 = run_pipeline(silo_2_data, output_prefix="silo2")

# Mỗi silo có KG riêng, không share raw data
# → Ready for federated learning!
```

## 📝 License

MIT License - Free to use for research and education

---

**Author**: Knowledge Graph Construction Pipeline for pFGL-BizKG  
**Date**: February 2026  
**Version**: 1.0.0
