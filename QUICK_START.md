# ⚡ Quick Reference - HUIT KG Pipeline

## 🚀 Chạy Pipeline

```bash
python run.py
```

**Output**: `outputs/kg_filtered.*` (JSON, GraphML, PNG)  
**Time**: ~4 seconds

---

## 📁 Files Quan Trọng

| File | Mục đích |
|------|----------|
| **run.py** | ⭐ Chạy toàn bộ pipeline |
| **outputs/kg_filtered.json** | KG cuối cùng (JSON) |
| **outputs/kg_filtered.graphml** | Open trong Gephi |
| **outputs/kg_filtered_visualization.png** | Hình ảnh graph |

---

## 📊 Kết Quả

- **104 nodes** (entities có ý nghĩa)
- **229 edges** (relations)
- **3 components**
- **Processing**: 3.7s

---

## 🔧 Components

| Component | File | Chức năng |
|-----------|------|-----------|
| **NER** | component_a_ner.py | Trích xuất entities |
| **RE** | component_b_re.py | Trích xuất relations |
| **KG** | component_c_kg_assembly.py | Xây graph |
| **Filter** | filter_kg.py | Loại bỏ noise |
| **Viz** | visualize_filtered.py | Vẽ graph |

---

## 🎯 Entity Types

- **ORG** (84): Tổ chức
- **POLICY** (11): Chính sách, học bổng
- **LOC** (4): Địa điểm
- **EMAIL** (3), **WEBSITE** (1), **ADDRESS** (1)

---

## 🔗 Relation Types

- **part_of** (184): X thuộc Y
- **located_at** (17): X tại Y
- **has_contact** (8): X có liên lạc Y
- **offers** (4), **supports** (7), **affiliated_with** (9)

---

## 👑 Top Hubs

1. **HUIT** (35 connections)
2. **THPT** (17)
3. **TPHCM** (14)
4. **Khoa Ngoại ngữ** (10)
5. **ĐGNL** (9)

---

## 🎨 Visualization

**View PNG**:
```
outputs/kg_filtered_visualization.png
```

**Open in Gephi**:
```
outputs/kg_filtered.graphml
```

---

## 🔄 Multi-Silo

```python
from run import run_full_pipeline

# Silo 1
run_full_pipeline(
    data_files=['data_HUIT/cam_nang_tuyen_sinh_2.json'],
    output_prefix='silo1'
)

# Silo 2
run_full_pipeline(
    data_files=['data_HUIT/so_tay_sinh_vien_2.json'],
    output_prefix='silo2'
)
```

---

## 📚 Docs

- **README.md**: Hướng dẫn đầy đủ
- **FINAL_SUMMARY.md**: Tổng kết chi tiết
- **CHANGELOG.md**: Version history

---

## 🐛 Troubleshooting

**Lỗi encoding**:
```powershell
$env:PYTHONIOENCODING="utf-8"
python run.py
```

**Graph quá lớn**: Edit `filter_kg.py`, tăng `min_degree` từ 2 → 3

---

## ✅ Status

**Phase 1**: ✅ Completed  
**Version**: 1.0.0  
**Next**: Phase 2 - GNN Training

---

**Quick Start**: `python run.py` → `outputs/` 🎉
