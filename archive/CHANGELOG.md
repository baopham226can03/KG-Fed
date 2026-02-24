# Changelog

All notable changes to the HUIT Knowledge Graph Pipeline project.

---

## [1.0.0] - 2026-02-23 - FINAL RELEASE

### ✅ Completed Features

#### Core Components
- **Component A (NER)**: Rule-based NER cho tiếng Việt
  - 7 entity types: ORG, POLICY, LOC, ADDRESS, PHONE, EMAIL, WEBSITE
  - Pattern matching + keyword detection
  - Text normalization
  
- **Component B (RE)**: Relation extraction
  - 6 relation types: part_of, located_at, has_contact, offers, supports, affiliated_with
  - Distance-based + keyword matching
  - Confidence scoring
  
- **Component C (KG Assembly)**: Knowledge Graph construction
  - NetworkX MultiDiGraph
  - Entity linking & canonicalization
  - Multi-relation support
  - Export JSON, GraphML

#### Improvements
- **Filter Module**: Loại bỏ noise entities (v1.0)
  - Blacklist cho acronyms vô nghĩa (TẠO, ĐÀO, SINH...)
  - Min degree filtering (default: 2)
  - Keep largest connected components
  - Whitelist cho valid acronyms (HUIT, ĐHQG...)

- **Visualization**: Beautiful graph visualization (v1.0)
  - Kamada-Kawai layout
  - Color-coded entity types
  - Size by degree
  - Edge colors by relation type
  - High-res PNG export (200 DPI)

#### Pipeline
- **run.py**: One-command full pipeline ⭐
  - NER → RE → KG → Filter → Visualize
  - ~3s processing time (830 docs)
  - Clean output organization

### 📊 Results

**Input**: 830 documents (HUIT data)

**Output (Filtered)**:
- 104 nodes (meaningful entities)
- 229 edges (relations)
- 3 connected components
- Density: 0.021

**Performance**: ~3s total on GTX 1650Ti

### 🎯 Quality Improvements

#### Before Filtering
- ❌ 1,665 nodes (nhiều noise: HCM, TẠO, ĐÀO, SINH...)
- ❌ 1,234 components (fragmented)
- ❌ Graph "gớm ghiếc"

#### After Filtering
- ✅ 104 nodes (clean: HUIT, Khoa CNTT, Học bổng...)
- ✅ 3 components (structured)
- ✅ Graph đẹp, rõ ràng

### 📁 Project Structure Reorganization

```
KG-Fed/
├── run.py              ⭐ Main entry point
├── component_*.py      Core components
├── filter_kg.py        Filter module
├── visualize_*.py      Visualization
├── pipeline.py         Step-by-step pipeline
│
├── outputs/            📊 All results here
├── docs/               📚 Documentation
├── scripts/            🛠️ Utilities
└── data_HUIT/          Input data
```

### 🔧 Technical Details

- **Language**: Python 3.11
- **Main Libraries**: PyTorch 2.5, NetworkX 3.5, Matplotlib
- **Approach**: Rule-based (no deep learning for Phase 1)
- **Time Complexity**: O(n*m) where n=docs, m=avg_entities
- **Space Complexity**: O(nodes + edges)

---

## [0.3.0] - 2026-02-23

### Added
- Filter module to remove noise entities
- Improved visualization with better layout and colors
- Analysis functions for graph structure

### Changed
- NER: Stricter filtering for ORG entities (min 3 chars for acronyms)
- NER: Blacklist common noise words
- Visualize: Switched to Kamada-Kawai layout

### Fixed
- Graph fragmentation issue (1234 → 3 components)
- Visual clarity (node labels, colors, sizes)

---

## [0.2.0] - 2026-02-23

### Added
- Component C: KG Assembly with entity linking
- Visualization module
- Demo script for testing
- GraphML export for Gephi

### Changed
- Pipeline now outputs both JSON and GraphML

---

## [0.1.0] - 2026-02-23 - Initial Release

### Added
- Component A: NER for Vietnamese text
- Component B: Relation extraction
- Basic pipeline script
- README documentation

---

## Future Versions

### [2.0.0] - Phase 2: GNN Training (Planned)
- [ ] GNN models (GCN, GAT) với PyTorch Geometric
- [ ] Node classification task
- [ ] Link prediction task
- [ ] Training loop với GPU support

### [3.0.0] - Phase 3: Federated Learning (Planned)
- [ ] FedSSP: Spectral summaries
- [ ] FedSpray: Structure proxies
- [ ] FedVN: Virtual nodes
- [ ] Multi-silo experiments

### [4.0.0] - Phase 4: Privacy & Evaluation (Planned)
- [ ] Differential Privacy implementation
- [ ] Secure Aggregation
- [ ] Membership Inference attacks
- [ ] Utility/Fairness/Privacy metrics

---

**Project**: pFGL-BizKG (Federated Learning on Multi-Silo Knowledge Graphs)  
**Phase 1**: KG Construction - ✅ COMPLETED  
**Current Version**: 1.0.0 (Final)  
**Next Phase**: GNN Training & Federated Learning
