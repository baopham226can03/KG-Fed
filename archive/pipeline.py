"""
End-to-End Pipeline: Text → NER → RE → KG
Chạy toàn bộ pipeline từ văn bản đến Knowledge Graph
"""

import json
import time
from component_a_ner import VietnameseNER, process_json_data as ner_process
from component_b_re import RelationExtractor
from component_c_kg_assembly import KnowledgeGraph
from collections import defaultdict


def run_pipeline(data_files: list, output_prefix: str = "output"):
    """Chạy pipeline đầy đủ"""
    
    print("=" * 80)
    print("KNOWLEDGE GRAPH CONSTRUCTION PIPELINE")
    print("=" * 80)
    
    start_time = time.time()
    
    # ========================================
    # Step 1: NER
    # ========================================
    print("\n[1/3] Running NER (Named Entity Recognition)...")
    print("-" * 80)
    
    ner = VietnameseNER()
    all_ner_results = []
    
    for data_file in data_files:
        print(f"  Processing: {data_file}")
        try:
            results = ner_process(data_file, ner)
            all_ner_results.extend(results)
            
            total_entities = sum(len(r['entities']) for r in results)
            print(f"    ✅ {len(results)} docs, {total_entities} entities")
        except FileNotFoundError:
            print(f"    ❌ File not found: {data_file}")
    
    # Stats
    entity_types = defaultdict(int)
    for doc in all_ner_results:
        for ent in doc['entities']:
            entity_types[ent['type']] += 1
    
    print(f"\n  📊 NER Summary:")
    print(f"    • Total documents: {len(all_ner_results)}")
    print(f"    • Total entities: {sum(entity_types.values())}")
    print(f"    • Entity types: {dict(entity_types)}")
    
    # Save NER results
    ner_output = f"{output_prefix}_ner_results.json"
    with open(ner_output, 'w', encoding='utf-8') as f:
        json.dump(all_ner_results, f, ensure_ascii=False, indent=2)
    print(f"    💾 Saved to: {ner_output}")
    
    # ========================================
    # Step 2: Relation Extraction
    # ========================================
    print("\n[2/3] Running RE (Relation Extraction)...")
    print("-" * 80)
    
    extractor = RelationExtractor()
    all_re_results = []
    
    for doc in all_ner_results:
        relations = extractor.extract_relations_from_doc(doc['text'], doc['entities'])
        all_re_results.append({
            'doc_id': doc['doc_id'],
            'title': doc['title'],
            'entities': doc['entities'],
            'relations': relations
        })
    
    # Stats
    relation_types = defaultdict(int)
    for doc in all_re_results:
        for rel in doc['relations']:
            relation_types[rel['relation']] += 1
    
    print(f"\n  📊 RE Summary:")
    print(f"    • Total relations: {sum(relation_types.values())}")
    print(f"    • Relation types: {dict(relation_types)}")
    
    # Save RE results
    re_output = f"{output_prefix}_re_results.json"
    with open(re_output, 'w', encoding='utf-8') as f:
        json.dump(all_re_results, f, ensure_ascii=False, indent=2)
    print(f"    💾 Saved to: {re_output}")
    
    # ========================================
    # Step 3: KG Assembly
    # ========================================
    print("\n[3/3] Building Knowledge Graph...")
    print("-" * 80)
    
    kg = KnowledgeGraph()
    entity_mapping = kg.build_from_re_results(all_re_results)
    
    # Stats
    stats = kg.get_statistics()
    
    print(f"\n  📊 KG Summary:")
    print(f"    • Nodes: {stats['num_nodes']}")
    print(f"    • Edges: {stats['num_edges']}")
    print(f"    • Density: {stats['density']:.6f}")
    print(f"    • Connected components: {stats['num_connected_components']}")
    
    # Export
    kg_json = f"{output_prefix}_kg.json"
    kg_graphml = f"{output_prefix}_kg.graphml"
    entity_map = f"{output_prefix}_entity_mapping.json"
    
    kg.export_to_json(kg_json)
    kg.export_to_graphml(kg_graphml)
    
    with open(entity_map, 'w', encoding='utf-8') as f:
        json.dump(entity_mapping, f, ensure_ascii=False, indent=2)
    print(f"    💾 Entity mapping saved to: {entity_map}")
    
    # Top entities
    print(f"\n  📊 Top 10 Hub Entities:")
    top_entities = kg.get_top_entities(10, by='degree')
    for i, (eid, label, etype, degree) in enumerate(top_entities, 1):
        print(f"    {i:2}. [{etype:8}] {label[:40]:40} (degree: {degree})")
    
    # ========================================
    # Summary
    # ========================================
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETED")
    print("=" * 80)
    print(f"\n⏱️  Time elapsed: {elapsed:.2f}s")
    print(f"\n📊 Final Statistics:")
    print(f"  • Documents processed: {len(all_ner_results)}")
    print(f"  • Entities extracted: {sum(entity_types.values())}")
    print(f"  • Relations extracted: {sum(relation_types.values())}")
    print(f"  • KG nodes (unique entities): {stats['num_nodes']}")
    print(f"  • KG edges: {stats['num_edges']}")
    
    print(f"\n📁 Output Files:")
    print(f"  • NER results: {ner_output}")
    print(f"  • RE results: {re_output}")
    print(f"  • KG (JSON): {kg_json}")
    print(f"  • KG (GraphML): {kg_graphml}")
    print(f"  • Entity mapping: {entity_map}")
    
    print("\n✅ Pipeline executed successfully!")
    
    return {
        'ner_results': all_ner_results,
        're_results': all_re_results,
        'kg': kg,
        'stats': stats
    }


def main():
    # Dữ liệu input
    data_files = [
        'data_HUIT/cam_nang_tuyen_sinh_2.json',
        'data_HUIT/so_tay_sinh_vien_2.json'
    ]
    
    # Chạy pipeline
    results = run_pipeline(data_files, output_prefix="output")
    
    print("\n" + "=" * 80)
    print("Next Steps:")
    print("=" * 80)
    print("  1. Visualize KG: python visualize_kg.py")
    print("  2. View KG in Gephi: Open output_kg.graphml")
    print("  3. Ready for GNN training on the constructed KG!")


if __name__ == '__main__':
    main()
