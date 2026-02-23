"""
🚀 RUN - Complete Pipeline for Knowledge Graph Construction
Chạy toàn bộ: NER → RE → KG → Filter → Visualize
"""

import os
import sys
import time
from pathlib import Path

# Import components
from component_a_ner import VietnameseNER, process_json_data as ner_process
from component_b_re import RelationExtractor
from component_c_kg_assembly import KnowledgeGraph
from filter_kg import filter_knowledge_graph
from visualize_filtered import visualize_filtered_kg, analyze_filtered_graph

import json
from collections import defaultdict


def ensure_output_dir():
    """Tạo output directory nếu chưa có"""
    os.makedirs('outputs', exist_ok=True)


def run_full_pipeline(data_files=None, output_prefix='', verbose=True):
    """
    Chạy pipeline đầy đủ: NER → RE → KG → Filter → Visualize
    
    Args:
        data_files: List các file JSON input (default: dữ liệu HUIT)
        output_prefix: Prefix cho output files (dùng cho multi-silo)
        verbose: In chi tiết quá trình
    
    Returns:
        dict: Results chứa KG và các metrics
    """
    
    if data_files is None:
        data_files = [
            'data_HUIT/cam_nang_tuyen_sinh_2.json',
            'data_HUIT/so_tay_sinh_vien_2.json'
        ]
    
    ensure_output_dir()
    
    # Output paths
    if output_prefix:
        output_prefix = output_prefix + '_'
    
    ner_output = f'outputs/{output_prefix}ner_results.json'
    re_output = f'outputs/{output_prefix}re_results.json'
    kg_output = f'outputs/{output_prefix}kg.json'
    kg_filtered_output = f'outputs/{output_prefix}kg_filtered.json'
    viz_output = f'outputs/{output_prefix}kg_filtered_visualization.png'
    
    if verbose:
        print("=" * 80)
        print("🚀 KNOWLEDGE GRAPH CONSTRUCTION PIPELINE")
        print("=" * 80)
        print(f"\n📁 Input files: {len(data_files)}")
        for f in data_files:
            print(f"   • {f}")
        print(f"\n📊 Output prefix: '{output_prefix if output_prefix else 'default'}'")
    
    start_time = time.time()
    
    # ========================================
    # STEP 1: NER
    # ========================================
    if verbose:
        print("\n" + "=" * 80)
        print("⚙️  [1/5] Named Entity Recognition (NER)")
        print("=" * 80)
    
    ner = VietnameseNER()
    all_ner_results = []
    
    for data_file in data_files:
        if verbose:
            print(f"   Processing: {data_file}")
        try:
            results = ner_process(data_file, ner)
            all_ner_results.extend(results)
            if verbose:
                total_entities = sum(len(r['entities']) for r in results)
                print(f"   ✅ {len(results)} docs, {total_entities} entities")
        except FileNotFoundError:
            print(f"   ❌ File not found: {data_file}")
    
    # Stats
    entity_types = defaultdict(int)
    for doc in all_ner_results:
        for ent in doc['entities']:
            entity_types[ent['type']] += 1
    
    if verbose:
        print(f"\n   📊 Total: {len(all_ner_results)} docs, "
              f"{sum(entity_types.values())} entities")
    
    # Save NER
    with open(ner_output, 'w', encoding='utf-8') as f:
        json.dump(all_ner_results, f, ensure_ascii=False, indent=2)
    
    # ========================================
    # STEP 2: Relation Extraction
    # ========================================
    if verbose:
        print("\n" + "=" * 80)
        print("⚙️  [2/5] Relation Extraction (RE)")
        print("=" * 80)
    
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
    
    if verbose:
        print(f"   📊 Total: {sum(relation_types.values())} relations")
    
    # Save RE
    with open(re_output, 'w', encoding='utf-8') as f:
        json.dump(all_re_results, f, ensure_ascii=False, indent=2)
    
    # ========================================
    # STEP 3: KG Assembly
    # ========================================
    if verbose:
        print("\n" + "=" * 80)
        print("⚙️  [3/5] Knowledge Graph Assembly")
        print("=" * 80)
    
    kg = KnowledgeGraph()
    entity_mapping = kg.build_from_re_results(all_re_results)
    
    stats_raw = kg.get_statistics()
    
    if verbose:
        print(f"   📊 Raw KG: {stats_raw['num_nodes']} nodes, "
              f"{stats_raw['num_edges']} edges")
    
    # Save raw KG
    kg.export_to_json(kg_output)
    
    # ========================================
    # STEP 4: Filter
    # ========================================
    if verbose:
        print("\n" + "=" * 80)
        print("⚙️  [4/5] Filtering Noise Entities")
        print("=" * 80)
    
    kg_filtered = filter_knowledge_graph(
        kg_path=kg_output,
        output_path=kg_filtered_output,
        min_degree=2,
        remove_isolated=True
    )
    
    # ========================================
    # STEP 5: Visualization
    # ========================================
    if verbose:
        print("\n" + "=" * 80)
        print("⚙️  [5/5] Visualization")
        print("=" * 80)
    
    # Override output path in visualize function
    import visualize_filtered
    original_func = visualize_filtered.visualize_filtered_kg
    
    def wrapped_viz(*args, **kwargs):
        # Call original function
        original_func(kg_path=kg_filtered_output)
        # Rename output (remove existing first)
        if os.path.exists('kg_filtered_visualization.png'):
            if os.path.exists(viz_output):
                os.remove(viz_output)
            os.rename('kg_filtered_visualization.png', viz_output)
    
    wrapped_viz()
    
    if verbose:
        analyze_filtered_graph(kg_path=kg_filtered_output)
    
    # ========================================
    # Summary
    # ========================================
    elapsed = time.time() - start_time
    
    if verbose:
        print("\n" + "=" * 80)
        print("✅ PIPELINE COMPLETED")
        print("=" * 80)
        print(f"\n⏱️  Time elapsed: {elapsed:.2f}s")
        print(f"\n📁 Output Files:")
        print(f"   • {ner_output}")
        print(f"   • {re_output}")
        print(f"   • {kg_filtered_output}")
        print(f"   • {kg_filtered_output.replace('.json', '.graphml')}")
        print(f"   • {viz_output}")
        print(f"\n🎉 Knowledge Graph successfully constructed!")
        print(f"   ➜ Open {viz_output} to view the graph")
        print(f"   ➜ Import {kg_filtered_output.replace('.json', '.graphml')} to Gephi")
    
    return {
        'ner_results': all_ner_results,
        're_results': all_re_results,
        'kg_raw': kg,
        'kg_filtered': kg_filtered,
        'stats': {
            'documents': len(all_ner_results),
            'entities': sum(entity_types.values()),
            'relations': sum(relation_types.values()),
            'kg_nodes_raw': stats_raw['num_nodes'],
            'kg_edges_raw': stats_raw['num_edges'],
            'kg_nodes_filtered': kg_filtered.number_of_nodes(),
            'kg_edges_filtered': kg_filtered.number_of_edges(),
            'time': elapsed
        }
    }


def main():
    """Main function"""
    
    print("\n" + "=" * 80)
    print("🎓 HUIT Knowledge Graph Pipeline")
    print("   Federated Learning on Multi-Silo Knowledge Graphs (pFGL-BizKG)")
    print("=" * 80)
    
    # Check data exists
    data_files = [
        'data_HUIT/cam_nang_tuyen_sinh_2.json',
        'data_HUIT/so_tay_sinh_vien_2.json'
    ]
    
    for f in data_files:
        if not os.path.exists(f):
            print(f"\n❌ Error: Data file not found: {f}")
            print("   Please make sure data_HUIT/ folder contains the JSON files.")
            sys.exit(1)
    
    # Run pipeline
    try:
        results = run_full_pipeline(data_files=data_files, verbose=True)
        
        print("\n" + "=" * 80)
        print("📊 FINAL STATISTICS")
        print("=" * 80)
        stats = results['stats']
        print(f"""
   Documents processed     : {stats['documents']}
   Entities extracted      : {stats['entities']}
   Relations extracted     : {stats['relations']}
   
   Raw KG:
      Nodes                : {stats['kg_nodes_raw']}
      Edges                : {stats['kg_edges_raw']}
   
   Filtered KG (Clean):
      Nodes                : {stats['kg_nodes_filtered']}
      Edges                : {stats['kg_edges_filtered']}
      Density              : {stats['kg_edges_filtered'] / (stats['kg_nodes_filtered'] * (stats['kg_nodes_filtered'] - 1)):.6f}
   
   Processing time         : {stats['time']:.2f}s
        """)
        
        print("\n" + "=" * 80)
        print("🎯 NEXT STEPS")
        print("=" * 80)
        print("""
   1. View visualization:
      > Open outputs/kg_filtered_visualization.png
   
   2. Explore in Gephi:
      > Open outputs/kg_filtered.graphml in Gephi
   
   3. Multi-silo setup:
      > Edit run.py and call run_full_pipeline() 
        with different data files for each silo
   
   4. Ready for Phase 2:
      > Implement GNN training on the constructed KG
      > Start Federated Learning experiments!
        """)
        
        print("=" * 80)
        print("✅ All done! Happy researching! 🚀")
        print("=" * 80 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
