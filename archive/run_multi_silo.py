"""
🚀 RUN MULTI-SILO - Tạo nhiều Knowledge Graphs riêng biệt
Mỗi file JSON → 1 KG độc lập (không merge)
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


def build_single_kg(data_file, silo_name, verbose=True):
    """
    Xây dựng 1 KG từ 1 file dữ liệu
    
    Args:
        data_file: Path to JSON file
        silo_name: Tên silo (dùng làm prefix cho output)
        verbose: Print chi tiết
    
    Returns:
        dict: Results với KG metrics
    """
    
    ensure_output_dir()
    
    # Output paths
    ner_output = f'outputs/{silo_name}_ner_results.json'
    re_output = f'outputs/{silo_name}_re_results.json'
    kg_output = f'outputs/{silo_name}_kg.json'
    kg_filtered_output = f'outputs/{silo_name}_kg_filtered.json'
    graphml_output = f'outputs/{silo_name}_kg_filtered.graphml'
    viz_output = f'outputs/{silo_name}_kg_filtered_visualization.png'
    
    if verbose:
        print("=" * 80)
        print(f"🏗️  BUILDING KG FOR SILO: {silo_name.upper()}")
        print("=" * 80)
        print(f"📁 Input file: {data_file}")
        print(f"📊 Output prefix: {silo_name}")
    
    start_time = time.time()
    
    # ========================================
    # STEP 1: NER
    # ========================================
    if verbose:
        print("\n" + "-" * 80)
        print("⚙️  [1/5] Named Entity Recognition (NER)")
        print("-" * 80)
    
    ner = VietnameseNER()
    
    try:
        ner_results = ner_process(data_file, ner)
        
        # Stats
        entity_types = defaultdict(int)
        for doc in ner_results:
            for ent in doc['entities']:
                entity_types[ent['type']] += 1
        
        if verbose:
            print(f"✅ Processed: {len(ner_results)} documents")
            print(f"   Total entities: {sum(entity_types.values())}")
            print(f"   Entity types: {dict(entity_types)}")
        
        # Save NER results
        with open(ner_output, 'w', encoding='utf-8') as f:
            json.dump(ner_results, f, ensure_ascii=False, indent=2)
        if verbose:
            print(f"   💾 Saved: {ner_output}")
            
    except FileNotFoundError:
        print(f"❌ ERROR: File not found: {data_file}")
        return None
    except Exception as e:
        print(f"❌ ERROR in NER: {e}")
        return None
    
    # ========================================
    # STEP 2: Relation Extraction
    # ========================================
    if verbose:
        print("\n" + "-" * 80)
        print("⚙️  [2/5] Relation Extraction (RE)")
        print("-" * 80)
    
    extractor = RelationExtractor()
    re_results = []
    
    for doc in ner_results:
        relations = extractor.extract_relations_from_doc(doc['text'], doc['entities'])
        re_results.append({
            'doc_id': doc['doc_id'],
            'title': doc['title'],
            'entities': doc['entities'],
            'relations': relations
        })
    
    # Stats
    relation_types = defaultdict(int)
    for doc in re_results:
        for rel in doc['relations']:
            relation_types[rel['relation']] += 1
    
    if verbose:
        print(f"✅ Extracted: {sum(relation_types.values())} relations")
        print(f"   Relation types: {dict(relation_types)}")
    
    # Save RE results
    with open(re_output, 'w', encoding='utf-8') as f:
        json.dump(re_results, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"   💾 Saved: {re_output}")
    
    # ========================================
    # STEP 3: KG Assembly
    # ========================================
    if verbose:
        print("\n" + "-" * 80)
        print("⚙️  [3/5] Knowledge Graph Assembly")
        print("-" * 80)
    
    kg = KnowledgeGraph()
    kg.build_from_re_results(re_results)
    
    # Export to JSON
    kg.export_to_json(kg_output)
    
    # Get stats
    kg_stats = kg.get_statistics()
    
    if verbose:
        print(f"✅ Built KG: {kg_stats['num_nodes']} nodes, {kg_stats['num_edges']} edges")
    
    # ========================================
    # STEP 4: Filter KG
    # ========================================
    if verbose:
        print("\n" + "-" * 80)
        print("⚙️  [4/5] Filtering Knowledge Graph")
        print("-" * 80)
    
    try:
        filter_knowledge_graph(
            kg_path=kg_output,
            output_path=kg_filtered_output,
            min_degree=2,
            remove_isolated=True
        )
        
        if verbose:
            print(f"✅ Filtered KG saved to: {kg_filtered_output}")
            
    except Exception as e:
        print(f"❌ ERROR in filtering: {e}")
        return None
    
    # ========================================
    # STEP 5: Visualize
    # ========================================
    if verbose:
        print("\n" + "-" * 80)
        print("⚙️  [5/5] Visualizing Knowledge Graph")
        print("-" * 80)
    
    try:
        # Analyze
        stats = analyze_filtered_graph(kg_filtered_output)
        
        # Visualize
        visualize_filtered_kg(
            kg_path=kg_filtered_output,
            output_path=viz_output,
            title=f"Knowledge Graph: {silo_name.replace('_', ' ').title()}"
        )
        
        if verbose:
            print(f"✅ Visualization saved to: {viz_output}")
            print(f"\n📊 Final KG Statistics:")
            print(f"   • Nodes: {stats['num_nodes']}")
            print(f"   • Edges: {stats['num_edges']}")
            print(f"   • Density: {stats['density']:.4f}")
            print(f"   • Connected Components: {stats['num_components']}")
            
    except Exception as e:
        print(f"❌ ERROR in visualization: {e}")
        stats = None
    
    # ========================================
    # Summary
    # ========================================
    elapsed = time.time() - start_time
    
    if verbose:
        print("\n" + "=" * 80)
        print(f"✅ KG '{silo_name}' COMPLETED in {elapsed:.2f}s")
        print("=" * 80)
    
    return {
        'silo_name': silo_name,
        'data_file': data_file,
        'stats': stats,
        'elapsed_time': elapsed,
        'outputs': {
            'ner': ner_output,
            're': re_output,
            'kg': kg_output,
            'kg_filtered': kg_filtered_output,
            'graphml': graphml_output,
            'visualization': viz_output
        }
    }


def run_multi_silo(silos_config, verbose=True):
    """
    Chạy pipeline cho nhiều silos
    
    Args:
        silos_config: List of (data_file, silo_name) tuples
        verbose: Print chi tiết
    
    Returns:
        dict: Results cho tất cả silos
    """
    
    print("=" * 80)
    print("🌐 MULTI-SILO KNOWLEDGE GRAPH CONSTRUCTION")
    print("=" * 80)
    print(f"\n📊 Number of silos: {len(silos_config)}")
    for data_file, silo_name in silos_config:
        print(f"   • {silo_name}: {data_file}")
    
    overall_start = time.time()
    results = []
    
    # Build KG cho từng silo
    for i, (data_file, silo_name) in enumerate(silos_config, 1):
        print(f"\n{'=' * 80}")
        print(f"Processing Silo {i}/{len(silos_config)}")
        print(f"{'=' * 80}")
        
        result = build_single_kg(data_file, silo_name, verbose=verbose)
        if result:
            results.append(result)
    
    # Overall summary
    overall_elapsed = time.time() - overall_start
    
    print("\n" + "=" * 80)
    print("🎉 ALL SILOS COMPLETED")
    print("=" * 80)
    print(f"\n⏱️  Total time: {overall_elapsed:.2f}s")
    print(f"📊 Successfully built: {len(results)}/{len(silos_config)} KGs\n")
    
    # Print summary table
    print("Summary:")
    print("-" * 80)
    for result in results:
        stats = result['stats']
        if stats:
            print(f"  {result['silo_name']:25} | "
                  f"Nodes: {stats['num_nodes']:4} | "
                  f"Edges: {stats['num_edges']:4} | "
                  f"Time: {result['elapsed_time']:.1f}s")
    print("-" * 80)
    
    return {
        'results': results,
        'total_time': overall_elapsed,
        'num_silos': len(results)
    }


if __name__ == '__main__':
    """
    Main entry point - Tạo 2 KG riêng biệt cho 2 file JSON
    """
    
    # Định nghĩa 2 silos
    silos = [
        ('data_HUIT/cam_nang_tuyen_sinh_2.json', 'cam_nang_tuyen_sinh'),
        ('data_HUIT/so_tay_sinh_vien_2.json', 'so_tay_sinh_vien'),
    ]
    
    # Chạy pipeline cho tất cả silos
    results = run_multi_silo(silos, verbose=True)
    
    print("\n" + "=" * 80)
    print("📁 OUTPUT FILES:")
    print("=" * 80)
    for result in results['results']:
        print(f"\n{result['silo_name'].upper()}:")
        for key, path in result['outputs'].items():
            if os.path.exists(path):
                print(f"  ✅ {key:15} : {path}")
            else:
                print(f"  ⚠️  {key:15} : {path} (not found)")
    
    print("\n" + "=" * 80)
    print("✅ DONE! Bạn có 2 KG riêng biệt:")
    print("   1. cam_nang_tuyen_sinh_kg_filtered.json")
    print("   2. so_tay_sinh_vien_kg_filtered.json")
    print("=" * 80)
