"""
COMPLETE PIPELINE - pFGL-BizKG
Secure Knowledge Graph Federation with Privacy-Preserving Federated Learning

Full Pipeline:
    Phase 1: Multi-Silo KG Construction
    Phase 2: Local GNN Training (GCN/GAT)
    Phase 3: Federated Aggregation (FedSSP + FedSpray + FedVN)
    Phase 4: Evaluation (Node Classification, Link Prediction, Privacy Testing)
"""

import subprocess
import time
import json
import os


def run_phase(phase_name, script_path, description):
    """Run a single phase and measure time"""
    print("\n" + "=" * 80)
    print(f"🚀 RUNNING: {phase_name}")
    print("=" * 80)
    print(f"Description: {description}")
    print(f"Script: {script_path}")
    print()
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            ['python', script_path],
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=300  # 5 minutes timeout
        )
        
        elapsed = time.time() - start_time
        
        # Print output
        if result.stdout:
            print(result.stdout)
        
        if result.returncode != 0:
            print(f"\n❌ ERROR in {phase_name}")
            if result.stderr:
                print("STDERR:", result.stderr)
            return False, elapsed
        
        print(f"\n✅ {phase_name} completed in {elapsed:.2f}s")
        return True, elapsed
    
    except subprocess.TimeoutExpired:
        print(f"\n⏱️  TIMEOUT: {phase_name} exceeded 5 minutes")
        return False, time.time() - start_time
    
    except Exception as e:
        print(f"\n❌ EXCEPTION: {e}")
        return False, time.time() - start_time


def main():
    """
    Run complete pFGL-BizKG pipeline
    """
    print("=" * 80)
    print("🌐 pFGL-BizKG: SECURE KNOWLEDGE GRAPH FEDERATION")
    print("=" * 80)
    print("\nComplete Federated Learning Pipeline for Multi-Silo Knowledge Graphs")
    print("Privacy-Preserving | No Raw Data Sharing | Mathematical Abstractions Only")
    print()
    
    # Pipeline definition
    pipeline = [
        {
            'name': 'Phase 1: Multi-Silo KG Construction',
            'script': 'run_multi_silo.py',
            'description': 'Build separate KGs from multiple data sources (NER→RE→Assembly→Filtering)'
        },
        {
            'name': 'Phase 2: Local GNN Training',
            'script': 'phase2_gnn_training.py',
            'description': 'Train GCN/GAT locally on each KG, extract spectral summaries + structure proxies'
        },
        {
            'name': 'Phase 3.1: Federated Aggregation (FedSSP + FedSpray)',
            'script': 'phase3_federated_aggregation.py',
            'description': 'Aggregate spectral summaries and structure proxies via FedAvg'
        },
        {
            'name': 'Phase 3.2: FedVN (Virtual Nodes)',
            'script': 'phase3_fedvn.py',
            'description': 'Create virtual anchor nodes for distribution alignment'
        },
        {
            'name': 'Phase 4: Evaluation',
            'script': 'phase4_evaluation.py',
            'description': 'Downstream tasks: Node Classification, Link Prediction, Privacy Testing'
        }
    ]
    
    # Run pipeline
    results = []
    total_start = time.time()
    
    for phase in pipeline:
        success, elapsed = run_phase(
            phase_name=phase['name'],
            script_path=phase['script'],
            description=phase['description']
        )
        
        results.append({
            'phase': phase['name'],
            'success': success,
            'time': elapsed
        })
        
        # Stop if phase fails
        if not success:
            print("\n" + "=" * 80)
            print(f"❌ PIPELINE STOPPED: {phase['name']} failed")
            print("=" * 80)
            break
        
        # Small delay between phases
        time.sleep(0.5)
    
    total_elapsed = time.time() - total_start
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 PIPELINE SUMMARY")
    print("=" * 80)
    print()
    
    all_success = all(r['success'] for r in results)
    
    for result in results:
        status = "✅" if result['success'] else "❌"
        print(f"{status} {result['phase']:50} {result['time']:6.2f}s")
    
    print()
    print(f"Total time: {total_elapsed:.2f}s")
    
    if all_success:
        print("\n" + "=" * 80)
        print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        
        # Load and display key metrics
        try:
            print("\n📊 KEY METRICS:")
            print()
            
            # Phase 1: KG sizes
            kg_files = [
                'outputs/cam_nang_tuyen_sinh_kg.json',
                'outputs/so_tay_sinh_vien_kg.json'
            ]
            
            total_nodes = 0
            total_edges = 0
            
            for kg_file in kg_files:
                if os.path.exists(kg_file):
                    with open(kg_file, 'r', encoding='utf-8') as f:
                        kg = json.load(f)
                        nodes = len(kg['nodes'])
                        edges = len(kg['edges'])
                        total_nodes += nodes
                        total_edges += edges
                        silo_name = kg_file.split('/')[-1].replace('_kg.json', '')
                        print(f"   • {silo_name:25} : {nodes:3} nodes, {edges:3} edges")
            
            print(f"\n   Total across silos: {total_nodes} nodes, {total_edges} edges")
            
            # Phase 3: Federation metrics
            fed_file = 'outputs/federated_aggregated_results.json'
            if os.path.exists(fed_file):
                with open(fed_file, 'r', encoding='utf-8') as f:
                    fed_results = json.load(f)
                    ac = fed_results['federation_metrics']['global_algebraic_connectivity']
                    print(f"\n   • Global Algebraic Connectivity: {ac:.4f}")
            
            # Phase 3.2: FedVN
            fedvn_file = 'outputs/fedvn_results.json'
            if os.path.exists(fedvn_file):
                with open(fedvn_file, 'r', encoding='utf-8') as f:
                    fedvn = json.load(f)
                    num_vn = sum(vn['num_nodes'] for vn in fedvn['virtual_nodes'].values())
                    print(f"   • Virtual Nodes Created: {num_vn}")
                    
                    if fedvn['alignment_metrics']['global']:
                        mean_loss = fedvn['alignment_metrics']['global']['mean_alignment_loss']
                        print(f"   • Mean Alignment Loss: {mean_loss:.4f}")
            
            # Phase 4: Evaluation
            eval_file = 'outputs/evaluation_results.json'
            if os.path.exists(eval_file):
                with open(eval_file, 'r', encoding='utf-8') as f:
                    eval_results = json.load(f)
                    
                    if 'aggregate' in eval_results['node_classification']:
                        nc_f1 = eval_results['node_classification']['aggregate']['avg_f1']
                        print(f"\n   • Node Classification F1: {nc_f1:.4f}")
                    
                    if 'aggregate' in eval_results['link_prediction']:
                        lp_auc = eval_results['link_prediction']['aggregate']['avg_auc_roc']
                        print(f"   • Link Prediction AUC: {lp_auc:.4f}")
                    
                    if 'aggregate' in eval_results['membership_inference']:
                        privacy = eval_results['membership_inference']['aggregate']['avg_privacy_score']
                        print(f"   • Privacy Score: {privacy:.4f}")
        
        except Exception as e:
            print(f"\n⚠️  Could not load metrics: {e}")
        
        print("\n" + "=" * 80)
        print("📁 OUTPUT FILES:")
        print("=" * 80)
        print("\nAll results are saved in outputs/ directory:")
        print("   • *_kg.json - Knowledge graphs")
        print("   • *_kg.graphml - Graph visualizations")
        print("   • *_local_results.json - Local GNN training results")
        print("   • federated_aggregated_results.json - FedSSP + FedSpray")
        print("   • fedvn_results.json - Virtual nodes")
        print("   • evaluation_results.json - Downstream task metrics")
        
        print("\n" + "=" * 80)
        print("🎓 NEXT STEPS:")
        print("=" * 80)
        print("""
1. Analyze outputs/ directory for detailed results
2. Visualize KGs using *.graphml files (import into Gephi/Cytoscape)
3. Compare metrics across silos (heterogeneity analysis)
4. Implement Differential Privacy (add Gaussian noise to aggregations)
5. Add more downstream tasks (entity linking, relation prediction)
6. Compare with baselines (centralized, local-only)
        """)
        
        print("\n" + "=" * 80)
        print("✅ pFGL-BizKG: COMPLETE PIPELINE EXECUTED")
        print("=" * 80)
    
    else:
        print("\n" + "=" * 80)
        print("❌ PIPELINE FAILED")
        print("=" * 80)
        print("\nCheck error messages above for details")
    
    # Save pipeline results
    pipeline_results = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_time': total_elapsed,
        'success': all_success,
        'phases': results
    }
    
    with open('outputs/pipeline_results.json', 'w', encoding='utf-8') as f:
        json.dump(pipeline_results, f, indent=2)
    
    print(f"\n💾 Pipeline results saved to: outputs/pipeline_results.json")


if __name__ == '__main__':
    main()
