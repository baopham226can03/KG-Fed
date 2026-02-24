"""
Phase 3 - Federated Aggregation
Aggregate mathematical abstractions từ multiple silos WITHOUT sharing raw graph data
"""

import json
import numpy as np
from collections import defaultdict
import os


def load_local_results(silo_paths):
    """
    Load local training results từ nhiều silos
    
    Args:
        silo_paths: List of paths to local_results.json files
    
    Returns:
        list: Local results từ tất cả silos
    """
    print("=" * 80)
    print("📥 LOADING LOCAL RESULTS")
    print("=" * 80)
    
    all_results = []
    
    for path in silo_paths:
        print(f"\nLoading: {path}")
        
        if not os.path.exists(path):
            print(f"  ❌ File not found!")
            continue
        
        with open(path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        print(f"  ✅ Loaded: {results['silo_name']}")
        print(f"     • Nodes: {results['num_nodes']}")
        print(f"     • Edges: {results['num_edges']}")
        print(f"     • Embedding dim: {results['embedding_dim']}")
        
        all_results.append(results)
    
    print(f"\n📊 Total silos loaded: {len(all_results)}")
    
    return all_results


def aggregate_spectral_summaries(all_results):
    """
    Aggregate spectral summaries từ multiple silos
    
    Strategy: Weighted average by graph size (num_nodes)
    
    Mathematical justification:
    - Eigenvalues reflect graph structure at different scales
    - Weighted average preserves global spectral properties
    - Larger graphs have more influence (proportional to size)
    
    Returns:
        dict: Aggregated spectral summary
    """
    print("\n" + "=" * 80)
    print("🔢 AGGREGATING SPECTRAL SUMMARIES")
    print("=" * 80)
    
    # Filter silos có spectral summary
    valid_results = [r for r in all_results if r['spectral_summary'] is not None]
    
    if not valid_results:
        print("⚠️  No valid spectral summaries to aggregate")
        return None
    
    # Calculate weights (proportional to graph size)
    total_nodes = sum(r['num_nodes'] for r in valid_results)
    weights = [r['num_nodes'] / total_nodes for r in valid_results]
    
    print("\nWeights (by graph size):")
    for r, w in zip(valid_results, weights):
        print(f"  • {r['silo_name']:25} : {w:.4f} (n={r['num_nodes']})")
    
    # Check if all silos have same k
    k_values = [r['spectral_summary']['k'] for r in valid_results]
    if len(set(k_values)) > 1:
        print(f"\n⚠️  Warning: Different k values across silos: {k_values}")
        k = min(k_values)
        print(f"   Using k = {k}")
    else:
        k = k_values[0]
    
    # Aggregate eigenvalues (weighted average)
    aggregated_eigenvalues = np.zeros(k)
    for r, w in zip(valid_results, weights):
        eigenvalues = np.array(r['spectral_summary']['eigenvalues'][:k])
        aggregated_eigenvalues += w * eigenvalues
    
    # Aggregate eigenvectors (weighted average, then orthonormalize)
    # Note: This is approximate, true eigenvector aggregation is complex
    aggregated_eigenvectors = None  # Skipping for simplicity
    
    # Compute global metrics
    aggregated_spectral_gap = float(aggregated_eigenvalues[1] - aggregated_eigenvalues[0]) if k >= 2 else 0.0
    aggregated_algebraic_connectivity = float(aggregated_eigenvalues[1]) if k >= 2 else 0.0
    
    aggregated_summary = {
        'k': k,
        'eigenvalues': aggregated_eigenvalues.tolist(),
        'spectral_gap': aggregated_spectral_gap,
        'algebraic_connectivity': aggregated_algebraic_connectivity,
        'aggregation_weights': dict(zip([r['silo_name'] for r in valid_results], weights)),
        'num_silos': len(valid_results)
    }
    
    print("\n✅ Aggregated Spectral Summary:")
    print(f"   • Eigenvalues: {aggregated_eigenvalues[:5]}")
    print(f"   • Spectral gap: {aggregated_spectral_gap:.4f}")
    print(f"   • Algebraic connectivity: {aggregated_algebraic_connectivity:.4f}")
    
    # Compare with individual silos
    print("\n📊 Comparison:")
    print("   Silo                      | Alg. Connectivity | Spectral Gap")
    print("   " + "-" * 70)
    for r in valid_results:
        print(f"   {r['silo_name']:25} | "
              f"{r['spectral_summary']['algebraic_connectivity']:17.4f} | "
              f"{r['spectral_summary']['spectral_gap']:12.4f}")
    print("   " + "-" * 70)
    print(f"   {'GLOBAL (Aggregated)':25} | "
          f"{aggregated_algebraic_connectivity:17.4f} | "
          f"{aggregated_spectral_gap:12.4f}")
    
    return aggregated_summary


def aggregate_structure_proxies(all_results):
    """
    Aggregate structure proxies từ multiple silos
    
    Strategy: FedAvg - Weighted average class-wise embeddings
    
    Mathematical justification:
    - Each silo has class-wise statistics (mean, std)
    - Aggregate by weighted average (proportional to class count)
    - Preserves neighborhood structure without sharing nodes
    
    Returns:
        dict: Aggregated structure proxies
    """
    print("\n" + "=" * 80)
    print("🏗️  AGGREGATING STRUCTURE PROXIES")
    print("=" * 80)
    
    # Collect all entity types across silos
    all_entity_types = set()
    for r in all_results:
        all_entity_types.update(r['structure_proxies']['class_wise_stats'].keys())
    
    print(f"\n📊 Entity types across all silos: {sorted(all_entity_types)}")
    
    # Aggregate class-wise statistics
    aggregated_class_stats = {}
    
    for etype in sorted(all_entity_types):
        print(f"\n  Aggregating: {etype}")
        
        # Collect stats from silos that have this entity type
        etype_stats = []
        etype_weights = []
        
        for r in all_results:
            if etype in r['structure_proxies']['class_wise_stats']:
                stats = r['structure_proxies']['class_wise_stats'][etype]
                count = stats['count']
                etype_stats.append(stats)
                etype_weights.append(count)
                print(f"    • {r['silo_name']:25} : {count:3} nodes")
        
        if not etype_stats:
            continue
        
        # Normalize weights
        total_count = sum(etype_weights)
        weights = [c / total_count for c in etype_weights]
        
        # Weighted average of means
        mean_dim = len(etype_stats[0]['mean'])
        aggregated_mean = np.zeros(mean_dim)
        for stats, w in zip(etype_stats, weights):
            aggregated_mean += w * np.array(stats['mean'])
        
        # Weighted average of stds (approximate)
        aggregated_std = np.zeros(mean_dim)
        for stats, w in zip(etype_stats, weights):
            aggregated_std += w * np.array(stats['std'])
        
        aggregated_class_stats[etype] = {
            'mean': aggregated_mean.tolist(),
            'std': aggregated_std.tolist(),
            'total_count': total_count,
            'num_silos': len(etype_stats)
        }
        
        print(f"    → Aggregated: {total_count} total nodes from {len(etype_stats)} silos")
    
    # Aggregate global statistics
    total_nodes = sum(r['num_nodes'] for r in all_results)
    weights = [r['num_nodes'] / total_nodes for r in all_results]
    
    embedding_dim = all_results[0]['embedding_dim']
    global_mean = np.zeros(embedding_dim)
    global_std = np.zeros(embedding_dim)
    
    for r, w in zip(all_results, weights):
        global_mean += w * np.array(r['structure_proxies']['global_stats']['mean'])
        global_std += w * np.array(r['structure_proxies']['global_stats']['std'])
    
    aggregated_proxies = {
        'class_wise_stats': aggregated_class_stats,
        'global_stats': {
            'mean': global_mean.tolist(),
            'std': global_std.tolist(),
            'total_nodes': total_nodes,
            'embedding_dim': embedding_dim
        },
        'num_silos': len(all_results)
    }
    
    print(f"\n✅ Aggregated Structure Proxies:")
    print(f"   • Total entity types: {len(aggregated_class_stats)}")
    print(f"   • Total nodes: {total_nodes}")
    print(f"   • Embedding dim: {embedding_dim}")
    
    return aggregated_proxies


def compute_federation_metrics(all_results, aggregated_spectral, aggregated_proxies):
    """
    Compute metrics để đánh giá federated learning quality
    
    Returns:
        dict: Federation metrics
    """
    print("\n" + "=" * 80)
    print("📈 COMPUTING FEDERATION METRICS")
    print("=" * 80)
    
    # Data heterogeneity metrics
    graph_sizes = [r['num_nodes'] for r in all_results]
    density_variation = np.std(graph_sizes) / np.mean(graph_sizes) if len(graph_sizes) > 1 else 0.0
    
    # Training quality metrics
    final_losses = [r['training_stats']['final_loss'] for r in all_results]
    avg_loss = np.mean(final_losses)
    loss_variance = np.var(final_losses)
    
    # Spectral diversity
    if aggregated_spectral:
        local_connectivities = [
            r['spectral_summary']['algebraic_connectivity'] 
            for r in all_results if r['spectral_summary']
        ]
        connectivity_variance = np.var(local_connectivities) if local_connectivities else 0.0
    else:
        connectivity_variance = None
    
    metrics = {
        'num_silos': len(all_results),
        'total_nodes': sum(r['num_nodes'] for r in all_results),
        'total_edges': sum(r['num_edges'] for r in all_results),
        'graph_size_variance': float(density_variation),
        'avg_final_loss': float(avg_loss),
        'loss_variance': float(loss_variance),
        'connectivity_variance': float(connectivity_variance) if connectivity_variance is not None else None,
        'entity_type_coverage': {
            etype: stats['num_silos'] 
            for etype, stats in aggregated_proxies['class_wise_stats'].items()
        }
    }
    
    print("\n📊 Federation Quality Metrics:")
    print(f"   • Number of silos: {metrics['num_silos']}")
    print(f"   • Total nodes: {metrics['total_nodes']}")
    print(f"   • Total edges: {metrics['total_edges']}")
    print(f"   • Graph size variance: {metrics['graph_size_variance']:.4f}")
    print(f"   • Avg final loss: {metrics['avg_final_loss']:.4f}")
    print(f"   • Loss variance: {metrics['loss_variance']:.4f}")
    if metrics['connectivity_variance'] is not None:
        print(f"   • Connectivity variance: {metrics['connectivity_variance']:.4f}")
    
    print("\n📊 Entity Type Coverage (# silos):")
    for etype, n_silos in metrics['entity_type_coverage'].items():
        print(f"   • {etype:15} : {n_silos}/{metrics['num_silos']} silos")
    
    return metrics


def federated_aggregation_pipeline(silo_paths, output_dir='outputs'):
    """
    Complete federated aggregation pipeline
    
    Steps:
    1. Load local results từ tất cả silos
    2. Aggregate spectral summaries (weighted by graph size)
    3. Aggregate structure proxies (FedAvg class-wise)
    4. Compute federation metrics
    5. Save aggregated results
    
    Returns:
        dict: Aggregated results
    """
    print("=" * 80)
    print("🌐 FEDERATED AGGREGATION PIPELINE")
    print("=" * 80)
    print("\nPrivacy-Preserving Strategy:")
    print("  ✅ NO raw edges/nodes shared between silos")
    print("  ✅ Only mathematical abstractions transmitted:")
    print("     • Spectral summaries (eigenvalues)")
    print("     • Structure proxies (class-wise statistics)")
    print()
    
    # Load local results
    all_results = load_local_results(silo_paths)
    
    if not all_results:
        print("\n❌ No valid results loaded. Exiting.")
        return None
    
    # Aggregate spectral summaries
    aggregated_spectral = aggregate_spectral_summaries(all_results)
    
    # Aggregate structure proxies
    aggregated_proxies = aggregate_structure_proxies(all_results)
    
    # Compute federation metrics
    federation_metrics = compute_federation_metrics(
        all_results, 
        aggregated_spectral, 
        aggregated_proxies
    )
    
    # Package results
    federated_results = {
        'aggregation_method': 'FedAvg (weighted by graph size)',
        'num_silos': len(all_results),
        'silo_names': [r['silo_name'] for r in all_results],
        'aggregated_spectral_summary': aggregated_spectral,
        'aggregated_structure_proxies': aggregated_proxies,
        'federation_metrics': federation_metrics,
        'privacy_preserving': True,
        'raw_data_shared': False
    }
    
    # Save results
    output_path = f"{output_dir}/federated_aggregated_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(federated_results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("✅ FEDERATED AGGREGATION COMPLETED")
    print("=" * 80)
    print(f"\n💾 Saved to: {output_path}")
    
    return federated_results


if __name__ == '__main__':
    """
    Main: Aggregate mathematical abstractions từ 2 silos
    """
    
    # Configuration
    silo_paths = [
        'outputs/cam_nang_tuyen_sinh_local_results.json',
        'outputs/so_tay_sinh_vien_local_results.json'
    ]
    
    # Run federated aggregation
    results = federated_aggregation_pipeline(silo_paths)
    
    if results:
        print("\n" + "=" * 80)
        print("🎉 SUCCESS: Global Knowledge Constructed")
        print("=" * 80)
        print("\n📊 Global Knowledge Summary:")
        print(f"   • Aggregated from {results['num_silos']} silos")
        print(f"   • Total nodes: {results['federation_metrics']['total_nodes']}")
        print(f"   • Total edges: {results['federation_metrics']['total_edges']}")
        print(f"   • Privacy preserved: {results['privacy_preserving']}")
        print(f"   • Raw data shared: {results['raw_data_shared']}")
        
        if results['aggregated_spectral_summary']:
            print(f"\n   Spectral Properties (Global):")
            print(f"   • Algebraic connectivity: {results['aggregated_spectral_summary']['algebraic_connectivity']:.4f}")
            print(f"   • Spectral gap: {results['aggregated_spectral_summary']['spectral_gap']:.4f}")
        
        print(f"\n   Structure Knowledge:")
        print(f"   • Entity types: {len(results['aggregated_structure_proxies']['class_wise_stats'])}")
        print(f"   • Entity type coverage:")
        for etype, n in results['federation_metrics']['entity_type_coverage'].items():
            print(f"     - {etype:15} : {n}/{results['num_silos']} silos")
        
        print("\n" + "=" * 80)
        print("🎯 FEDERATED LEARNING PIPELINE COMPLETED!")
        print("=" * 80)
        print("\n✅ Phase 1: KG Construction → DONE")
        print("✅ Phase 2: Local GNN Training → DONE")
        print("✅ Phase 3: Federated Aggregation → DONE")
        print("\n🚀 Ready for downstream tasks:")
        print("   • Node classification")
        print("   • Link prediction")
        print("   • Graph-level tasks")
        print("   • Cross-silo knowledge transfer")
        print("=" * 80)
