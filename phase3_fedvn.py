"""
Phase 3.5 - FedVN: Virtual Nodes для Distribution Alignment
Tạo virtual anchor nodes để align distributions giữa các silos
"""

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from sklearn.cluster import KMeans
import os


def create_virtual_nodes(all_local_results, num_virtual_nodes=10, method='kmeans'):
    """
    Create virtual anchor nodes từ local embeddings
    
    Strategy: 
    - Cluster tất cả class-wise embeddings
    - Centers = virtual nodes
    - Each silo learns to align với virtual nodes
    
    Args:
        all_local_results: List of local training results
        num_virtual_nodes: Number of virtual nodes per entity type
        method: 'kmeans' or 'random'
    
    Returns:
        dict: Virtual nodes cho mỗi entity type
    """
    print("\n" + "=" * 80)
    print("🎯 CREATING VIRTUAL NODES (FedVN)")
    print("=" * 80)
    print(f"\nMethod: {method}")
    print(f"Virtual nodes per entity type: {num_virtual_nodes}")
    
    # Collect all entity types
    all_entity_types = set()
    for result in all_local_results:
        all_entity_types.update(result['structure_proxies']['class_wise_stats'].keys())
    
    print(f"\nEntity types: {sorted(all_entity_types)}")
    
    virtual_nodes = {}
    
    for etype in sorted(all_entity_types):
        print(f"\n  Creating virtual nodes for: {etype}")
        
        # Collect all embeddings for this entity type across silos
        all_embeddings = []
        silo_counts = []
        
        for result in all_local_results:
            if etype in result['structure_proxies']['class_wise_stats']:
                stats = result['structure_proxies']['class_wise_stats'][etype]
                mean_emb = np.array(stats['mean'])
                count = stats['count']
                
                # Add mean embedding (weighted by count)
                for _ in range(min(count, 10)):  # Cap at 10 to avoid domination
                    all_embeddings.append(mean_emb)
                
                silo_counts.append(count)
                print(f"    • {result['silo_name']:25} : {count:3} nodes")
        
        if not all_embeddings:
            print(f"    ⚠️  No embeddings found, skipping")
            continue
        
        all_embeddings = np.array(all_embeddings)
        
        # Create virtual nodes
        if method == 'kmeans':
            # K-means clustering to find representative centers
            k = min(num_virtual_nodes, len(all_embeddings))
            if k < 2:
                # Not enough data for clustering
                virtual_nodes[etype] = {
                    'centers': all_embeddings.tolist(),
                    'num_nodes': len(all_embeddings),
                    'method': 'mean'
                }
            else:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(all_embeddings)
                centers = kmeans.cluster_centers_
                
                virtual_nodes[etype] = {
                    'centers': centers.tolist(),
                    'num_nodes': k,
                    'method': 'kmeans',
                    'inertia': float(kmeans.inertia_)
                }
                print(f"    ✅ Created {k} virtual nodes (inertia: {kmeans.inertia_:.4f})")
        
        elif method == 'random':
            # Random sampling
            k = min(num_virtual_nodes, len(all_embeddings))
            indices = np.random.choice(len(all_embeddings), k, replace=False)
            centers = all_embeddings[indices]
            
            virtual_nodes[etype] = {
                'centers': centers.tolist(),
                'num_nodes': k,
                'method': 'random'
            }
            print(f"    ✅ Created {k} virtual nodes (random)")
    
    print(f"\n✅ Created virtual nodes for {len(virtual_nodes)} entity types")
    
    return virtual_nodes


def compute_distribution_alignment(local_embeddings, virtual_nodes, entity_type):
    """
    Tính distribution alignment loss giữa local embeddings và virtual nodes
    
    Loss: MMD (Maximum Mean Discrepancy) or KL divergence
    
    Args:
        local_embeddings: Local class-wise embeddings
        virtual_nodes: Virtual node centers
        entity_type: Entity type
    
    Returns:
        float: Alignment loss
    """
    if entity_type not in virtual_nodes:
        return 0.0
    
    # Convert to tensors
    local_mean = torch.tensor(local_embeddings['mean'], dtype=torch.float32)
    virtual_centers = torch.tensor(virtual_nodes[entity_type]['centers'], dtype=torch.float32)
    
    # Compute MMD (simplified by comparing means)
    # Distance from local mean to nearest virtual center
    distances = torch.cdist(local_mean.unsqueeze(0), virtual_centers)
    min_distance = distances.min()
    
    return float(min_distance.item())


def evaluate_distribution_shift(all_local_results, virtual_nodes):
    """
    Đánh giá distribution shift giữa local distributions và virtual nodes
    
    Returns:
        dict: Alignment metrics
    """
    print("\n" + "=" * 80)
    print("📊 EVALUATING DISTRIBUTION ALIGNMENT")
    print("=" * 80)
    
    alignment_metrics = {
        'per_silo': {},
        'per_entity_type': defaultdict(list),
        'global': {}
    }
    
    for result in all_local_results:
        silo_name = result['silo_name']
        silo_alignment = {}
        
        print(f"\n  {silo_name}:")
        
        for etype, stats in result['structure_proxies']['class_wise_stats'].items():
            if etype not in virtual_nodes:
                continue
            
            alignment_loss = compute_distribution_alignment(stats, virtual_nodes, etype)
            silo_alignment[etype] = alignment_loss
            alignment_metrics['per_entity_type'][etype].append(alignment_loss)
            
            print(f"    • {etype:15} : alignment loss = {alignment_loss:.4f}")
        
        avg_alignment = np.mean(list(silo_alignment.values())) if silo_alignment else 0.0
        alignment_metrics['per_silo'][silo_name] = {
            'per_type': silo_alignment,
            'average': float(avg_alignment)
        }
    
    # Global statistics
    all_losses = []
    for losses in alignment_metrics['per_entity_type'].values():
        all_losses.extend(losses)
    
    if all_losses:
        alignment_metrics['global'] = {
            'mean_alignment_loss': float(np.mean(all_losses)),
            'std_alignment_loss': float(np.std(all_losses)),
            'max_alignment_loss': float(np.max(all_losses)),
            'min_alignment_loss': float(np.min(all_losses))
        }
        
        print(f"\n📊 Global Alignment Metrics:")
        print(f"   • Mean loss: {alignment_metrics['global']['mean_alignment_loss']:.4f}")
        print(f"   • Std loss: {alignment_metrics['global']['std_alignment_loss']:.4f}")
        print(f"   • Max loss: {alignment_metrics['global']['max_alignment_loss']:.4f}")
        print(f"   • Min loss: {alignment_metrics['global']['min_alignment_loss']:.4f}")
    
    return alignment_metrics


def fedvn_pipeline(local_results_paths, num_virtual_nodes=10, output_dir='outputs'):
    """
    Complete FedVN pipeline
    
    Steps:
    1. Load local results
    2. Create virtual nodes (clustering)
    3. Evaluate distribution alignment
    4. Save virtual nodes
    
    Returns:
        dict: FedVN results
    """
    print("=" * 80)
    print("🌐 FedVN PIPELINE")
    print("=" * 80)
    print("\nFedVN: Virtual Nodes for Distribution Alignment")
    print("Purpose: Minimize distribution shift between heterogeneous silos")
    print()
    
    # Load local results
    print("Loading local results...")
    all_local_results = []
    for path in local_results_paths:
        with open(path, 'r', encoding='utf-8') as f:
            result = json.load(f)
            all_local_results.append(result)
        print(f"  ✅ Loaded: {result['silo_name']}")
    
    # Create virtual nodes
    virtual_nodes = create_virtual_nodes(
        all_local_results,
        num_virtual_nodes=num_virtual_nodes,
        method='kmeans'
    )
    
    # Evaluate alignment
    alignment_metrics = evaluate_distribution_shift(all_local_results, virtual_nodes)
    
    # Package results
    fedvn_results = {
        'method': 'FedVN',
        'num_virtual_nodes_per_type': num_virtual_nodes,
        'virtual_nodes': virtual_nodes,
        'alignment_metrics': alignment_metrics,
        'num_silos': len(all_local_results),
        'silo_names': [r['silo_name'] for r in all_local_results]
    }
    
    # Save results
    output_path = f"{output_dir}/fedvn_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(fedvn_results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("✅ FedVN PIPELINE COMPLETED")
    print("=" * 80)
    print(f"\n💾 Saved to: {output_path}")
    
    print("\n📊 Summary:")
    print(f"   • Virtual node types: {len(virtual_nodes)}")
    print(f"   • Total virtual nodes: {sum(vn['num_nodes'] for vn in virtual_nodes.values())}")
    print(f"   • Silos aligned: {len(all_local_results)}")
    if alignment_metrics['global']:
        print(f"   • Mean alignment loss: {alignment_metrics['global']['mean_alignment_loss']:.4f}")
    
    return fedvn_results


if __name__ == '__main__':
    """
    Main: Create virtual nodes and evaluate alignment
    """
    
    # Configuration
    local_results_paths = [
        'outputs/cam_nang_tuyen_sinh_local_results.json',
        'outputs/so_tay_sinh_vien_local_results.json'
    ]
    
    NUM_VIRTUAL_NODES = 5  # Per entity type
    
    # Run FedVN pipeline
    results = fedvn_pipeline(
        local_results_paths=local_results_paths,
        num_virtual_nodes=NUM_VIRTUAL_NODES
    )
    
    print("\n" + "=" * 80)
    print("🎯 INTERPRETATION:")
    print("=" * 80)
    print("""
Virtual Nodes serve as:
1. **Anchor points**: Common reference points across silos
2. **Distribution alignment**: Minimize distribution shift
3. **Privacy preserving**: Share only cluster centers, not raw embeddings

Lower alignment loss = Better distribution alignment between silos
    """)
    
    print("=" * 80)
    print("✅ Phase 3 COMPLETE: FedSSP + FedSpray + FedVN")
    print("=" * 80)
