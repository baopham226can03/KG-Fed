"""
Phase 2 - GNN Training (Local) - PEAK OPTIMIZED VERSION
Train advanced GNN models (Transformer, GAT v2, Deep GCN, Super Ensemble)
Extract features cho Federated Learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data
import networkx as nx
import numpy as np
import json
from scipy.sparse.linalg import eigsh
from scipy import sparse
from collections import defaultdict
import time
import sys
import os

# Import FIXED KG loader (no label leakage!)
from load_kg_fixed import load_kg_to_pyg_fixed

# Import peak models
try:
    from peak_1_advanced_models import get_peak_model, SuperEnsembleModel
    PEAK_MODELS_AVAILABLE = True
    print("✓ Peak advanced models loaded!")
except ImportError:
    PEAK_MODELS_AVAILABLE = False
    print("⚠️ Peak models not available, using baseline GCN/GAT")


class GCN(nn.Module):
    """Graph Convolutional Network"""
    
    def __init__(self, input_dim, hidden_dim=64, output_dim=32, num_layers=2, dropout=0.5):
        super(GCN, self).__init__()
        
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        self.convs.append(GCNConv(hidden_dim, output_dim))
        self.dropout = dropout
    
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.convs[-1](x, edge_index)
        return x


class GAT(nn.Module):
    """Graph Attention Network"""
    
    def __init__(self, input_dim, hidden_dim=64, output_dim=32, num_layers=2, 
                 heads=4, dropout=0.5):
        super(GAT, self).__init__()
        
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout))
        
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout))
        
        self.convs.append(GATConv(hidden_dim * heads, output_dim, heads=1, dropout=dropout))
        self.dropout = dropout
    
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.convs[-1](x, edge_index)
        return x


def load_kg_to_pyg(kg_path):
    """
    FIXED: Load KG with PROPER features (NO LABEL LEAKAGE!)
    
    Uses text embeddings + graph structure features
    NO entity type in features!
    
    Returns:
        data: PyG Data object with proper features
        node_id_map: Mapping từ node_id sang index
        id_to_node: Mapping từ index sang node_id
        entity_types: List of entity types (for evaluation only!)
    """
    # Use fixed loader (no label leakage!)
    return load_kg_to_pyg_fixed(kg_path, use_text_embeddings=True)


def compute_spectral_summary(kg_path, k=10):
    """
    Tính spectral summary: top-k eigenpairs của Laplacian
    Supports both 'nodes'/'edges' and 'entities'/'relations' formats
    
    Mathematical Abstraction cho Federated Learning:
    - Không share raw edges/nodes
    - Share eigenvalues + eigenvectors (nắm "shape" của graph)
    
    Args:
        kg_path: Path to KG JSON
        k: Number of top eigenpairs
    
    Returns:
        dict: Spectral summary
    """
    print(f"\nComputing Spectral Summary (top-{k} eigenpairs)...")
    
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg = json.load(f)
    
    # Auto-detect format
    if 'nodes' in kg:
        nodes_key, edges_key = 'nodes', 'edges'
    elif 'entities' in kg:
        nodes_key, edges_key = 'entities', 'relations'
    else:
        raise ValueError(f"KG format not recognized. Expected 'nodes'/'edges' or 'entities'/'relations', got: {list(kg.keys())}")
    
    # Build NetworkX graph
    G = nx.DiGraph()
    for node in kg[nodes_key]:
        G.add_node(node['id'])
    
    for edge in kg[edges_key]:
        G.add_edge(edge['source'], edge['target'])
    
    # Convert to undirected for Laplacian
    G_undirected = G.to_undirected()
    
    num_nodes = G_undirected.number_of_nodes()
    k = min(k, num_nodes - 2)  # Ensure k < n
    
    if num_nodes < 3:
        print(f"  ⚠️  Graph too small ({num_nodes} nodes), skipping spectral analysis")
        return None
    
    # Compute Laplacian matrix
    L = nx.laplacian_matrix(G_undirected)
    
    # Compute top-k smallest eigenpairs
    # Laplacian có eigenvalues >= 0, smallest eigenpairs = lowest frequencies
    try:
        eigenvalues, eigenvectors = eigsh(L.astype(float), k=k, which='SM')
        
        spectral_summary = {
            'num_nodes': num_nodes,
            'num_edges': G.number_of_edges(),
            'k': k,
            'eigenvalues': eigenvalues.tolist(),
            'eigenvectors': eigenvectors.tolist(),
            'spectral_gap': float(eigenvalues[1] - eigenvalues[0]) if k >= 2 else 0.0,
            'algebraic_connectivity': float(eigenvalues[1]) if k >= 2 else 0.0
        }
        
        print(f"  ✅ Computed spectral summary:")
        print(f"     • Eigenvalues (top-{k}): {eigenvalues[:5]}")
        print(f"     • Spectral gap: {spectral_summary['spectral_gap']:.4f}")
        print(f"     • Algebraic connectivity: {spectral_summary['algebraic_connectivity']:.4f}")
        
        return spectral_summary
        
    except Exception as e:
        print(f"  ❌ Error computing eigenpairs: {e}")
        return None


def train_gnn_local(data, model_type='super_ensemble', epochs=100, lr=0.001, hidden_dim=256, seed=None):
    """
    Train GNN locally trên 1 KG - PEAK OPTIMIZED VERSION
    
    Unsupervised training với reconstruction loss (link prediction)
    
    Args:
        model_type: 'super_ensemble', 'transformer', 'gatv2', 'deep_gcn', 'GCN', 'GAT'
        hidden_dim: 256 for peak models (vs 64 baseline)
        lr: 0.001 for peak models (vs 0.01 baseline)
        seed: Random seed for reproducibility (optional)
    
    Returns:
        model: Trained GNN
        embeddings: Node embeddings
        training_stats: Training statistics
    """
    import random
    
    # Set seeds if provided
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
    
    print(f"\nTraining {model_type} locally...")
    print(f"  • Epochs: {epochs}")
    print(f"  • Learning rate: {lr}")
    print(f"  • Hidden dim: {hidden_dim}")
    
    input_dim = data.x.shape[1]
    output_dim = 64  # Increased from 32 for peak models
    
    # Initialize model - try peak models first
    if PEAK_MODELS_AVAILABLE and model_type in ['super_ensemble', 'transformer', 'gatv2', 'deep_gcn']:
        try:
            model, num_params = get_peak_model(
                model_type,
                in_channels=input_dim,
                hidden_channels=hidden_dim,
                out_channels=output_dim
            )
            print(f"  ✓ Using PEAK model with {num_params:,} parameters")
        except Exception as e:
            print(f"  ⚠️ Peak model failed: {e}")
            print(f"  Falling back to baseline GCN")
            model = GCN(input_dim=input_dim, hidden_dim=64, output_dim=32)
            output_dim = 32
    elif model_type == 'GCN':
        model = GCN(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    elif model_type == 'GAT':
        model = GAT(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    else:
        print(f"  ⚠️ Unknown model type: {model_type}, using GCN")
        model = GCN(input_dim=input_dim, hidden_dim=64, output_dim=32)
        output_dim = 32
    
    # Use AdamW optimizer (better than Adam)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Unsupervised training: link prediction
    # Positive samples: existing edges
    # Negative samples: random non-edges
    
    edge_index = data.edge_index
    num_nodes = data.x.shape[0]
    
    training_stats = {
        'losses': [],
        'epoch_times': []
    }
    
    model.train()
    for epoch in range(epochs):
        start_time = time.time()
        
        optimizer.zero_grad()
        
        # Forward pass
        z = model(data.x, edge_index)
        
        # Link prediction loss (inner product)
        # Positive edges
        pos_edge_index = edge_index
        pos_scores = (z[pos_edge_index[0]] * z[pos_edge_index[1]]).sum(dim=1)
        pos_loss = -torch.log(torch.sigmoid(pos_scores) + 1e-15).mean()
        
        # Negative edges (random sampling) - SEEDED
        num_neg_samples = edge_index.shape[1]
        # Create generator with seed for reproducibility
        if seed is not None:
            generator = torch.Generator()
            generator.manual_seed(seed + epoch)  # Different seed per epoch
            neg_edge_index = torch.randint(0, num_nodes, (2, num_neg_samples), generator=generator)
        else:
            neg_edge_index = torch.randint(0, num_nodes, (2, num_neg_samples))
        neg_scores = (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=1)
        neg_loss = -torch.log(1 - torch.sigmoid(neg_scores) + 1e-15).mean()
        
        loss = pos_loss + neg_loss
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        epoch_time = time.time() - start_time
        training_stats['losses'].append(float(loss.item()))
        training_stats['epoch_times'].append(epoch_time)
        
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f} | Time: {epoch_time:.3f}s")
    
    # Get final embeddings
    model.eval()
    with torch.no_grad():
        embeddings = model(data.x, edge_index)
    
    training_stats['final_loss'] = float(loss.item())
    training_stats['total_time'] = sum(training_stats['epoch_times'])
    training_stats['avg_epoch_time'] = np.mean(training_stats['epoch_times'])
    
    print(f"  ✅ Training completed:")
    print(f"     • Final loss: {training_stats['final_loss']:.4f}")
    print(f"     • Total time: {training_stats['total_time']:.2f}s")
    print(f"     • Avg epoch time: {training_stats['avg_epoch_time']:.3f}s")
    
    return model, embeddings, training_stats


def extract_structure_proxies(embeddings, data, entity_types, id_to_node, kg_path):
    """
    Extract structure proxies: class-wise statistics
    Supports both 'nodes'/'edges' and 'entities'/'relations' formats
    
    Mathematical Abstraction cho Federated Learning:
    - Class-wise mean/std embeddings
    - Neighborhood statistics
    - Không share raw node embeddings
    
    Returns:
        dict: Structure proxies
    """
    print("\nExtracting Structure Proxies...")
    
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg = json.load(f)
    
    # Auto-detect format
    if 'nodes' in kg:
        nodes_key = 'nodes'
    elif 'entities' in kg:
        nodes_key = 'entities'
    else:
        raise ValueError(f"KG format not recognized. Expected 'nodes' or 'entities', got: {list(kg.keys())}")
    
    # Build entity type mapping
    node_types = {}
    for node in kg[nodes_key]:
        node_idx = list(id_to_node.keys())[list(id_to_node.values()).index(node['id'])]
        node_types[node_idx] = node['type']
    
    # Class-wise statistics
    class_embeddings = defaultdict(list)
    for idx, emb in enumerate(embeddings):
        etype = node_types[idx]
        class_embeddings[etype].append(emb.numpy())
    
    structure_proxies = {
        'class_wise_stats': {},
        'global_stats': {}
    }
    
    # Compute class-wise mean/std
    for etype, embs in class_embeddings.items():
        embs_array = np.array(embs)
        structure_proxies['class_wise_stats'][etype] = {
            'mean': embs_array.mean(axis=0).tolist(),
            'std': embs_array.std(axis=0).tolist(),
            'count': len(embs)
        }
        print(f"  • {etype}: {len(embs)} nodes")
    
    # Global statistics
    all_embs = embeddings.numpy()
    structure_proxies['global_stats'] = {
        'mean': all_embs.mean(axis=0).tolist(),
        'std': all_embs.std(axis=0).tolist(),
        'num_nodes': all_embs.shape[0],
        'embedding_dim': all_embs.shape[1]
    }
    
    print(f"  ✅ Extracted structure proxies for {len(class_embeddings)} entity types")
    
    return structure_proxies


def train_local_silo(kg_path, silo_name, model_type='super_ensemble', epochs=100, 
                     spectral_k=10, output_dir='outputs'):
    """
    Complete local training pipeline cho 1 silo - PEAK OPTIMIZED VERSION
    
    Steps:
    1. Load KG → PyG Data
    2. Train GNN (Peak models: Super Ensemble, Transformer, GAT v2, Deep GCN)
    3. Extract spectral summary (Laplacian eigenpairs)
    4. Extract structure proxies (class-wise embeddings)
    
    Args:
        model_type: 'super_ensemble' (default), 'transformer', 'gatv2', 'deep_gcn', 'GCN', 'GAT'
    
    Returns:
        dict: Local training results
    """
    print("=" * 80)
    print(f"🚀 LOCAL TRAINING (PEAK): {silo_name.upper()}")
    print("=" * 80)
    
    start_time = time.time()
    
    # Load KG
    data, node_id_map, id_to_node, entity_types = load_kg_to_pyg(kg_path)
    
    # Compute spectral summary
    spectral_summary = compute_spectral_summary(kg_path, k=spectral_k)
    
    # Train GNN
    model, embeddings, training_stats = train_gnn_local(
        data, 
        model_type=model_type, 
        epochs=epochs
    )
    
    # Extract structure proxies
    structure_proxies = extract_structure_proxies(
        embeddings, 
        data, 
        entity_types, 
        id_to_node,
        kg_path
    )
    
    elapsed = time.time() - start_time
    
    # Save results
    results = {
        'silo_name': silo_name,
        'kg_path': kg_path,
        'model_type': model_type,
        'num_nodes': data.x.shape[0],
        'num_edges': data.edge_index.shape[1],
        'embedding_dim': embeddings.shape[1],
        'spectral_summary': spectral_summary,
        'structure_proxies': structure_proxies,
        'training_stats': training_stats,
        'total_time': elapsed
    }
    
    # Save to JSON (mathematical abstractions only, no raw data)
    output_path = f"{output_dir}/{silo_name}_local_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Local training completed in {elapsed:.2f}s")
    print(f"💾 Results saved to: {output_path}")
    
    return results, model, embeddings


if __name__ == '__main__':
    """
    Main: Train GNN locally trên 2 silos - PEAK OPTIMIZED VERSION
    """
    
    print("=" * 80)
    print("🎯 PHASE 2: LOCAL GNN TRAINING (PEAK OPTIMIZED)")
    print("=" * 80)
    print("\nStrategy:")
    print("  1. Train PEAK models (Super Ensemble/Transformer) locally trên mỗi silo")
    print("  2. Use AUGMENTED datasets (3x larger)")
    print("  3. Extract mathematical abstractions:")
    print("     • Spectral summaries (Laplacian eigenpairs)")
    print("     • Structure proxies (class-wise embeddings)")
    print("  4. KHÔNG share raw edges/nodes")
    print()
    
    # PEAK CONFIGURATION
    USE_AUGMENTED = True  # Use augmented datasets (3x larger)
    USE_FILTERED = True   # Fallback to filtered if augmented not available
    
    if USE_AUGMENTED:
        # Try augmented datasets first (from peak_2_quick_augmentation.py)
        silos = [
            ('outputs/kg_cam_nang_tuyen_sinh_super_aug.json', 'cam_nang_tuyen_sinh'),
            ('outputs/kg_so_tay_sinh_vien_super_aug.json', 'so_tay_sinh_vien'),
        ]
        
        # Check if augmented files exist
        import os
        all_exist = all(os.path.exists(path) for path, _ in silos)
        
        if not all_exist:
            print("⚠️  Augmented datasets not found. Using original filtered datasets.")
            print("   To create augmented datasets: python peak_2_quick_augmentation.py")
            USE_AUGMENTED = False
    
    if not USE_AUGMENTED and USE_FILTERED:
        # Fallback to filtered datasets
        silos = [
            ('outputs/cam_nang_tuyen_sinh_kg_filtered.json', 'cam_nang_tuyen_sinh'),
            ('outputs/so_tay_sinh_vien_kg_filtered.json', 'so_tay_sinh_vien'),
        ]
    
    # PEAK MODEL CONFIGURATION (from peak #1 and peak #3)
    MODEL_TYPE = 'super_ensemble'  # Peak model! (or 'transformer', 'gatv2', 'deep_gcn', 'GCN', 'GAT')
    EPOCHS = 100          # Good balance for peak models
    SPECTRAL_K = 10       # Increased from 5 (more spectral information)
    
    print(f"Configuration:")
    print(f"  • Model: {MODEL_TYPE}")
    print(f"  • Epochs: {EPOCHS}")
    print(f"  • Spectral K: {SPECTRAL_K}")
    print(f"  • Augmented data: {USE_AUGMENTED}")
    print()
    
    all_results = []
    
    # Train each silo locally
    for kg_path, silo_name in silos:
        results, model, embeddings = train_local_silo(
            kg_path=kg_path,
            silo_name=silo_name,
            model_type=MODEL_TYPE,
            epochs=EPOCHS,
            spectral_k=SPECTRAL_K
        )
        all_results.append(results)
        print()
    
    # Summary
    print("=" * 80)
    print("✅ ALL LOCAL TRAINING COMPLETED")
    print("=" * 80)
    print("\nSummary:")
    print("-" * 80)
    for res in all_results:
        print(f"  {res['silo_name']:25} | "
              f"Nodes: {res['num_nodes']:3} | "
              f"Edges: {res['num_edges']:3} | "
              f"Loss: {res['training_stats']['final_loss']:.4f} | "
              f"Time: {res['total_time']:.1f}s")
    print("-" * 80)
    
    print("\n📊 Mathematical Abstractions (Ready for Federation):")
    for res in all_results:
        print(f"\n  {res['silo_name'].upper()}:")
        if res['spectral_summary']:
            print(f"    • Spectral: {res['spectral_summary']['k']} eigenpairs")
            print(f"    • Algebraic connectivity: {res['spectral_summary']['algebraic_connectivity']:.4f}")
        print(f"    • Structure proxies: {len(res['structure_proxies']['class_wise_stats'])} entity types")
        print(f"    • Embedding dim: {res['embedding_dim']}")
    
    print("\n" + "=" * 80)
    print("🎯 NEXT STEP: Federated Aggregation (Phase 3)")
    print("   → Aggregate spectral summaries + structure proxies")
    print("   → WITHOUT sharing raw graph data")
    print("=" * 80)
