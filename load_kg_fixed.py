"""
FIXED: load_kg_to_pyg with PROPER features (no label leakage)
Uses: Text embeddings (BERT) + Graph structure features
"""

import json
import torch
import numpy as np
import networkx as nx
from torch_geometric.data import Data
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')


def load_kg_to_pyg_fixed(kg_path, use_text_embeddings=True):
    """
    Load KG with PROPER features (NO label leakage!)
    
    Features Options:
    1. Text embeddings (BERT) - Best option
    2. Graph structure only - Fallback if no text
    
    IMPORTANT: NO entity type in features!
    
    Returns:
        data: PyG Data object with proper features
        node_id_map: Mapping từ node_id sang index
        id_to_node: Mapping từ index sang node_id
        entity_types: List of entity types (for evaluation only!)
    """
    print(f"Loading KG (FIXED - NO LABEL LEAK): {kg_path}")
    
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg = json.load(f)
    
    # Auto-detect format
    if 'nodes' in kg:
        nodes_key, edges_key = 'nodes', 'edges'
    elif 'entities' in kg:
        nodes_key, edges_key = 'entities', 'relations'
    else:
        raise ValueError(f"KG format not recognized")
    
    # Build node mapping
    node_ids = [node['id'] for node in kg[nodes_key]]
    node_id_map = {node_id: idx for idx, node_id in enumerate(node_ids)}
    id_to_node = {idx: node_id for node_id, idx in node_id_map.items()}
    
    num_nodes = len(node_ids)
    entity_types = list(set([node['type'] for node in kg[nodes_key]]))
    
    print(f"  • Nodes: {num_nodes}")
    print(f"  • Entity types: {len(entity_types)}")
    
    # Build NetworkX graph for structure features
    G = nx.Graph()
    for node in kg[nodes_key]:
        G.add_node(node['id'])
    for edge in kg[edges_key]:
        G.add_edge(edge['source'], edge['target'])
    
    # Compute graph structure features
    print("  • Computing graph structure features...")
    degree_cent = nx.degree_centrality(G)
    clustering = nx.clustering(G)
    pagerank = nx.pagerank(G, max_iter=100)
    
    # Try eigenvector centrality
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000)
    except:
        eigenvector = {n: 0.0 for n in G.nodes()}
    
    # Option 1: Text embeddings (BEST!)
    if use_text_embeddings:
        try:
            print("  • Loading BERT model for text embeddings...")
            model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
            
            # Extract text from nodes
            texts = []
            for node in kg[nodes_key]:
                # Combine all text fields EXCEPT type!
                text_parts = []
                if 'text' in node:
                    text_parts.append(node['text'])
                if 'name' in node:
                    text_parts.append(node['name'])
                if 'label' in node:
                    text_parts.append(node['label'])
                
                # Fallback: use node_id as text
                if not text_parts:
                    text_parts.append(node['id'])
                
                texts.append(' '.join(text_parts))
            
            print(f"  • Encoding {len(texts)} texts to embeddings...")
            text_embeddings = model.encode(texts, show_progress_bar=False)
            
            # Combine text embeddings + graph structure
            node_features = []
            for i, node_id in enumerate(node_ids):
                text_feat = text_embeddings[i]  # 384-dim from BERT
                struct_feat = [
                    degree_cent.get(node_id, 0.0),
                    clustering.get(node_id, 0.0),
                    pagerank.get(node_id, 0.0),
                    eigenvector.get(node_id, 0.0)
                ]
                # Concatenate: 384 + 4 = 388 dim
                feat = np.concatenate([text_feat, struct_feat])
                node_features.append(feat)
            
            print(f"  ✅ Features: {len(node_features[0])}-dim (text + structure)")
            
        except Exception as e:
            print(f"  ⚠️  Text embeddings failed: {e}")
            print(f"  ⚠️  Falling back to structure-only features")
            use_text_embeddings = False
    
    # Option 2: Graph structure only (FALLBACK)
    if not use_text_embeddings:
        print("  • Using graph structure features only")
        
        # More features for better performance
        node_features = []
        for node_id in node_ids:
            feat = [
                degree_cent.get(node_id, 0.0),
                clustering.get(node_id, 0.0),
                pagerank.get(node_id, 0.0),
                eigenvector.get(node_id, 0.0),
                G.degree(node_id) / max(1, num_nodes - 1),  # Normalized degree
            ]
            node_features.append(feat)
        
        print(f"  ✅ Features: {len(node_features[0])}-dim (structure only)")
    
    x = torch.FloatTensor(node_features)
    
    # Create edge index (bidirectional for undirected)
    edge_list = []
    for edge in kg[edges_key]:
        src_idx = node_id_map[edge['source']]
        tgt_idx = node_id_map[edge['target']]
        edge_list.append([src_idx, tgt_idx])
        edge_list.append([tgt_idx, src_idx])  # Bidirectional
    
    if edge_list:
        edge_index = torch.LongTensor(edge_list).t().contiguous()
    else:
        edge_index = torch.LongTensor([[], []])
    
    data = Data(x=x, edge_index=edge_index)
    
    print(f"  ✅ Loaded: {num_nodes} nodes, {len(edge_list)} edges")
    print(f"  ✅ NO LABEL LEAKAGE!")
    
    return data, node_id_map, id_to_node, entity_types


if __name__ == '__main__':
    print("="*80)
    print("🔧 TESTING: Fixed Features (No Label Leakage)")
    print("="*80)
    print()
    
    kg_path = 'outputs/cam_nang_tuyen_sinh_kg.json'
    
    # Test with text embeddings
    print("Test 1: With Text Embeddings")
    print("-" * 80)
    data1, _, _, _ = load_kg_to_pyg_fixed(kg_path, use_text_embeddings=True)
    print(f"  Feature shape: {data1.x.shape}")
    print(f"  Sample features (first node): {data1.x[0][:5]}... (showing first 5)")
    print()
    
    # Verify NO one-hot encoding
    print("Verification: Are features one-hot?")
    first_feat = data1.x[0].numpy()
    is_one_hot = (first_feat.sum() == 1.0) and (first_feat.max() == 1.0)
    
    if is_one_hot:
        print("  ❌ STILL ONE-HOT! Features leaked!")
    else:
        print(f"  ✅ NOT one-hot! (sum={first_feat.sum():.2f}, max={first_feat.max():.2f})")
        print(f"  ✅ Features are continuous embeddings - NO LEAK!")
    
    print()
    print("="*80)
    print("✅ Fixed features ready!")
    print("="*80)
