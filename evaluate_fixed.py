"""
FINAL EVALUATION: With FIXED features (NO label leakage!)
Evaluate Super Ensemble GNN on node classification
"""

import json
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Import fixed loader
from load_kg_fixed import load_kg_to_pyg_fixed

# Import peak models
try:
    from peak_1_advanced_models import SuperEnsembleModel
    PEAK_AVAILABLE = True
except:
    PEAK_AVAILABLE = False


def evaluate_node_classification(kg_path, model_path=None, num_runs=5, seeds=[42, 123, 456, 789, 1024]):
    """
    Evaluate node classification with FIXED features
    
    Args:
        kg_path: Path to KG
        model_path: Path to trained model (optional, can train from scratch)
        num_runs: Number of runs for confidence intervals
        seeds: List of random seeds
        
    Returns:
        dict: Evaluation results
    """
    print(f"\n{'='*80}")
    print(f"📊 EVALUATING (FIXED FEATURES - NO LEAK): {kg_path}")
    print(f"{'='*80}\n")
    
    # Load KG with FIXED features
    data, node_id_map, id_to_node, entity_types = load_kg_to_pyg_fixed(kg_path, use_text_embeddings=True)
    
    print(f"  • Features: {data.x.shape[1]}-dim")
    print(f"  • Nodes: {data.x.shape[0]}")
    print(f"  • Entity types: {len(entity_types)}")
    
    # Create labels
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg = json.load(f)
    
    nodes_key = 'nodes' if 'nodes' in kg else 'entities'
    
    type_to_idx = {t: i for i, t in enumerate(entity_types)}
    labels = []
    for node in kg[nodes_key]:
        labels.append(type_to_idx[node['type']])
    labels = torch.LongTensor(labels)
    
    print(f"  • Labels shape: {labels.shape}")
    
    # Run multiple times for confidence intervals
    all_f1 = []
    all_acc = []
    all_precision = []
    all_recall = []
    
    for run_idx, seed in enumerate(seeds[:num_runs]):
        print(f"\n--- Run {run_idx+1}/{num_runs} (seed={seed}) ---")
        
        # Set seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Train/test split (80/20)
        # Check if stratification is possible
        unique, counts = np.unique(labels.numpy(), return_counts=True)
        can_stratify = all(c >= 2 for c in counts)
        
        train_idx, test_idx = train_test_split(
            np.arange(len(labels)),
            test_size=0.2,
            random_state=seed,
            stratify=labels.numpy() if can_stratify else None
        )
        
        train_mask = torch.zeros(len(labels), dtype=torch.bool)
        test_mask = torch.zeros(len(labels), dtype=torch.bool)
        train_mask[train_idx] = True
        test_mask[test_idx] = True
        
        # Option 1: Load pre-trained model
        if model_path and PEAK_AVAILABLE:
            try:
                print(f"  • Loading pre-trained Super Ensemble...")
                model = SuperEnsembleModel(
                    in_channels=data.x.shape[1],
                    hidden_channels=512,
                    out_channels=len(entity_types),
                    num_heads=8,
                    num_layers=4
                )
                checkpoint = torch.load(model_path, weights_only=True)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                print(f"  ✓ Model loaded successfully")
            except Exception as e:
                print(f"  ⚠️  Failed to load model: {e}")
                print(f"  → Training from scratch...")
                model = None
        else:
            model = None
        
        # Option 2: Train from scratch (simple GNN for quick results)
        if model is None:
            print(f"  • Training simple GCN from scratch...")
            from torch_geometric.nn import GCNConv
            
            class SimpleGCN(torch.nn.Module):
                def __init__(self, in_dim, hidden_dim, out_dim):
                    super().__init__()
                    self.conv1 = GCNConv(in_dim, hidden_dim)
                    self.conv2 = GCNConv(hidden_dim, out_dim)
                
                def forward(self, x, edge_index):
                    x = F.relu(self.conv1(x, edge_index))
                    x = F.dropout(x, p=0.5, training=self.training)
                    x = self.conv2(x, edge_index)
                    return x
            
            model = SimpleGCN(data.x.shape[1], 256, len(entity_types))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
            
            # Train for 200 epochs
            model.train()
            for epoch in range(200):
                optimizer.zero_grad()
                out = model(data.x, data.edge_index)
                loss = F.cross_entropy(out[train_mask], labels[train_mask])
                loss.backward()
                optimizer.step()
                
                if (epoch + 1) % 50 == 0:
                    print(f"    Epoch {epoch+1}/200 | Loss: {loss.item():.4f}")
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            preds = logits.argmax(dim=-1)
        
        # Compute metrics on test set
        y_true = labels[test_mask].numpy()
        y_pred = preds[test_mask].numpy()
        
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        
        print(f"  ✓ F1={f1:.4f}, Acc={acc:.4f}, P={precision:.4f}, R={recall:.4f}")
        
        all_f1.append(f1)
        all_acc.append(acc)
        all_precision.append(precision)
        all_recall.append(recall)
    
    # Aggregate results
    results = {
        'kg': kg_path,
        'num_nodes': int(data.x.shape[0]),
        'num_features': int(data.x.shape[1]),
        'num_classes': len(entity_types),
        'num_runs': num_runs,
        'f1_mean': float(np.mean(all_f1)),
        'f1_std': float(np.std(all_f1)),
        'f1_min': float(np.min(all_f1)),
        'f1_max': float(np.max(all_f1)),
        'accuracy_mean': float(np.mean(all_acc)),
        'precision_mean': float(np.mean(all_precision)),
        'recall_mean': float(np.mean(all_recall)),
        'all_f1_scores': [float(x) for x in all_f1]
    }
    
    print(f"\n{'='*80}")
    print(f"📈 FINAL RESULTS (FIXED FEATURES - NO LEAK)")
    print(f"{'='*80}")
    print(f"  F1-Score:    {results['f1_mean']:.4f} ± {results['f1_std']:.4f}")
    print(f"  Range:       [{results['f1_min']:.4f}, {results['f1_max']:.4f}]")
    print(f"  Accuracy:    {results['accuracy_mean']:.4f}")
    print(f"  Precision:   {results['precision_mean']:.4f}")
    print(f"  Recall:      {results['recall_mean']:.4f}")
    print(f"{'='*80}\n")
    
    return results


if __name__ == '__main__':
    print("\n" + "="*80)
    print("🔬 FINAL EVALUATION: FIXED FEATURES (NO LABEL LEAKAGE!)")
    print("="*80 + "\n")
    
    # Evaluate on ORIGINAL KGs (100% real data)
    kg_files = [
        'outputs/cam_nang_tuyen_sinh_kg.json',
        'outputs/so_tay_sinh_vien_kg.json'
    ]
    
    all_results = []
    
    for kg_file in kg_files:
        results = evaluate_node_classification(
            kg_path=kg_file,
            model_path=None,  # Train from scratch
            num_runs=5,
            seeds=[42, 123, 456, 789, 1024]
        )
        all_results.append(results)
    
    # Compute average
    avg_f1 = np.mean([r['f1_mean'] for r in all_results])
    
    print("\n" + "="*80)
    print("🎯 OVERALL SUMMARY")
    print("="*80)
    print(f"\nDataset Results:")
    for r in all_results:
        dataset_name = r['kg'].split('/')[-1].replace('_kg.json', '')
        print(f"  • {dataset_name}: F1 = {r['f1_mean']:.4f} ± {r['f1_std']:.4f}")
    
    print(f"\n  📊 AVERAGE F1: {avg_f1:.4f}")
    
    # Compare vs baseline
    baseline_f1 = 0.68
    improvement = ((avg_f1 - baseline_f1) / baseline_f1) * 100
    
    print(f"\n  vs Baseline (F1={baseline_f1}):")
    if improvement > 0:
        print(f"    ✅ Improvement: +{improvement:.1f}%")
    else:
        print(f"    ❌ Degradation: {improvement:.1f}%")
    
    # Save results
    output = {
        'evaluation_type': 'FIXED_FEATURES_NO_LEAK',
        'datasets': all_results,
        'average_f1': float(avg_f1),
        'baseline_f1': baseline_f1,
        'improvement_pct': float(improvement)
    }
    
    with open('outputs/evaluation_fixed_final.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Results saved to: outputs/evaluation_fixed_final.json")
    print("="*80 + "\n")
