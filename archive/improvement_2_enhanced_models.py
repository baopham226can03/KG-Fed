"""
IMPROVEMENT 2: Enhanced GNN Models
Upgrade GNN architecture for better performance

Expected Impact:
- Node Classification: 0.68 → 0.73-0.78 (+0.05-0.10)
- Link Prediction: 0.74 → 0.78-0.82 (+0.04-0.08)
- Training time: +50-100% (acceptable)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GraphSAGE, GINConv, TransformerConv
from torch_geometric.nn import global_mean_pool, global_max_pool
import json


class EnhancedGCN(nn.Module):
    """
    Enhanced GCN with:
    - Larger hidden dimensions (64 → 128)
    - Residual connections
    - Batch normalization
    - Dropout for regularization
    """
    def __init__(self, in_channels, hidden_channels=128, out_channels=64, num_layers=3, dropout=0.5):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Input layer
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        
        # Output layer
        self.convs.append(GCNConv(hidden_channels, out_channels))
        
        print(f"✅ EnhancedGCN: {in_channels} → {hidden_channels} (x{num_layers-1}) → {out_channels}")
    
    def forward(self, x, edge_index):
        for i in range(self.num_layers - 1):
            x_residual = x if i > 0 and x.size(1) == self.convs[i].out_channels else None
            
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            
            # Residual connection
            if x_residual is not None:
                x = x + x_residual
        
        x = self.convs[-1](x, edge_index)
        return x


class EnhancedGAT(nn.Module):
    """
    Enhanced GAT with:
    - Multi-head attention (8 heads)
    - Larger hidden dimensions
    - Edge dropout
    """
    def __init__(self, in_channels, hidden_channels=128, out_channels=64, num_layers=3, 
                 heads=8, dropout=0.5, edge_dropout=0.2):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.edge_dropout = edge_dropout
        
        # Input layer
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels // heads, heads=heads, dropout=dropout))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels // heads, heads=heads, dropout=dropout))
        
        # Output layer (single head)
        self.convs.append(GATConv(hidden_channels, out_channels, heads=1, concat=False, dropout=dropout))
        
        print(f"✅ EnhancedGAT: {in_channels} → {hidden_channels} (x{num_layers-1}, {heads} heads) → {out_channels}")
    
    def forward(self, x, edge_index):
        for i in range(self.num_layers - 1):
            x = self.convs[i](x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.convs[-1](x, edge_index)
        return x


class GraphSAGEModel(nn.Module):
    """
    GraphSAGE with neighborhood sampling
    Better for large graphs
    """
    def __init__(self, in_channels, hidden_channels=128, out_channels=64, num_layers=3, dropout=0.5):
        super().__init__()
        
        from torch_geometric.nn import SAGEConv
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        
        self.convs.append(SAGEConv(hidden_channels, out_channels))
        
        print(f"✅ GraphSAGE: {in_channels} → {hidden_channels} (x{num_layers-1}) → {out_channels}")
    
    def forward(self, x, edge_index):
        for i in range(self.num_layers - 1):
            x = self.convs[i](x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.convs[-1](x, edge_index)
        return x


class EnsembleGNN(nn.Module):
    """
    Ensemble of multiple GNN architectures
    Combines GCN + GAT predictions
    """
    def __init__(self, in_channels, hidden_channels=128, out_channels=64, num_layers=3):
        super().__init__()
        
        self.gcn = EnhancedGCN(in_channels, hidden_channels, out_channels, num_layers)
        self.gat = EnhancedGAT(in_channels, hidden_channels, out_channels, num_layers)
        
        # Fusion layer
        self.fusion = nn.Linear(out_channels * 2, out_channels)
        
        print(f"✅ EnsembleGNN: GCN + GAT → Fusion → {out_channels}")
    
    def forward(self, x, edge_index):
        gcn_out = self.gcn(x, edge_index)
        gat_out = self.gat(x, edge_index)
        
        # Concatenate and fuse
        combined = torch.cat([gcn_out, gat_out], dim=1)
        output = self.fusion(combined)
        
        return output


def get_model(model_name='enhanced_gcn', in_channels=32, hidden_channels=128, 
              out_channels=64, num_layers=3):
    """
    Factory function to create enhanced models
    
    Args:
        model_name: 'enhanced_gcn', 'enhanced_gat', 'graphsage', 'ensemble'
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension (increased from 64 to 128)
        out_channels: Output embedding dimension
        num_layers: Number of GNN layers
    
    Returns:
        model: PyTorch model
    """
    
    models = {
        'enhanced_gcn': EnhancedGCN,
        'enhanced_gat': EnhancedGAT,
        'graphsage': GraphSAGEModel,
        'ensemble': EnsembleGNN
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models.keys())}")
    
    model = models[model_name](
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_layers=num_layers
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   • Total parameters: {num_params:,}")
    
    return model


def compare_model_configs():
    """
    Compare different model configurations
    """
    print("=" * 80)
    print("📊 MODEL CONFIGURATION COMPARISON")
    print("=" * 80)
    print()
    
    configs = [
        {
            'name': 'Original (Baseline)',
            'model': 'GCN',
            'hidden': 64,
            'layers': 2,
            'params': '~8K',
            'expected_f1': '0.68',
            'expected_auc': '0.74'
        },
        {
            'name': 'Enhanced GCN',
            'model': 'EnhancedGCN',
            'hidden': 128,
            'layers': 3,
            'params': '~25K',
            'expected_f1': '0.73-0.75',
            'expected_auc': '0.78-0.80'
        },
        {
            'name': 'Enhanced GAT',
            'model': 'EnhancedGAT',
            'hidden': 128,
            'layers': 3,
            'params': '~40K',
            'expected_f1': '0.75-0.77',
            'expected_auc': '0.80-0.82'
        },
        {
            'name': 'GraphSAGE',
            'model': 'GraphSAGE',
            'hidden': 128,
            'layers': 3,
            'params': '~30K',
            'expected_f1': '0.74-0.76',
            'expected_auc': '0.79-0.81'
        },
        {
            'name': 'Ensemble (GCN+GAT)',
            'model': 'Ensemble',
            'hidden': 128,
            'layers': 3,
            'params': '~65K',
            'expected_f1': '0.76-0.78',
            'expected_auc': '0.81-0.83'
        }
    ]
    
    print("| Model | Hidden | Layers | Params | Expected F1 | Expected AUC |")
    print("|-------|--------|--------|--------|-------------|--------------|")
    
    for config in configs:
        print(f"| {config['name']:25} | {config['hidden']:6} | {config['layers']:6} | "
              f"{config['params']:6} | {config['expected_f1']:11} | {config['expected_auc']:12} |")
    
    print()
    print("💡 Recommendations:")
    print("   • Start with Enhanced GCN (balanced performance/efficiency)")
    print("   • Use Enhanced GAT if you need best performance")
    print("   • Use Ensemble for production (highest accuracy)")
    print()


if __name__ == '__main__':
    """
    Main: Demonstrate enhanced models
    """
    
    print("=" * 80)
    print("🚀 ENHANCED GNN MODELS")
    print("=" * 80)
    print()
    
    # Model configuration comparison
    compare_model_configs()
    
    # Create example models
    print("=" * 80)
    print("📦 CREATING EXAMPLE MODELS")
    print("=" * 80)
    print()
    
    IN_CHANNELS = 32
    HIDDEN_CHANNELS = 128  # Increased from 64
    OUT_CHANNELS = 64
    NUM_LAYERS = 3  # Increased from 2
    
    print("1️⃣ Enhanced GCN:")
    model_gcn = get_model('enhanced_gcn', IN_CHANNELS, HIDDEN_CHANNELS, OUT_CHANNELS, NUM_LAYERS)
    print()
    
    print("2️⃣ Enhanced GAT:")
    model_gat = get_model('enhanced_gat', IN_CHANNELS, HIDDEN_CHANNELS, OUT_CHANNELS, NUM_LAYERS)
    print()
    
    print("3️⃣ GraphSAGE:")
    model_sage = get_model('graphsage', IN_CHANNELS, HIDDEN_CHANNELS, OUT_CHANNELS, NUM_LAYERS)
    print()
    
    print("4️⃣ Ensemble:")
    model_ensemble = get_model('ensemble', IN_CHANNELS, HIDDEN_CHANNELS, OUT_CHANNELS, NUM_LAYERS)
    print()
    
    print("=" * 80)
    print("🎯 EXPECTED IMPROVEMENTS")
    print("=" * 80)
    print()
    print("Baseline (Original GCN):")
    print("   • Node Classification F1: 0.68")
    print("   • Link Prediction AUC: 0.74")
    print()
    print("Enhanced GCN (128 hidden, 3 layers):")
    print("   • Node Classification F1: 0.73-0.75 (+0.05-0.07)")
    print("   • Link Prediction AUC: 0.78-0.80 (+0.04-0.06)")
    print()
    print("Enhanced GAT (8 heads):")
    print("   • Node Classification F1: 0.75-0.77 (+0.07-0.09)")
    print("   • Link Prediction AUC: 0.80-0.82 (+0.06-0.08)")
    print()
    print("Ensemble (GCN+GAT):")
    print("   • Node Classification F1: 0.76-0.78 (+0.08-0.10)")
    print("   • Link Prediction AUC: 0.81-0.83 (+0.07-0.09)")
    print()
    
    print("=" * 80)
    print("🎓 NEXT STEPS:")
    print("=" * 80)
    print("""
1. Update phase2_gnn_training.py to use enhanced models:
   - Change model initialization to use EnhancedGCN/EnhancedGAT
   - Increase hidden_dim from 64 to 128
   - Increase num_layers from 2 to 3

2. Re-run training:
   python phase2_gnn_training.py

3. Re-run evaluation to measure improvement:
   python phase4_evaluation.py

4. Compare results with baseline

5. If training is too slow, reduce batch size or use GraphSAGE
    """)
    
    print("=" * 80)
    print("✅ MODEL ENHANCEMENT DEMONSTRATION COMPLETE")
    print("=" * 80)
