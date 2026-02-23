"""
Visualize Filtered Knowledge Graph - Clean and Beautiful
"""

import json
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict


def visualize_filtered_kg(kg_path: str = 'output_kg_filtered.json'):
    """Visualize filtered KG - clean and structured"""
    
    print("=" * 80)
    print("Visualizing Filtered Knowledge Graph")
    print("=" * 80)
    
    # Load KG
    print(f"\nLoading: {kg_path}")
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg_data = json.load(f)
    
    # Build graph
    G = nx.DiGraph()
    
    for node in kg_data['nodes']:
        G.add_node(node['id'], label=node['label'], type=node['type'])
    
    for edge in kg_data['edges']:
        G.add_edge(edge['source'], edge['target'], relation=edge['relation'])
    
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Entity types and colors
    entity_types = set(nx.get_node_attributes(G, 'type').values())
    color_map = {
        'ORG': '#FF6B6B',      # Red
        'POLICY': '#4ECDC4',   # Teal
        'LOC': '#FFD93D',      # Yellow
        'ADDRESS': '#FFA500',  # Orange
        'PHONE': '#95E1D3',    # Mint
        'EMAIL': '#A8E6CF',    # Light green
        'WEBSITE': '#C7CEEA'   # Purple
    }
    
    node_colors = [color_map.get(G.nodes[n]['type'], '#CCCCCC') for n in G.nodes()]
    
    # Node sizes by degree
    degrees = dict(G.degree())
    node_sizes = [400 + degrees[n] * 50 for n in G.nodes()]
    
    # Layout - hierarchical if possible
    print("Computing layout...")
    
    # Tìm root node (HUIT hoặc node có out-degree cao nhất)
    out_degrees = dict(G.out_degree())
    root = max(out_degrees, key=out_degrees.get)
    
    try:
        # Thử kamada_kawai layout (tốt cho graph nhỏ)
        pos = nx.kamada_kawai_layout(G)
    except:
        # Fallback to spring layout
        pos = nx.spring_layout(G, k=2.5, iterations=100, seed=42)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(28, 24))
    ax.set_facecolor('#F8F9FA')
    fig.patch.set_facecolor('white')
    
    # Draw edges with different styles per relation type
    relation_colors = {
        'located_at': '#E63946',
        'has_contact': '#F77F00',
        'offers': '#06A77D',
        'supports': '#118AB2',
        'part_of': '#999999',
        'affiliated_with': '#6C757D'
    }
    
    # Group edges by relation
    edges_by_relation = defaultdict(list)
    for u, v, data in G.edges(data=True):
        rel = data.get('relation', 'unknown')
        edges_by_relation[rel].append((u, v))
    
    # Draw edges by relation type
    for rel, edges in edges_by_relation.items():
        if edges:
            color = relation_colors.get(rel, '#CCCCCC')
            width = 2.5 if rel in ['located_at', 'has_contact', 'offers'] else 1.5
            alpha = 0.7 if rel in ['located_at', 'has_contact', 'offers'] else 0.4
            
            nx.draw_networkx_edges(
                G, pos,
                edgelist=edges,
                edge_color=color,
                width=width,
                alpha=alpha,
                arrows=True,
                arrowsize=20,
                arrowstyle='-|>',
                connectionstyle='arc3,rad=0.15',
                ax=ax
            )
    
    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.95,
        edgecolors='black',
        linewidths=2,
        ax=ax
    )
    
    # Draw labels with better formatting
    labels = {}
    for n in G.nodes():
        label = G.nodes[n]['label']
        # Rút gọn thông minh
        if len(label) > 35:
            words = label.split()
            if len(words) > 5:
                label = ' '.join(words[:3]) + '\n' + ' '.join(words[3:6])
                if len(words) > 6:
                    label += '...'
            else:
                label = label[:32] + '\n' + label[32:60]
        labels[n] = label
    
    nx.draw_networkx_labels(
        G, pos,
        labels,
        font_size=9,
        font_weight='bold',
        font_family='sans-serif',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                 edgecolor='gray', alpha=0.85, linewidth=1.5),
        ax=ax
    )
    
    # Legend for entity types
    legend_elements = []
    for etype in sorted(entity_types):
        count = sum(1 for n in G.nodes() if G.nodes[n]['type'] == etype)
        legend_elements.append(
            plt.scatter([], [], c=color_map.get(etype, '#CCC'), s=300,
                       label=f'{etype} ({count})',
                       edgecolors='black', linewidths=2, alpha=0.9)
        )
    
    # Legend for important relations
    relation_counts = {rel: len(edges) for rel, edges in edges_by_relation.items()}
    top_relations = sorted(relation_counts.items(), key=lambda x: -x[1])[:4]
    
    legend_elements.append(plt.Line2D([0], [0], color='white', linewidth=0, label=''))
    legend_elements.append(plt.Line2D([0], [0], color='white', linewidth=0, 
                                     label='Relations:'))
    
    for rel, count in top_relations:
        color = relation_colors.get(rel, '#CCC')
        legend_elements.append(
            plt.Line2D([0], [0], color=color, linewidth=3, alpha=0.7,
                      label=f'{rel} ({count})')
        )
    
    ax.legend(handles=legend_elements, loc='upper left', fontsize=12,
             frameon=True, fancybox=True, shadow=True, 
             framealpha=0.95, edgecolor='black', title='Legend',
             title_fontsize=14)
    
    # Title
    stats = kg_data.get('metadata', {})
    ax.set_title(
        f"HUIT Knowledge Graph - Filtered & Structured\n"
        f"{G.number_of_nodes()} Entities | {G.number_of_edges()} Relations | "
        f"{stats.get('num_components', '?')} Components | "
        f"Density: {stats.get('density', 0):.4f}",
        fontsize=20, fontweight='bold', pad=25,
        bbox=dict(boxstyle='round,pad=0.8', facecolor='white', 
                 edgecolor='#333', linewidth=2)
    )
    
    ax.axis('off')
    plt.tight_layout()
    
    # Save
    output_path = 'kg_filtered_visualization.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight', 
               facecolor='white', edgecolor='none')
    print(f"\n✅ Visualization saved to: {output_path}")
    
    # plt.show()


def analyze_filtered_graph(kg_path: str = 'output_kg_filtered.json'):
    """Analyze filtered graph structure"""
    
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg_data = json.load(f)
    
    G = nx.DiGraph()
    for node in kg_data['nodes']:
        G.add_node(node['id'], **node)
    for edge in kg_data['edges']:
        G.add_edge(edge['source'], edge['target'], **edge)
    
    print("\n" + "=" * 80)
    print("Graph Structure Analysis")
    print("=" * 80)
    
    # Connected components
    components = list(nx.weakly_connected_components(G))
    print(f"\n📊 Connected Components: {len(components)}")
    for i, comp in enumerate(sorted(components, key=len, reverse=True), 1):
        print(f"  Component {i}: {len(comp)} nodes")
        if len(comp) <= 5:
            comp_nodes = [G.nodes[n]['label'] for n in comp]
            print(f"    Nodes: {', '.join(comp_nodes[:5])}")
    
    # Top hubs with context
    print(f"\n📊 Top Hub Entities with Relations:")
    degrees = dict(G.degree())
    top_hubs = sorted(degrees.items(), key=lambda x: -x[1])[:5]
    
    for node_id, degree in top_hubs:
        label = G.nodes[node_id]['label']
        etype = G.nodes[node_id]['type']
        in_deg = G.in_degree(node_id)
        out_deg = G.out_degree(node_id)
        
        print(f"\n  🔹 [{etype}] {label}")
        print(f"     Total degree: {degree} (in: {in_deg}, out: {out_deg})")
        
        # Sample connections
        out_rels = defaultdict(list)
        for succ in list(G.successors(node_id))[:5]:
            rel = G[node_id][succ]['relation']
            target_label = G.nodes[succ]['label']
            out_rels[rel].append(target_label)
        
        if out_rels:
            print(f"     Outgoing:")
            for rel, targets in list(out_rels.items())[:3]:
                print(f"       --[{rel}]--> {', '.join(targets[:2])}")


def main():
    visualize_filtered_kg()
    analyze_filtered_graph()
    
    print("\n" + "=" * 80)
    print("✅ Visualization & Analysis completed!")
    print("=" * 80)
    print("\n📁 Output: kg_filtered_visualization.png")
    print("💡 Much cleaner graph with meaningful entities!")


if __name__ == '__main__':
    main()
