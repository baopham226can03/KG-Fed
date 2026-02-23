"""
Visualize Knowledge Graph
Vẽ một phần KG để xem cấu trúc
"""

import json
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict


def visualize_kg_subset(kg_path: str, max_nodes: int = 80, min_degree: int = 3):
    """Visualize một phần nhỏ của KG - CHỈ GIỮ NODES QUAN TRỌNG"""
    
    # Load KG
    print(f"Loading KG from: {kg_path}")
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg_data = json.load(f)
    
    # Build NetworkX graph
    G = nx.DiGraph()
    
    # Add nodes
    for node in kg_data['nodes']:
        G.add_node(node['id'], label=node['label'], type=node['type'])
    
    # Add edges
    for edge in kg_data['edges']:
        G.add_edge(edge['source'], edge['target'], relation=edge['relation'])
    
    print(f"Full graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # FILTER 1: Chỉ giữ nodes có degree >= min_degree (hub nodes)
    degrees = dict(G.degree())
    high_degree_nodes = [n for n, d in degrees.items() if d >= min_degree]
    G = G.subgraph(high_degree_nodes).copy()
    print(f"After filtering (degree >= {min_degree}): {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # FILTER 2: Lấy largest connected component
    if G.number_of_nodes() > 0:
        if nx.is_directed(G):
            largest_cc = max(nx.weakly_connected_components(G), key=len)
        else:
            largest_cc = max(nx.connected_components(G), key=len)
        
        G = G.subgraph(largest_cc).copy()
        print(f"Largest connected component: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # FILTER 3: Nếu vẫn quá lớn, lấy top nodes by PageRank
    if G.number_of_nodes() > max_nodes:
        pagerank = nx.pagerank(G)
        top_nodes = sorted(pagerank.items(), key=lambda x: -x[1])[:max_nodes]
        top_node_ids = [n[0] for n in top_nodes]
        G = G.subgraph(top_node_ids).copy()
    
    print(f"Final visualization: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Tạo color map theo entity type
    entity_types = set(nx.get_node_attributes(G, 'type').values())
    colors = plt.cm.Set3(range(len(entity_types)))
    type_to_color = {etype: colors[i] for i, etype in enumerate(entity_types)}
    
    node_colors = [type_to_color[G.nodes[n]['type']] for n in G.nodes()]
    
    # Layout - sử dụng layout hierarchy nếu có cấu trúc rõ ràng
    print("Computing layout...")
    
    # Thử dùng hierarchical layout trước
    try:
        # Tìm root nodes (nhiều outgoing, ít incoming)
        in_degrees = dict(G.in_degree())
        out_degrees = dict(G.out_degree())
        root_candidates = [n for n in G.nodes() 
                          if out_degrees[n] > in_degrees[n] and out_degrees[n] >= 5]
        
        if root_candidates and len(G.nodes()) > 10:
            # Dùng hierarchical layout
            pos = nx.spring_layout(G, k=1.5, iterations=100, seed=42)
        else:
            # Dùng spring layout thông thường nhưng với parameters tốt hơn
            pos = nx.spring_layout(G, k=2.0, iterations=100, seed=42)
    except:
        pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
    
    # Plot
    plt.figure(figsize=(24, 20))
    
    # Draw nodes - size theo degree
    node_sizes = [300 + degrees[n] * 30 for n in G.nodes()]
    
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.9,
        edgecolors='black',
        linewidths=1.5
    )
    
    # Draw edges - màu theo relation type
    edge_colors = []
    edge_widths = []
    for u, v, data in G.edges(data=True):
        rel = data.get('relation', 'unknown')
        if rel in ['located_at', 'has_contact']:
            edge_colors.append('red')
            edge_widths.append(2.0)
        elif rel in ['offers', 'supports']:
            edge_colors.append('blue')
            edge_widths.append(1.5)
        else:
            edge_colors.append('gray')
            edge_widths.append(0.8)
    
    nx.draw_networkx_edges(
        G, pos,
        edge_color=edge_colors,
        alpha=0.5,
        arrows=True,
        arrowsize=15,
        width=edge_widths,
        arrowstyle='-|>',
        connectionstyle='arc3,rad=0.1'
    )
    
    # Draw labels
    labels = {}
    for n in G.nodes():
        label = G.nodes[n]['label']
        # Rút gọn label thông minh hơn
        if len(label) > 30:
            # Giữ từ đầu và cuối
            words = label.split()
            if len(words) > 4:
                label = ' '.join(words[:2]) + '...' + ' '.join(words[-1:])
            else:
                label = label[:27] + "..."
        labels[n] = label
    
    nx.draw_networkx_labels(
        G, pos,
        labels,
        font_size=8,
        font_weight='bold',
        font_family='sans-serif',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='none', alpha=0.7)
    )
    
    # Legend cho entity types
    legend_elements = []
    for etype in sorted(entity_types):
        legend_elements.append(
            plt.scatter([], [], c=[type_to_color[etype]], s=200, 
                       label=f'{etype} ({sum(1 for n in G.nodes() if G.nodes[n]["type"] == etype)})',
                       edgecolors='black', linewidths=1.5)
        )
    
    # Legend cho relation types (top 3)
    relation_counts = defaultdict(int)
    for _, _, data in G.edges(data=True):
        relation_counts[data.get('relation', 'unknown')] += 1
    
    top_relations = sorted(relation_counts.items(), key=lambda x: -x[1])[:3]
    
    # Add relation colors to legend
    legend_elements.append(plt.Line2D([0], [0], color='red', linewidth=2, label='located_at/has_contact'))
    legend_elements.append(plt.Line2D([0], [0], color='blue', linewidth=2, label='offers/supports'))
    legend_elements.append(plt.Line2D([0], [0], color='gray', linewidth=1, label='other relations'))
    
    plt.legend(handles=legend_elements, loc='upper left', fontsize=11, 
              frameon=True, fancybox=True, shadow=True)
    
    # Title với thông tin
    plt.title(f"HUIT Knowledge Graph - Core Structure\n"
             f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges | "
             f"Top relations: {', '.join([f'{r}({c})' for r, c in top_relations])}",
             fontsize=18, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()
    
    # Save
    output_path = 'kg_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Visualization saved to: {output_path}")
    
    # plt.show()


def analyze_hub_nodes(kg_path: str, top_k: int = 20):
    """Phân tích các hub nodes (nodes có nhiều connections)"""
    
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg_data = json.load(f)
    
    G = nx.DiGraph()
    
    for node in kg_data['nodes']:
        G.add_node(node['id'], label=node['label'], type=node['type'])
    
    for edge in kg_data['edges']:
        G.add_edge(edge['source'], edge['target'], relation=edge['relation'])
    
    print("\n" + "=" * 80)
    print("Hub Nodes Analysis")
    print("=" * 80)
    
    # Degree centrality
    degrees = dict(G.degree())
    top_degree = sorted(degrees.items(), key=lambda x: -x[1])[:top_k]
    
    print(f"\n📊 Top {top_k} nodes by degree:")
    for i, (node_id, degree) in enumerate(top_degree, 1):
        label = G.nodes[node_id]['label']
        ntype = G.nodes[node_id]['type']
        in_deg = G.in_degree(node_id)
        out_deg = G.out_degree(node_id)
        print(f"  {i:2}. [{ntype:8}] {label[:40]:40} | "
              f"Total: {degree:3} (in: {in_deg:3}, out: {out_deg:3})")
    
    # Relation distribution per hub
    print(f"\n📊 Relations of top hub:")
    top_hub = top_degree[0][0]
    hub_label = G.nodes[top_hub]['label']
    print(f"  Hub: {hub_label}\n")
    
    # Incoming relations
    in_relations = defaultdict(int)
    for pred in G.predecessors(top_hub):
        rel = G[pred][top_hub]['relation']
        in_relations[rel] += 1
    
    print(f"  Incoming relations:")
    for rel, count in sorted(in_relations.items(), key=lambda x: -x[1]):
        print(f"    • {rel}: {count}")
    
    # Outgoing relations
    out_relations = defaultdict(int)
    for succ in G.successors(top_hub):
        rel = G[top_hub][succ]['relation']
        out_relations[rel] += 1
    
    print(f"\n  Outgoing relations:")
    for rel, count in sorted(out_relations.items(), key=lambda x: -x[1]):
        print(f"    • {rel}: {count}")


def main():
    print("=" * 80)
    print("Knowledge Graph Visualization")
    print("=" * 80)
    
    kg_path = 'output_kg.json'
    
    try:
        # Visualize
        visualize_kg_subset(kg_path, max_nodes=50)
        
        # Analyze hubs
        analyze_hub_nodes(kg_path, top_k=15)
        
        print("\n✅ Visualization completed!")
        
    except FileNotFoundError:
        print(f"❌ File not found: {kg_path}")
        print("Please run component_c_kg_assembly.py first")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
