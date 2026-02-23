"""
Filter Knowledge Graph - Loại bỏ nodes vô nghĩa, giữ lại structure có ý nghĩa
"""

import json
import networkx as nx
from collections import defaultdict


# Blacklist các từ viết tắt vô nghĩa (không phải tên riêng)
NOISE_ACRONYMS = {
    'HCM', 'TẠO', 'ĐÀO', 'ĐẠI', 'TIN', 'QUẢN', 'SINH', 'NGÀNH', 'DOANH', 
    'NGHIỆP', 'KINH', 'TÀI', 'CHÍNH', 'TRÌNH', 'CHƯƠNG', 'TOÀN', 'HÀNH',
    'CUNG', 'CẤP', 'TRUNG', 'QUỐC', 'GIA', 'HỌC','ĐƯỢC', 'KHÔNG', 'THEO',
    'HSSV', 'KKHT', 'CTSV', 'ĐOÀN', 'ĐÃ'
}

# Whitelist các acronym hợp lệ (tên tổ chức thực)
VALID_ACRONYMS = {
    'HUIT', 'ĐHQG', 'ĐHQG-HCM', 'TACRED', 'DOCRED', 'CONLL', 'GDPR', 'HIPAA',
    'THPT', 'ĐGNL', 'CNTT', 'NCKH', 'CLB', 'TP.HCM', 'TPHCM'
}


def is_valid_entity(entity_id: str, entity_data: dict) -> bool:
    """Kiểm tra entity có hợp lệ không"""
    
    label = entity_data['label']
    etype = entity_data['type']
    
    # Luôn giữ PHONE, EMAIL, WEBSITE, ADDRESS
    if etype in ['PHONE', 'EMAIL', 'WEBSITE', 'ADDRESS']:
        return True
    
    # POLICY: giữ nếu >= 3 từ
    if etype == 'POLICY':
        return len(label.split()) >= 3
    
    # ORG: kiểm tra kỹ hơn
    if etype == 'ORG':
        words = label.split()
        
        # Nếu chỉ 1 từ và là acronym
        if len(words) == 1:
            acronym = words[0].upper()
            # Kiểm tra whitelist
            if acronym in VALID_ACRONYMS:
                return True
            # Loại bỏ nếu trong blacklist
            if acronym in NOISE_ACRONYMS:
                return False
            # Loại bỏ acronym quá ngắn
            if len(acronym) < 4:
                return False
        
        # Nếu >= 3 từ, giữ lại
        if len(words) >= 3:
            return True
        
        # Nếu 2 từ, kiểm tra có keywords không
        if len(words) == 2:
            keywords = ['Trường', 'Đại học', 'Khoa', 'Phòng', 'Ban', 'Câu lạc bộ', 'CLB']
            if any(kw in label for kw in keywords):
                return True
        
        return False
    
    # LOC: giữ nếu >= 2 từ
    if etype == 'LOC':
        return len(label.split()) >= 2
    
    return True


def filter_knowledge_graph(kg_path: str, output_path: str, 
                          min_degree: int = 2,
                          remove_isolated: bool = True):
    """
    Filter Knowledge Graph
    
    Args:
        kg_path: Path to KG JSON file
        output_path: Path to save filtered KG
        min_degree: Minimum degree to keep node
        remove_isolated: Remove isolated components
    """
    
    print("=" * 80)
    print("Filtering Knowledge Graph")
    print("=" * 80)
    
    # Load KG
    print(f"\nLoading: {kg_path}")
    with open(kg_path, 'r', encoding='utf-8') as f:
        kg_data = json.load(f)
    
    # Build NetworkX graph
    G = nx.DiGraph()
    
    for node in kg_data['nodes']:
        G.add_node(node['id'], **node)
    
    for edge in kg_data['edges']:
        G.add_edge(edge['source'], edge['target'], **edge)
    
    print(f"  Original: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # STEP 1: Remove noise entities
    print("\n[1/4] Removing noise entities...")
    nodes_to_remove = []
    
    for node_id, node_data in G.nodes(data=True):
        if not is_valid_entity(node_id, node_data):
            nodes_to_remove.append(node_id)
    
    G.remove_nodes_from(nodes_to_remove)
    print(f"  Removed {len(nodes_to_remove)} noise entities")
    print(f"  Remaining: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # STEP 2: Remove low-degree nodes
    print(f"\n[2/4] Removing nodes with degree < {min_degree}...")
    degrees = dict(G.degree())
    low_degree_nodes = [n for n, d in degrees.items() if d < min_degree]
    G.remove_nodes_from(low_degree_nodes)
    
    print(f"  Removed {len(low_degree_nodes)} low-degree nodes")
    print(f"  Remaining: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # STEP 3: Keep only largest connected component(s)
    if remove_isolated and G.number_of_nodes() > 0:
        print("\n[3/4] Keeping largest connected component...")
        
        components = list(nx.weakly_connected_components(G))
        components = sorted(components, key=len, reverse=True)
        
        print(f"  Found {len(components)} connected components")
        print(f"  Largest component size: {len(components[0])}")
        
        # Giữ top 3 components lớn nhất (nếu có)
        keep_components = []
        for comp in components[:3]:
            if len(comp) >= 10:  # Component phải có ít nhất 10 nodes
                keep_components.extend(comp)
        
        if keep_components:
            G = G.subgraph(keep_components).copy()
            print(f"  Kept top components with {G.number_of_nodes()} nodes")
    
    # STEP 4: Statistics
    print("\n[4/4] Computing statistics...")
    stats = {
        'num_nodes': G.number_of_nodes(),
        'num_edges': G.number_of_edges(),
        'density': nx.density(G),
        'num_components': nx.number_weakly_connected_components(G)
    }
    
    # Entity type distribution
    entity_types = defaultdict(int)
    for node in G.nodes(data=True):
        entity_types[node[1]['type']] += 1
    
    # Relation type distribution
    relation_types = defaultdict(int)
    for edge in G.edges(data=True):
        relation_types[edge[2]['relation']] += 1
    
    print(f"\n📊 Filtered Graph Statistics:")
    print(f"  • Nodes: {stats['num_nodes']}")
    print(f"  • Edges: {stats['num_edges']}")
    print(f"  • Density: {stats['density']:.6f}")
    print(f"  • Connected components: {stats['num_components']}")
    
    print(f"\n  Entity types:")
    for etype, count in sorted(entity_types.items(), key=lambda x: -x[1]):
        print(f"    - {etype}: {count}")
    
    print(f"\n  Relation types:")
    for rtype, count in sorted(relation_types.items(), key=lambda x: -x[1]):
        print(f"    - {rtype}: {count}")
    
    # Export filtered graph
    print(f"\n💾 Exporting filtered graph...")
    
    filtered_data = {
        'nodes': [],
        'edges': [],
        'metadata': stats
    }
    
    for node_id, node_data in G.nodes(data=True):
        filtered_data['nodes'].append({
            'id': node_id,
            **node_data
        })
    
    for u, v, edge_data in G.edges(data=True):
        filtered_data['edges'].append({
            'source': u,
            'target': v,
            **edge_data
        })
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, ensure_ascii=False, indent=2)
    
    print(f"  ✅ Saved to: {output_path}")
    
    # Export GraphML
    graphml_path = output_path.replace('.json', '.graphml')
    nx.write_graphml(G, graphml_path)
    print(f"  ✅ GraphML saved to: {graphml_path}")
    
    # Top entities
    print(f"\n📊 Top 10 Hub Entities:")
    degrees = dict(G.degree())
    top_entities = sorted(degrees.items(), key=lambda x: -x[1])[:10]
    
    for i, (node_id, degree) in enumerate(top_entities, 1):
        label = G.nodes[node_id]['label']
        etype = G.nodes[node_id]['type']
        print(f"  {i:2}. [{etype:8}] {label[:50]:50} (degree: {degree})")
    
    return G


def main():
    # Filter KG
    G = filter_knowledge_graph(
        kg_path='output_kg.json',
        output_path='output_kg_filtered.json',
        min_degree=2,
        remove_isolated=True
    )
    
    print("\n" + "=" * 80)
    print("✅ Filtering completed!")
    print("=" * 80)
    print("\nNext: Visualize filtered graph:")
    print("  python visualize_kg.py  # Edit to load 'output_kg_filtered.json'")


if __name__ == '__main__':
    main()
