"""
Component C - Knowledge Graph Assembly
Entity linking + canonicalization + graph construction
"""

import json
import networkx as nx
from typing import List, Dict, Tuple, Set
from collections import defaultdict
import re


class EntityLinker:
    """Entity linking và canonicalization"""
    
    def __init__(self):
        # Mapping các tên viết tắt/tương đương
        self.equivalence_map = {
            'HUIT': 'Trường Đại học Công Thương TP',
            'Đại học Công Thương': 'Trường Đại học Công Thương TP',
            'ĐH Công Thương': 'Trường Đại học Công Thương TP',
            'ĐHCT': 'Trường Đại học Công Thương TP',
            'TP.HCM': 'Thành phố Hồ Chí Minh',
            'TP HCM': 'Thành phố Hồ Chí Minh',
            'Tp. HCM': 'Thành phố Hồ Chí Minh',
            'TPHCM': 'Thành phố Hồ Chí Minh',
        }
    
    def normalize_text(self, text: str) -> str:
        """Chuẩn hóa text: loại bỏ khoảng trắng thừa, lowercase"""
        text = re.sub(r'\s+', ' ', text.strip())
        return text
    
    def canonicalize_entity(self, entity_text: str, entity_type: str) -> str:
        """Chuyển entity về dạng canonical (chuẩn)"""
        entity_text = self.normalize_text(entity_text)
        
        # Kiểm tra trong equivalence map
        if entity_text in self.equivalence_map:
            return self.equivalence_map[entity_text]
        
        # Chuẩn hóa số điện thoại
        if entity_type == 'PHONE':
            phone = re.sub(r'[^\d]', '', entity_text)  # Chỉ giữ số
            if phone.startswith('84'):
                phone = '0' + phone[2:]  # Convert +84 về 0
            return phone
        
        # Chuẩn hóa email (lowercase)
        if entity_type == 'EMAIL':
            return entity_text.lower()
        
        # Chuẩn hóa website
        if entity_type == 'WEBSITE':
            url = entity_text.lower()
            url = re.sub(r'^https?://', '', url)  # Bỏ protocol
            url = re.sub(r'^www\.', '', url)      # Bỏ www
            url = url.rstrip('/')                 # Bỏ / cuối
            return url
        
        return entity_text
    
    def fuzzy_match(self, text1: str, text2: str, threshold: float = 0.85) -> bool:
        """Kiểm tra 2 text có giống nhau không (fuzzy matching)"""
        # Simple Jaccard similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return False
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        similarity = intersection / union if union > 0 else 0
        return similarity >= threshold
    
    def link_entities(self, entities: List[Dict]) -> Dict[str, str]:
        """Tạo mapping từ entity text sang canonical ID"""
        # Group entities by type
        entities_by_type = defaultdict(list)
        for ent in entities:
            canonical = self.canonicalize_entity(ent['text'], ent['type'])
            entities_by_type[ent['type']].append({
                'original': ent['text'],
                'canonical': canonical,
                'type': ent['type']
            })
        
        # Tạo entity ID mapping
        entity_to_id = {}
        id_counter = defaultdict(int)
        
        for ent_type, ent_list in entities_by_type.items():
            # Deduplicate by canonical form
            seen_canonical = {}
            
            for ent in ent_list:
                canonical = ent['canonical']
                
                if canonical not in seen_canonical:
                    # New entity
                    entity_id = f"{ent_type}_{id_counter[ent_type]}"
                    id_counter[ent_type] += 1
                    seen_canonical[canonical] = entity_id
                
                entity_to_id[ent['original']] = seen_canonical[canonical]
        
        return entity_to_id


class KnowledgeGraph:
    """Knowledge Graph builder với NetworkX"""
    
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entity_linker = EntityLinker()
        self.entity_metadata = {}  # Store entity info
        self.relation_metadata = {}  # Store relation info
    
    def add_entity(self, entity_id: str, entity_text: str, entity_type: str, **attrs):
        """Thêm entity vào graph"""
        if not self.graph.has_node(entity_id):
            self.graph.add_node(
                entity_id,
                label=entity_text,
                type=entity_type,
                **attrs
            )
            self.entity_metadata[entity_id] = {
                'id': entity_id,
                'label': entity_text,
                'type': entity_type,
                **attrs
            }
    
    def add_relation(self, head_id: str, tail_id: str, relation_type: str, **attrs):
        """Thêm relation vào graph"""
        self.graph.add_edge(
            head_id,
            tail_id,
            relation=relation_type,
            **attrs
        )
    
    def build_from_re_results(self, re_results: List[Dict]):
        """Xây dựng KG từ kết quả RE"""
        print("Building Knowledge Graph...")
        
        # Collect all entities first
        all_entities = []
        for doc in re_results:
            all_entities.extend(doc['entities'])
        
        print(f"  • Total entities before linking: {len(all_entities)}")
        
        # Entity linking
        entity_to_id = self.entity_linker.link_entities(all_entities)
        
        print(f"  • Unique entities after linking: {len(set(entity_to_id.values()))}")
        
        # Add entities to graph
        entity_added = set()
        for ent in all_entities:
            ent_id = entity_to_id[ent['text']]
            if ent_id not in entity_added:
                self.add_entity(
                    ent_id,
                    ent['text'],
                    ent['type']
                )
                entity_added.add(ent_id)
        
        # Add relations to graph
        relation_count = 0
        for doc in re_results:
            for rel in doc['relations']:
                head_text = rel['head']
                tail_text = rel['tail']
                
                # Get entity IDs
                if head_text in entity_to_id and tail_text in entity_to_id:
                    head_id = entity_to_id[head_text]
                    tail_id = entity_to_id[tail_text]
                    
                    self.add_relation(
                        head_id,
                        tail_id,
                        rel['relation'],
                        confidence=rel.get('confidence', 0.5)
                    )
                    relation_count += 1
        
        print(f"  • Relations added: {relation_count}")
        
        return entity_to_id
    
    def get_statistics(self) -> Dict:
        """Lấy thống kê về graph"""
        stats = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'num_connected_components': nx.number_weakly_connected_components(self.graph),
            'density': nx.density(self.graph),
        }
        
        # Entity type distribution
        entity_types = defaultdict(int)
        for node in self.graph.nodes(data=True):
            entity_types[node[1]['type']] += 1
        stats['entity_types'] = dict(entity_types)
        
        # Relation type distribution
        relation_types = defaultdict(int)
        for edge in self.graph.edges(data=True):
            relation_types[edge[2]['relation']] += 1
        stats['relation_types'] = dict(relation_types)
        
        # Degree statistics
        in_degrees = [d for n, d in self.graph.in_degree()]
        out_degrees = [d for n, d in self.graph.out_degree()]
        
        if in_degrees:
            stats['avg_in_degree'] = sum(in_degrees) / len(in_degrees)
            stats['max_in_degree'] = max(in_degrees)
        
        if out_degrees:
            stats['avg_out_degree'] = sum(out_degrees) / len(out_degrees)
            stats['max_out_degree'] = max(out_degrees)
        
        return stats
    
    def export_to_json(self, output_path: str):
        """Export graph to JSON format"""
        data = {
            'nodes': [],
            'edges': []
        }
        
        # Export nodes
        for node_id, node_data in self.graph.nodes(data=True):
            data['nodes'].append({
                'id': node_id,
                **node_data
            })
        
        # Export edges
        for u, v, edge_data in self.graph.edges(data=True):
            data['edges'].append({
                'source': u,
                'target': v,
                **edge_data
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"  💾 Graph exported to: {output_path}")
    
    def export_to_graphml(self, output_path: str):
        """Export graph to GraphML format (for Gephi, Cytoscape)"""
        nx.write_graphml(self.graph, output_path)
        print(f"  💾 GraphML exported to: {output_path}")
    
    def get_top_entities(self, n: int = 10, by: str = 'degree') -> List[Tuple[str, int]]:
        """Lấy top entities theo degree/in_degree/out_degree"""
        if by == 'in_degree':
            degrees = dict(self.graph.in_degree())
        elif by == 'out_degree':
            degrees = dict(self.graph.out_degree())
        else:
            degrees = dict(self.graph.degree())
        
        top_entities = sorted(degrees.items(), key=lambda x: -x[1])[:n]
        
        # Add labels
        result = []
        for entity_id, degree in top_entities:
            label = self.graph.nodes[entity_id]['label']
            etype = self.graph.nodes[entity_id]['type']
            result.append((entity_id, label, etype, degree))
        
        return result


def main():
    """Main function"""
    print("=" * 80)
    print("Component C - Knowledge Graph Assembly")
    print("=" * 80)
    
    # Load RE results
    re_results_path = 'output_re_results.json'
    
    try:
        print(f"\n📁 Loading: {re_results_path}")
        with open(re_results_path, 'r', encoding='utf-8') as f:
            re_results = json.load(f)
        
        print(f"  ✅ Loaded {len(re_results)} documents")
        
        # Build KG
        print("\n" + "=" * 80)
        kg = KnowledgeGraph()
        entity_mapping = kg.build_from_re_results(re_results)
        
        # Statistics
        print("\n" + "=" * 80)
        print("Knowledge Graph Statistics")
        print("=" * 80)
        
        stats = kg.get_statistics()
        
        print(f"\n📊 Graph Overview:")
        print(f"  • Nodes (Entities): {stats['num_nodes']}")
        print(f"  • Edges (Relations): {stats['num_edges']}")
        print(f"  • Connected Components: {stats['num_connected_components']}")
        print(f"  • Graph Density: {stats['density']:.6f}")
        print(f"  • Avg In-Degree: {stats.get('avg_in_degree', 0):.2f}")
        print(f"  • Avg Out-Degree: {stats.get('avg_out_degree', 0):.2f}")
        
        print(f"\n📊 Entity Type Distribution:")
        for etype, count in sorted(stats['entity_types'].items(), key=lambda x: -x[1]):
            print(f"  • {etype}: {count}")
        
        print(f"\n📊 Relation Type Distribution:")
        for rtype, count in sorted(stats['relation_types'].items(), key=lambda x: -x[1]):
            print(f"  • {rtype}: {count}")
        
        # Top entities
        print(f"\n📊 Top 10 Entities (by degree):")
        top_entities = kg.get_top_entities(10, by='degree')
        for i, (eid, label, etype, degree) in enumerate(top_entities, 1):
            print(f"  {i:2}. [{etype:8}] {label[:50]:50} (degree: {degree})")
        
        # Export
        print("\n" + "=" * 80)
        print("Exporting Knowledge Graph...")
        print("=" * 80)
        
        kg.export_to_json('output_kg.json')
        kg.export_to_graphml('output_kg.graphml')
        
        # Save mapping
        with open('output_entity_mapping.json', 'w', encoding='utf-8') as f:
            json.dump(entity_mapping, f, ensure_ascii=False, indent=2)
        print(f"  💾 Entity mapping saved to: output_entity_mapping.json")
        
        print("\n✅ Knowledge Graph assembly completed!")
        
    except FileNotFoundError:
        print(f"  ❌ File not found: {re_results_path}")
        print("  ℹ️  Please run component_b_re.py first")


if __name__ == '__main__':
    main()
