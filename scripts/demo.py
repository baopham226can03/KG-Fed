"""
Demo: Test KG Pipeline với văn bản tùy ý
Kiểm tra nhanh NER → RE → KG trên văn bản mới
"""

from component_a_ner import VietnameseNER
from component_b_re import RelationExtractor
from component_c_kg_assembly import KnowledgeGraph
import json


def demo_text_to_kg(text: str, visualize: bool = False):
    """
    Chuyển đổi văn bản → Knowledge Graph
    
    Args:
        text: Văn bản tiếng Việt
        visualize: In ra graph dạng text
    """
    
    print("=" * 80)
    print("DEMO: Text → Knowledge Graph")
    print("=" * 80)
    
    print("\n📝 Input Text:")
    print("-" * 80)
    print(text)
    
    # Step 1: NER
    print("\n[1/3] Named Entity Recognition...")
    print("-" * 80)
    
    ner = VietnameseNER()
    entities = ner.extract_entities(text)
    
    print(f"✅ Extracted {len(entities)} entities:")
    for ent in entities:
        print(f"  • [{ent['type']:8}] {ent['text']}")
    
    # Step 2: RE
    print("\n[2/3] Relation Extraction...")
    print("-" * 80)
    
    extractor = RelationExtractor()
    relations = extractor.extract_relations_from_doc(text, entities)
    
    print(f"✅ Extracted {len(relations)} relations:")
    for rel in relations:
        print(f"  • {rel['head']} --[{rel['relation']}]--> {rel['tail']} "
              f"(confidence: {rel['confidence']:.2f})")
    
    # Step 3: KG
    print("\n[3/3] Building Knowledge Graph...")
    print("-" * 80)
    
    # Create mini KG
    kg = KnowledgeGraph()
    
    # Prepare data in expected format
    doc_data = [{
        'doc_id': 0,
        'title': 'Demo',
        'text': text,
        'entities': entities,
        'relations': relations
    }]
    
    entity_mapping = kg.build_from_re_results(doc_data)
    stats = kg.get_statistics()
    
    print(f"✅ Knowledge Graph created:")
    print(f"  • Nodes: {stats['num_nodes']}")
    print(f"  • Edges: {stats['num_edges']}")
    
    if visualize and stats['num_nodes'] > 0:
        print("\n📊 Graph Structure:")
        print("-" * 80)
        
        # Print graph structure
        for node_id, node_data in kg.graph.nodes(data=True):
            print(f"\n[{node_data['type']}] {node_data['label']}")
            
            # Outgoing edges
            out_edges = list(kg.graph.out_edges(node_id, data=True))
            if out_edges:
                print("  → Outgoing:")
                for u, v, edge_data in out_edges:
                    target_label = kg.graph.nodes[v]['label']
                    print(f"    --[{edge_data['relation']}]--> {target_label}")
            
            # Incoming edges
            in_edges = list(kg.graph.in_edges(node_id, data=True))
            if in_edges:
                print("  ← Incoming:")
                for u, v, edge_data in in_edges:
                    source_label = kg.graph.nodes[u]['label']
                    print(f"    <--[{edge_data['relation']}]-- {source_label}")
    
    print("\n" + "=" * 80)
    print("✅ Demo completed!")
    print("=" * 80)
    
    return entities, relations, kg


def main():
    """Test với các ví dụ"""
    
    # Example 1: HUIT info
    example_1 = """
    Trường Đại học Công Thương TP. HCM (HUIT) tọa lạc tại Số 140 Lê Trọng Tấn, 
    Phường Tây Thạnh, Quận Tân Phú, Thành phố Hồ Chí Minh.
    
    Liên hệ:
    - Hotline: 096 205 1080
    - Email: ts@huit.edu.vn
    - Website: https://huit.edu.vn
    
    Nhà trường cung cấp nhiều chương trình đào tạo chất lượng cao và 
    có Học bổng khuyến khích học tập cho sinh viên xuất sắc.
    Câu lạc bộ Kỹ năng mềm thuộc Trường hoạt động rất tích cực.
    """
    
    print("\n🎯 EXAMPLE 1: University Information")
    entities, relations, kg = demo_text_to_kg(example_1, visualize=True)
    
    # Example 2: Policy info
    print("\n\n")
    example_2 = """
    Chính sách hỗ trợ sinh viên của HUIT bao gồm:
    
    1. Học bổng khuyến khích học tập
    2. Học bổng thủ khoa, á khoa đầu vào
    3. Trợ cấp cho sinh viên có hoàn cảnh khó khăn
    
    Liên hệ Phòng Công tác sinh viên qua email: ctsv@huit.edu.vn
    hoặc điện thoại: 028 6270 6275 để biết thêm chi tiết.
    """
    
    print("\n🎯 EXAMPLE 2: Student Support Policy")
    entities, relations, kg = demo_text_to_kg(example_2, visualize=True)
    
    print("\n\n💡 Next: Try your own text!")
    print("Import and use: demo_text_to_kg(your_text, visualize=True)")


if __name__ == '__main__':
    main()
