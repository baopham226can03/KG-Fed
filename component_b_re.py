"""
Component B - Relation Extraction (RE)
Trích xuất quan hệ giữa các entities trong văn bản
"""

import json
import re
from typing import List, Dict, Tuple
from collections import defaultdict


class RelationExtractor:
    """Trích xuất quan hệ giữa entities - rule-based approach"""
    
    def __init__(self):
        # Định nghĩa các loại quan hệ và patterns
        self.relation_patterns = {
            'located_at': {
                'head': ['ORG', 'POLICY'],
                'tail': ['LOC', 'ADDRESS'],
                'keywords': ['tại', 'ở', 'địa chỉ', 'đặt tại', 'nằm ở'],
                'max_distance': 100
            },
            'has_contact': {
                'head': ['ORG'],
                'tail': ['PHONE', 'EMAIL', 'WEBSITE'],
                'keywords': ['điện thoại', 'hotline', 'email', 'website', 'liên hệ', 'liên lạc'],
                'max_distance': 150
            },
            'offers': {
                'head': ['ORG'],
                'tail': ['POLICY'],
                'keywords': ['có', 'cung cấp', 'tổ chức', 'triển khai', 'thực hiện', 'mở', 'đào tạo'],
                'max_distance': 200
            },
            'part_of': {
                'head': ['ORG'],
                'tail': ['ORG'],
                'keywords': ['thuộc', 'của', 'trực thuộc', 'trong', 'tại'],
                'max_distance': 100
            },
            'affiliated_with': {
                'head': ['POLICY'],
                'tail': ['ORG'],
                'keywords': ['của', 'do', 'từ', 'bởi', 'tại'],
                'max_distance': 150
            },
            'supports': {
                'head': ['ORG'],
                'tail': ['POLICY'],
                'keywords': ['hỗ trợ', 'giúp đỡ', 'trợ cấp', 'tài trợ', 'cấp'],
                'max_distance': 150
            }
        }
    
    def check_keyword_between(self, text: str, start1: int, end1: int, 
                              start2: int, end2: int, keywords: List[str]) -> bool:
        """Kiểm tra có keyword nào giữa 2 entities không"""
        # Đảm bảo thứ tự đúng
        if start1 > start2:
            start1, end1, start2, end2 = start2, end2, start1, end1
        
        between_text = text[end1:start2].lower()
        return any(kw in between_text for kw in keywords)
    
    def extract_relations_from_doc(self, text: str, entities: List[Dict]) -> List[Dict]:
        """Trích xuất quan hệ từ 1 document"""
        relations = []
        
        # Tạo index entities theo type
        entities_by_type = defaultdict(list)
        for ent in entities:
            entities_by_type[ent['type']].append(ent)
        
        # Duyệt qua các cặp entity theo rule
        for rel_type, config in self.relation_patterns.items():
            head_types = config['head']
            tail_types = config['tail']
            keywords = config['keywords']
            max_dist = config['max_distance']
            
            # Tìm cặp head-tail phù hợp
            for head_type in head_types:
                for head_ent in entities_by_type[head_type]:
                    for tail_type in tail_types:
                        for tail_ent in entities_by_type[tail_type]:
                            # Không tự liên kết với chính nó
                            if head_ent == tail_ent:
                                continue
                            
                            # Kiểm tra khoảng cách
                            distance = abs(head_ent['start'] - tail_ent['start'])
                            if distance > max_dist:
                                continue
                            
                            # Kiểm tra keyword giữa 2 entities
                            has_keyword = self.check_keyword_between(
                                text, 
                                head_ent['start'], head_ent['end'],
                                tail_ent['start'], tail_ent['end'],
                                keywords
                            )
                            
                            # Nếu có keyword hoặc khoảng cách rất gần, tạo relation
                            if has_keyword or distance < 50:
                                confidence = 0.9 if has_keyword else 0.6
                                
                                relations.append({
                                    'head': head_ent['text'],
                                    'head_type': head_ent['type'],
                                    'relation': rel_type,
                                    'tail': tail_ent['text'],
                                    'tail_type': tail_ent['type'],
                                    'confidence': confidence,
                                    'distance': distance
                                })
        
        # Loại bỏ relations trùng lặp
        unique_relations = self.deduplicate_relations(relations)
        
        return unique_relations
    
    def deduplicate_relations(self, relations: List[Dict]) -> List[Dict]:
        """Loại bỏ relations trùng lặp, giữ lại confidence cao nhất"""
        seen = {}
        
        for rel in relations:
            key = (rel['head'], rel['relation'], rel['tail'])
            
            if key not in seen:
                seen[key] = rel
            else:
                # Giữ lại relation có confidence cao hơn
                if rel['confidence'] > seen[key]['confidence']:
                    seen[key] = rel
        
        return list(seen.values())
    
    def extract_co_occurrence_relations(self, text: str, entities: List[Dict], 
                                       window_size: int = 100) -> List[Dict]:
        """Trích xuất quan hệ co-occurrence đơn giản (entities gần nhau)"""
        relations = []
        
        # Sort entities by position
        sorted_entities = sorted(entities, key=lambda x: x['start'])
        
        for i, ent1 in enumerate(sorted_entities):
            for ent2 in sorted_entities[i+1:]:
                # Kiểm tra trong window
                if ent2['start'] - ent1['end'] > window_size:
                    break
                
                # Không tạo relation giữa cùng type PHONE, EMAIL, WEBSITE
                if ent1['type'] in ['PHONE', 'EMAIL', 'WEBSITE'] and \
                   ent2['type'] in ['PHONE', 'EMAIL', 'WEBSITE']:
                    continue
                
                relations.append({
                    'head': ent1['text'],
                    'head_type': ent1['type'],
                    'relation': 'co_occurs_with',
                    'tail': ent2['text'],
                    'tail_type': ent2['type'],
                    'confidence': 0.5,
                    'distance': ent2['start'] - ent1['end']
                })
        
        return relations


def process_ner_results(ner_results_path: str, extractor: RelationExtractor) -> List[Dict]:
    """Xử lý kết quả NER và trích xuất relations"""
    with open(ner_results_path, 'r', encoding='utf-8') as f:
        ner_data = json.load(f)
    
    results = []
    
    for doc in ner_data:
        text = doc['text']
        entities = doc['entities']
        
        # Trích xuất relations
        relations = extractor.extract_relations_from_doc(text, entities)
        
        results.append({
            'doc_id': doc['doc_id'],
            'title': doc['title'],
            'entities': entities,
            'relations': relations
        })
    
    return results


def main():
    """Test Relation Extraction component"""
    print("=" * 80)
    print("Component B - Relation Extraction")
    print("=" * 80)
    
    extractor = RelationExtractor()
    
    # Test với dữ liệu mẫu
    test_text = """
    Trường Đại học Công Thương TP. HCM tại Số 140 Lê Trọng Tấn, Quận Tân Phú.
    Hotline: 096 205 1080, Website: https://huit.edu.vn
    Trường có Học bổng khuyến khích học tập cho sinh viên.
    """
    
    test_entities = [
        {'text': 'Trường Đại học Công Thương TP', 'type': 'ORG', 'start': 5, 'end': 40},
        {'text': 'Số 140 Lê Trọng Tấn, Quận Tân Phú', 'type': 'ADDRESS', 'start': 49, 'end': 83},
        {'text': '096 205 1080', 'type': 'PHONE', 'start': 95, 'end': 107},
        {'text': 'https://huit.edu.vn', 'type': 'WEBSITE', 'start': 119, 'end': 138},
        {'text': 'Học bổng khuyến khích học tập', 'type': 'POLICY', 'start': 152, 'end': 182},
    ]
    
    print("\n📝 Test text:")
    print(test_text)
    
    print(f"\n📊 Entities: {len(test_entities)}")
    for ent in test_entities:
        print(f"  • [{ent['type']:8}] {ent['text']}")
    
    relations = extractor.extract_relations_from_doc(test_text, test_entities)
    
    print(f"\n✅ Extracted {len(relations)} relations:")
    for rel in relations:
        print(f"  • {rel['head']} --[{rel['relation']}]--> {rel['tail']} "
              f"(conf: {rel['confidence']:.2f})")
    
    # Xử lý dữ liệu thực từ NER output
    print("\n" + "=" * 80)
    print("Processing NER results...")
    print("=" * 80)
    
    ner_output = 'output_ner_results.json'
    
    try:
        print(f"\n📁 Loading: {ner_output}")
        results = process_ner_results(ner_output, extractor)
        
        # Thống kê
        total_relations = sum(len(r['relations']) for r in results)
        relation_types = defaultdict(int)
        
        for doc in results:
            for rel in doc['relations']:
                relation_types[rel['relation']] += 1
        
        print(f"  ✅ {len(results)} documents processed")
        print(f"  ✅ {total_relations} relations extracted")
        print(f"  📊 Relation distribution:")
        for rtype, count in sorted(relation_types.items(), key=lambda x: -x[1]):
            print(f"     - {rtype}: {count}")
        
        # Lưu kết quả
        output_path = 'output_re_results.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Results saved to: {output_path}")
        
    except FileNotFoundError:
        print(f"  ❌ File not found: {ner_output}")
        print("  ℹ️  Please run component_a_ner.py first")


if __name__ == '__main__':
    main()
