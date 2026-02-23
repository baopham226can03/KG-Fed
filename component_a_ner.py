"""
Component A - Named Entity Recognition (NER)
Trích xuất entities từ văn bản tiếng Việt về HUIT
"""

import re
import json
from typing import List, Dict, Tuple
from collections import defaultdict


class VietnameseNER:
    """NER cho văn bản tiếng Việt - kết hợp rule-based và pattern matching"""
    
    def __init__(self):
        # Định nghĩa patterns cho các loại entity
        self.patterns = {
            'PHONE': [
                r'\b0\d{9,10}\b',  # 0xxxxxxxxx
                r'\b\(\d{3}\)\s*\d{4}\s*\d{4}\b',  # (028) 3816 3315
                r'\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b'  # 096-205-1080
            ],
            'EMAIL': [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            ],
            'WEBSITE': [
                r'https?://[^\s]+',
                r'www\.[^\s]+',
            ],
            'ADDRESS': [
                r'Số\s+\d+[^,]+,[^,]+,[^,]+,[^,\n]+',  # Số 140 Lê Trọng Tấn, ...
                r'[Đ|đ]ịa\s+chỉ:\s*[^\n]+',
            ],
        }
        
        # Keywords cho các loại organization
        self.org_keywords = [
            'Trường', 'Đại học', 'Bộ', 'Khoa', 'Viện', 'Trung tâm',
            'Phòng', 'Ban', 'Câu lạc bộ', 'CLB', 'Đội', 'Nhóm',
            'Tập đoàn', 'Doanh nghiệp', 'Công ty'
        ]
        
        # Keywords cho policy/program
        self.policy_keywords = [
            'Học bổng', 'Chính sách', 'Chương trình', 'Quy định',
            'Quy chế', 'Kỹ năng', 'Đào tạo', 'Tuyển sinh'
        ]
        
    def extract_by_pattern(self, text: str, entity_type: str) -> List[Tuple[str, int, int]]:
        """Trích xuất entities theo pattern"""
        entities = []
        if entity_type in self.patterns:
            for pattern in self.patterns[entity_type]:
                for match in re.finditer(pattern, text):
                    entities.append((match.group(), match.start(), match.end()))
        return entities
    
    def extract_organizations(self, text: str) -> List[Tuple[str, int, int]]:
        """Trích xuất tên tổ chức"""
        entities = []
        
        # Pattern: Keyword + capitalized words
        for keyword in self.org_keywords:
            # Tìm keyword và lấy các từ tiếp theo cho đến dấu câu
            pattern = rf'{keyword}\s+[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ][^,.\n]*'
            for match in re.finditer(pattern, text):
                entity_text = match.group().strip()
                # Làm sạch
                entity_text = re.sub(r'\s+', ' ', entity_text)
                if len(entity_text.split()) >= 2:  # Ít nhất 2 từ
                    entities.append((entity_text, match.start(), match.end()))
        
        # Thêm tên viết tắt HUIT, ĐHQG-HCM, etc. - CHỈ LẤY TÊN DÀI
        acronym_pattern = r'\b[A-ZĐÁÀẢÃẠ]{4,}(?:-[A-ZĐÁÀẢÃẠ]{2,})*\b'
        for match in re.finditer(acronym_pattern, text):
            acronym = match.group()
            # Loại bỏ các từ vô nghĩa
            if acronym not in ['ĐƯỢC', 'KHÔNG', 'SINH', 'VIỆC', 'THEO', 
                               'NGÀNH', 'CHƯƠNG', 'TRÌNH', 'DOANH', 'NGHIỆP']:
                entities.append((acronym, match.start(), match.end()))
        
        # Thêm pattern cho tên đầy đủ có số/địa chỉ
        full_name_pattern = r'(?:Trường|Đại học|Khoa|Viện|Trung tâm|Phòng|Ban)\s+[A-ZĐÁÀẢÃẠ][^\n,;]{10,80}'
        for match in re.finditer(full_name_pattern, text):
            entity_text = match.group().strip()
            entity_text = re.sub(r'\s+', ' ', entity_text)
            if len(entity_text.split()) >= 3:  # Ít nhất 3 từ
                entities.append((entity_text, match.start(), match.end()))
        
        return entities
    
    def extract_locations(self, text: str) -> List[Tuple[str, int, int]]:
        """Trích xuất địa điểm"""
        entities = []
        
        # Keywords địa điểm
        loc_keywords = ['Phường', 'Quận', 'Huyện', 'Thành phố', 'TP.', 'Tỉnh', 'Đường', 'Số']
        
        for keyword in loc_keywords:
            pattern = rf'{keyword}\s+[^,.\n]+'
            for match in re.finditer(pattern, text):
                entity_text = match.group().strip()
                entity_text = re.sub(r'\s+', ' ', entity_text)
                entities.append((entity_text, match.start(), match.end()))
        
        return entities
    
    def extract_policies(self, text: str) -> List[Tuple[str, int, int]]:
        """Trích xuất các chính sách, học bổng, chương trình"""
        entities = []
        
        for keyword in self.policy_keywords:
            pattern = rf'{keyword}\s+[^,.\n]+(?:[,.\n]|$)'
            for match in re.finditer(pattern, text):
                entity_text = match.group().strip()
                # Loại bỏ dấu câu cuối
                entity_text = re.sub(r'[,.\n]+$', '', entity_text)
                entity_text = re.sub(r'\s+', ' ', entity_text)
                if len(entity_text.split()) >= 2:
                    entities.append((entity_text, match.start(), match.end()))
        
        return entities
    
    def remove_overlapping(self, entities: List[Tuple[str, int, int, str]]) -> List[Dict]:
        """Loại bỏ entities chồng chéo, ưu tiên entity dài hơn"""
        if not entities:
            return []
        
        # Sort theo vị trí bắt đầu, sau đó theo độ dài (dài hơn trước)
        entities = sorted(entities, key=lambda x: (x[1], -(x[2] - x[1])))
        
        result = []
        last_end = -1
        
        for text, start, end, entity_type in entities:
            if start >= last_end:  # Không overlap
                result.append({
                    'text': text,
                    'start': start,
                    'end': end,
                    'type': entity_type
                })
                last_end = end
        
        return result
    
    def extract_entities(self, text: str) -> List[Dict]:
        """Trích xuất tất cả entities từ text"""
        all_entities = []
        
        # Trích xuất từng loại
        for entity_type in ['PHONE', 'EMAIL', 'WEBSITE', 'ADDRESS']:
            entities = self.extract_by_pattern(text, entity_type)
            all_entities.extend([(e[0], e[1], e[2], entity_type) for e in entities])
        
        # Organizations
        orgs = self.extract_organizations(text)
        all_entities.extend([(e[0], e[1], e[2], 'ORG') for e in orgs])
        
        # Locations
        locs = self.extract_locations(text)
        all_entities.extend([(e[0], e[1], e[2], 'LOC') for e in locs])
        
        # Policies
        policies = self.extract_policies(text)
        all_entities.extend([(e[0], e[1], e[2], 'POLICY') for e in policies])
        
        # Loại bỏ overlapping
        return self.remove_overlapping(all_entities)


def process_json_data(json_path: str, ner: VietnameseNER) -> List[Dict]:
    """Xử lý file JSON và trích xuất entities"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    results = []
    for idx, item in enumerate(data):
        # Trích xuất entities từ title + content
        full_text = f"{item.get('title', '')} {item.get('content', '')}"
        entities = ner.extract_entities(full_text)
        
        results.append({
            'doc_id': idx,
            'title': item.get('title', ''),
            'text': full_text,
            'entities': entities
        })
    
    return results


def main():
    """Test NER component"""
    print("=" * 80)
    print("Component A - Named Entity Recognition")
    print("=" * 80)
    
    # Khởi tạo NER
    ner = VietnameseNER()
    
    # Test với dữ liệu mẫu
    test_text = """
    Trường Đại học Công Thương TP. HCM (HUIT) tại Số 140 Lê Trọng Tấn, 
    Phường Tây Thạnh, Quận Tân Phú, Thành phố Hồ Chí Minh.
    Điện thoại: 028 6270 6275 - Hotline: 096 205 1080
    Website: https://huit.edu.vn
    """
    
    print("\n📝 Test text:")
    print(test_text)
    
    entities = ner.extract_entities(test_text)
    
    print(f"\n✅ Extracted {len(entities)} entities:")
    for ent in entities:
        print(f"  • [{ent['type']:8}] {ent['text']}")
    
    # Xử lý dữ liệu thực
    print("\n" + "=" * 80)
    print("Processing real data...")
    print("=" * 80)
    
    data_files = [
        'data_HUIT/cam_nang_tuyen_sinh_2.json',
        'data_HUIT/so_tay_sinh_vien_2.json'
    ]
    
    all_results = []
    for file_path in data_files:
        print(f"\n📁 Processing: {file_path}")
        try:
            results = process_json_data(file_path, ner)
            all_results.extend(results)
            
            # Thống kê
            total_entities = sum(len(r['entities']) for r in results)
            entity_types = defaultdict(int)
            for r in results:
                for ent in r['entities']:
                    entity_types[ent['type']] += 1
            
            print(f"  ✅ {len(results)} documents processed")
            print(f"  ✅ {total_entities} entities extracted")
            print(f"  📊 Entity distribution:")
            for etype, count in sorted(entity_types.items(), key=lambda x: -x[1]):
                print(f"     - {etype}: {count}")
        except FileNotFoundError:
            print(f"  ❌ File not found: {file_path}")
    
    # Lưu kết quả
    output_path = 'output_ner_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")
    print(f"📊 Total: {len(all_results)} documents, "
          f"{sum(len(r['entities']) for r in all_results)} entities")


if __name__ == '__main__':
    main()
