"""
Test Relation Extraction (RE) cho tiếng Việt sử dụng GPT-4o-mini

Cách hoạt động:
1. Không phụ thuộc vào NER của underthesea (vì NER có thể bỏ sót entities)
2. Gửi trực tiếp câu văn bản cho GPT-4o-mini
3. GPT tự động:
   - Nhận diện các thực thể (entities) trong câu: người, địa danh, tổ chức, thời gian, v.v.
   - Xác định loại thực thể (PER, LOC, ORG, TIME, ...)
   - Trích xuất quan hệ (relations) giữa các cặp thực thể
4. Trả về kết quả dạng: [subject] --[relation]--> [object]

Ưu điểm:
- GPT-4o-mini hiểu tiếng Việt rất tốt, không cần fine-tune
- Nhận diện được nhiều loại entities và relations phức tạp
- Chi phí thấp (~$0.15/1M input tokens, ~$0.6/1M output tokens)

Nhược điểm:
- Cần API key của OpenAI (trả phí, dù rẻ)
- Cần kết nối Internet
- Chậm hơn so với model local
"""

from underthesea import sent_tokenize, ner
from openai import OpenAI
import os
import json
from dotenv import load_dotenv

# Load environment variables từ file .env
load_dotenv()

# Khởi tạo OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

print("Sử dụng GPT-4o-mini cho Relation Extraction\n")


def extract_relations_gpt(sentence):
    """
    Trích xuất quan hệ sử dụng GPT-4o-mini API
    Để GPT tự nhận diện entities và quan hệ luôn, không phụ thuộc vào NER
    
    Tại sao không dùng NER của underthesea?
    - underthesea NER có thể bỏ sót nhiều entities (ví dụ: "FPT", "Đại học Quốc gia Hà Nội")
    - GPT-4o-mini có khả năng nhận diện entities tốt hơn nhiều
    - GPT hiểu ngữ cảnh và quan hệ ngữ nghĩa sâu hơn
    
    Cách hoạt động:
    1. Gửi câu văn bản gốc cho GPT (không qua NER trước)
    2. GPT tự nhận diện entities và phân loại (PER, LOC, ORG, TIME, ...)
    3. GPT tìm quan hệ giữa các cặp entities
    4. Trả về JSON có cấu trúc: subject, relation, object
    """
    
    # Tạo prompt cho GPT - để GPT tự nhận diện entities và quan hệ
    prompt = f"""Bạn là chuyên gia trích xuất quan hệ (Relation Extraction) cho tiếng Việt.

Câu: "{sentence}"

Nhiệm vụ: 
1. Nhận diện các thực thể quan trọng trong câu (người, địa danh, tổ chức, thời gian, v.v.)
2. Trích xuất tất cả các quan hệ (relations) giữa các cặp thực thể
3. Quan hệ phải ngắn gọn, rõ ràng (ví dụ: "sinh_tại", "làm_việc_tại", "học_tại", "sống_tại", "thành_lập", "là_giám_đốc", v.v.)
4. Trả về JSON format theo cấu trúc:
[
  {{"subject": "tên thực thể 1", "subject_type": "loại (PER/LOC/ORG/...)", "relation": "loại quan hệ", "object": "tên thực thể 2", "object_type": "loại (PER/LOC/ORG/...)"}}
]

Nếu không có quan hệ nào, trả về: []

CHÚ Ý: Chỉ trả về JSON, không giải thích thêm."""

    try:
        # Gọi GPT-4o-mini API với temperature thấp để kết quả ổn định
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Bạn là chuyên gia xử lý ngôn ngữ tiếng Việt, chuyên về Relation Extraction. Chỉ trả về JSON, không giải thích thêm."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,  # Thấp để kết quả ổn định, không sáng tạo
            max_tokens=500
        )
        
        result_text = response.choices[0].message.content.strip()
        
        # Parse JSON từ kết quả - xử lý trường hợp GPT trả về markdown code block
        # GPT đôi khi wrap JSON trong ```json ... ``` hoặc ``` ... ```
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()
        
        relations_raw = json.loads(result_text)
        
        # Format lại kết quả thành cấu trúc chuẩn
        # GPT trả về: {subject, subject_type, relation, object, object_type}
        # Ta thêm metadata: actual_context (câu gốc), confidence (độ tin cậy)
        relations = []
        for rel in relations_raw:
            relations.append({
                'subject': rel.get('subject', ''),
                'subject_type': rel.get('subject_type', 'UNKNOWN'),
                'relation': rel.get('relation', ''),
                'actual_context': sentence,  # Lưu câu gốc để trace back
                'confidence': 0.95,  # GPT-4o-mini thường có độ tin cậy cao
                'object': rel.get('object', ''),
                'object_type': rel.get('object_type', 'UNKNOWN')
            })
        
        return relations
        
    except Exception as e:
        print(f"Lỗi khi gọi GPT API: {e}")
        return []


# Đoạn văn bản tiếng Việt để test RE
text = "Nguyễn Văn A sinh năm 1990 tại Hà Nội. Anh làm việc ở công ty FPT. Nguyễn Văn B học tại Đại học Quốc gia Hà Nội."

# ============ SENTENCE-LEVEL RELATION EXTRACTION ============
# Trích xuất quan hệ trong từng câu riêng lẻ
# Ưu điểm: Quan hệ chính xác hơn, tránh nhầm lẫn giữa các câu
print("=" * 60)
print("Sentence-level Relation Extraction (GPT-4o-mini):")
print("=" * 60)
sentences = sent_tokenize(text)  # Tách văn bản thành các câu
all_relations = []

for idx, sent in enumerate(sentences, 1):
    print(f"\nCâu {idx}: {sent}")
    relations = extract_relations_gpt(sent)  # Gọi GPT cho từng câu
    
    if relations:
        for rel in relations:
            print(f"  → [{rel['subject']}] ({rel['subject_type']}) --[{rel['relation']}]--> [{rel['object']}] ({rel['object_type']})")
            all_relations.append(rel)  # Lưu vào danh sách tổng
    else:
        print("  (Không tìm thấy quan hệ)")

# ============ DOC-LEVEL RELATION EXTRACTION ============
# Tổng hợp tất cả quan hệ trong toàn văn bản
# Có thể mở rộng: thêm coreference resolution để gộp "Anh" -> "Nguyễn Văn A"
print("\n" + "=" * 60)
print("Doc-level Relation Extraction (Tổng hợp):")
print("=" * 60)
if all_relations:
    for idx, rel in enumerate(all_relations, 1):
        print(f"{idx}. [{rel['subject']}] ({rel['subject_type']}) --[{rel['relation']}]--> [{rel['object']}] ({rel['object_type']})")
else:
    print("Không tìm thấy quan hệ nào trong toàn văn bản.")

print("\n" + "=" * 60)
print("TÓM TẮT:")
print("- Sử dụng GPT-4o-mini API (rẻ, chất lượng tốt)")
print("- GPT tự nhận diện entities và quan hệ (không phụ thuộc NER)")
print("- Chi phí: ~$0.15/1M input tokens, ~$0.6/1M output tokens")
print("- Cần: file .env với OPENAI_API_KEY hoặc set biến môi trường")
print("=" * 60)
