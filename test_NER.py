from underthesea import ner

# Đoạn văn bản tiếng Việt để test NER
text = "Cam kết 3 KHÔNG của Hiệu trưởng đối với người học:\n\n  Không tăng học phí trong suốt khóa học.\n\n  Không có bất cứ sinh viên khó khăn nào bị bỏ lại phía sau.\n\nKhông phải đóng bất kỳ khoản phí nào khác, ngoài học phí"

# Thực hiện NER
entities = ner(text)

# In kết quả
for entity in entities:
    print(entity)
