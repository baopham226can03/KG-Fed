import PyPDF2

pdf_path = r"c:\Users\ACER\Downloads\pFGL-BizKG_TomTat.pptx.pdf"

with open(pdf_path, 'rb') as file:
    pdf_reader = PyPDF2.PdfReader(file)
    num_pages = len(pdf_reader.pages)
    
    print(f"Số trang: {num_pages}\n")
    print("=" * 80)
    
    for page_num in range(num_pages):
        page = pdf_reader.pages[page_num]
        text = page.extract_text()
        print(f"\n--- Trang {page_num + 1} ---\n")
        print(text)
        print("\n" + "=" * 80)
