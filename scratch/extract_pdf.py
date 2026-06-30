import pypdf

def main():
    pdf_path = "archive/kospi/KOSPI_v3.pdf"
    reader = pypdf.PdfReader(pdf_path)
    print(f"Total pages: {len(reader.pages)}")
    
    with open("scratch/extracted_pdf.txt", "w", encoding="utf-8") as f:
        for idx, page in enumerate(reader.pages):
            text = page.extract_text()
            f.write(f"--- Page {idx + 1} ---\n")
            f.write(text + "\n")
            
    print("Extraction complete! Saved to scratch/extracted_pdf.txt")

if __name__ == "__main__":
    main()
