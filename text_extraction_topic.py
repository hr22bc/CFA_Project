import fitz  # PyMuPDF
import json
from typing import Union

def extract_text_from_pdf(start_page: int, end_page: int, doc: fitz.Document, page_offset: int) -> str:
    """Extract text from PDF using adjusted page numbers."""
    adjusted_start = start_page + page_offset - 1
    adjusted_end = end_page + page_offset
    text = ""
    for page_num in range(adjusted_start, adjusted_end):
        if 0 <= page_num < len(doc):
            text += doc[page_num].get_text()
    return text.strip()

def process_json(obj: Union[dict, list], doc: fitz.Document, page_offset: int):
    """Recursively process JSON-like data structure to extract text."""
    if isinstance(obj, dict):
        if "Start Page" in obj and "End Page" in obj:
            start = obj["Start Page"]
            end = obj["End Page"]
            if isinstance(start, int) and isinstance(end, int):
                obj["text"] = extract_text_from_pdf(start, end, doc, page_offset)
        for value in obj.values():
            process_json(value, doc, page_offset)
    elif isinstance(obj, list):
        for item in obj:
            process_json(item, doc, page_offset)

def process_json_text_extraction(pdf_path: str, toc_json: Union[str, dict], page_offset: int) -> dict:
    """
    Main function to process JSON and extract text from PDF.
    Args:
        pdf_path: Path to the PDF file.
        toc_json: Either a file path to JSON or a Python dictionary.
        page_offset: Offset to adjust TOC pages to actual PDF pages.
    Returns:
        Updated dictionary with extracted text.
    """
    # Load the PDF
    doc = fitz.open(pdf_path)

    # Load the JSON (from path or dict)
    if isinstance(toc_json, str):
        with open(toc_json, "r") as f:
            content_json = json.load(f)
    elif isinstance(toc_json, dict):
        content_json = toc_json
    else:
        raise ValueError("toc_json must be a file path (str) or a dictionary.")

    # Process and extract
    process_json(content_json, doc, page_offset)
    return content_json

# ---- Optional test driver ----
# if __name__ == "__main__":
#     PDF_PATH = "/home/ubuntu/CFA_project/2025_CFA_L1V2_Econ_ONLINE (1).pdf"
#     TOC_JSON_PATH = "/home/ubuntu/CFA_project/toc_with_los.json"
#     PAGE_OFFSET = 8

#     output_dict = process_json_text_extraction(pdf_path=PDF_PATH, toc_json=TOC_JSON_PATH, page_offset=PAGE_OFFSET)

#     with open("output_with_text.json", "w") as f:
#         json.dump(output_dict, f, indent=2)

#     print("✅ Extraction completed. Output saved to 'output_with_text.json'")
