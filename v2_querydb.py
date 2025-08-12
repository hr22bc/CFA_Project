import os
import json
import faiss
import re
import hashlib
import boto3
from sentence_transformers import SentenceTransformer

# ------------------------------
# Config
# ------------------------------
S3_BUCKET = "cfa-project-1"
MODEL_PATH = "/home/ubuntu/CFA_project/models/all-MiniLM-L6-v2"

# Local cache
LOCAL_INDEX_PATH = "subtopic_fulltext.index"
LOCAL_MAPPING_PATH = "subtopic_fulltext_mapping.json"

s3_client = boto3.client("s3")


# ------------------------------
# Utils: PDF Hash + S3 Helpers
# ------------------------------
def get_file_hash(file_path):
    """Generate SHA256 hash for file content."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def s3_file_exists(key):
    try:
        s3_client.head_object(Bucket=S3_BUCKET, Key=key)
        return True
    except:
        return False


def s3_download(key, local_path):
    s3_client.download_file(S3_BUCKET, key, local_path)


# ------------------------------
# Snippet Extraction Function
# ------------------------------
def extract_near_subtopic(full_text, start_statement, end_statement, subtopic_title="", window=500):
    """
    Extracts the most relevant snippet for a subtopic.
    Priority: start/end statement → subtopic title heading → window fallback.
    """
    if not full_text.strip():
        return ""

    def normalize(s):
        return re.sub(r'\s+', ' ', s.strip().lower())

    text_norm = normalize(full_text)
    start_norm = normalize(start_statement)
    end_norm = normalize(end_statement)
    subtopic_norm = normalize(subtopic_title)

    # --- 1. Exact start/end match ---
    if start_norm and end_norm and start_norm in text_norm and end_norm in text_norm:
        start_idx = text_norm.index(start_norm)
        end_idx = text_norm.index(end_norm, start_idx) + len(end_norm)
        return full_text[start_idx:end_idx].strip()

    # --- 2. Subtopic title heading match ---
    if subtopic_norm and subtopic_norm in text_norm:
        heading_idx = text_norm.index(subtopic_norm)
        match_heading = re.search(r'(\n[A-Z0-9 .]{4,}\n)', full_text[heading_idx:], re.MULTILINE)
        end_idx = heading_idx + match_heading.start() if match_heading else heading_idx + window
        return full_text[heading_idx:end_idx].strip()

    # --- 3. Fallback: window around start statement ---
    if start_norm and start_norm in text_norm:
        start_idx = text_norm.index(start_norm)
        start_char = max(0, start_idx - window)
        end_char = min(len(full_text), start_idx + window)
        return full_text[start_char:end_char].strip()

    # --- 4. Last fallback: first window chars ---
    return full_text[:window].strip()


# ------------------------------
# Load FAISS + Mapping for a PDF
# ------------------------------
def load_index_and_mapping(pdf_path):
    pdf_hash = get_file_hash(pdf_path)
    index_key = f"{pdf_hash}/subtopic_fulltext.index"
    mapping_key = f"{pdf_hash}/subtopic_fulltext_mapping.json"

    if not os.path.exists(LOCAL_INDEX_PATH) or not os.path.exists(LOCAL_MAPPING_PATH):
        if s3_file_exists(index_key) and s3_file_exists(mapping_key):
            print(f"📥 Downloading FAISS index & mapping for PDF hash: {pdf_hash}")
            s3_download(index_key, LOCAL_INDEX_PATH)
            s3_download(mapping_key, LOCAL_MAPPING_PATH)
        else:
            raise FileNotFoundError(f"❌ No FAISS index found in S3 for PDF hash {pdf_hash}")

    index = faiss.read_index(LOCAL_INDEX_PATH)
    with open(LOCAL_MAPPING_PATH, "r") as f:
        mapping = json.load(f)

    return index, mapping


# ------------------------------
# Search Function
# ------------------------------
def search_subtopics(query, pdf_path, top_k=5):
    index, mapping = load_index_and_mapping(pdf_path)
    model = SentenceTransformer(MODEL_PATH)

    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = index.search(query_vec, top_k)

    results = []
    seen = set()  # to track duplicates

    for idx in indices[0]:
        entry = mapping[idx]
        metadata = entry.get("Metadata", "")

        snippet = extract_near_subtopic(
            full_text=entry.get("Text", ""),
            start_statement=metadata.get("start_statement", ""),
            end_statement=metadata.get("end_statement", ""),
            subtopic_title=entry.get("Subtopic", "")
        ).strip()

        # Key to identify duplicates — snippet text normalized + topic/subtopic
        dedupe_key = (snippet.lower(), entry.get("Topic", "").lower(), entry.get("Subtopic", "").lower())
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        results.append({
            "Module": entry.get("Module", ""),
            "Module Title": entry.get("Module Title", ""),
            "Topic": entry.get("Topic", ""),
            "Subtopic": entry.get("Subtopic", ""),
            "Learning Outcome": entry.get("Learning Outcome", ""),
            "Text Snippet": snippet,
            "Full Text": entry.get("Text", ""),
            "Metadata": metadata
        })

    return results



# ------------------------------
# Example Run
# ------------------------------
# if __name__ == "__main__":
#     query = "The Shutdown Decision"
#     pdf_path = "my_uploaded.pdf"  # Path to PDF whose index is already in S3
#     matches = search_subtopics(query, pdf_path, top_k=3)

#     for match in matches:
#         print("🧩 Subtopic:", match["Subtopic"])
#         print("📚 Module:", match["Module Title"])
#         print("🔖 Learning Outcome:", match["Learning Outcome"])
#         print("📌 Extracted Text:\n", match["Text Snippet"])
#         print("⚙️ Metadata:", match["Metadata"])
#         print("=" * 80)
