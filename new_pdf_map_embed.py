import os
import json
import hashlib
import boto3
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

s3_client = boto3.client("s3")
S3_BUCKET = "cfa-project-1"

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

def s3_upload(local_path, key):
    s3_client.upload_file(local_path, S3_BUCKET, key)

import json
import re

def normalize_key(s):
    """Normalize text for matching: lowercase, strip spaces, remove punctuation."""
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', s.strip().lower()))

def merge_metadata_into_flatten(flattened_path, metadata_path, output_path):
    with open(flattened_path, "r") as f:
        flattened = json.load(f)
    with open(metadata_path, "r") as f:
        metadata_entries = json.load(f)

    # Create lookup from normalized topic + subtopic
    metadata_lookup = {
        (
            normalize_key(entry["Metadata"]["Topic"]),
            normalize_key(entry["Metadata"]["Subtopic"])
        ): entry["Metadata"]
        for entry in metadata_entries
    }

    for entry in flattened:
        topic_key = normalize_key(entry.get("Topic", ""))
        subtopic_key = normalize_key(entry.get("Subtopic", ""))
        match_key = (topic_key, subtopic_key)

        if match_key in metadata_lookup:
            entry["Metadata"] = metadata_lookup[match_key]
        else:
            # Default empty metadata if no match
            entry["Metadata"] = {
                "summary": "",
                "concepts": "",
                "start_statement": "",
                "end_statement": "",
                "tags": [],
                "difficulty": "",
                "relevant_figures": [],
                "last_updated_by": "",
                "last_updated_on": ""
            }

    with open(output_path, "w") as f:
        json.dump(flattened, f, indent=2)
    return output_path


def create_faiss_index(data_path, model_path, index_path, mapping_path):
    with open(data_path, "r") as f:
        data = json.load(f)
    model = SentenceTransformer(model_path)

    embedding_inputs = []
    index_to_data = []

    for entry in data:
        subtopic = entry.get("Subtopic", "")
        metadata = entry.get("Metadata", {})
        full_text = entry.get("Text", "")

        embedding_text = (
            subtopic + "\n" +
            metadata.get("summary", "") + "\n" +
            (metadata.get("concepts", "") if isinstance(metadata.get("concepts", ""), str) else " ".join(metadata.get("concepts", []))) + "\n" +
            full_text
        )
        embedding_inputs.append(embedding_text)
        index_to_data.append(entry)

    embeddings = model.encode(embedding_inputs, convert_to_numpy=True, normalize_embeddings=True)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, index_path)
    with open(mapping_path, "w") as f:
        json.dump(index_to_data, f, indent=2)

    return index_path, mapping_path

def process_new_pdf_with_s3(pdf_path, flattened_json_path, metadata_json_path, model_path):
    pdf_hash = get_file_hash(pdf_path)
    s3_prefix = f"{pdf_hash}/"

    # File keys
    flattened_key = s3_prefix + "flattened_output.json"
    merged_key = s3_prefix + "flattened_with_metadata.json"
    index_key = s3_prefix + "subtopic_fulltext.index"
    mapping_key = s3_prefix + "subtopic_fulltext_mapping.json"

    # Check if already exists in S3
    if all(s3_file_exists(k) for k in [flattened_key, merged_key, index_key, mapping_key]):
        print("✅ Files already exist in S3. Downloading...")
        s3_download(merged_key, "flattened_with_metadata.json")
        s3_download(index_key, "subtopic_fulltext.index")
        s3_download(mapping_key, "subtopic_fulltext_mapping.json")
        return

    # Step 1: Merge metadata
    merged_path = merge_metadata_into_flatten(flattened_json_path, metadata_json_path, "flattened_with_metadata.json")

    # Step 2: Create FAISS index
    index_path, mapping_path = create_faiss_index(merged_path, model_path, "subtopic_fulltext.index", "subtopic_fulltext_mapping.json")

    # Step 3: Upload to S3
    s3_upload(flattened_json_path, flattened_key)
    s3_upload(merged_path, merged_key)
    s3_upload(index_path, index_key)
    s3_upload(mapping_path, mapping_key)

    print(f"🚀 Processed and uploaded files for PDF hash: {pdf_hash}")
