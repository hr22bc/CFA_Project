import os
import json
import re
import fitz  # PyMuPDF
import pprint
import boto3
from dotenv import load_dotenv

# Optional: Langchain & embeddings (if you're using later)
from langchain.vectorstores import FAISS
from langchain.schema import Document
from sentence_transformers import SentenceTransformer
from langchain.embeddings import HuggingFaceEmbeddings
import boto3
from botocore.config import Config

config = Config(
    read_timeout=120,  # increase timeout in seconds
    connect_timeout=10,
    retries={
        'max_attempts': 3,
        'mode': 'standard'
    }
)

bedrock_runtime = boto3.client("bedrock-runtime", region_name="us-east-1", config=config)

# ------------------------------
# Step 1: Extract TOC from PDF
# ------------------------------
def extract_toc_text(pdf_path, max_pages=10):
    print("📄 Extracting TOC pages from PDF...")
    doc = fitz.open(pdf_path)
    toc_text = ""
    for i in range(min(max_pages, len(doc))):
        toc_text += doc[i].get_text() + "\n"
    return toc_text.strip()

# ------------------------------
# Helper: Extract clean JSON from messy text
# ------------------------------
import re
import json

def extract_json_block(text):
    try:
        # Remove markdown/Claude wrappers (```json, '''json, etc.)
        cleaned = text.strip()
        cleaned = re.sub(r"^(```|''')\s*json\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^(```|''')", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"(```|''')\s*$", "", cleaned).strip()

        # Try parsing to confirm validity
        json.loads(cleaned)  # If this fails, it'll jump to except
        return cleaned

    except Exception as e:
        print("❌ JSON cleanup/parsing failed:", str(e))
        return text.strip()


# ------------------------------
# Step 2: Use Claude via Bedrock

def fetch_structure_from_toc_claude(toc_text, model_id="us.anthropic.claude-3-7-sonnet-20250219-v1:0", region="us-east-1",config=config):
    print("🤖 Calling Claude via Bedrock...")
    prompt = f"""

You are given the Table of Contents (TOC) of a course PDF. Extract the structure into a nested JSON format with this hierarchy:

Learning Module Number -> Learning Module Title → Topic → Subtopics (if available) → Start Page -> End Page
Use the Above Keywords dont change them.
Return only JSON. Do not include explanations. Follow the Required Format Always donot give Extra INformation or Explation.

TOC Text:
{toc_text}
"""
#     #prompt = f"""
# You are given the Table of Contents (TOC) of a course PDF. Extract the structure into a clean JSON array with this hierarchy:

# Subject → Learning Module Number → Learning Module Title → Lesson → Subtopic (optional) → Page Number

# Strictly follow the TOC formatting and ensure all items are captured. Return only JSON.

# Example format:

# [
#   {{
#     "Subject": "Economics",
#     "Module Number": "Learning Module 1",
#     "Module Title": "The Firm and Market Structures",
#     "Lesson": "Introduction",
#     "Subtopic": null,
#     "Page Number": 3
#   }},
#   ...
# ]

# TOC Text:
# {toc_text}
# """

    bedrock = boto3.client("bedrock-runtime", region_name=region)

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "messages": [
            {
                "role": "user",
                "content": prompt.strip()
            }
        ],
        "max_tokens": 100000,
        "temperature": 0.0
    }

    try:
        response = bedrock.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json"
        )

        result = json.loads(response["body"].read().decode())
        structured_text = result["content"][0]["text"].strip()
        print("raw data came ")
        # ✅ Save raw response from Claude (complete)
        with open("claude_full_raw_output.txt", "w", encoding="utf-8") as f:
            f.write(structured_text)
        print("done")
        # Extract and parse JSON
        cleaned_json = extract_json_block(structured_text)
        print("cleaned json")
        try:
            parsed = json.loads(cleaned_json)
            with open("texttoc_cleaned_output.json", "w", encoding="utf-8") as f:
                json.dump(parsed, f, indent=2, ensure_ascii=False)
            return parsed

        except json.JSONDecodeError as e:
            print("❌ JSON parsing failed:", e)
            return {
                "error": f"❌ Failed to parse JSON: {str(e)}"
            }

    except Exception as e:
        print("❌ Claude API call failed:", str(e))
        return {
            "error": f"❌ Claude API call failed: {str(e)}"
        }

# ------------------------------
# Step 3: Main Runner
# # ------------------------------
if __name__ == "__main__":
    print("✅ Script started...")

    pdf_path = "/home/ubuntu/CFA_project/2025_CFA_L1V2_Econ_ONLINE (1).pdf"
    toc_text = extract_toc_text(pdf_path)

    if not toc_text.strip():
        print("❗ TOC text is empty. Check PDF path or TOC pages.")
        exit(1)

    toc_json = fetch_structure_from_toc_claude(toc_text)

    print("\n📚 Final TOC Output:")
    pprint.pprint(toc_json)
