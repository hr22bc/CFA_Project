import os
import json
import fitz  # PyMuPDF
import boto3
from typing import List, Union
from dotenv import load_dotenv

# Load AWS Credentials for Bedrock IAM role
load_dotenv()
session = boto3.Session()
bedrock = session.client("bedrock-runtime", region_name="us-east-1")  # Adjust region if needed

# Claude prompt builder
def build_prompt(text):
    return f"""You are a helpful assistant. Extract complete Learning Outcome statements from the following educational text. Donot Break the sentence in two parts if you encounter "and" in between the full LO statement. Each text is having one LO so extract full statement donot break it into multiple statement.
These could be the starting words for Learning ouctomes starting words for your help : describe|calculate|explain|compare|determine|identify|evaluate|interpret|analyze|distinguish|demonstrate|discuss|define|contrast|understand|assess|recognize|list|differentiate|state|outline

Text:
{text}

Only return Learning Outcomes as a list like:
1. ...
2. ...
If none found, return "None"."""

# Claude Bedrock call
def call_claude(prompt):
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1000,
        "temperature": 0.3,
        "top_k": 250,
        "top_p": 1,
        "stop_sequences": ["\n\nHuman:"],
        "messages": [{"role": "user", "content": prompt}],
    }

    response = bedrock.invoke_model(
        modelId="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
        body=json.dumps(body),
        contentType="application/json"
    )
    result = json.loads(response["body"].read().decode())
    return result["content"][0]["text"].strip()

# Extract page text from topic page
def extract_page_text(pdf_path, page_num):
    doc = fitz.open(pdf_path)
    if 0 <= page_num < len(doc):
        return doc.load_page(page_num).get_text("text")
    return ""

# Parse Claude output into list
def parse_lo_output(text):
    if "None" in text:
        return []
    lines = text.strip().split('\n')
    outcomes = [line.split('.', 1)[1].strip() if '.' in line else line.strip() for line in lines]
    return [o for o in outcomes if len(o) > 5]

# Helper to skip unwanted topics
def should_skip_topic(title: str) -> bool:
    """
    Returns True only if the title is an exact match (or close variant)
    of sections that should be skipped, like "Introduction", "Solutions", etc.
    """
    title_clean = title.strip().lower()

    skip_titles = {
        "introduction",
        "practice problems",
        "solutions",
        "solution",
        "practice problem"
    }

    return title_clean in skip_titles

# Main pipeline
def process_pdf_with_toc_json(pdf_path: str, toc_json_or_dict: Union[str, dict], output_json_path: str) -> dict:
    # Load TOC data from path or dict
    if isinstance(toc_json_or_dict, dict):
        toc_data = toc_json_or_dict
    else:
        with open(toc_json_or_dict, "r") as f:
            toc_data = json.load(f)

    # Process each module and topic
    for module_key, module_data in toc_data.items():
        for topic in module_data.get("Topics", []):
            title = topic.get("Topic") or topic.get("title", "Unknown Topic")
            if should_skip_topic(title):
                print(f"⏭️ Skipping topic: {title}")
                topic["learning_outcomes"] = []
                continue

            page = topic.get("Start Page") or topic.get("Start page")
            if page is None:
                topic["learning_outcomes"] = []
                continue

            adjusted_page = page + 8  # Manual offset

            print(f"\n🔍 Processing: {title} (Page {adjusted_page})")

            text = extract_page_text(pdf_path, adjusted_page - 1)
            if not text.strip():
                print("⚠️ No text found on page")
                topic["learning_outcomes"] = []
                continue

            prompt = build_prompt(text)
            try:
                response = call_claude(prompt)
                learning_outcomes = parse_lo_output(response)
                topic["learning_outcomes"] = learning_outcomes
                print(f"✅ Extracted {len(learning_outcomes)} outcomes.")
            except Exception as e:
                print(f"❌ Error: {e}")
                topic["learning_outcomes"] = []

    # Save updated JSON
    with open(output_json_path, "w") as f:
        json.dump(toc_data, f, indent=2)

    print(f"\n✅ Final JSON with Learning Outcomes saved to {output_json_path}")
    return toc_data



# # Main pipeline
# def process_pdf_with_toc_json(pdf_path: str, toc_json_or_dict: Union[str, dict], output_json_path: str) -> dict:
#     # Load TOC data from path or dict
#     if isinstance(toc_json_or_dict, dict):
#         toc_data = toc_json_or_dict
#     else:
#         with open(toc_json_or_dict, "r") as f:
#             toc_data = json.load(f)

#     # Process each module and topic
#     for module_key, module_data in toc_data.items():
#         for topic in module_data.get("Topics", []):
#             page = topic.get("Start Page") or topic.get("Start page")
#             if page is None:
#                 topic["learning_outcomes"] = []
#                 continue

#             adjusted_page = page + 8  # Manual offset
#             title = topic.get("Topic") or topic.get("title", "Unknown Topic")

#             print(f"\n🔍 Processing: {title} (Page {adjusted_page})")

#             text = extract_page_text(pdf_path, adjusted_page - 1)
#             if not text.strip():
#                 print("⚠️ No text found on page")
#                 topic["learning_outcomes"] = []
#                 continue

#             prompt = build_prompt(text)
#             try:
#                 response = call_claude(prompt)
#                 learning_outcomes = parse_lo_output(response)
#                 topic["learning_outcomes"] = learning_outcomes
#                 print(f"✅ Extracted {len(learning_outcomes)} outcomes.")
#             except Exception as e:
#                 print(f"❌ Error: {e}")
#                 topic["learning_outcomes"] = []

#     # Save updated JSON
#     with open(output_json_path, "w") as f:
#         json.dump(toc_data, f, indent=2)

#     print(f"\n✅ Final JSON with Learning Outcomes saved to {output_json_path}")
#     return toc_data
# process_pdf_with_toc_json(
#     pdf_path="/home/ubuntu/CFA_project/2025_CFA_L1V2_Econ_ONLINE (1).pdf",
#     toc_json_or_dict="/home/ubuntu/CFA_project/texttoc_cleaned_output.json",
#     output_json_path="TOC_with_LOs.json"
# )
