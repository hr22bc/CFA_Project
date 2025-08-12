import streamlit as st
import os
import tempfile
import json
import pandas as pd
import fitz  # PyMuPDF
from io import BytesIO
import re

# Import your logic functions (make sure these modules are importable)
from step1_toc import *
from pipeline_lo import *
from text_extraction_topic import *
from flatten import flatten_learning_outcomes
from v2_querydb import search_subtopics
from new_pdf_map_embed import process_new_pdf_with_s3

st.title("Extraction from PDF as per Learning Outcome")

# Paths for persistent files
FLATTENED_JSON_PATH = "flattened_output.json"
FLATTENED_EXCEL_PATH = "flattened_output.xlsx"
PDF_CACHE_PATH = "last_uploaded.pdf"
TOC_WITH_LOS_JSON_PATH = "TOC_with_LOs.json"
PAGE_OFFSET = 8  # Adjust as per need

# --------------------------
# Utility: normalize text
# --------------------------
def normalize_text(s: str) -> str:
    if not s:
        return ""
    # remove extra whitespace, normalize quotes, lower-case, remove non-word chars except spaces
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'[^\w\s]', ' ', s)  # keep words and spaces
    return s.strip().lower()

# --------------------------
# Merge consecutive pages
# --------------------------
def merge_consecutive_pages(pages):
    """Take sorted list of ints, return merged ranges e.g. [1,2,3,5] -> [(1,3),(5,5)]"""
    if not pages:
        return []
    pages = sorted(set(pages))
    ranges = []
    start = prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append((start, prev))
            start = prev = p
    ranges.append((start, prev))
    return ranges

# --------------------------
# Find pages for snippet
# --------------------------
def find_pages_for_snippet(pdf_path: str, snippet: str, min_match_words: int = 5, rel_threshold: float = 0.15):
    """
    Robust search for pages that contain the snippet.
    Returns a list of page numbers (1-indexed).
    Steps:
      1) Try to find first & last sentence occurrences -> return full range between them
      2) Token overlap scoring and thresholding
      3) Substring fallback
    """
    if not snippet or not os.path.exists(pdf_path):
        return []

    # Load doc and get page texts (cached in list)
    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    page_texts = []
    page_texts_norm = []
    for i in range(num_pages):
        txt = doc[i].get_text("text") or ""
        page_texts.append(txt)
        page_texts_norm.append(normalize_text(txt))

    # Normalize snippet and split into sentences
    snippet_norm = snippet.strip()
    # split into sentences (simple heuristic)
    sentences = re.split(r'(?<=[\.\?\!])\s+', snippet_norm)
    first_sent = sentences[0].strip() if sentences else ""
    last_sent = sentences[-1].strip() if len(sentences) > 1 else first_sent

    # Function to find page of a sentence (substring search on normalized text)
    def find_page_of_sentence(sentence):
        if not sentence:
            return -1
        s_norm = normalize_text(sentence)
        for i, pt in enumerate(page_texts_norm):
            if s_norm and s_norm in pt:
                return i + 1
        return -1

    # 1) Try first/last sentence approach
    first_page = find_page_of_sentence(first_sent)
    last_page = find_page_of_sentence(last_sent)
    if first_page != -1 and last_page != -1:
        # ensure correct order
        start_p = min(first_page, last_page)
        end_p = max(first_page, last_page)
        return list(range(start_p, end_p + 1))

    # 2) Token-overlap scoring
    # Build token sets
    def tokens(s):
        s2 = normalize_text(s)
        toks = [t for t in s2.split() if len(t) > 2]  # ignore tiny tokens
        return set(toks)

    snippet_tokens = tokens(snippet)
    if not snippet_tokens:
        # fallback: substring search
        return [i+1 for i,pt in enumerate(page_texts_norm) if snippet_norm.lower() in pt]

    # compute threshold
    rel_thresh_count = max(min_match_words, int(len(snippet_tokens) * rel_threshold))

    page_scores = []
    for i, p_tokens in enumerate(page_texts_norm):
        page_tok_set = set([t for t in p_tokens.split() if len(t) > 2])
        common = snippet_tokens.intersection(page_tok_set)
        count = len(common)
        page_scores.append((i + 1, count))

    # pick pages meeting threshold
    matched_pages = [p for p, score in page_scores if score >= rel_thresh_count]

    # If none meet threshold, pick top 1 or 2 best-scoring pages (but only if score > 0)
    if not matched_pages:
        sorted_scores = sorted(page_scores, key=lambda x: x[1], reverse=True)
        if sorted_scores and sorted_scores[0][1] > 0:
            # pick top 1-3 pages with positive score
            top_pages = [p for p, s in sorted_scores[:3] if s > 0]
            matched_pages = top_pages

    # 3) substring fallback if still none
    if not matched_pages:
        for i, pt in enumerate(page_texts_norm):
            if snippet_norm.lower() in pt:
                matched_pages.append(i + 1)

    # dedupe and merge consecutive pages
    matched_pages = sorted(set(matched_pages))
    return matched_pages

# --------------------------
# Extract pages and return BytesIO
# --------------------------
def extract_pdf_matched_pages(pdf_path, pages):
    """Given list of 1-indexed pages, extract them into a new PDF BytesIO"""
    if not pages:
        return None
    # ensure pages are valid numbers
    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    pages = [p for p in pages if 1 <= p <= num_pages]
    if not pages:
        return None
    output = fitz.open()
    for p in pages:
        output.insert_pdf(doc, from_page=p - 1, to_page=p - 1)
    out_bytes = BytesIO()
    output.save(out_bytes)
    out_bytes.seek(0)
    return out_bytes

# --------------------------
# Load session data if available
# --------------------------
if "flattened_df" not in st.session_state:
    if os.path.exists(FLATTENED_JSON_PATH):
        with open(FLATTENED_JSON_PATH, "r") as f:
            flattened_data = json.load(f)
            st.session_state.flattened_df = pd.DataFrame(flattened_data)
    else:
        st.session_state.flattened_df = None

if "mapped_json" not in st.session_state:
    if os.path.exists(TOC_WITH_LOS_JSON_PATH):
        with open(TOC_WITH_LOS_JSON_PATH, "r") as f:
            st.session_state.mapped_json = json.load(f)
    else:
        st.session_state.mapped_json = None

# ---------- LOGIN SETUP ----------
VALID_USERNAME = "admin"
VALID_PASSWORD = "1234"

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🔐 Login to Use PDF QA App")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

        if submitted:
            if username == VALID_USERNAME and password == VALID_PASSWORD:
                st.session_state.logged_in = True
                st.success("✅ Logged in successfully!")
                st.rerun()
            else:
                st.error("❌ Invalid username or password")
    st.stop()

# --- Upload / process PDF (your pipeline) ---
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])



if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_pdf_path = tmp_file.name

    st.success("✅ PDF uploaded successfully")

    if st.button("Extract TOC and Learning Outcomes"):
        with st.spinner("Processing..."):
            try:
                toc_text = extract_toc_text(tmp_pdf_path)
                if not toc_text.strip():
                    st.error("❗ TOC text is empty. Check TOC pages.")
                    st.stop()

                toc_json = fetch_structure_from_toc_claude(toc_text)

                mapped_json = process_pdf_with_toc_json(tmp_pdf_path, toc_json, output_json_path=TOC_WITH_LOS_JSON_PATH)
                st.session_state.mapped_json = mapped_json
                st.subheader("📘 TOC with Learning Outcomes")
                st.json(mapped_json)

                output_dict = process_json_text_extraction(tmp_pdf_path, mapped_json, page_offset=PAGE_OFFSET)
                with open("output_with_text.json", "w") as f:
                    json.dump(output_dict, f, indent=2)

                st.download_button(
                    label="📥 Download Full JSON",
                    data=json.dumps(output_dict, indent=2),
                    file_name="toc_with_los.json",
                    mime="application/json"
                )

                flattened_entries = flatten_learning_outcomes(output_dict)
                df = pd.DataFrame(flattened_entries)
                st.session_state.flattened_df = df

                with open(FLATTENED_JSON_PATH, "w") as f:
                    json.dump(flattened_entries, f, indent=2)
                df.to_excel(FLATTENED_EXCEL_PATH, index=False)
                

                # Cache PDF for query stage
                with open(tmp_pdf_path, "rb") as src, open(PDF_CACHE_PATH, "wb") as dest:
                    dest.write(src.read())
                process_new_pdf_with_s3(
    pdf_path=PDF_CACHE_PATH,
    flattened_json_path=FLATTENED_JSON_PATH,
    metadata_json_path="subtopic_metadata.json",
    model_path="/home/ubuntu/CFA_project/models/all-MiniLM-L6-v2"
)
                st.success("✅ Flattening complete. You can now explore Learning Outcomes.")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    # Clean up temp file
    if os.path.exists(tmp_pdf_path):
        os.remove(tmp_pdf_path)

if st.session_state.mapped_json:
    with st.expander("📑 View TOC  Structure"):
        st.json(st.session_state.mapped_json)
else:
    st.info("ℹ️ No previously extracted structure found.")

# with st.expander("View Knowledge Graph"):
#     try:
#         with open("/home/ubuntu/CFA_project/full_kg.html", "r", encoding="utf-8") as f:
#             kg_html = f.read()
#         # Bigger and full width KG
#         st.components.v1.html(kg_html, height=900, width=1000, scrolling=True)
#     except FileNotFoundError:
#         st.warning("⚠️ KG HTML file not found. Please generate it first.")

##############LO Selection ###############
if st.session_state.flattened_df is not None:
    st.subheader("🔍 Search by Learning Outcome(s)")
    df = st.session_state.flattened_df
    df.columns = df.columns.str.strip()
    df["Learning Outcome"] = df["Learning Outcome"].astype(str).str.strip()

    lo_list = df["Learning Outcome"].dropna().unique().tolist()

    # Use a form so pressing Enter triggers
    with st.form("lo_form", clear_on_submit=False):
        lo_selected_list = st.multiselect("Select Learning Outcomes", lo_list)
        lo_submit = st.form_submit_button("Show LO Details")

    if lo_submit and lo_selected_list:
        # Filter by selected LO(s)
        selected_rows = df[df["Learning Outcome"].isin(lo_selected_list)]

        # Remove duplicates (keeping the first occurrence for each LO)
        selected_rows = selected_rows.drop_duplicates(
            subset=["Learning Outcome", "Module", "Topic", "Start Page", "End Page"]
        ).reset_index(drop=True)

        for idx, (_, selected_row) in enumerate(selected_rows.iterrows(), start=1):
            st.markdown(f"### {idx}. Learning Outcome Details")
            st.markdown(f"**Module:** {selected_row['Module']}")
            st.markdown(f"**Topic:** {selected_row['Topic']}")
            st.markdown(f"**Learning Outcome:** {selected_row['Learning Outcome']}")

            start_page = selected_row.get("Start Page")
            end_page = selected_row.get("End Page")

            if start_page is not None and end_page is not None:
                st.markdown(f"**PDF Page Range:** {start_page} – {end_page}")
                if os.path.exists(PDF_CACHE_PATH):
                    snippet_pdf = extract_pdf_matched_pages(
                        PDF_CACHE_PATH,
                        list(range(start_page + PAGE_OFFSET, end_page + PAGE_OFFSET + 1))
                    )
                    if snippet_pdf:
                        st.download_button(
                            label=f"📥 Download LO PDF Snippet ({start_page}-{end_page})",
                            data=BytesIO(snippet_pdf.getvalue()),  # fresh BytesIO
                            file_name=f"LO_Pages_{start_page}_to_{end_page}.pdf",
                            mime="application/pdf",
                            key=f"download_btn_lo_{idx}"
                        )
                else:
                    st.warning("⚠️ Cached PDF not found. Please re-upload the source PDF.")
            st.markdown("---")



# --- Query interface ---
st.subheader("💬 Search by Content Meta Tag")
with st.form("query_form"):
    user_query = st.text_input("Enter your question/query:")
    query_submit = st.form_submit_button("Search")

if query_submit and user_query:
    if not os.path.exists(PDF_CACHE_PATH):
        st.error("⚠️ No cached PDF available. Upload and 'Extract TOC and Learning Outcomes' first.")
    else:
        # Split by comma and strip whitespace
        query_terms = [q.strip() for q in user_query.split(",") if q.strip()]
        all_matches = []

        with st.spinner("Searching..."):
            for q in query_terms:
                matches = search_subtopics(q, PDF_CACHE_PATH, top_k=3)
                # Tag each match with its query term
                for m in matches:
                    m["Search Term"] = q
                all_matches.extend(matches)

        st.markdown("### 🔎 Search Results")
        for idx, match in enumerate(all_matches):
            snippet_text = match.get("Text Snippet", "").strip()
            matched_pages = []
            snippet_pdf = None

            if snippet_text:
                matched_pages = find_pages_for_snippet(PDF_CACHE_PATH, snippet_text)
                if not matched_pages:
                    words = [w for w in normalize_text(snippet_text).split() if len(w) > 3]
                    fallback_text = " ".join(words[:6])
                    if fallback_text:
                        matched_pages = find_pages_for_snippet(PDF_CACHE_PATH, fallback_text)

                if matched_pages:
                    snippet_pdf = extract_pdf_matched_pages(PDF_CACHE_PATH, matched_pages)

            st.markdown(f"**🔍 Search Term:** {match.get('Search Term')}")
            st.markdown(f"**📘 Module:** {match.get('Module Title')}")
            st.markdown(f"**📌 Topic:** {match.get('Topic')}")
            st.markdown(f"**🔹 Subtopic:** {match.get('Subtopic')}")
            st.markdown(f"**📝 Learning Outcome:** {match.get('Learning Outcome')}")
            st.markdown(f"**📄 Extracted Snippet:**\n{snippet_text}")
            #st.markdown(f"**📝 Meta_Data:** {match.get('Metadata')}")

            if matched_pages:
                ranges = merge_consecutive_pages(matched_pages)
                ranges_str = ", ".join([f"{a}-{b}" if a != b else f"{a}" for a, b in ranges])
                st.markdown(f"**📑 Matched Pages:** {ranges_str}")
                if snippet_pdf:
                    st.download_button(
                        label=f"📥 Download Matched Pages ({ranges_str})",
                        data=BytesIO(snippet_pdf.getvalue()),
                        file_name=f"Matched_pages_{'_'.join(map(str, matched_pages))}.pdf",
                        mime="application/pdf",
                        key=f"download_btn_{idx}"
                    )
            else:
                st.markdown("**📑 Matched Pages:** _No confident page match found_")
            st.markdown("---")
