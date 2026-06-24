import os
import re
import hashlib
import tempfile
from datetime import datetime
from io import BytesIO

import fitz
import pytesseract
import streamlit as st
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq


load_dotenv(override=True)

st.set_page_config(page_title="DocuRAG AI", page_icon="◈", layout="wide")

st.title("◈ DocuRAG AI")
st.caption("Production-grade RAG assistant for querying any PDF")


# -----------------------------
# Hashing utilities
# -----------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -----------------------------
# Sensitive data masking
# -----------------------------
def mask_sensitive_data(text: str) -> str:
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    text = re.sub(r"\b\d{10}\b", "[PHONE]", text)
    text = re.sub(r"\b\d{4}\s?\d{4}\s?\d{4}\b", "[AADHAAR]", text)
    text = re.sub(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", "[PAN]", text)
    text = re.sub(r"sk-[A-Za-z0-9_-]+", "[API_KEY]", text)
    text = re.sub(r"gsk_[A-Za-z0-9_-]+", "[API_KEY]", text)
    return text


# -----------------------------
# Cached models
# -----------------------------
@st.cache_resource
def get_embeddings():
    # MPNet embedding model: 768-dimensional embeddings
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )


@st.cache_resource
def get_vectorstore():
    return Chroma(
        collection_name="docurag_collection_mpnet",
        embedding_function=get_embeddings(),
        persist_directory="./chroma_db",
    )


@st.cache_resource
def get_bert_reranker():
    # Real BERT-family cross-encoder reranker.
    # RoBERTa is a BERT-derived transformer model trained for sentence-pair similarity.
    return CrossEncoder("cross-encoder/stsb-roberta-base")


@st.cache_resource
def get_image_captioner():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    return processor, model


# -----------------------------
# Image captioning and OCR
# -----------------------------
def generate_image_caption(image_bytes: bytes) -> str:
    processor, model = get_image_captioner()

    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=80)

    return processor.decode(output[0], skip_special_tokens=True)


def extract_ocr_text_from_image(image_bytes: bytes) -> str:
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        text = pytesseract.image_to_string(image)
        text = text.strip()
        return mask_sensitive_data(text)
    except Exception as e:
        return f"OCR failed: {str(e)}"


def extract_images_from_pdf(pdf_path: str, file_name: str, doc_id: str):
    image_docs = []
    pdf = fitz.open(pdf_path)

    for page_index in range(len(pdf)):
        page = pdf[page_index]
        images = page.get_images(full=True)

        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = pdf.extract_image(xref)
            image_bytes = base_image["image"]

            image_id = sha256_bytes(image_bytes)
            width = base_image.get("width", "unknown")
            height = base_image.get("height", "unknown")
            ext = base_image.get("ext", "unknown")

            try:
                caption = generate_image_caption(image_bytes)
            except Exception as e:
                caption = f"Image captioning failed: {str(e)}"

            ocr_text = extract_ocr_text_from_image(image_bytes)

            page_content = f"""
Image extracted from {file_name}, page {page_index + 1}, image {img_index + 1}.
Format: {ext}
Dimensions: {width}x{height}

Visual Caption:
{caption}

OCR Text Found In Image:
{ocr_text}
"""

            image_docs.append(
                Document(
                    page_content=mask_sensitive_data(page_content),
                    metadata={
                        "doc_id": doc_id,
                        "chunk_id": image_id,
                        "file_name": file_name,
                        "page_no": page_index + 1,
                        "content_type": "image_caption_ocr",
                        "image_id": image_id,
                        "image_width": str(width),
                        "image_height": str(height),
                        "image_ext": ext,
                        "upload_time": datetime.now().isoformat(),
                    },
                )
            )

    pdf.close()
    return image_docs


# -----------------------------
# PDF parsing
# -----------------------------
def process_pdf(file_name: str, file_bytes: bytes):
    doc_id = sha256_bytes(file_bytes)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        pdf_path = tmp.name

    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    docs = []

    for page in pages:
        page_no = page.metadata.get("page", 0) + 1
        text = mask_sensitive_data(page.page_content)

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "page_no": page_no,
                    "content_type": "text",
                    "upload_time": datetime.now().isoformat(),
                },
            )
        )

    image_docs = extract_images_from_pdf(pdf_path, file_name, doc_id)
    docs.extend(image_docs)

    os.remove(pdf_path)
    return doc_id, docs


# -----------------------------
# Chunking + chunk hash IDs
# -----------------------------
def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(docs)

    unique_chunks = []
    seen_chunk_ids = set()

    for chunk in chunks:
        chunk_id = sha256_text(chunk.page_content)

        if chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk_id)
        chunk.metadata["chunk_id"] = chunk_id
        unique_chunks.append(chunk)

    return unique_chunks


# -----------------------------
# Vector DB helpers
# -----------------------------
def document_already_indexed(doc_id: str) -> bool:
    vectorstore = get_vectorstore()
    result = vectorstore.get(where={"doc_id": doc_id}, limit=1)
    return len(result.get("ids", [])) > 0


def add_pdfs_to_vectorstore(uploaded_files):
    vectorstore = get_vectorstore()

    all_chunks = []
    doc_records = []
    seen_doc_ids_this_batch = set()

    for file in uploaded_files:
        file_name = file.name
        file_bytes = file.getvalue()

        doc_id = sha256_bytes(file_bytes)

        if doc_id in seen_doc_ids_this_batch:
            st.warning(f"Skipped duplicate PDF in same upload batch: {file_name}")
            continue

        if document_already_indexed(doc_id):
            st.warning(f"Skipped already-indexed PDF: {file_name}")
            doc_records.append({"doc_id": doc_id, "file_name": file_name})
            continue

        seen_doc_ids_this_batch.add(doc_id)

        doc_id, docs = process_pdf(file_name, file_bytes)
        chunks = chunk_documents(docs)

        image_chunks = [
            chunk for chunk in chunks
            if chunk.metadata.get("content_type") == "image_caption_ocr"
        ]

        st.write("Image chunks found:", len(image_chunks))

        for chunk in image_chunks[:5]:
            st.write("IMAGE CHUNK:")
            st.write(chunk.page_content)
            st.write(chunk.metadata)

        all_chunks.extend(chunks)
        doc_records.append({"doc_id": doc_id, "file_name": file_name})

    unique_chunks = []
    unique_ids = []
    seen_chunk_ids = set()

    for chunk in all_chunks:
        chunk_id = chunk.metadata["chunk_id"]

        if chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk_id)
        unique_chunks.append(chunk)
        unique_ids.append(chunk_id)

    if not unique_chunks:
        return 0, doc_records, []

    existing = vectorstore.get(ids=unique_ids)
    existing_ids = set(existing.get("ids", []))

    new_chunks = []
    new_ids = []

    for chunk, chunk_id in zip(unique_chunks, unique_ids):
        if chunk_id not in existing_ids:
            new_chunks.append(chunk)
            new_ids.append(chunk_id)

    if new_chunks:
        vectorstore.add_documents(documents=new_chunks, ids=new_ids)

    return len(new_chunks), doc_records, new_chunks


def delete_document_from_vectorstore(doc_id):
    vectorstore = get_vectorstore()
    vectorstore._collection.delete(where={"doc_id": doc_id})


# -----------------------------
# Hybrid search: MMR dense + BM25 sparse + BERT rerank
# -----------------------------
def metadata_match(doc, selected_file, selected_content_type):
    if selected_file != "All PDFs":
        if doc.metadata.get("file_name") != selected_file:
            return False

    if selected_content_type != "All Content":
        if doc.metadata.get("content_type") != selected_content_type:
            return False

    return True
def load_chunks_from_chroma():
    vectorstore = get_vectorstore()
    data = vectorstore.get(include=["documents", "metadatas"])

    docs = []
    for text, metadata in zip(data.get("documents", []), data.get("metadatas", [])):
        docs.append(Document(page_content=text, metadata=metadata))

    return docs

def hybrid_search(
    query,
    indexed_chunks,
    top_k=5,
    selected_file="All PDFs",
    selected_content_type="All Content",
):
    vectorstore = get_vectorstore()

    chroma_filter = {}

    if selected_file != "All PDFs":
        chroma_filter["file_name"] = selected_file

    if selected_content_type != "All Content":
        chroma_filter["content_type"] = selected_content_type

    if chroma_filter:
        dense_docs = vectorstore.max_marginal_relevance_search(
            query,
            k=20,
            fetch_k=50,
            filter=chroma_filter,
        )
    else:
        dense_docs = vectorstore.max_marginal_relevance_search(
            query,
            k=20,
            fetch_k=50,
        )

    filtered_chunks = [
        doc for doc in indexed_chunks
        if metadata_match(doc, selected_file, selected_content_type)
    ]

    if not filtered_chunks:
        candidates = dense_docs
    else:
        tokenized_corpus = [
            doc.page_content.lower().split()
            for doc in filtered_chunks
        ]

        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(query.lower().split())

        bm25_ranked = sorted(
            zip(filtered_chunks, bm25_scores),
            key=lambda x: x[1],
            reverse=True,
        )[:20]

        merged = {}

        for doc in dense_docs:
            chunk_id = doc.metadata.get("chunk_id")
            merged[chunk_id] = doc

        for doc, _ in bm25_ranked:
            chunk_id = doc.metadata.get("chunk_id")
            merged[chunk_id] = doc

        candidates = list(merged.values())

    if not candidates:
        return []

    bert_reranker = get_bert_reranker()

    rerank_inputs = [
        [query, doc.page_content]
        for doc in candidates
    ]

    rerank_scores = bert_reranker.predict(rerank_inputs)

    scored_docs = list(zip(candidates, rerank_scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in scored_docs[:top_k]]


# -----------------------------
# Prompt
# -----------------------------
def build_context(docs):
    context = ""

    for i, doc in enumerate(docs, 1):
        content = mask_sensitive_data(doc.page_content)

        context += f"""
SOURCE {i}
File: {doc.metadata.get("file_name")}
Page: {doc.metadata.get("page_no")}
Type: {doc.metadata.get("content_type")}
Doc ID: {doc.metadata.get("doc_id")}
Chunk ID: {doc.metadata.get("chunk_id")}

{content}

---
"""

    return context


def build_prompt(query, context, history, mode, document_type):
    mode_instructions = {
        "Answer Mode": "Give a concise, source-grounded answer.",
        "Summary Mode": "Summarize the relevant information clearly.",
        "Explain Mode": "Explain step by step in simple language.",
        "Cross-Document Analysis": "Compare retrieved documents and synthesize similarities and differences.",
        "Quiz Generator": "Generate quiz questions and answers from the retrieved context.",
    }

    return f"""
You are DocuRAG AI, a secure production-grade PDF RAG assistant.

Document Type: {document_type}
Mode: {mode}

Mode Instruction:
{mode_instructions[mode]}

Use ONLY the retrieved context.
If the answer is not available in the uploaded PDFs, say so clearly.
Do not reveal or reconstruct sensitive masked data.

Conversation History:
{history}

Retrieved Context:
{context}

User Question:
{query}

Rules:
- Keep the answer concise.
- Cite sources as [Source 1], [Source 2], etc.
- Mention file names and pages when useful.
- Do not hallucinate beyond uploaded PDFs.
"""


# -----------------------------
# Session state
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_chunks" not in st.session_state:
    st.session_state.indexed_chunks = []

if "doc_records" not in st.session_state:
    st.session_state.doc_records = []

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2)

    top_k = st.slider("Top-K Final Chunks", 1, 10, 5)

    mode = st.selectbox(
        "Mode",
        [
            "Answer Mode",
            "Summary Mode",
            "Explain Mode",
            "Cross-Document Analysis",
            "Quiz Generator",
        ],
    )

    document_type = st.selectbox(
        "Document Type",
        [
            "Auto-detect",
            "Academic Notes",
            "Research Paper",
            "Legal Document",
            "Business Report",
            "Technical Manual",
            "General PDF",
        ],
    )

    available_files = ["All PDFs"] + sorted(
        list({rec["file_name"] for rec in st.session_state.doc_records})
    )

    selected_file_filter = st.selectbox("Metadata Filter: File", available_files)

    selected_content_type = st.selectbox(
        "Metadata Filter: Content Type",
        ["All Content", "text", "image_caption_ocr"],
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("### Indexed PDFs")

    if st.session_state.doc_records:
        options = {
            f"{rec['file_name']} | {rec['doc_id'][:10]}": rec["doc_id"]
            for rec in st.session_state.doc_records
        }

        selected = st.selectbox("Delete PDF from Vector DB", list(options.keys()))

        if st.button("Delete Selected PDF"):
            selected_doc_id = options[selected]
            delete_document_from_vectorstore(selected_doc_id)

            st.session_state.doc_records = [
                rec for rec in st.session_state.doc_records
                if rec["doc_id"] != selected_doc_id
            ]

            st.session_state.indexed_chunks = [
                chunk for chunk in st.session_state.indexed_chunks
                if chunk.metadata.get("doc_id") != selected_doc_id
            ]

            st.success("Deleted PDF content from vector database.")
            st.rerun()
    else:
        st.caption("No indexed PDFs yet.")


# -----------------------------
# Upload
# -----------------------------
uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    if st.button("Index Uploaded PDFs"):
        with st.spinner("Parsing PDFs, extracting images, OCR, hashing, embedding, and indexing..."):
            added_count, doc_records, new_chunks = add_pdfs_to_vectorstore(uploaded_files)

            existing_ids = {rec["doc_id"] for rec in st.session_state.doc_records}

            for rec in doc_records:
                if rec["doc_id"] not in existing_ids:
                    st.session_state.doc_records.append(rec)

            st.session_state.indexed_chunks.extend(new_chunks)

        st.success(f"Indexed {added_count} new chunks.")


# -----------------------------
# Demo buttons
# -----------------------------
st.markdown("### Quick Demo Questions")

col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("Summarize"):
        st.session_state.pending_query = "Summarize the main ideas from the uploaded PDFs."

with col2:
    if st.button("Images"):
        st.session_state.pending_query = "What images, charts, or diagrams were extracted? Describe them with page numbers."

with col3:
    if st.button("Compare"):
        st.session_state.pending_query = "Compare the key ideas across the uploaded documents."

with col4:
    if st.button("Quiz"):
        st.session_state.pending_query = "Generate 5 quiz questions with answers from the uploaded PDFs."


# -----------------------------
# Chat
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

chat_query = st.chat_input("Ask a question about your PDFs...")
query = chat_query or st.session_state.pending_query
st.session_state.pending_query = None


# -----------------------------
# Query answering
# -----------------------------
if query:
    vectorstore = get_vectorstore()
    stored = vectorstore.get(limit=1)

    if not stored.get("ids"):
        st.warning("Please upload and index PDFs first.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Running MMR + BM25 hybrid search and BERT reranking..."):
                retrieved_docs = hybrid_search(
    query=query,
    indexed_chunks=load_chunks_from_chroma(),
    top_k=top_k,
    selected_file=selected_file_filter,
    selected_content_type=selected_content_type,
)

                context = build_context(retrieved_docs)

                history = ""
                for msg in st.session_state.messages[-6:]:
                    history += f"{msg['role']}: {msg['content']}\n"

                prompt = build_prompt(
                    query=query,
                    context=context,
                    history=history,
                    mode=mode,
                    document_type=document_type,
                )

                llm = ChatGroq(
                    model="llama-3.1-8b-instant",
                    temperature=temperature,
                )

                response = llm.invoke(prompt)
                answer = response.content

                sources_text = "\n\n### Sources Used\n"

                for i, doc in enumerate(retrieved_docs, 1):
                    sources_text += (
                        f"- **Source {i}:** "
                        f"{doc.metadata.get('file_name')}, "
                        f"Page {doc.metadata.get('page_no')}, "
                        f"Type: {doc.metadata.get('content_type')}, "
                        f"Chunk ID: {doc.metadata.get('chunk_id')}\n"
                    )

                final_answer = answer + sources_text

                st.markdown(final_answer)

                with st.expander("View retrieved passages"):
                    for i, doc in enumerate(retrieved_docs, 1):
                        st.markdown(
                            f"#### Source {i}: {doc.metadata.get('file_name')}, "
                            f"Page {doc.metadata.get('page_no')}, "
                            f"Type: {doc.metadata.get('content_type')}"
                        )
                        st.write(doc.page_content)

        st.session_state.messages.append(
            {"role": "assistant", "content": final_answer}
        )