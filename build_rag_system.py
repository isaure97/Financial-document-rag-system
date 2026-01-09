"""
build_rag_system.py
Build the RAG system by creating ChromaDB from PDFs or evaluation dataset

USAGE:
1. Place your PDF files in the 'DIC/' folder at project root
2. Run: python build_rag_system.py
3. Choose option 1 (evaluation dataset) or option 2 (your PDFs)

This script will:
- Extract text from PDFs or load corpus.json
- Create intelligent chunks with overlap
- Generate embeddings with E5-large
- Store in ChromaDB for fast retrieval
"""

import os
import re
import json
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import chromadb
from PyPDF2 import PdfReader


# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = SCRIPT_DIR

PDF_FOLDER = os.path.join(PROJECT_DIR, "DIC")
CHROMA_DIR = os.path.join(PROJECT_DIR, "chroma_db")
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset_eval")
CORPUS_FILE = os.path.join(DATASET_DIR, "corpus.json")

# Chunking parameters
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300


# ============================================================================
# OPTION 1: BUILD FROM EVALUATION DATASET (corpus.json)
# ============================================================================

def build_from_corpus():
    """
    Build ChromaDB from the evaluation dataset (corpus.json)
    Recommended for testing and evaluation
    """
    print("\n📂 Loading corpus.json...")
    
    if not os.path.exists(CORPUS_FILE):
        print(f"❌ File not found: {CORPUS_FILE}")
        print("💡 Make sure you have the dataset_eval folder with corpus.json")
        return False
    
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    
    print(f"✓ {len(corpus)} chunks loaded")
    
    uuids = list(corpus.keys())
    texts = list(corpus.values())
    
    # Generate embeddings
    print("\n🧠 Computing embeddings with E5-large...")
    print("   This may take 5-15 minutes depending on your hardware")
    
    model = SentenceTransformer('intfloat/multilingual-e5-large')
    
    # Add "passage:" prefix for E5 (required)
    prefixed_texts = [f"passage: {text}" for text in texts]
    
    batch_size = 16
    vectors = []
    
    for i in tqdm(range(0, len(prefixed_texts), batch_size), desc="Embeddings"):
        batch = prefixed_texts[i:i + batch_size]
        emb = model.encode(
            batch, 
            convert_to_numpy=True, 
            show_progress_bar=False, 
            normalize_embeddings=True
        )
        vectors.extend(emb)
    
    # Store in ChromaDB
    print("\n💾 Storing in ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    
    try:
        client.delete_collection(name="rag_collection")
        print("🗑️  Previous collection deleted")
    except:
        pass
    
    collection = client.create_collection(name="rag_collection")
    
    embeddings = [v.tolist() if hasattr(v, "tolist") else v for v in vectors]
    
    collection.add(
        documents=texts,
        metadatas=[{"corpus_id": uuid} for uuid in uuids],
        ids=uuids,
        embeddings=embeddings
    )
    
    print(f"✅ {len(uuids)} chunks added to ChromaDB (collection: rag_collection)")
    return True


# ============================================================================
# OPTION 2: BUILD FROM YOUR PDF FILES
# ============================================================================

def clean_text(text):
    """Clean extracted text"""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def smart_chunk(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Intelligent chunking with overlap
    Tries to end chunks on sentence boundaries
    """
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to end on a period
        if end < len(text):
            last_period = text[max(start, end-200):end].rfind('.')
            if last_period != -1:
                end = max(start, end-200) + last_period + 1
        
        chunk = text[start:end].strip()
        if len(chunk) > 50:  # Only keep chunks with meaningful content
            chunks.append(chunk)
        
        start = end - overlap
    
    return chunks


def build_from_pdfs():
    """
    Build ChromaDB from PDF files in DIC/ folder
    For production use with your actual documents
    """
    print(f"\n📂 Reading PDFs from {PDF_FOLDER}...")
    
    if not os.path.exists(PDF_FOLDER):
        print(f"❌ Folder not found: {PDF_FOLDER}")
        print("💡 Create the DIC/ folder and add your PDF files")
        return False
    
    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print(f"❌ No PDF files found in {PDF_FOLDER}")
        return False
    
    all_chunks = []
    
    for filename in tqdm(pdf_files, desc="Processing PDFs"):
        path = os.path.join(PDF_FOLDER, filename)
        
        try:
            reader = PdfReader(path)
            text = ""
            
            # Extract text from all pages
            for page in reader.pages:
                text += (page.extract_text() or "") + " "
            
            text = clean_text(text)
            
            if len(text) < 100:
                print(f"⚠️  {filename}: text too short, skipped")
                continue
            
            # Create chunks
            chunks = smart_chunk(text)
            
            for i, chunk in enumerate(chunks):
                all_chunks.append({
                    "text": chunk,
                    "metadata": {
                        "source": filename,
                        "chunk_id": i,
                        "total_chunks": len(chunks)
                    }
                })
            
            print(f"✓ {filename}: {len(chunks)} chunks created")
            
        except Exception as e:
            print(f"❌ Error with {filename}: {e}")
    
    if not all_chunks:
        print("❌ No chunks created")
        return False
    
    print(f"\n📊 Total: {len(all_chunks)} chunks from {len(pdf_files)} PDFs")
    
    # Generate embeddings
    print("\n🧠 Computing embeddings with E5-large...")
    print("   This may take 5-15 minutes depending on your hardware")
    
    model = SentenceTransformer('intfloat/multilingual-e5-large')
    
    texts = [f"passage: {c['text']}" for c in all_chunks]
    
    batch_size = 16
    vectors = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Embeddings"):
        batch = texts[i:i + batch_size]
        emb = model.encode(
            batch, 
            convert_to_numpy=True, 
            show_progress_bar=False, 
            normalize_embeddings=True
        )
        vectors.extend(emb)
    
    # Store in ChromaDB
    print("\n💾 Storing in ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    
    try:
        client.delete_collection(name="rag_collection")
        print("🗑️  Previous collection deleted")
    except:
        pass
    
    collection = client.create_collection(name="rag_collection")
    
    embeddings = [v.tolist() if hasattr(v, "tolist") else v for v in vectors]
    
    collection.add(
        documents=[c["text"] for c in all_chunks],
        metadatas=[c["metadata"] for c in all_chunks],
        ids=[f"chunk_{i}" for i in range(len(all_chunks))],
        embeddings=embeddings
    )
    
    print(f"✅ {len(all_chunks)} chunks added to ChromaDB (collection: rag_collection)")
    return True


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("="*70)
    print(" 🏗️  RAG SYSTEM BUILDER")
    print("="*70)
    
    print("\nChoose your data source:")
    print("  1. Evaluation dataset (corpus.json) - Recommended for testing")
    print("  2. Your PDF files (DIC/ folder) - For production")
    
    choice = input("\nYour choice (1 or 2): ").strip()
    
    success = False
    
    if choice == "1":
        success = build_from_corpus()
    
    elif choice == "2":
        success = build_from_pdfs()
    
    else:
        print("❌ Invalid choice")
        return
    
    if success:
        print("\n" + "="*70)
        print(" ✅ BUILD COMPLETED!")
        print("="*70)
        print("\nNext steps:")
        print("  • Test with CLI: python chatbot_langchain.py")
        print("  • Test with web UI: streamlit run interface_langchain.py")
        print("  • Evaluate: python evaluate_system.py")
        print("="*70)
    else:
        print("\n❌ Build failed. Please check the errors above.")


if __name__ == "__main__":
    main()