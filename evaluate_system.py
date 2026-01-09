"""
evaluate_system.py
Evaluate the RAG system performance using the evaluation dataset

USAGE:
1. Make sure you've run build_rag_system.py first
2. Place evaluation dataset in dataset_eval/ folder:
   - queries.json
   - answers.json
   - corpus.json
   - relevant_docs.json
3. Run: python evaluate_system.py
4. Choose evaluation mode (Quick/Medium/Complete)

This script will:
- Load test queries and expected answers
- Run RAG pipeline on each query
- Compute F1 scores with BERTScore
- Generate detailed performance report
- Save results to evaluation_results.json
"""

import os
import json
import signal
import sys
from datetime import datetime
from typing import Dict, List, Tuple

from bert_score import score as bert_score
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from ollama import chat


# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = SCRIPT_DIR
CHROMA_DIR = os.path.join(PROJECT_DIR, "chroma_db")
DATA_DIR = os.path.join(PROJECT_DIR, "dataset_eval")


# Handle Ctrl+C gracefully
def signal_handler(sig, frame):
    print('\n\n⚠️  Evaluation interrupted (Ctrl+C)')
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)


# ============================================================================
# RAG EVALUATOR CLASS
# ============================================================================

class RAGEvaluator:
    """
    RAG system evaluator
    Runs the complete pipeline and computes metrics
    """
    
    def __init__(self):
        """Initialize all components"""
        print("🔥 Loading RAG system...")
        
        # Embedding model
        print("  - E5-large (embeddings)...")
        self.embedder = SentenceTransformer('intfloat/multilingual-e5-large')
        
        # Reranker
        print("  - Cross-Encoder (reranking)...")
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        # ChromaDB
        print("  - ChromaDB (vector database)...")
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = client.get_collection("rag_collection")
        
        print("✅ System loaded\n")
    
    
    def answer(self, question: str) -> str:
        """
        Complete RAG pipeline
        
        Steps:
        1. Retrieve 15 candidate chunks using E5 embeddings
        2. Rerank to top 5 using Cross-Encoder
        3. Generate answer using LLaMA 3.2
        
        Args:
            question: User question
            
        Returns:
            Generated answer
        """
        # Step 1: Retrieve candidates
        query_emb = self.embedder.encode(
            [f"query: {question}"], 
            convert_to_numpy=True
        )[0].tolist()
        
        results = self.collection.query(
            query_embeddings=[query_emb], 
            n_results=15
        )
        candidates = results['documents'][0]
        
        # Step 2: Rerank
        pairs = [[question, c] for c in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        top_chunks = [c for c, _ in ranked[:5]]
        
        # Step 3: Generate answer
        context_text = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(top_chunks)])
        
        try:
            response = chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert assistant on investment funds. Answer precisely based on the provided documents."
                    },
                    {
                        "role": "user",
                        "content": f"Question: {question}\n\nDocuments:\n{context_text}"
                    }
                ],
                options={
                    "temperature": 0.0,
                    "num_predict": 150
                }
            )
            return response["message"]["content"]
        
        except Exception as e:
            print(f"⚠️  LLM error: {e}")
            return ""


# ============================================================================
# DATASET LOADING
# ============================================================================

def load_dataset() -> Tuple[Dict, Dict]:
    """
    Load evaluation dataset
    
    Returns:
        (queries, answers) dictionaries
    """
    print("📂 Loading evaluation dataset...")
    
    queries_file = os.path.join(DATA_DIR, "queries.json")
    answers_file = os.path.join(DATA_DIR, "answers.json")
    
    if not os.path.exists(queries_file):
        raise FileNotFoundError(f"queries.json not found in {DATA_DIR}")
    
    if not os.path.exists(answers_file):
        raise FileNotFoundError(f"answers.json not found in {DATA_DIR}")
    
    with open(queries_file, "r", encoding="utf-8") as f:
        queries = json.load(f)
    
    with open(answers_file, "r", encoding="utf-8") as f:
        answers = json.load(f)
    
    print(f"✓ {len(queries)} queries loaded\n")
    return queries, answers


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate(
    evaluator: RAGEvaluator, 
    queries: Dict, 
    answers: Dict, 
    n_samples: int = 50
) -> Tuple[List[float], List[Dict]]:
    """
    Evaluate the system on n_samples queries
    
    Args:
        evaluator: RAG system evaluator
        queries: Dictionary of queries {id: text}
        answers: Dictionary of expected answers {id: text}
        n_samples: Number of queries to evaluate
        
    Returns:
        (f1_scores, detailed_results)
    """
    print(f"🎯 Evaluating on {n_samples} queries")
    print("⏱️  Estimated time: ~10-15 seconds per query\n")
    
    query_items = list(queries.items())[:n_samples]
    all_f1 = []
    results = []
    
    for query_id, query_text in tqdm(query_items, desc="Evaluation"):
        expected = answers.get(query_id, "")
        if not expected:
            continue
        
        # Get prediction
        try:
            predicted = evaluator.answer(query_text)
        except Exception as e:
            print(f"\n⚠️  Error on query {query_id}: {e}")
            continue
        
        if not predicted:
            continue
        
        # Compute F1 score using BERTScore
        P, R, F1 = bert_score(
            [predicted], 
            [expected], 
            lang="en",  # Change to "fr" if French
            rescale_with_baseline=False
        )
        f1 = max(0.0, min(1.0, F1.mean().item()))
        all_f1.append(f1)
        
        # Store detailed result
        results.append({
            "query_id": query_id,
            "f1": f1,
            "predicted": predicted[:150] + "..." if len(predicted) > 150 else predicted,
            "expected": expected[:150] + "..." if len(expected) > 150 else expected
        })
    
    return all_f1, results


# ============================================================================
# RESULTS DISPLAY
# ============================================================================

def print_results(scores: List[float]):
    """
    Display evaluation results
    
    Args:
        scores: List of F1 scores
    """
    if not scores:
        print("❌ No scores computed")
        return
    
    mean = sum(scores) / len(scores)
    excellent = sum(1 for s in scores if s >= 0.6)
    good = sum(1 for s in scores if 0.4 <= s < 0.6)
    poor = sum(1 for s in scores if s < 0.4)
    total = len(scores)
    
    print(f"\n{'='*70}")
    print(" 📊 EVALUATION RESULTS")
    print(f"{'='*70}")
    
    print(f"\n🎯 F1 Score Performance:")
    print(f"  Mean F1 Score : {mean:.3f} ({mean*100:.1f}%)")
    print(f"  Min / Max     : {min(scores):.3f} / {max(scores):.3f}")
    print(f"  Queries       : {total}")
    
    print(f"\n📈 Distribution:")
    print(f"  Excellent (≥0.6) : {excellent} ({excellent/total*100:.0f}%)")
    print(f"  Good (0.4-0.6)   : {good} ({good/total*100:.0f}%)")
    print(f"  Poor (<0.4)      : {poor} ({poor/total*100:.0f}%)")
    
    print(f"\n{'='*70}")
    print(" 💡 DIAGNOSIS")
    print(f"{'='*70}")
    
    if mean >= 0.6:
        print("🎉 EXCELLENT! Target achieved (F1 ≥ 0.6)")
        print("   → Your RAG system performs very well")
        print("   → Ready for production deployment")
    elif mean >= 0.45:
        print("✅ VERY GOOD result, close to target")
        print("   → System is operational")
        print("   → Minor improvements possible")
    else:
        print("⚠️  BELOW target")
        print("   → Consider improvements:")
        print("     • Adjust chunk size or overlap")
        print("     • Increase top_k for retrieval")
        print("     • Optimize prompts")
        print("     • Add more training data")


# ============================================================================
# SAVE RESULTS
# ============================================================================

def save_results(scores: List[float], results: List[Dict]):
    """
    Save evaluation results to JSON file
    
    Args:
        scores: List of F1 scores
        results: Detailed results for each query
    """
    output = {
        "timestamp": datetime.now().isoformat(),
        "mean_f1": sum(scores) / len(scores),
        "num_queries": len(scores),
        "scores": scores,
        "details": results
    }
    
    output_file = os.path.join(PROJECT_DIR, "evaluation_results.json")
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Results saved: evaluation_results.json")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("="*70)
    print(" 📊 RAG SYSTEM EVALUATION")
    print("="*70)
    
    print("\nEvaluation options:")
    print("  1. Quick   (50 queries,  ~10 min)")
    print("  2. Medium  (100 queries, ~20 min)")
    print("  3. Complete (200 queries, ~40 min)")
    print("\n💡 Press Ctrl+C to stop at any time")
    
    choice = input("\nYour choice (1-3, default=1): ").strip() or "1"
    n_samples = {"1": 50, "2": 100, "3": 200}.get(choice, 50)
    
    try:
        # Load dataset
        queries, answers = load_dataset()
        
        # Initialize evaluator
        evaluator = RAGEvaluator()
        
        # Run evaluation
        scores, results = evaluate(evaluator, queries, answers, n_samples)
        
        # Display results
        print_results(scores)
        
        # Save results
        save_results(scores, results)
        
        print("\n" + "="*70)
        print(" ✅ EVALUATION COMPLETED")
        print("="*70)
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("💡 Make sure you have the dataset_eval/ folder with:")
        print("   - queries.json")
        print("   - answers.json")
        print("   - corpus.json")
        print("   - relevant_docs.json")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("💡 Make sure you've run build_rag_system.py first")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()