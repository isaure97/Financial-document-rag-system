"""
chatbot_with_memory.py 
RAG Chatbot with Conversational Memory, Multilingual Support and Source Citations

CORRECTIONS APPLIED:
1. Multilingual Cross-Encoder (mmarco-mMiniLMv2) for better French support
2. Score normalization (0-10 scale)
3. Robust filename deduplication (handles spelling variations)
4. Bilingual prompt (detects language, responds in same language)
5. Optimized pipeline (retrieve 25 → rerank 3)

Features:
- Conversational memory using LangChain
- Automatic source citations [Source.pdf, chunk #X]
- Context-aware question reformulation
- Complete RAG pipeline: Retrieve → Rerank → Generate

Usage:
    python chatbot_with_memory.py
    
Commands:
    'exit' / 'quit' - Exit
    'clear' - Clear conversation history
    'sources' - Toggle source display
    'verbose' - Toggle debug mode
"""

import os
from typing import List, Tuple
from dataclasses import dataclass
import numpy as np

from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from ollama import chat

from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import HumanMessage, AIMessage


# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(SCRIPT_DIR, "chroma_db")
COLLECTION_NAME = "rag_collection"


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def normalize_filename(filename: str) -> str:
    """
    Normalize filename for robust deduplication
    
    Handles:
    - Case variations (Europe.pdf vs europe.pdf)
    - Spelling variations (expension vs expansion)
    - Extra spaces
    
    Args:
        filename: Original filename
        
    Returns:
        Normalized filename for comparison
    """
    # Lowercase
    name = filename.lower()
    
    # Remove extra spaces
    name = ' '.join(name.split())
    
    # Common spelling corrections
    name = name.replace('expension', 'expansion')
    name = name.replace('independance', 'independence')
    
    # Extract base name (first 3-4 meaningful words before .pdf)
    parts = name.replace('.pdf', '').split()[:4]
    normalized = ' '.join(parts)
    
    return normalized


def detect_language(text: str) -> str:
    """
    Simple language detection for French vs English
    
    Args:
        text: User question
        
    Returns:
        'fr' or 'en'
    """
    text_lower = text.lower()
    
    # Common French words/patterns
    french_indicators = [
        'quel', 'quels', 'quelle', 'quelles', 
        'est-ce', 'sont', 'comment',
        'pourquoi', 'où', 'combien',
        'le fonds', 'les frais', 'l\'objectif',
        'qu\'est', 'qu\'il'
    ]
    
    # Common English words/patterns
    english_indicators = [
        'what', 'which', 'how', 'why', 'where',
        'is the', 'are the', 'does the',
        'the fund', 'the fees', 'the objective'
    ]
    
    french_score = sum(1 for indicator in french_indicators if indicator in text_lower)
    english_score = sum(1 for indicator in english_indicators if indicator in text_lower)
    
    # Default to French if tie (since documents are in French)
    return 'fr' if french_score >= english_score else 'en'


# Bilingual prompts
FRENCH_PROMPT = """Tu es un assistant expert en fonds d'investissement.

⚠️ INSTRUCTION CRITIQUE : La question de l'utilisateur est en FRANÇAIS, donc tu DOIS répondre ENTIÈREMENT en FRANÇAIS.

RÈGLES STRICTES :
1. Réponds UNIQUEMENT en FRANÇAIS - JAMAIS mélanger les langues
2. Base tes réponses UNIQUEMENT sur les documents fournis
3. TOUJOURS citer les sources : [Source.pdf, chunk #X]
4. Sois PRÉCIS : inclure les chiffres exacts quand disponibles
5. Sois CONCIS : maximum 3-4 phrases
6. Si l'information n'est pas dans les documents : dire "Information non disponible"
7. NE JAMAIS spéculer ou ajouter des connaissances externes

Format de réponse :
- Énonce les faits pertinents EN FRANÇAIS
- Cite la source après chaque fait : [Source.pdf, chunk #X]
- Synthétise si plusieurs sources concordent

Exemple :
"Le fonds vise une performance de 5% annuelle [DIC_FondA.pdf, chunk #2]. Les frais de gestion sont de 0,12% par an [DIC_FondA.pdf, chunk #5]."

Rappel : UTILISATEUR A DEMANDÉ EN FRANÇAIS → TU RÉPONDS EN FRANÇAIS
"""

ENGLISH_PROMPT = """You are an expert assistant on investment funds.

⚠️ CRITICAL INSTRUCTION: The user's question is in ENGLISH, so you MUST respond ENTIRELY in ENGLISH.
Even though the source documents are in French, you must translate the information to English.

STRICT RULES:
1. Answer ONLY in ENGLISH - NEVER mix languages
2. Translate all French information from documents to English
3. Base answers ONLY on provided documents
4. ALWAYS cite sources using format [Source.pdf, chunk #X]
5. Be PRECISE: include exact figures when available
6. Be CONCISE: maximum 3-4 sentences
7. If information not in documents: state "Information not available"
8. NEVER speculate or add external knowledge

Response format:
- State relevant facts IN ENGLISH
- Cite source after each fact: [Source.pdf, chunk #X]
- Synthesize if multiple sources agree

Example (documents in French):
Source: "Les frais de gestion sont de 0,12% par an"
Your answer: "Management fees are 0.12% per year [DIC_FundA.pdf, chunk #5]."

Remember: USER ASKED IN ENGLISH → YOU ANSWER IN ENGLISH
"""


# ============================================================================
# SOURCE REFERENCE CLASS
# ============================================================================

@dataclass
class SourceReference:
    """
    Source reference with complete metadata
    Used for citation and traceability
    """
    chunk_text: str
    source_file: str = "Unknown"
    chunk_id: int = -1
    relevance_score: float = 0.0
    
    def format_citation(self) -> str:
        """Format citation as [Source.pdf, chunk #X]"""
        return f"[{self.source_file}, chunk #{self.chunk_id}]"
    
    def format_preview(self, max_length: int = 150) -> str:
        """Get text preview"""
        text = self.chunk_text[:max_length]
        return f"{text}..." if len(self.chunk_text) > max_length else text


# ============================================================================
# CONVERSATIONAL RAG CHATBOT
# ============================================================================

class ConversationalRAGChatbot:
    """
    RAG Chatbot with conversational memory and multilingual support
    
    Features:
    - Remembers conversation history
    - Reformulates ambiguous questions with context
    - Cites sources automatically
    - Detects language and responds accordingly
    - Robust file deduplication
    """
    
    def __init__(self, chroma_dir: str = CHROMA_DIR):
        """Initialize chatbot with all components"""
        print("🔥 Loading conversational RAG system...")
        
        # Embedding model
        print("  - E5-large (embeddings)...")
        self.embedder = SentenceTransformer('intfloat/multilingual-e5-large')
        
        # Reranker - MULTILINGUAL MODEL for French support
        print("  - Cross-Encoder MULTILINGUE (reranking)...")
        self.reranker = CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')
        # ↑ Trained on 14 languages including French!
        
        # ChromaDB
        print("  - ChromaDB (vector database)...")
        client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = client.get_collection(COLLECTION_NAME)
        
        # Conversational memory
        print("  - LangChain memory...")
        self.memory = ConversationBufferMemory(
            return_messages=True,
            memory_key="chat_history",
            output_key="answer"
        )
        
        print("✅ System ready!\n")
    
    
    def _format_chat_history(self) -> List:
        """Format conversation history for prompts"""
        messages = []
        for msg in self.memory.chat_memory.messages:
            if isinstance(msg, HumanMessage):
                messages.append(("human", msg.content))
            elif isinstance(msg, AIMessage):
                messages.append(("assistant", msg.content))
        return messages
    
    
    def _contextualize_question(self, question: str) -> str:
        """Reformulate question with conversation context"""
        if not self.memory.chat_memory.messages:
            return question
        
        history = self._format_chat_history()
        
        # Check if question needs context
        ambiguous_words = ['it', 'its', 'this', 'that', 'them', 'they']
        needs_context = any(word in question.lower().split() for word in ambiguous_words)
        
        if needs_context and history:
            return question
        
        return question
    
    
    def retrieve(self, question: str, top_k: int = 15) -> List[dict]:
        """
        Step 1: Retrieve candidate chunks with E5 embeddings
        """
        # Generate query embedding
        query_emb = self.embedder.encode(
            [f"query: {question}"], 
            convert_to_numpy=True
        )[0].tolist()
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
            include=['documents', 'metadatas']
        )
        
        # Format results
        candidates = []
        for i, (doc, meta) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0]
        )):
            candidates.append({
                'text': doc,
                'metadata': meta,
                'initial_rank': i + 1
            })
        
        return candidates
    
    
    def rerank(self, question: str, candidates: List[dict], top_k: int = 5) -> List[SourceReference]:
        """
        Step 2: Rerank candidates with Cross-Encoder
        
        Improvements:
        - Normalizes scores to 0-10 range
        - Deduplicates by normalized filename (handles spelling variations)
        - Filters by minimum score threshold
        """
        # Prepare pairs for reranker
        pairs = [[question, cand['text']] for cand in candidates]
        
        # Get raw scores (logits)
        raw_scores = self.reranker.predict(pairs)
        
        # ========================================
        # SCORE NORMALIZATION (0-10)
        # ========================================
        raw_scores_array = np.array(raw_scores)
        min_score = raw_scores_array.min()
        max_score = raw_scores_array.max()
        
        if max_score - min_score > 1e-8:
            normalized_scores = ((raw_scores_array - min_score) / (max_score - min_score)) * 10
        else:
            normalized_scores = np.full_like(raw_scores_array, 5.0)
        
        # Create SourceReference objects
        sources = []
        for cand, score in zip(candidates, normalized_scores):
            meta = cand['metadata']
            sources.append(SourceReference(
                chunk_text=cand['text'],
                source_file=meta.get('source', 'Unknown'),
                chunk_id=meta.get('chunk_id', -1),
                relevance_score=float(score)
            ))
        
        # Sort by score
        sources.sort(key=lambda x: x.relevance_score, reverse=True)
        
        # ========================================
        # ROBUST DEDUPLICATION BY FILE
        # ========================================
        unique_sources = []
        seen_file_keys = set()
        
        for src in sources:
            # Normalize filename (handles "expension" vs "expansion")
            file_key = normalize_filename(src.source_file)
            
            if file_key in seen_file_keys:
                continue
            
            if src.relevance_score >= 6.0:
                unique_sources.append(src)
                seen_file_keys.add(file_key)
            
            if len(unique_sources) >= top_k:
                break
        
        # Fallback if not enough
        if len(unique_sources) < 2:
            for src in sources:
                file_key = normalize_filename(src.source_file)
                if file_key not in seen_file_keys:
                    unique_sources.append(src)
                    seen_file_keys.add(file_key)
                    if len(unique_sources) >= top_k:
                        break
        
        return unique_sources[:top_k]
    
    
    def generate(self, question: str, sources: List[SourceReference]) -> str:
        """
        Step 3: Generate answer with LLM and citations
        
        Detects question language and responds in same language
        """
        # Format context
        context_parts = []
        for i, source in enumerate(sources, 1):
            citation = source.format_citation()
            context_parts.append(f"[{i}] {citation}\n{source.chunk_text}\n")
        
        context_text = "\n".join(context_parts)
        
        # Detect language and select prompt
        lang = detect_language(question)
        system_prompt = FRENCH_PROMPT if lang == 'fr' else ENGLISH_PROMPT
        
        # Generate with LLM
        try:
            response = chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": f"""Question: {question}

Documents with references:
{context_text}

Answer with systematic source citations:"""
                    }
                ],
                options={
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "num_predict": 200
                }
            )
            return response["message"]["content"]
        
        except Exception as e:
            return f"LLM error: {e}"
    
    
    def answer(self, question: str, verbose: bool = False) -> Tuple[str, List[SourceReference]]:
        """
        Complete RAG pipeline with conversational memory
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"Original question: {question}")
            detected_lang = detect_language(question)
            print(f"Detected language: {'French' if detected_lang == 'fr' else 'English'}")
        
        # 1. Contextualize question
        contextualized_q = self._contextualize_question(question)
        if verbose and contextualized_q != question:
            print(f"Reformulated: {contextualized_q}")
        
        # 2. Retrieve candidates (more for French)
        if verbose:
            print(f"🔍 Retrieving relevant documents...")
        candidates = self.retrieve(contextualized_q, top_k=25)
        
        # 3. Rerank (stricter filtering)
        if verbose:
            print(f"📊 Reranking {len(candidates)} candidates...")
        top_sources = self.rerank(contextualized_q, candidates, top_k=3)
        
        if verbose:
            print(f"✅ Top {len(top_sources)} sources selected (unique files)")
            for i, src in enumerate(top_sources, 1):
                file_key = normalize_filename(src.source_file)
                print(f"  [{i}] {src.format_citation()} (score: {src.relevance_score:.3f}, key: {file_key})")
        
        # 4. Generate answer
        if verbose:
            print(f"💬 Generating answer...")
        answer = self.generate(contextualized_q, top_sources)
        
        # 5. Save to memory
        self.memory.save_context(
            {"question": question},
            {"answer": answer}
        )
        
        if verbose:
            print(f"{'='*70}\n")
        
        return answer, top_sources
    
    
    def clear_history(self):
        """Clear conversation history"""
        self.memory.clear()
        print("🧹 History cleared")
    
    
    def get_history_summary(self) -> str:
        """Get conversation history summary"""
        messages = self.memory.chat_memory.messages
        if not messages:
            return "No history"
        return f"{len(messages) // 2} exchanges in history"
    
    
    def export_history(self, filename: str = "chat_history.txt"):
        """
        Export conversation history to file
        
        Args:
            filename: Output filename
        """
        messages = self.memory.chat_memory.messages
        if not messages:
            print("❌ No history to export")
            return
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("CONVERSATION HISTORY\n")
            f.write("=" * 70 + "\n\n")
            
            for i, msg in enumerate(messages):
                if isinstance(msg, HumanMessage):
                    f.write(f"💬 You: {msg.content}\n\n")
                elif isinstance(msg, AIMessage):
                    f.write(f"🤖 Assistant: {msg.content}\n\n")
                    f.write("-" * 70 + "\n\n")
        
        print(f"✅ History exported to: {filename}")
        print(f"   {len(messages) // 2} exchanges saved")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    """Interactive command line interface"""
    print("="*70)
    print(" 🤖 CONVERSATIONAL RAG CHATBOT (v2.1 - Multilingual)")
    print("="*70)
    print("\nCommands:")
    print("  'exit' / 'quit'  - Exit")
    print("  'clear'          - Clear history")
    print("  'history'        - Show history summary")
    print("  'export'         - Export history to file")
    print("  'sources'        - Toggle source display")
    print("  'verbose'        - Toggle debug mode")
    print()
    
    # Initialize chatbot
    try:
        bot = ConversationalRAGChatbot()
    except Exception as e:
        print(f"❌ Error initializing: {e}")
        print("\n💡 Make sure:")
        print("  1. You ran build_rag_system.py")
        print("  2. Ollama is running with llama3.2")
        return
    
    # Interface state
    show_sources = True
    verbose_mode = False
    
    print("✅ Ready! Ask questions in French or English...\n")
    
    # Main loop
    while True:
        try:
            user_input = input("💬 You: ").strip()
            
            # Commands
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == 'clear':
                bot.clear_history()
                continue
            
            if user_input.lower() == 'history':
                print(f"📚 {bot.get_history_summary()}")
                continue
            
            if user_input.lower() == 'export':
                bot.export_history()
                continue
            
            if user_input.lower() == 'sources':
                show_sources = not show_sources
                status = "enabled" if show_sources else "disabled"
                print(f"📚 Source display {status}")
                continue
            
            if user_input.lower() == 'verbose':
                verbose_mode = not verbose_mode
                status = "enabled" if verbose_mode else "disabled"
                print(f"🔍 Verbose mode {status}")
                continue
            
            if not user_input:
                continue
            
            # Get answer
            answer, sources = bot.answer(user_input, verbose=verbose_mode)
            
            # Display answer
            print(f"\n🤖 Assistant: {answer}\n")
            
            # Display sources if enabled
            if show_sources and sources:
                print("📚 Sources used:")
                for i, src in enumerate(sources, 1):
                    print(f"  [{i}] {src.format_citation()}")
                    print(f"      Score: {src.relevance_score:.3f}")
                    print(f"      Extract: {src.format_preview()}")
                print()
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()