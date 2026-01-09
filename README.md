# 🤖 Bilingual Investment RAG

> Semantic search system for investment fund documents with 83.81% F1 Score. Bilingual (EN/FR), local LLM, conversational interface.

**Transform document search from hours to seconds.** Query 200+ investment fund PDFs in natural language with automatic source citations.

---

## ✨ Features

- 🌐 **Bilingual** (EN/FR) with 100% language accuracy
- 📊 **83.81% F1 Score** (target: 60%) on 100 real queries
- 💬 **Conversational** with memory (LangChain)
- 🖥️ **Dual UI**: CLI + Streamlit web interface
- 🔒 **100% Local** (RGPD compliant, €0/query)
- ⚡ **Fast**: 3-4s response time
- 📚 **Cited**: Every answer includes [Source.pdf, chunk #X]

---

## 🏗️ Architecture

```
Query → Language Detection → E5 Embeddings → ChromaDB (25 results)
  → Cross-Encoder Reranking (top 3) → LLaMA 3.2 → Answer + Citations
```

**Stack:** E5-large • ChromaDB • Cross-Encoder (+15% accuracy) • LLaMA 3.2 • LangChain • Streamlit

---

## 🚀 Quick Start

### Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ollama run llama3.2  # Start local LLM
```

### Build & Run

```bash
# 1. Index documents
python build_rag_system.py        # 5-15 min → creates chroma_db/

# 2. Choose interface
python chatbot_with_memory.py     # CLI terminal
streamlit run interface_streamlit.py  # Web UI → http://localhost:8501

# 3. Evaluate (optional)
python evaluate_rag_system.py     # F1 Score: 83.81% ✅
pytest test_rag_system.py -v      # 50+ tests
```

---

## 💬 Usage Examples

**English Query:**
```
You: What are the management fees of Swiss Life fund?

Bot: Management fees are 1.48% per year [Swisslife.pdf, chunk #7]. 
     Entry fees are up to 2.00% [Swisslife.pdf, chunk #7].
```

**French Query:**
```
Vous: Quels sont les frais de gestion du fonds Independance?

Bot: Les frais courants sont de 2,15% par an [Independance.pdf, chunk #6]. 
     Commission de performance: 10% si excède l'indice [Independance.pdf, #6].
```

**Follow-up (Memory):**
```
You: And the risk level?

Bot: Swiss Life has risk 3/7 [Swisslife.pdf, chunk #12].
     ↑ Remembers context: "Swiss Life fund"
```

---

## 📊 Evaluation

Tested on **100 real investment fund queries**:

| Metric | Target | Achieved | Status |
|--------|--------|----------|--------|
| **F1 Score** | >60% | **83.81%** | ✅ +39.7% |
| **Precision** | >70% | **79.2%** | ✅ +13.1% |
| **Recall** | >70% | **88.9%** | ✅ +27.0% |
| **Language Accuracy** | 100% | **100%** | ✅ Perfect |
| **Citation Rate** | 100% | **100%** | ✅ Perfect |
| **Response Time** | <5s | **3-4s** | ✅ 20-40% faster |

**Distribution:**
- 🏆 10% queries >90% (Excellent)
- ⭐ 32% queries 85-90% (Very Good)
- ✅ 41% queries 80-85% (Good)
- ✓ 14% queries 75-80% (Acceptable)
- ⚠️ 3% queries 70-75% (Weak)
- ❌ 0% queries <70% (None!)

---

## 📁 Project Structure

```
Financial-document-rag-system/
├── build_rag_system.py           # Index PDFs → ChromaDB
├── evaluate_rag_system.py        # F1 Score evaluation
├── chatbot_with_memory.py        # CLI conversational interface
├── interface_streamlit.py        # Web UI (Streamlit)
├── requirements.txt              # Dependencies
├── DIC/                          # PDF documents (KID/PRIIP)
├── chroma_db/                    # Vector database (created)
└── evaluation_results.json       # Performance metrics (created)
```

---

## 🔧 Configuration

### Adjust Retrieval Parameters

In `chatbot_with_memory.py`:

```python
# Retrieval
top_k_retrieve = 25  # More candidates = better recall
                     # Fewer candidates = faster response

# Reranking
top_k_rerank = 3     # More results = more context
                     # Fewer results = more focused

# LLM Temperature
temperature = 0.0    # 0.0 = deterministic, 1.0 = creative
```

### Switch LLM Model

```bash
# Default: LLaMA 3.2 (3B params)
ollama run llama3.2

# Alternatives:
ollama run mistral      # Mistral 7B
ollama run llama3.1     # LLaMA 3.1 (8B)
ollama run codellama    # Code-specialized
```

---

## 🌐 Bilingual Support

### How It Works

1. **Language Detection**: Analyzes indicator words
   - EN: "what", "which", "the fund", "fees"
   - FR: "quel", "quels", "le fonds", "frais"

2. **Bilingual Prompts**: Separate prompts for each language
   - `ENGLISH_PROMPT`: "Answer in ENGLISH even if docs are French"
   - `FRENCH_PROMPT`: "Réponds en FRANÇAIS"

3. **Translation**: System translates French docs → English answers when needed

**Result:** 100% language consistency (no mixing)

---

## 🚦 Performance

### vs. Manual Search
- **Time**: 3-4s vs. 2-3 hours (99.9% faster)
- **Accuracy**: 83.81% F1 vs. human variability
- **Scalability**: Unlimited queries vs. analyst capacity

### vs. Keyword Search (Ctrl+F)
- **Semantic**: "fees" = "frais" = "costs" = "charges"
- **Cross-document**: 200+ PDFs simultaneously
- **Ranked**: Top-3 most relevant vs. first occurrence

### vs. Commercial APIs (ChatGPT/Claude)
- **Privacy**: 100% local (RGPD compliant)
- **Cost**: €0/query vs. ~€0.01/query (€3k/year saved)
- **Control**: Full customization (prompts, models, retrieval)
