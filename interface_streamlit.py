"""
interface_streamlit.py
Streamlit Web Interface for RAG Chatbot

Features:
- Web-based chat interface
- Source visualization with citations
- Conversation history
- Export functionality
- Real-time statistics

Usage:
    streamlit run interface_streamlit.py
    
Opens automatically at: http://localhost:8501
"""

import streamlit as st
import os
import sys
from pathlib import Path

# Add path for imports
SCRIPT_DIR = Path(__file__).parent
sys.path.append(str(SCRIPT_DIR))

# Import chatbot
from chatbot_with_memory import ConversationalRAGChatbot


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="ALM Assistant - Investment Fund Analysis",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
<style>
    .main > div {
        padding-top: 2rem;
    }
    .stChatMessage {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
    h1 {
        background: linear-gradient(90deg, #1e3c72, #2a5298);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .source-box {
        background-color: #f0f2f6;
        border-left: 3px solid #2a5298;
        padding: 10px;
        margin: 5px 0;
        border-radius: 5px;
    }
    .citation {
        color: #2a5298;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# INITIALIZATION
# ============================================================================

@st.cache_resource
def init_chatbot():
    """Initialize chatbot once (singleton)"""
    CHROMA_DIR = "./chroma_db"
    return ConversationalRAGChatbot(CHROMA_DIR)


# ============================================================================
# MAIN INTERFACE
# ============================================================================

# Title
st.title("💼 ALM Assistant")
st.markdown("**Conversational Assistant for Key Information Documents (KID) Analysis**")
st.divider()


# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.header("⚙️ Settings")
    
    # RAG Parameters
    st.subheader("🔍 RAG Parameters")
    top_k_retrieve = st.slider(
        "Documents to retrieve", 
        min_value=5, 
        max_value=30, 
        value=15,
        help="Number of candidate documents for initial retrieval"
    )
    
    top_k_rerank = st.slider(
        "Documents after reranking", 
        min_value=1, 
        max_value=10, 
        value=5,
        help="Number of documents kept after reranking"
    )
    
    st.divider()
    
    # Display Options
    st.subheader("📊 Display Options")
    show_sources = st.checkbox(
        "Show detailed sources", 
        value=True,
        help="Display document extracts with citations"
    )
    
    show_scores = st.checkbox(
        "Show relevance scores",
        value=False,
        help="Display reranking scores"
    )
    
    verbose_mode = st.checkbox(
        "Verbose mode (debug)",
        value=False,
        help="Show intermediate pipeline steps"
    )
    
    st.divider()
    
    # Statistics
    st.subheader("📈 Statistics")
    if "message_count" not in st.session_state:
        st.session_state.message_count = 0
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Questions", st.session_state.message_count)
    with col2:
        if "chatbot" in st.session_state:
            history_info = st.session_state.chatbot.get_history_summary()
            num_exchanges = history_info.split()[0] if "exchange" in history_info else "0"
            st.metric("Memory", num_exchanges)
    
    st.divider()
    
    # Actions
    st.subheader("🔧 Actions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🧹 Clear", use_container_width=True):
            if "chatbot" in st.session_state:
                st.session_state.chatbot.clear_history()
            st.session_state.messages = []
            st.session_state.message_count = 0
            st.rerun()
    
    with col2:
        if st.button("📥 Export", use_container_width=True):
            if "messages" in st.session_state and st.session_state.messages:
                export_text = "\n\n".join([
                    f"{'='*60}\n{msg['role'].upper()}: {msg['content']}\n{'='*60}" 
                    for msg in st.session_state.messages
                ])
                st.download_button(
                    label="💾 Download",
                    data=export_text,
                    file_name="conversation_alm_assistant.txt",
                    mime="text/plain",
                    use_container_width=True
                )
    
    st.divider()
    
    # Quick Help
    with st.expander("❓ Quick Help"):
        st.markdown("""
        **Features:**
        - ✅ Conversational memory
        - ✅ Automatic citations
        - ✅ Context-aware reformulation
        
        **Example questions:**
        - "What is the objective of fund X?"
        - "What are its fees?"
        - "Compare it with fund Y"
        """)


# ============================================================================
# CHATBOT INITIALIZATION
# ============================================================================

if "chatbot" not in st.session_state:
    with st.spinner("🚀 Initializing RAG system with conversational memory..."):
        try:
            st.session_state.chatbot = init_chatbot()
            st.success("✅ System ready with conversational memory!", icon="✅")
        except Exception as e:
            st.error(f"❌ Initialization error: {e}")
            st.info("💡 Make sure you ran build_rag_system.py first.")
            st.stop()


# ============================================================================
# MESSAGE HISTORY
# ============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []
    
    # Welcome message
    welcome_msg = """👋 Hello! I'm your **ALM Assistant** with conversational memory.

I can help you:
- 📋 Analyze investment fund characteristics
- 💰 Compare management fees
- 📊 Evaluate risks and performance
- 🔄 **Remember our previous exchanges**

**New:** I understand conversation context! You can ask follow-up questions like "And its fees?" and I'll know which fund you're talking about.

How can I help you today?"""
    
    st.session_state.messages.append({
        "role": "assistant", 
        "content": welcome_msg
    })


# ============================================================================
# DISPLAY MESSAGE HISTORY
# ============================================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display sources if available
        if "sources" in message and show_sources:
            with st.expander("📚 Sources used", expanded=False):
                for i, source in enumerate(message["sources"], 1):
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        st.markdown(f"""
                        <div class="source-box">
                            <span class="citation">[{i}] {source['citation']}</span><br>
                            <small>{source['preview']}</small>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        if show_scores:
                            st.metric("Score", f"{source['score']:.3f}")


# ============================================================================
# CHAT INPUT
# ============================================================================

if prompt := st.chat_input("💬 Ask your question about investment funds..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.message_count += 1
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Analysis in progress..."):
            try:
                # Get answer with verbose mode if enabled
                answer, sources = st.session_state.chatbot.answer(
                    prompt,
                    verbose=verbose_mode
                )
                
                # Display answer
                st.markdown(answer)
                
                # Display sources if enabled
                if show_sources and sources:
                    with st.expander("📚 View sources", expanded=True):
                        for i, source in enumerate(sources, 1):
                            col1, col2 = st.columns([3, 1])
                            
                            with col1:
                                citation = source.format_citation()
                                preview = source.format_preview()
                                
                                st.markdown(f"""
                                <div class="source-box">
                                    <span class="citation">[{i}] {citation}</span><br>
                                    <small>{preview}</small>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            with col2:
                                if show_scores:
                                    st.metric("Score", f"{source.relevance_score:.3f}")
                
                # Save to history with sources
                message_data = {
                    "role": "assistant",
                    "content": answer
                }
                
                if sources:
                    message_data["sources"] = [
                        {
                            "citation": src.format_citation(),
                            "preview": src.format_preview(),
                            "score": src.relevance_score
                        }
                        for src in sources
                    ]
                
                st.session_state.messages.append(message_data)
                
            except Exception as e:
                st.error(f"❌ Error: {e}")
                st.info("💡 Check that Ollama is running with llama3.2 model")


# ============================================================================
# FOOTER
# ============================================================================

st.divider()
col1, col2, col3 = st.columns(3)

with col1:
    st.caption("🤖 Powered by LLaMA 3.2 + E5-large")

with col2:
    st.caption("💼 ALM Assistant - Version 2.0 (LangChain)")

with col3:
    st.caption("📚 RAG with conversational memory")


# ============================================================================
# COMPLETE HELP SECTION
# ============================================================================

with st.expander("📖 Complete Documentation"):
    st.markdown("""
    ## 🎯 Main Features
    
    ### 1. Conversational Memory
    - System remembers previous questions
    - Ask natural follow-up questions
    - Example: "Which fund has lowest fees?" then "And its risk?"
    
    ### 2. Automatic Citations
    - Each piece of information is sourced
    - Format: [File.pdf, chunk #X]
    - Complete traceability of answers
    
    ### 3. Context-aware Reformulation
    - Ambiguous questions clarified automatically
    - "And its performance?" → "What is the performance of fund X?"
    
    ## 💡 Usage Tips
    
    ### Effective Questions
    ✅ **Good question:** "What are the management fees of Europe Equities fund?"
    ❌ **Vague question:** "Tell me about fees"
    
    ### Follow-up Questions
    ✅ "What is the objective of fund X?"
    ✅ "And its fees?"
    ✅ "Compare it with Y"
    
    ### Comparisons
    ✅ "Compare risks of funds A and B"
    ✅ "Which fund has best fees?"
    
    ## 🔍 Understanding Sources
    
    - **Score**: Chunk relevance (0-10, higher is better)
    - **Citation**: Exact document reference
    - **Extract**: Text preview used
    
    ## ⚠️ Limitations
    
    - Answers based only on indexed KIDs
    - No internet or external database access
    - Always verify critical information
    
    ## 🆘 Common Issues
    
    **"System doesn't start"**
    → Check that build_rag_system.py was run
    
    **"Ollama error"**
    → Check Ollama is running: `ollama run llama3.2`
    
    **"No sources"**
    → Check that PDFs are in DIC/ folder
    """)