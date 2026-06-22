import streamlit as st
import tempfile
import os
from google import genai

# --- LangChain Imports for Chunking & Database ---
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# --- 1. Page Configuration ---
st.set_page_config(page_title="AI Business Assistant", page_icon="🤖")
st.title("🤖 Custom AI Business Assistant")
st.caption("Enterprise RAG Mode (Chunked Processing)")

# --- 2. In-Browser Authentication (THE MISSING PIECE) ---
st.info("System locked. Please provide your API credentials to initiate the bot.")
user_api_key = st.text_input("🔑 Paste your Gemini API Key here:", type="password")

if not user_api_key:
    st.warning("Awaiting API Key...")
    st.stop() # This forces Python to stop reading until the key is pasted!

try:
    # Initialize the main Gemini client for answering
    client = genai.Client(api_key=user_api_key)
except Exception as e:
    st.error(f"Failed to initialize AI: {e}")
    st.stop()

# --- 3. Sidebar: File Upload & Database Creation ---
st.sidebar.header("📁 Knowledge Base Setup")
uploaded_file = st.sidebar.file_uploader("Upload your business FAQ (CSV format)", type=["csv"])

if st.sidebar.button("🗑️ Clear Chat History"):
    st.session_state.messages = []
    st.rerun()

# This is where the magic happens: We process the file into chunks and build a database
if uploaded_file is not None:
    # We only build the database once per upload to save time and API calls
    if "vector_store" not in st.session_state:
        with st.spinner("Building AI Database..."):
            try:
                # We initialize embeddings here, using the API key we defined at the top
                embeddings = GoogleGenerativeAIEmbeddings(
                    model="gemini-embedding-2-preview", 
                    google_api_key=user_api_key
                )
                
                # Create a temporary hidden file just for LangChain to read
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name

                # 1. LOAD & CHUNK
                loader = CSVLoader(file_path=tmp_file_path)
                chunks = loader.load()

                # 2. STORE in FAISS Database
                st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
                
                # Clean up the temporary file
                os.remove(tmp_file_path)
                st.sidebar.success(f"✅ Database built! Processed {len(chunks)} chunks.")
                
            except Exception as e:
                st.sidebar.error(f"Database error: {e}")
else:
    st.sidebar.warning("⚠️ No data loaded. Please upload a CSV.")

# --- 4. Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_query := st.chat_input("Ask a question about our business..."):
    
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    with st.chat_message("assistant"):
        with st.spinner("Searching Database & Generating Answer..."):
            try:
                #)
                if "vector_store" in st.session_state:
                    retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                    relevant_chunks = retriever.invoke(user_query)
                    
                    # Extract the text from those top 3 chunks
                    filtered_context = "\n\n".join([chunk.page_content for chunk in relevant_chunks])
                       # 🚨 ADD THESE TWO LINES FOR DEBUGGING 🚨
                with st.expander("🔍 Debug: See what the AI is reading"):
                        st.info(filtered_context)
                
                # 4. GENERATE: Feed ONLY those top 3 chunks to Gemini
                system_instruction = f"""
                You are an expert customer support assistant.
                Use ONLY the provided Data Chunks below to answer the customer's question.
                If the answer is not in the data, say EXACTLY: "I will flag your question for human review."
                
                --- RELEVANT DATA CHUNKS ONLY ---
                {filtered_context}
                --- END DATA ---
                
                Customer Question: {user_query}
                """
                
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=system_instruction
                )
                
                st.markdown(response.text)
                st.session_state.messages.append({"role": "assistant", "content": response.text})
                
            except Exception as e:
                st.error(f"Live API Error: {e}")