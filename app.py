import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from groq import Groq

st.set_page_config(
    page_title="Multi-PDF AI Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
<style>
.user-message {
    background-color: #DCF8C6;
    padding: 10px 15px;
    border-radius: 10px;
    margin: 5px 0;
    text-align: right;
}
.ai-message {
    background-color: #F0F0F0;
    padding: 10px 15px;
    border-radius: 10px;
    margin: 5px 0;
    text-align: left;
}
.stButton>button {
    background-color: #1E3A5F;
    color: white;
    border-radius: 8px;
    width: 100%;
}
.footer {
    text-align: center;
    color: #888;
    font-size: 0.8rem;
    padding: 1rem 0;
}
</style>
""", unsafe_allow_html=True)


def get_pdf_text(pdf_files):
    text = ""
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page in reader.pages:
            text += page.extract_text()
    return text


def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_text(text)
    return chunks


def get_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store


def get_answer(vector_store, question, api_key):
    try:
        docs = vector_store.similarity_search(question, k=3)
        context = ""
        sources = []
        for i, doc in enumerate(docs):
            context += doc.page_content + "\n"
            sources.append(f"Source {i+1}: {doc.page_content[:100]}...")

        client = Groq(api_key=api_key)
        prompt = f"""You are a helpful assistant.
        Use the following context to answer the question.
        Context: {context}
        Question: {question}
        Answer clearly and concisely."""

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content, sources, None

    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg:
            return None, None, "API quota exceeded. Please try again later!"
        elif "invalid_api_key" in error_msg.lower():
            return None, None, "Invalid API Key. Please check your Groq API Key!"
        else:
            return None, None, f"Error: {error_msg}"


def main():
    st.markdown(
        '<h1 style="font-size:2.5rem;font-weight:700;color:#1E3A5F;text-align:center;padding:1rem 0;">📚 Multi-PDF AI Research Assistant</h1>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    with st.sidebar:
        st.markdown("### Upload Documents")

        api_key = st.text_input(
            "Enter Groq API Key:",
            type="password"
        )

        pdf_files = st.file_uploader(
            "Upload PDF files",
            type="pdf",
            accept_multiple_files=True
        )

        if pdf_files:
            if st.button("Process PDFs"):
                with st.spinner("Processing..."):
                    raw_text = get_pdf_text(pdf_files)
                    st.info(f"Total words: {len(raw_text.split())}")
                    chunks = get_text_chunks(raw_text)
                    st.info(f"Total chunks: {len(chunks)}")
                    st.session_state.vector_store = get_vector_store(chunks)
                    st.success("PDFs processed successfully!")

        if st.button("Clear History"):
            st.session_state.chat_history = []
            st.session_state.vector_store = None
            st.success("History cleared!")

    question = st.text_input("Ask a question about your PDFs:")

    if question:
        if not api_key:
            st.warning("Please enter Groq API Key in the sidebar!")
        elif not st.session_state.vector_store:
            st.warning("Please upload and process PDFs first!")
        else:
            with st.spinner("Finding answer..."):
                answer, sources, error = get_answer(
                    st.session_state.vector_store,
                    question,
                    api_key
                )
                if error:
                    st.error(error)
                else:
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "sources": sources
                    })

    if st.session_state.chat_history:
        st.markdown("### Conversation History:")
        for chat in st.session_state.chat_history:
            st.markdown(
                f'<div class="user-message">You: {chat["question"]}</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div class="ai-message">AI: {chat["answer"]}</div>',
                unsafe_allow_html=True
            )
            with st.expander("View Sources"):
                for source in chat["sources"]:
                    st.write(f"- {source}")
            st.markdown("---")

    st.markdown(
        '<p class="footer">Built with LangChain, FAISS, HuggingFace & Streamlit</p>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()