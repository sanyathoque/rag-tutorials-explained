import os  # Imports operating-system utilities for path checks and path construction.
from dotenv import load_dotenv  # Imports dotenv support for loading environment variables from a .env file.
from src.vectorstore import FaissVectorStore  # Imports the local FAISS-backed vector store class.
from langchain_groq import ChatGroq  # Imports the LangChain wrapper for Groq chat models.

load_dotenv()
# Loads variables from a .env file into the process environment, if a .env file exists.

class RAGSearch:
    # Provides a higher-level RAG workflow: retrieve relevant chunks, then summarize them with an LLM.
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "gemma2-9b-it"):
        # Initializes the retriever and the LLM used for answer generation.
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        # Creates a FAISS vector store object using the selected embedding model.
        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        # Builds the expected path to the saved FAISS index file.
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        # Builds the expected path to the saved metadata file.
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            # Checks whether both saved vector store files exist; if either is missing, rebuild the store.
            from data_loader import load_all_documents
            # Imports the document loader only when rebuilding is needed.
            docs = load_all_documents("data")
            # Loads source documents from the local data folder.
            self.vectorstore.build_from_documents(docs)
            # Chunks, embeds, indexes, and saves the documents into FAISS.
        else:
            # Runs when the saved FAISS index and metadata are already available.
            self.vectorstore.load()
            # Loads the existing FAISS index and metadata from disk.
        groq_api_key = ""
        # Stores the Groq API key; this is currently empty and must be filled or replaced with an environment variable.
        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
        # Creates the Groq chat model client that will generate the summary.
        print(f"[INFO] Groq LLM initialized: {llm_model}")
        # Prints which Groq LLM model was initialized.

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        # Retrieves relevant chunks for a query and asks the LLM to summarize them.
        results = self.vectorstore.query(query, top_k=top_k)
        # Embeds the query, searches FAISS, and returns the top matching chunks.
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        # Extracts the stored chunk text from each search result that has metadata.
        context = "\n\n".join(texts)
        # Combines the retrieved chunks into one context string separated by blank lines.
        if not context:
            # Handles the case where no retrieved text was available.
            return "No relevant documents found."
            # Returns a simple fallback response instead of calling the LLM with empty context.
        prompt = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        # Builds the prompt that tells the LLM what query was asked and what retrieved context to summarize.
        response = self.llm.invoke([prompt])
        # Sends the prompt to the Groq chat model through LangChain.
        return response.content
        # Returns only the generated text content from the model response.

# Example usage
if __name__ == "__main__":
    # Runs this block only when this file is executed directly.
    rag_search = RAGSearch()
    # Creates the RAG search object, loading or building the vector store.
    query = "What is attention mechanism?"
    # Defines a sample user question.
    summary = rag_search.search_and_summarize(query, top_k=3)
    # Retrieves the top 3 chunks and summarizes them for the sample query.
    print("Summary:", summary)
    # Prints the generated summary.
