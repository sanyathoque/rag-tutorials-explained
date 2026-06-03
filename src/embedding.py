from typing import List, Any  # Imports typing helpers used in method signatures.
from langchain.text_splitter import RecursiveCharacterTextSplitter  # Imports LangChain's text splitter for creating overlapping chunks.
from sentence_transformers import SentenceTransformer  # Imports the embedding model class from SentenceTransformers.
import numpy as np  # Imports NumPy, mainly for the ndarray return type.
from src.data_loader import load_all_documents  # Imports the document loader used in the example block.

class EmbeddingPipeline:
    # Groups document chunking and embedding generation into one reusable pipeline.
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        # Initializes the pipeline with an embedding model and chunking settings.
        self.chunk_size = chunk_size
        # Stores the maximum number of characters allowed in each chunk.
        self.chunk_overlap = chunk_overlap
        # Stores how many characters should overlap between neighboring chunks.
        self.model = SentenceTransformer(model_name)
        # Loads the SentenceTransformers model used to convert text into vectors.
        print(f"[INFO] Loaded embedding model: {model_name}")
        # Prints which embedding model was loaded.

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        # Splits LangChain documents into smaller chunks that are easier to embed and retrieve.
        splitter = RecursiveCharacterTextSplitter(
            # Creates a text splitter that tries larger separators first, then smaller ones.
            chunk_size=self.chunk_size,
            # Sets the target maximum chunk length.
            chunk_overlap=self.chunk_overlap,
            # Sets the overlap between chunks so context is not lost at chunk boundaries.
            length_function=len,
            # Uses Python's len function to measure text length.
            separators=["\n\n", "\n", " ", ""]
            # Splits by paragraphs first, then lines, then spaces, and finally characters if needed.
        )
        chunks = splitter.split_documents(documents)
        # Applies the splitter to the input documents and returns LangChain Document chunks.
        print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks.")
        # Prints how many original documents became how many chunks.
        return chunks
        # Returns the chunked documents to the caller.

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        # Converts each text chunk into a numeric embedding vector.
        texts = [chunk.page_content for chunk in chunks]
        # Extracts plain text from each LangChain Document chunk.
        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        # Prints how many chunks will be embedded.
        embeddings = self.model.encode(texts, show_progress_bar=True)
        # Uses the embedding model to convert all chunk texts into vectors.
        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        # Prints the embedding matrix shape: number of chunks by vector dimension.
        return embeddings
        # Returns the NumPy array of embeddings.

# Example usage
if __name__ == "__main__":
    # Runs this block only when this file is executed directly.
    
    docs = load_all_documents("data")
    # Loads supported files from the local data folder.
    emb_pipe = EmbeddingPipeline()
    # Creates an embedding pipeline using the default model and chunk settings.
    chunks = emb_pipe.chunk_documents(docs)
    # Splits the loaded documents into smaller overlapping chunks.
    embeddings = emb_pipe.embed_chunks(chunks)
    # Generates embedding vectors for those chunks.
    print("[INFO] Example embedding:", embeddings[0] if len(embeddings) > 0 else None)
    # Prints the first embedding vector if at least one embedding exists.
