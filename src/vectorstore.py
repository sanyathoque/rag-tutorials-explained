import os
# os is a built-in Python module.
# In this file, it is used to create folders and build file paths like:
# faiss_store/faiss.index

import faiss
# faiss is the vector search library.
# It stores embedding vectors and finds the closest vectors to a query vector.

import numpy as np
# numpy is used for numeric arrays.
# Embeddings are stored as NumPy arrays before they are added to FAISS.

import pickle
# pickle saves normal Python objects to a file.
# Here it saves the metadata list, which contains the original text chunks.

from typing import List, Any
# List and Any are type hints.
# They help readers understand what kind of data a function expects.
# They do not change how the code runs.

from sentence_transformers import SentenceTransformer
# SentenceTransformer loads an embedding model.
# The model converts text into vectors, for example:
# "What is attention?" -> [0.12, -0.44, 0.05, ...]

from src.embedding import EmbeddingPipeline
# EmbeddingPipeline is our own class from src/embedding.py.
# It does two jobs:
# 1. splits documents into chunks
# 2. converts those chunks into embedding vectors

# Big picture:
# This file is the "vector database" layer of the RAG project.
# It stores document chunks as numeric vectors, searches for chunks that are close to a query vector,
# and returns the original text metadata so another part of the app can pass that text to an LLM.
#
# Important idea:
# FAISS only stores vectors and returns vector positions. It does not know about your original text.
# That is why this class also keeps a separate metadata list. The vector at FAISS position 0 should
# match metadata[0], the vector at FAISS position 1 should match metadata[1], and so on.

class FaissVectorStore:
    # class means we are defining a reusable object.
    # This object knows how to build, save, load, and search a FAISS vector store.
    #
    # Think of this class as a small local vector database manager.

    # Wraps FAISS indexing, persistence, and search behavior in one reusable class.
    # The rest of the application does not need to know FAISS details; it can call build, load, or query.
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        # def means we are defining a function.
        #
        # __init__ is a special Python function.
        # It runs automatically when you create the class, like this:
        # store = FaissVectorStore("faiss_store")
        #
        # self means "this current FaissVectorStore object".
        # Anything stored on self can be used by other methods in this same class.
        #
        # persist_dir: str = "faiss_store"
        # means persist_dir is expected to be a string.
        # If the caller does not pass a value, Python uses "faiss_store".
        #
        # "faiss_store" is a folder name.
        # The code will save these files inside that folder:
        # faiss_store/faiss.index
        # faiss_store/metadata.pkl
        #
        # embedding_model is the name of the model used to create vectors.
        #
        # chunk_size controls the maximum size of each text chunk.
        #
        # chunk_overlap controls how much neighboring chunks overlap.

        # Initializes the vector store with storage location, embedding model, and chunking settings.
        # persist_dir is the folder where the saved vector index and saved text metadata live.
        # embedding_model must be the same model family used both for document chunks and user queries.
        # chunk_size and chunk_overlap control how source documents are split before embedding.
        self.persist_dir = persist_dir
        # This saves the folder name into the object.
        # Example:
        # if persist_dir is "faiss_store",
        # then self.persist_dir is also "faiss_store".

        # Stores the folder where the FAISS index and metadata will be saved.
        os.makedirs(self.persist_dir, exist_ok=True)
        # This creates the folder stored in self.persist_dir.
        #
        # If self.persist_dir is "faiss_store", this creates:
        # faiss_store/
        #
        # exist_ok=True means:
        # if the folder already exists, do not raise an error.

        # Creates the persistence folder if it does not already exist.
        self.index = None
        # This creates a variable named self.index.
        #
        # self.index will hold the actual FAISS index later.
        # For now, it is None, meaning "nothing is loaded yet".

        # Starts with no FAISS index loaded or created.
        # It becomes a real FAISS index later in add_embeddings() or load().
        self.metadata = []
        # This creates an empty list.
        #
        # FAISS stores only vectors.
        # It does not store your original text.
        #
        # So this metadata list stores the text that belongs to each vector.
        # Example:
        # self.metadata[0] belongs to vector 0 in FAISS.
        # self.metadata[1] belongs to vector 1 in FAISS.

        # Starts with an empty list for storing chunk metadata alongside vectors.
        # Each item is currently shaped like {"text": "...chunk text..."}.
        self.embedding_model = embedding_model
        # This saves the model name into the object.
        #
        # Example:
        # self.embedding_model = "all-MiniLM-L6-v2"

        # Stores the embedding model name so it can be reused when building the index.
        self.model = SentenceTransformer(embedding_model)
        # This loads the embedding model into memory.
        #
        # Later, query() uses this model to convert the user's question into a vector.
        #
        # Important:
        # The same embedding model should be used for documents and questions.
        # Otherwise, the vectors may not be comparable.

        # Loads the SentenceTransformers model used to embed query text.
        # This same model name is also passed into EmbeddingPipeline when building document embeddings.
        # Query embeddings and document embeddings must have the same dimension, or FAISS search will fail.
        self.chunk_size = chunk_size
        # This saves the chunk size setting into the object.
        # It is used when building the vector store from documents.

        # Stores the chunk size used when building a vector store from documents.
        self.chunk_overlap = chunk_overlap
        # This saves the chunk overlap setting into the object.
        # It is also used when building the vector store from documents.

        # Stores the chunk overlap used when building a vector store from documents.
        print(f"[INFO] Loaded embedding model: {embedding_model}")
        # This prints a message so you know which embedding model was loaded.
        #
        # f"...{embedding_model}..." is an f-string.
        # It inserts the value of embedding_model into the printed message.

        # Prints which embedding model was loaded.

    def build_from_documents(self, documents: List[Any]):
        # This method builds the FAISS vector store from raw documents.
        #
        # documents: List[Any]
        # means this method expects a list of document-like objects.
        #
        # The documents usually come from data_loader.py.

        # Builds a complete FAISS vector store from raw LangChain documents.
        # This is the indexing phase of RAG:
        # 1. Start with source documents.
        # 2. Split them into smaller text chunks.
        # 3. Convert each chunk into an embedding vector.
        # 4. Store vectors in FAISS.
        # 5. Store matching chunk text in metadata.
        print(f"[INFO] Building vector store from {len(documents)} raw documents...")
        # len(documents) counts how many documents are in the list.
        # This line prints that count.

        # Prints how many original documents will be processed.
        emb_pipe = EmbeddingPipeline(model_name=self.embedding_model, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        # This creates an EmbeddingPipeline object.
        #
        # model_name=self.embedding_model
        # tells the pipeline to use the same embedding model saved earlier.
        #
        # chunk_size=self.chunk_size
        # tells the pipeline how large chunks should be.
        #
        # chunk_overlap=self.chunk_overlap
        # tells the pipeline how much chunks should overlap.

        # Creates an embedding pipeline with the same model and chunk settings as this vector store.
        chunks = emb_pipe.chunk_documents(documents)
        # This calls the chunk_documents() method from EmbeddingPipeline.
        #
        # It takes large documents and breaks them into smaller chunks.
        #
        # Example:
        # one 10-page PDF can become many smaller text chunks.

        # Splits the raw documents into smaller overlapping chunks.
        # Chunking is necessary because full documents may be too large to embed or pass to an LLM.
        # Overlap helps preserve context when an important sentence is near a chunk boundary.
        embeddings = emb_pipe.embed_chunks(chunks)
        # This converts each text chunk into a numeric vector.
        #
        # If there are 100 chunks, this creates 100 vectors.
        #
        # These vectors are what FAISS searches.

        # Converts every chunk into an embedding vector.
        # embeddings is usually a 2D matrix shaped like:
        # number_of_chunks x embedding_dimension.
        # For all-MiniLM-L6-v2, the embedding dimension is commonly 384.
        metadatas = [{"text": chunk.page_content} for chunk in chunks]
        # This creates a list of dictionaries.
        #
        # Each dictionary stores the original text of one chunk.
        #
        # chunk.page_content is the actual text inside the LangChain Document chunk.
        #
        # Example result:
        # [
        #   {"text": "This is the first chunk..."},
        #   {"text": "This is the second chunk..."}
        # ]

        # Creates metadata records that store the original text for each embedded chunk.
        # The order here matters. metadatas[i] describes embeddings[i].
        # FAISS returns only the numeric index i, so this list lets us recover the original text.
        self.add_embeddings(np.array(embeddings).astype('float32'), metadatas)
        # This adds the vectors and their matching metadata to the vector store.
        #
        # np.array(embeddings) converts embeddings into a NumPy array.
        #
        # .astype('float32') converts the numbers to 32-bit floating point numbers.
        # FAISS expects vectors in float32 format.
        #
        # metadatas is passed along so each vector can be connected back to its text.

        # Converts embeddings to float32, adds them to FAISS, and stores matching metadata.
        # FAISS expects float32 vectors for this index type. Some embedding models may return float64.
        self.save()
        # This saves the FAISS index and metadata to disk.
        # After saving, you do not need to rebuild the vector store every time.

        # Saves the FAISS index and metadata to disk.
        print(f"[INFO] Vector store built and saved to {self.persist_dir}")
        # This prints where the vector store was saved.

        # Prints the location where the vector store was saved.

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        # This method adds vectors into FAISS.
        #
        # embeddings is the matrix of vectors.
        #
        # metadatas is optional.
        # If provided, it stores text information for those vectors.

        # Adds embedding vectors and optional metadata into the FAISS index.
        # embeddings must be a 2D NumPy array:
        # rows = individual chunks
        # columns = numeric dimensions in each embedding vector
        dim = embeddings.shape[1]
        # embeddings.shape describes the size of the embeddings matrix.
        #
        # Example:
        # if embeddings.shape is (100, 384):
        # 100 means there are 100 vectors
        # 384 means each vector has 384 numbers
        #
        # embeddings.shape[1] gets the second number, 384.
        # FAISS needs to know this vector dimension when creating the index.

        # Reads the embedding dimension from the second axis of the matrix.
        # Example: if embeddings.shape is (100, 384), then dim is 384.
        if self.index is None:
            # This checks whether the FAISS index has not been created yet.
            #
            # If self.index is None, we need to create a FAISS index before adding vectors.

            # Creates a new FAISS index only if one does not already exist.
            self.index = faiss.IndexFlatL2(dim)
            # This creates the FAISS index.
            #
            # IndexFlatL2 has two important parts:
            #
            # Flat:
            # FAISS will compare the query vector against every stored vector.
            #
            # L2:
            # FAISS uses Euclidean distance.
            #
            # Smaller distance means a better match.

            # Uses a flat L2-distance index for exact nearest-neighbor search.
            # "Flat" means FAISS compares the query against every stored vector.
            # "L2" means it ranks results by Euclidean distance.
            # Smaller distance means the vectors are more similar under this metric.
            # This is simple and accurate, but can be slower than approximate indexes for very large datasets.
        self.index.add(embeddings)
        # This adds all embedding vectors into the FAISS index.
        #
        # FAISS stores them by position:
        # first vector -> index 0
        # second vector -> index 1
        # third vector -> index 2

        # Adds all embedding vectors to the FAISS index.
        # FAISS assigns implicit integer positions based on insertion order.
        # If this is the first batch, the first vector gets index 0, the next gets index 1, etc.
        if metadatas:
            # This checks whether metadata was passed in.
            #
            # If metadatas is not empty, this block runs.

            # Checks whether metadata was provided.
            self.metadata.extend(metadatas)
            # This adds the new metadata records to self.metadata.
            #
            # extend() adds every item from metadatas into the existing list.
            #
            # This must happen in the same order as vectors were added.

            # Adds metadata records in the same order as the vectors were added.
            # Keeping this order aligned is critical because search results use these integer positions.
        print(f"[INFO] Added {embeddings.shape[0]} vectors to Faiss index.")
        # embeddings.shape[0] is the number of rows in the embeddings matrix.
        # That is the number of vectors added.

        # Prints how many vectors were inserted.

    def save(self):
        # This method saves the vector store to disk.
        #
        # It saves two files:
        # 1. faiss.index: the FAISS vector index
        # 2. metadata.pkl: the Python metadata list

        # Persists the FAISS index and metadata list to disk.
        # Two files are saved because FAISS stores only vectors, while pickle stores Python metadata.
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        # os.path.join safely combines folder and file names.
        #
        # If self.persist_dir is "faiss_store",
        # this creates:
        # faiss_store/faiss.index

        # Builds the output path for the FAISS index file.
        # This file contains the numeric vectors and FAISS index structure.
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        # This creates the metadata file path.
        #
        # If self.persist_dir is "faiss_store",
        # this creates:
        # faiss_store/metadata.pkl

        # Builds the output path for the metadata pickle file.
        # This file contains the original text chunks and any other metadata you choose to store.
        faiss.write_index(self.index, faiss_path)
        # This saves the FAISS index to faiss_path.
        #
        # FAISS provides write_index() for saving FAISS indexes.

        # Writes the FAISS index object to disk.
        # After this, the app can restart without rebuilding all embeddings from scratch.
        with open(meta_path, "wb") as f:
            # This opens metadata.pkl for writing.
            #
            # "wb" means write binary.
            #
            # with open(...) as f:
            # safely opens the file and automatically closes it when the block finishes.

            # Opens the metadata file in binary write mode.
            pickle.dump(self.metadata, f)
            # This writes self.metadata into the metadata.pkl file.
            #
            # pickle.dump(object, file) saves a Python object into a file.

            # Serializes and saves the metadata list.
            # Pickle is convenient for Python objects, but only load pickle files you trust.
        print(f"[INFO] Saved Faiss index and metadata to {self.persist_dir}")
        # This prints a message confirming the files were saved.

        # Prints the folder where the files were saved.

    def load(self):
        # This method loads a saved vector store from disk.
        #
        # Use this when faiss_store/faiss.index and faiss_store/metadata.pkl already exist.

        # Loads a previously saved FAISS index and metadata list from disk.
        # This is the normal startup path after the vector store has already been built once.
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        # This recreates the path to the saved FAISS index file.

        # Builds the path to the saved FAISS index file.
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        # This recreates the path to the saved metadata file.

        # Builds the path to the saved metadata pickle file.
        self.index = faiss.read_index(faiss_path)
        # This loads the saved FAISS index from disk.
        #
        # After this line, self.index is no longer None.
        # It becomes a real FAISS index that can be searched.

        # Reads the FAISS index from disk into memory.
        # After this line, self.index can answer similarity searches.
        with open(meta_path, "rb") as f:
            # This opens metadata.pkl for reading.
            #
            # "rb" means read binary.

            # Opens the metadata file in binary read mode.
            self.metadata = pickle.load(f)
            # This loads the metadata list from the file back into Python.
            #
            # Now self.metadata once again lines up with the FAISS vector positions.

            # Deserializes the saved metadata list.
            # The loaded metadata list must match the saved FAISS index order.
        print(f"[INFO] Loaded Faiss index and metadata from {self.persist_dir}")
        # This prints a message confirming the vector store was loaded.

        # Prints the folder the vector store was loaded from.

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        # This method searches FAISS using a vector.
        #
        # It does not accept plain text.
        # It expects query_embedding, which is already a numeric vector.
        #
        # top_k means "return the best k results".
        # Example:
        # top_k=5 returns the 5 closest chunks.

        # Searches the FAISS index using an already-created query embedding.
        # query_embedding should be a 2D array, usually shaped like (1, embedding_dimension).
        # top_k controls how many nearest chunks are returned.
        D, I = self.index.search(query_embedding, top_k)
        # This is the actual FAISS search.
        #
        # FAISS returns two things:
        #
        # D = distances
        # I = indexes
        #
        # D tells you how close each result is.
        # I tells you which vector position matched.
        #
        # Example:
        # D might be [[0.42, 0.70, 1.15]]
        # I might be [[5, 9, 2]]
        #
        # That means:
        # best match is vector 5 with distance 0.42
        # second match is vector 9 with distance 0.70
        # third match is vector 2 with distance 1.15

        # FAISS returns distances D and vector indexes I for the nearest top_k matches.
        # D is a matrix of distance scores. Lower is better for IndexFlatL2.
        # I is a matrix of integer vector positions. Those positions map back to self.metadata.
        # Because this code searches with one query at a time, it uses D[0] and I[0].
        results = []
        # This creates an empty list.
        # The loop below will fill it with search results.

        # Creates an empty result list that will be returned to the caller.
        for idx, dist in zip(I[0], D[0]):
            # This loops through the FAISS search results.
            #
            # I[0] is the list of matched vector indexes for the first query.
            # D[0] is the list of distances for the first query.
            #
            # zip(I[0], D[0]) pairs each index with its distance.
            #
            # Example:
            # idx = 5, dist = 0.42

            # Iterates through each matched vector index and its distance score.
            # idx is the position of the matched vector inside FAISS.
            # dist is how far the matched vector is from the query vector.
            meta = self.metadata[idx] if idx < len(self.metadata) else None
            # This tries to find the metadata for the matched vector.
            #
            # If idx is 5, it tries self.metadata[5].
            #
            # The condition idx < len(self.metadata) prevents an error
            # if the metadata list is shorter than expected.
            #
            # If metadata exists, meta becomes something like:
            # {"text": "the matching document chunk..."}
            #
            # If metadata does not exist, meta becomes None.

            # Looks up metadata for the matched vector, or uses None if metadata is missing.
            # The guard avoids crashing if the metadata list is somehow shorter than the FAISS index.
            results.append({"index": idx, "distance": dist, "metadata": meta})
            # This adds one result dictionary to the results list.
            #
            # The dictionary has:
            # index: the FAISS vector position
            # distance: how close the match was
            # metadata: the original text chunk information

            # Adds a structured result containing the vector index, distance, and metadata.
            # Later code can read result["metadata"]["text"] to recover the retrieved text chunk.
        return results
        # This sends the completed results list back to whoever called search().

        # Returns the list of nearest-neighbor search results.

    def query(self, query_text: str, top_k: int = 5):
        # This method is easier to use than search().
        #
        # It accepts plain text, like:
        # "What is attention mechanism?"
        #
        # Then it converts that text into an embedding vector.
        # Then it calls search().

        # Converts a plain-text query into an embedding and searches the vector store.
        # This is the user-friendly method: callers can pass plain English instead of a vector.
        print(f"[INFO] Querying vector store for: '{query_text}'")
        # This prints the user query being searched.

        # Prints the query being searched.
        query_emb = self.model.encode([query_text]).astype('float32')
        # self.model.encode(...) converts text into a vector.
        #
        # [query_text] is a list containing one string.
        # The model expects a list because it can embed many texts at once.
        #
        # .astype('float32') converts the vector numbers to FAISS-compatible format.

        # Embeds the query text and converts it to float32 for FAISS compatibility.
        # The query is wrapped in a list because SentenceTransformer.encode can batch multiple texts.
        # A single query therefore becomes a 2D array with one row.
        return self.search(query_emb, top_k=top_k)
        # This searches FAISS using the query vector.
        #
        # It returns the closest stored document chunks.

        # Returns the nearest FAISS matches for the query embedding.

# Example usage
if __name__ == "__main__":
    # This block runs only if you execute this file directly:
    #
    # python src/vectorstore.py
    #
    # It does not run when another file imports FaissVectorStore.

    # Runs this block only when this file is executed directly.
    # This block demonstrates the full local flow for building and querying the FAISS store.
    from data_loader import load_all_documents
    # This imports the function that loads documents from a folder.

    # Imports the document loader for this direct-run example.
    docs = load_all_documents("data")
    # This loads documents from the data/ folder.
    #
    # The data folder should contain supported files like PDFs, TXT files, CSV files, etc.

    # Loads supported documents from the local data folder.
    store = FaissVectorStore("faiss_store")
    # This creates a FaissVectorStore object.
    #
    # "faiss_store" is the folder where the vector store files will be saved.

    # Creates a vector store that will persist files in the faiss_store folder.
    store.build_from_documents(docs)
    # This builds the vector store from the loaded documents:
    # documents -> chunks -> embeddings -> FAISS index -> saved files

    # Builds and saves the vector store from the loaded documents.
    store.load()
    # This loads the saved FAISS index and metadata back from disk.
    #
    # In a real app, you usually build once and then load on future runs.

    # Loads the saved vector store back from disk.
    print(store.query("What is attention mechanism?", top_k=3))
    # This asks a sample question.
    #
    # top_k=3 means return the 3 closest matching chunks.
    #
    # print(...) displays those results in the terminal.

    # Runs a sample semantic search and prints the top 3 results.
