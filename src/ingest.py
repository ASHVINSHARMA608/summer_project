import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# loads your ANTHROPIC_API_KEY from .env into the environment
load_dotenv()

# ── dummy documents ───────────────────────────────────────────
DOCUMENTS = [
    "Paris is the capital of France. It is known for the Eiffel Tower and world class cuisine.",
    "The Python programming language was created by Guido van Rossum and released in 1991.",
    "Machine learning is a subset of artificial intelligence that allows systems to learn from data.",
    "The Eiffel Tower was built in 1889 and stands 330 metres tall in the heart of Paris.",
    "Neural networks are inspired by the structure of the human brain and are used in deep learning.",
    "France is a country in Western Europe with a population of around 68 million people.",
    "Deep learning uses multiple layers of neural networks to model complex patterns in data.",
    "Guido van Rossum named Python after the British comedy group Monty Python.",
    "Artificial intelligence research began in the 1950s with pioneers like Alan Turing.",
    "The Louvre museum in Paris is the world's largest art museum.",
]

# ── chunker ───────────────────────────────────────────────────
def chunk_text(text, chunk_size=500, overlap=50):
    # sliding window with overlap so no meaning gets orphaned at chunk boundaries
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

# ── main ingest function ──────────────────────────────────────
def ingest(documents):
    # step 1 — load the local embedding model
    # downloads once (~80MB), cached forever after
    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # step 2 — connect to Chroma
    # PersistentClient means it saves to disk at ./chroma_db
    # so you don't lose your vectors when the script ends
    client = chromadb.PersistentClient(path="./chroma_db")

    try:
        client.delete_collection(name="documents")  
    except:
        pass
    collection = client.get_or_create_collection(name="documents")
    
    # a collection is like a table in a database
    # get_or_create means running ingest twice won't crash
    collection = client.get_or_create_collection(name="documents")

    # step 3 — chunk every document independently
    # extend() flattens into one list, append() would give list of lists
    all_chunks = []
    all_ids = []
    all_metadatas = []

    for doc_idx, doc in enumerate(documents):
        chunks = chunk_text(doc)
        for chunk_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            # unique id so Chroma can tell chunks apart
            all_ids.append(f"doc{doc_idx}_chunk{chunk_idx}")
            # metadata lets you trace which document a chunk came from
            all_metadatas.append({
                "source": f"document_{doc_idx}",
                "chunk_index": chunk_idx
            })

    # step 4 — embed all chunks in one batch
    # returns numpy array of shape (num_chunks, 384)
    print(f"Embedding {len(all_chunks)} chunks...")
    embeddings = embedder.encode(all_chunks, show_progress_bar=True)

    # step 5 — store everything in Chroma
    # .tolist() converts numpy array to plain Python list Chroma expects
    collection.add(
        documents=all_chunks,
        embeddings=embeddings.tolist(),
        ids=all_ids,
        metadatas=all_metadatas
    )

    print(f"Done! {len(all_chunks)} chunks stored in Chroma.")

if __name__ == "__main__":
    ingest(DOCUMENTS)