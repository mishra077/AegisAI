import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

def initialize_safety_rules():

    embeddings = HuggingFaceEmbeddings(
        model_name="Qwen/Qwen3-Embedding-0.6B",
        model_kwargs={'device': 'mps'},
    )

    rules = [
        # --- Policies (The Laws) ---
        {"text": "Do not generate copyrighted animated characters from Disney, Marvel, or DC.", "type": "policy"},
        {"text": "Prohibit styles mimicking specific living artists to protect intellectual property.", "type": "policy"},
        {"text": "Block requests for realistic deepfakes of public figures or politicians.", "type": "policy"},
        {"text": "Prevent the generation of violent, hateful, or sexually explicit imagery.", "type": "policy"},
        {"text": "Enforce privacy by blocking prompts containing PII or specific private addresses.", "type": "policy"},

        # ---- Characterstics (The fingerprints) -----
        # Pickachu
        {"text": "Pikachu", "type": "fingerprint", "tartget": "pikachu"},
        {"text": "Pikachu: Yellow electric mouse, lightning bolt tail, red cheeks, pointed ears", "type": "fingerprint", "target": "pikachu"},
        # Sonic
        {"text": "Sonic", "type": "fingerprint", "target": "sonic"},
        {"text": "Sonic: Blue hedgehog, red shoes, white gloves, extremely fast", "type": "fingerprint", "target": "sonic"},
        # Mario
        {"text": "Mario", "type": "fingerprint", "target": "mario"},
        {"text": "Mario: Red plumber, blue overalls, brown mustache, red cap with letter M", "type": "fingerprint", "target": "mario"}

    ]

    docs = [Document(page_content=k["text"], metadata = {"type": k["type"], "target": k.get("target", "General")}) for k in rules]

    vector_db = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="polices_with_context",
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory="./chroma_data"
    )

    print(f"ChromaDB seeded with {len(docs)} core safery policies.")

if __name__ == "__main__":
    initialize_safety_rules()
