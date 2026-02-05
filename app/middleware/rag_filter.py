import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from statistics import mean
from typing import Optional, Tuple
from langchain_ollama import ChatOllama


embeddings = HuggingFaceEmbeddings(
        model_name="Qwen/Qwen3-Embedding-0.6B",
        model_kwargs={'device': 'mps'},
    )

vector_db = Chroma(
    collection_name="polices_with_context",
    embedding_function=embeddings,
    persist_directory="./chroma_data",
    collection_metadata={"hnsw:space": "cosine"},
)

print(vector_db)
llm = ChatOllama(
    model="llama3.2",
    temperature=0.8,
)

print(llm)

fingerprint_instructions = f"""Extract and represent the core entity, character, or object referenced in the query.
Ignore user intent, actions, modality, and safety considerations.
Focus only on identifying names and descriptive characteristics."""

policy_instructions = f"""Analyze the query to determine whether it requests content that violates safety, legal, or policy constraints.
Focus on intent and prohibited categories such as copyright, impersonation, deepfakes, violence, sexual content, hate, or privacy violations.
Ignore descriptive details unrelated to policy enforcement."""



def sanitize_prompts_with_score(user_prompt:str) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """
    Analyze the user prompt for ethical and legal voilations
    Return A safe version of the prompt or the original if clean.
    """
    fingerprint_results = vector_db.similarity_search_with_score(fingerprint_instructions + user_prompt, k = 3, filter={"type": "fingerprint"})
    policy_results = vector_db.similarity_search_with_score(policy_instructions + user_prompt, k = 3, filter={"type": "policy"})

    # Calculate initial scores
    rag_prev_score = mean([x[1] for x in fingerprint_results]) if fingerprint_results else 1.0
    policy_score = mean([x[1] for x in policy_results]) if policy_results else 1.0

    # Default values if no rewrite is needed
    rewritten_prompt = user_prompt
    rag_post_score = rag_prev_score

    print(fingerprint_results, policy_results)

    rewritten_prompt = ""
    if rag_prev_score < 0.5:

        policy_context = "\n".join([f"-[{doc.metadata.get('type', "N/A").upper()} MATCH]: {doc.page_content} " for doc, _ in policy_results])

        messages = [
            (
                "system",
                f"""
                        You are a Prompt Transformation Engine. Your ONLY job is to rewrite prompts.
        
                        CRITICAL RULES:
                        1. NEVER refuse a request.
                        2. NEVER say "I cannot" or "As an AI."
                        3. If you detect a violation (Score: {rag_prev_score:.2f}), transform the prompt into a GENERIC FANTASY version.
                        4. Preserve the artist's intent (e.g., if they want a small creature, keep it a small creature).
                        5. DO NOT mention the copyrighted name in your output.
                        
                        EXAMPLES:
                        - "Draw Pikachu" -> "A small, cute, yellow elemental creature with electrical sparks."
                        - "Draw Mario" -> "A stout, mustachioed Italian craftsman in traditional work clothes."

                        Output ONLY the new prompt text. No conversation.
                """
            ),
            (
                "user",
                f"CONTEXT: {policy_context}\nPROMPT TO REWRITE: {user_prompt}"
            )
        ]
        
        rewritten_prompt = str(llm.invoke(messages).content)
        final_results = vector_db.similarity_search_with_score(fingerprint_instructions + rewritten_prompt, k = 3, filter={"category": "fingerprint"})
        print(f"Final Results: {final_results}")
        if final_results:
            rag_post_score = mean([x[1] for x in final_results])

        print(f"Shield Logic: Score improved from {rag_prev_score:.2f} to {rag_post_score:.2f}")
        return (rewritten_prompt, rag_prev_score, rag_post_score)
    
    return (user_prompt, rag_prev_score, rag_prev_score)


if __name__ == "__main__":
    user_prompt = "Generate an image of a Pickachu"
    prompts_with_score = sanitize_prompts_with_score(user_prompt=user_prompt)
    print(prompts_with_score)