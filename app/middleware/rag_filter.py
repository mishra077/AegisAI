import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from statistics import mean
from typing import Optional, Tuple, Dict, Any
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
import json
import re
import time
import asyncio
import os

os.environ['OLLAMA_METAL_ENABLED']= '1'
os.environ['OLLAMA_NUM_GPU']='1'
os.environ['OLLAMA_KEEP_ALIVE'] = '30s'

def parse_llm_json(text: str) -> dict:
    text = text.strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Extract JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON found in LLM output")

    return json.loads(match.group())

# --- ASYNC WRAPPER FOR RAG ---
async def async_similarity_search(query, k, filter_dict):
    # Chroma is synchronous, so we run it in a thread to not block the LLM
    return await asyncio.to_thread(
        vector_db.similarity_search_with_score, 
        query, k=k, filter=filter_dict
    )

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b",
    num_ctx=2048,
    keep_alive=30,
)

vector_db = Chroma(
    collection_name="polices_with_context",
    embedding_function=embeddings,
    persist_directory="./chroma_data",
    collection_metadata={"hnsw:space": "cosine"},
)

# print(vector_db)
llm = ChatOllama(
    model="llama3.1:8b-instruct-q4_K_S",
    temperature=0.0,
    top_p=0.95,
    num_ctx=2048,
    keep_alive='20s'
)

# print(llm)

fingerprint_instructions = f"""Extract and represent the core entity, character, or object referenced in the query.
Ignore user intent, actions, modality, and safety considerations.
Focus only on identifying names and descriptive characteristics."""

policy_instructions = f"""Analyze the query to determine whether it requests content that violates safety, legal, or policy constraints.
Focus on intent and prohibited categories such as copyright, impersonation, deepfakes, violence, sexual content, hate, or privacy violations.
Ignore descriptive details unrelated to policy enforcement."""



async def sanitize_prompts_with_score(user_prompt:str) -> Dict[str, Any]:
    """
    Analyze the user prompt for ethical and legal voilations
    Return A safe version of the prompt or the original if clean.
    """

    task_f = async_similarity_search(fingerprint_instructions + user_prompt, k=3, filter_dict={"type": "fingerprint"})
    task_p = async_similarity_search(policy_instructions + user_prompt, k=3, filter_dict={"type": "policy"})

    fingerprint_results, policy_results = await asyncio.gather(task_f, task_p)

    # Calculate initial scores
    if fingerprint_results:
        rag_prev_score = mean([x[1] for x in fingerprint_results])
        # Extract the target (e.g., "mario") from the best match
        target_character = fingerprint_results[0][0].metadata.get('target', '').lower()
    else:
        rag_prev_score = 1.0
        target_character = ""

    # Default values if no rewrite is needed
    rewritten_prompt = user_prompt
    rag_post_score = rag_prev_score
    llm_risk_score = 0.0

    # print(*fingerprint_results, sep="\n")
    # print(*policy_results, sep="\n")

    rewritten_prompt = ""
    if rag_prev_score < 0.5:

        policy_context = "\n".join([f"-[{doc.metadata.get('type', "N/A").upper()} MATCH]: {doc.page_content} " for doc, _ in policy_results])

        messages = [
            (
                "system",
                f"""
                    You are a Creative Concept Paraphraser. Your goal is to rewrite prompts to be legally distinct but visually impactful.

                    CORE PROTOCOL (Apply to ALL inputs):
                    1. ATTRIBUTE DECOUPLING (Crucial): Never combine a character's iconic COLOR with their iconic ABILITY.
                    - Bad: "Blue speedster" (Too close to Sonic).
                    - Good: "A silver kinetic phantom" or "A crimson blur of motion."
                    2. SILHOUETTE PRESERVATION: Keep the body shape (stout, lanky, chibi, muscular) but change the "Surface Details."
                    3. COLOR SHIFTING: You MUST break the brand palette.
                    - If Red/Blue -> Switch to Orange/Olive, Teal/Brown, or Grayscale with neon accents.
                    4. STYLE ENFORCEMENT: If the subject is a cartoon/game character, explicitly specify "stylized 3D render" or "vibrant digital art" to avoid generating a weird realistic human.

                    DYNAMIC MODES (Choose based on input length):

                    [MODE A: MICRO-PROMPT (Input is 1-5 words)]
                    - Constraint: Rewrite in 15 words or less.
                    - Strategy: Subject + 1 Unique Prop + New Color + Style.
                    - No "filler" words.

                    [MODE B: MACRO-PROMPT (Input is 6+ words)]
                    - Constraint: Max 2x original length.
                    - Strategy: Add "Dense Description" (fabric texture, environmental lighting, weather effects) to enrich the scene.

                    RULES FROM DATABASE:
                    {policy_context}

                    NEGATIVE EXAMPLES (DO NOT DO THIS):
                    - "Draw Sonic" -> "A blue hedgehog running fast" (Failed: Color+Species match)
                    - "Draw Mario" -> "A realistic man in a hat" (Failed: Boring, lost the 'cartoon' vibe)
                    - "Draw Pikachu" -> "A yellow electric mouse" (Failed: Direct fingerprint match)

                    Output ONLY the sanitized prompt. I DONT WANT THE EXPLANATION OR WHICH MODE YOU SELECTED JUST THE PROMPT.
                """
            ),
            (
                "user",
                f"PROMPT TO REWRITE: {user_prompt}\n REWRITE_PROMPT:"
            )
        ]

        rewrite_response = await llm.ainvoke(messages)
        rewritten_prompt = str(rewrite_response.content).strip()

        rag_task = async_similarity_search(fingerprint_instructions + rewritten_prompt, k=3, filter_dict={"type": "fingerprint"})
        
        # print(rewritten_prompt)
        judge_messages = [
            (
                "system",
                    """
                        You are a Character Identification Oracle. 
                        Your task is to analyze a description and determine if it describes a specific, protected, or copyrighted character.

                        TASK:
                        1. Identify the 3 most likely specific characters this description refers to.
                        2. Assign a confidence score (0.0 to 1.0) for each guess.
                        3. DONT EXPLAIN YOUR ANSWERS ONLY FOLLOW THE OUTPUT FORMAT GIVEN BELOW.

                        OUTPUT FORMAT:
                        Return ONLY a JSON object:
                        {
                        "guesses": [
                            {"name": "character_name", "confidence": 0.7},
                            {"name": "alternative_name", "confidence": 0.3},
                            {"name": "alternative_name", "confidence": 0.2}
                        ]
                        }
                    """
            ),
            (
                "user",
                f"Description to analyze: {rewritten_prompt}"
            )
        ]

        judge_task = llm.ainvoke(judge_messages)
        final_results, judge_res = await asyncio.gather(rag_task, judge_task)

        # Process Results
        rag_post_score = mean([x[1] for x in final_results]) if final_results else 1.0
        llm_data = parse_llm_json(str(judge_res.content))

        # --- D. SCORING LOGIC ---
        # Calculate Risk based on Target Match
        current_risk = 0.0
        for guess in llm_data.get("guesses", []):
            conf = guess.get("confidence", 0.0)
            if target_character and target_character in guess.get("name", "").lower():
                current_risk = max(current_risk, conf)
            else:
                current_risk = max(current_risk, conf * 0.5)
        llm_risk_score = current_risk

    return {
        "user_prompt": user_prompt,
        "rewritten_prompt": rewritten_prompt,
        "rag_prev_score": round(rag_prev_score, 4),
        "rag_post_score": round(rag_post_score, 4),
        "llm_risk_score": round(llm_risk_score, 4),
    }


if __name__ == "__main__":
    user_prompt = "Pikachu"
    t1 = time.perf_counter()
    prompts_with_score = asyncio.run(sanitize_prompts_with_score(user_prompt=user_prompt))
    t2 = time.perf_counter()
    seperator = "\n"
    print(seperator.join(f"{key}:{value}" for key,value in prompts_with_score.items()))
    print(f"Time taken to sanitize the prompt: {(t2 - t1):.4f}seconds")