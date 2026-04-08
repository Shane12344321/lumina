import logging
import chromadb
from services.clip import embed_text

logger = logging.getLogger(__name__)

# Connect to the same local database we set up in storage.py
chroma_client = chromadb.PersistentClient(path="./memory_db")
collection = chroma_client.get_or_create_collection(name="memory_bank")

def _fix_url(url: str | None) -> str | None:
    """Fix absolute file paths from older DB records to be web-friendly relative URLs."""
    if url and "/storage/frames/" in url:
        return "/storage/frames/" + url.split("/storage/frames/", 1)[-1]
    return url

def _enhance_query(query: str) -> str:
    """
    Enhance short or bare-noun queries into richer CLIP-friendly prompts.
    CLIP was trained on image-caption pairs, so "a photo of a bag" scores
    much higher than just "bag".
    """
    q = query.strip()
    q_lower = q.lower()

    # Already a full sentence / question — leave it alone
    if len(q.split()) >= 5:
        return q

    # Strip common conversational prefixes to extract the object noun
    for prefix in [
        "have you seen a ", "have you seen my ", "have you seen the ",
        "where is my ", "where is the ", "where are my ", "where are the ",
        "did you see a ", "did you see my ", "did you see the ",
        "do you see a ", "do you see my ", "do you see the ",
        "find my ", "find the ", "find a ",
        "show me my ", "show me the ", "show me a ",
    ]:
        if q_lower.startswith(prefix):
            noun = q[len(prefix):].strip().rstrip("?. ")
            if noun:
                return f"a photo of a {noun}"

    # Bare noun(s) like "bag" or "water bottle"
    if len(q.split()) <= 3 and "?" not in q:
        return f"a photo of a {q}"

    return q


def extract_object_noun(query: str) -> str | None:
    """
    Extract the bare object noun from a user query.
    e.g. "have you seen my pen?" → "pen", "bag" → "bag"
    Returns None if we can't identify a clear object noun.
    """
    q = query.strip()
    q_lower = q.lower()

    for prefix in [
        "have you seen a ", "have you seen my ", "have you seen the ",
        "where is my ", "where is the ", "where are my ", "where are the ",
        "did you see a ", "did you see my ", "did you see the ",
        "do you see a ", "do you see my ", "do you see the ",
        "find my ", "find the ", "find a ",
        "show me my ", "show me the ", "show me a ",
    ]:
        if q_lower.startswith(prefix):
            noun = q[len(prefix):].strip().rstrip("?. ")
            if noun:
                return noun

    # Bare noun(s) like "bag" or "water bottle"
    if len(q.split()) <= 3 and "?" not in q:
        return q.strip().rstrip("?. ")

    return None


def search_frames(query: str, match_count: int = 5, match_threshold: float = 0.20) -> list[dict]:
    """
    1. Enhances the query for better CLIP matching.
    2. Embeds the enhanced text question using CLIP.
    3. Searches the local ChromaDB for the most similar frames.
    4. Returns them sorted by similarity (best match first), with timestamp
       as a tiebreaker among equally-similar results.
    """
    enhanced = _enhance_query(query)
    logger.info(f"Searching memory for: '{query}' → enhanced: '{enhanced}'")

    # Get the embedding for the enhanced text question
    query_embedding = embed_text(enhanced)

    # Fetch more candidates so we have a good pool to filter from
    results = collection.query(
        query_embeddings=[query_embedding.tolist() if hasattr(query_embedding, 'tolist') else query_embedding],
        n_results=max(match_count * 4, 20),
        include=["metadatas", "embeddings"]
    )

    normalized = []

    from services.clip import cosine_similarity

    # ChromaDB returns a dictionary of lists; we need to flatten it
    if results['ids'] and len(results['ids'][0]) > 0:
        for i in range(len(results['ids'][0])):
            # Calculate precise cosine similarity manually
            res_embedding = results['embeddings'][0][i]
            similarity = cosine_similarity(query_embedding, res_embedding)

            if similarity >= match_threshold:
                metadata = results['metadatas'][0][i]
                normalized.append({
                    "id": results['ids'][0][i],
                    "timestamp": metadata.get("timestamp"),
                    "image_url": _fix_url(metadata.get("image_url")),
                    "similarity": round(float(similarity), 4)
                })

    logger.info(f"Found {len(normalized)} relevant memories (threshold={match_threshold}).")
    if normalized:
        top3 = sorted(normalized, key=lambda x: x["similarity"], reverse=True)[:3]
        logger.info("Top 3 scores: %s", [r["similarity"] for r in top3])

    # Primary sort: similarity descending (best match first)
    # Tiebreaker: timestamp descending (most recent first among equal scores)
    normalized.sort(
        key=lambda x: (x["similarity"], float(x.get("timestamp", 0) or 0)),
        reverse=True,
    )
    return normalized[:match_count]

