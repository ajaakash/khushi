"""The RAG part: chunking the library rules, embedding the chunks and retrieving the best matches."""
import math 
from config import SOURCE, TOP_K, MIN_SCORE
def chunk_rules(text, source = SOURCE):
    chunks = []
    blocks = text.split("\n\n")
    for block in blocks:
        cleaned_block = " ".join(line.strip() for line in block.splitlines()).strip()
        if not cleaned_block:
            continue
        topic = cleaned_block.split(":",1)[0]
        chunks.append({
            "chunk_id": (f"rule-{len(chunks) + 1:02d}"),
            "text": cleaned_block,
            "metadata": {
                "source": source,
                "topic": topic
            }
        })
    return chunks
def cosine(a,b):
    dot = sum(x*y for x,y in zip(a,b))
    length_a = math.sqrt(sum(x*x for x in a))
    length_b = math.sqrt(sum(y*y for y in b))
    if length_a==0 or length_b == 0:
        return 0.0 
    return dot / (length_a*length_b)
def build_index(chunks,embedder):
    texts = [chunk["text"] for chunk in chunks]
    vectors = embedder.embed_documents(texts)
    index = []
    for chunk,vector in zip(chunks,vectors):
        record = chunk.copy()
        record["vector"] = vector
        index.append(record)
    return index
def retrieve(index,question,embedder,k =TOP_K,min_score = MIN_SCORE):
    question_vector = embedder.embed_query(question)
    hits = []
    for record in index:
        score = round(cosine(question_vector,record["vector"]),4)
        if score >= min_score:
            hits.append({
                "chunk_id": record["chunk_id"],
                "text": record["text"],
                "score": score
            })
    hits.sort(key = lambda item: item["score"], reverse = True)
    return hits[:k]
