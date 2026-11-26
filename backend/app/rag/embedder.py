import numpy as np
import hashlib
from typing import List, Optional

# Lazy-loaded singleton model instance
_model_instance = None
_model_load_attempted = False

def get_sentence_transformer_model():
    """Lazy-loads and caches the all-MiniLM-L6-v2 SentenceTransformer model."""
    global _model_instance, _model_load_attempted
    if _model_instance is not None:
        return _model_instance
    if _model_load_attempted:
        return None
    
    try:
        from sentence_transformers import SentenceTransformer
        # Load all-MiniLM-L6-v2 (384-dimensional dense semantic representations)
        _model_instance = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as e:
        print(f"[WARN] Failed to load SentenceTransformer: {e}. Falling back to multi-pass vectorizer.")
        _model_instance = None
    finally:
        _model_load_attempted = True
        
    return _model_instance

def generate_embedding(text: str) -> List[float]:
    """
    Generates 384-dimensional dense semantic embeddings using Sentence-Transformers (all-MiniLM-L6-v2).
    Falls back to deterministic multi-pass CPU vectorization if PyTorch/HuggingFace is unavailable.
    Outputs unit-normalized dense vectors compatible with pgvector HNSW cosine ops.
    """
    if not text:
        text = "agriculture"

    # Attempt to generate embedding via real SentenceTransformer all-MiniLM-L6-v2
    model = get_sentence_transformer_model()
    if model is not None:
        try:
            emb = model.encode(text, normalize_embeddings=True)
            return emb.tolist()
        except Exception as e:
            print(f"[WARN] SentenceTransformer encode failed: {e}. Falling back to hashing vectorizer.")

    # Resilient Fallback: Multi-pass hashed n-gram vectorization (384-dim, unit-normalized)
    text_clean = text.lower().strip()
    words = text_clean.split()
    
    vec = np.zeros(384, dtype=np.float32)

    # 1. Whole phrase hash
    h_full = hashlib.sha256(text_clean.encode("utf-8")).digest()
    for i, b in enumerate(h_full):
        idx = (i * 12) % 384
        vec[idx] += (float(b) - 128.0) / 128.0

    # 2. Word-level semantic hashes
    for w in words:
        hw = hashlib.md5(w.encode("utf-8")).digest()
        for j, b in enumerate(hw):
            idx = (j * 23 + (b % 17)) % 384
            vec[idx] += (float(b) - 128.0) / 128.0

    # 3. Bigram semantic hashes
    for k in range(len(words) - 1):
        bigram = f"{words[k]}_{words[k+1]}"
        hb = hashlib.sha1(bigram.encode("utf-8")).digest()
        for m, b in enumerate(hb):
            idx = (m * 19 + (b % 13)) % 384
            vec[idx] += (float(b) - 128.0) / 128.0

    # Unit L2 normalization for pgvector cosine distance
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    else:
        vec[0] = 1.0

    return vec.tolist()
