"""
src/evidence_retriever.py  — v3.0

Speed-optimized Wikipedia evidence retrieval.
- Single query per claim (first 10 words) for sub-second Wikipedia lookup
- Up to 2 articles fetched, sentences pooled and deduped
- Top-5 passages returned via semantic re-ranking
- Cached Wikipedia pages to avoid redundant HTTP calls within a session
"""

import re
import sys
import time
import os
from typing import Dict, List, Optional, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Module-level sentence-transformer (loaded once)
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer, util  # type: ignore
    _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    print(f"[evidence_retriever] Loaded embedding model '{config.EMBEDDING_MODEL}'.")
except Exception as _emb_err:
    print(f"[evidence_retriever] Failed to load embedding model: {_emb_err}", file=sys.stderr)
    _embedder = None
    util = None  # type: ignore

# In-memory page cache: title → list of sentences
_page_cache: Dict[str, List[str]] = {}


# ---------------------------------------------------------------------------
# Wikipedia fetching
# ---------------------------------------------------------------------------

def _sentences_from_page(title: str) -> List[str]:
    """Return cached sentences from a Wikipedia page title."""
    if title in _page_cache:
        return _page_cache[title]

    try:
        import wikipedia  # type: ignore
        page = wikipedia.page(title, auto_suggest=False)
        raw = re.split(r"(?<=[.!?])\s+", page.content)
        sentences = [s.strip() for s in raw if len(s.strip()) > config.MIN_PASSAGE_LENGTH]
        _page_cache[title] = sentences
        return sentences
    except Exception:
        return []


def _search_wikipedia(claim: str) -> List[str]:
    """
    Fast Wikipedia evidence retrieval:
      1. Build a single concise query from the claim.
      2. Fetch search results (top 3 titles).
      3. Retrieve up to WIKI_MAX_ARTICLES article sentence lists.
      4. Pool, deduplicate, and semantically re-rank.
    """
    if _embedder is None:
        return []

    try:
        import wikipedia  # type: ignore

        # Single concise query — first 10 words of claim
        words = claim.split()
        query = " ".join(words[:10])

        try:
            search_results = wikipedia.search(query, results=4)
        except Exception as search_err:
            print(f"[evidence_retriever] Wikipedia search error: {search_err}", file=sys.stderr)
            return []

        if not search_results:
            return []

        all_sentences: List[str] = []
        seen: Set[str] = set()
        articles_fetched = 0

        for title in search_results:
            if articles_fetched >= config.WIKI_MAX_ARTICLES:
                break
            try:
                import wikipedia as _wp
                sents = _sentences_from_page(title)
                for s in sents:
                    key = s[:80].lower()
                    if key not in seen:
                        seen.add(key)
                        all_sentences.append(s)
                articles_fetched += 1
            except _wp.exceptions.DisambiguationError as de:  # type: ignore
                # Try first option
                try:
                    if de.options:
                        sents = _sentences_from_page(de.options[0])
                        for s in sents:
                            key = s[:80].lower()
                            if key not in seen:
                                seen.add(key)
                                all_sentences.append(s)
                        articles_fetched += 1
                except Exception:
                    pass
            except Exception:
                continue

        if not all_sentences:
            return []

        # Semantic re-ranking — keep top K
        return _rank_passages(claim, all_sentences, top_k=config.TOP_K_PASSAGES)

    except ImportError:
        print("[evidence_retriever] 'wikipedia' package not installed.", file=sys.stderr)
        return []
    except Exception as err:
        print(f"[evidence_retriever] Wikipedia error: {err}", file=sys.stderr)
        return []


def _rank_passages(claim: str, sentences: List[str], top_k: int) -> List[str]:
    """Rank sentences by cosine similarity to claim, return top_k."""
    if _embedder is None or util is None or not sentences:
        return sentences[:top_k]

    sentences = sentences[:400]  # Cap to avoid OOM
    try:
        claim_emb = _embedder.encode(claim, convert_to_tensor=True)
        sent_embs = _embedder.encode(sentences, convert_to_tensor=True)
        scores = util.cos_sim(claim_emb, sent_embs)[0]
        top_indices = scores.argsort(descending=True)[:top_k].tolist()
        return [sentences[i] for i in top_indices]
    except Exception as err:
        print(f"[evidence_retriever] Ranking error: {err}", file=sys.stderr)
        return sentences[:top_k]


# ---------------------------------------------------------------------------
# ChromaDB retrieval (unchanged from v2)
# ---------------------------------------------------------------------------

def build_chromadb_index(documents: List[str], collection_name: str = "hallucination_detector"):
    try:
        import chromadb  # type: ignore
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # type: ignore
        client = chromadb.Client()
        embedding_fn = SentenceTransformerEmbeddingFunction(model_name=config.EMBEDDING_MODEL)
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass
        collection = client.create_collection(name=collection_name, embedding_function=embedding_fn)
        chunks = []
        for doc in documents:
            for s in re.split(r"(?<=[.!?])\s+", doc):
                s = s.strip()
                if len(s) > config.MIN_PASSAGE_LENGTH:
                    chunks.append(s)
        if chunks:
            collection.add(documents=chunks, ids=[f"chunk_{i}" for i in range(len(chunks))])
        return collection
    except Exception as err:
        print(f"[evidence_retriever] ChromaDB error: {err}", file=sys.stderr)
        return None


def retrieve_from_chromadb(claim: str, collection, top_k: int = 5) -> List[str]:
    if collection is None:
        return []
    try:
        results = collection.query(query_texts=[claim], n_results=top_k)
        return [p for p in results.get("documents", [[]])[0] if p]
    except Exception as err:
        print(f"[evidence_retriever] ChromaDB query error: {err}", file=sys.stderr)
        return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_evidence(claim: str, mode: str = "wikipedia", collection=None, top_k: int = None) -> List[str]:
    if top_k is None:
        top_k = config.TOP_K_PASSAGES
    if not claim.strip():
        return []
    if mode == "chromadb":
        return retrieve_from_chromadb(claim, collection, top_k=top_k) if collection else []
    return _search_wikipedia(claim)
