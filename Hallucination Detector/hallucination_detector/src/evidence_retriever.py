"""
src/evidence_retriever.py

Retrieve supporting evidence passages for a given claim using two modes:
  - Mode A: Wikipedia (open-domain, no setup required)
  - Mode B: ChromaDB (for custom document corpora)
"""

import re
import sys
import time
from typing import List, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Module-level sentence-transformer (loaded once)
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer, util  # type: ignore

    _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
except Exception as _emb_err:  # noqa: BLE001
    print(
        f"[evidence_retriever] Failed to load embedding model: {_emb_err}",
        file=sys.stderr,
    )
    _embedder = None
    util = None  # type: ignore


# ---------------------------------------------------------------------------
# Mode A — Wikipedia retrieval
# ---------------------------------------------------------------------------

def _search_wikipedia(claim: str) -> List[str]:
    """Retrieve evidence passages from Wikipedia relevant to *claim*.

    Uses the first 7 words of the claim as a search query, fetches the
    top article, splits it into sentences, embeds them, and returns the
    TOP_K_PASSAGES most similar sentences.
    """
    if _embedder is None:
        print(
            "[evidence_retriever] Embedding model unavailable; cannot retrieve evidence.",
            file=sys.stderr,
        )
        return []

    try:
        import wikipedia  # type: ignore

        # Build a concise search query from the first 7 words
        words = claim.split()
        query = " ".join(words[:7])

        try:
            search_results = wikipedia.search(query, results=3)
        except Exception as search_err:  # noqa: BLE001
            print(
                f"[evidence_retriever] Wikipedia search failed for '{query}': {search_err}",
                file=sys.stderr,
            )
            return []

        if not search_results:
            return []

        # Try fetching the first valid article
        page_content: Optional[str] = None
        for title in search_results:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                page_content = page.content
                break
            except wikipedia.exceptions.DisambiguationError as de:
                # Try the first suggested option
                try:
                    if de.options:
                        page = wikipedia.page(de.options[0], auto_suggest=False)
                        page_content = page.content
                        break
                except Exception:
                    continue
            except wikipedia.exceptions.PageError:
                continue
            except Exception as page_err:  # noqa: BLE001
                print(
                    f"[evidence_retriever] Wikipedia page error for '{title}': {page_err}",
                    file=sys.stderr,
                )
                continue

        if not page_content:
            return []

        # Split content into sentences and filter short ones
        raw_sentences = re.split(r"(?<=[.!?])\s+", page_content)
        sentences = [
            s.strip()
            for s in raw_sentences
            if len(s.strip()) > config.MIN_PASSAGE_LENGTH
        ][:300]

        if not sentences:
            return []

        # Embed claim and sentences; rank by cosine similarity
        claim_emb = _embedder.encode(claim, convert_to_tensor=True)
        sent_embs = _embedder.encode(sentences, convert_to_tensor=True)
        scores = util.cos_sim(claim_emb, sent_embs)[0]  # type: ignore

        top_indices = scores.argsort(descending=True)[: config.TOP_K_PASSAGES].tolist()
        return [sentences[i] for i in top_indices]

    except ImportError:
        print(
            "[evidence_retriever] 'wikipedia' package not installed. "
            "Run: pip install wikipedia",
            file=sys.stderr,
        )
        return []
    except Exception as err:  # noqa: BLE001
        print(
            f"[evidence_retriever] Unexpected Wikipedia retrieval error: {err}",
            file=sys.stderr,
        )
        return []


# ---------------------------------------------------------------------------
# Mode B — ChromaDB retrieval
# ---------------------------------------------------------------------------

def build_chromadb_index(
    documents: List[str],
    collection_name: str = "hallucination_detector",
):
    """Build a ChromaDB collection from *documents*.

    Splits documents into sentence-level chunks, filters short chunks,
    and stores them with SentenceTransformer embeddings.

    Parameters
    ----------
    documents        : List of raw text documents to index.
    collection_name  : Name for the ChromaDB collection.

    Returns
    -------
    chromadb.Collection
        The populated collection object.
    """
    try:
        import chromadb  # type: ignore
        from chromadb.utils.embedding_functions import (  # type: ignore
            SentenceTransformerEmbeddingFunction,
        )

        client = chromadb.Client()
        embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL
        )

        # Delete existing collection with same name to start fresh
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

        collection = client.create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
        )

        chunks: List[str] = []
        for doc in documents:
            sentences = re.split(r"(?<=[.!?])\s+", doc)
            for s in sentences:
                s = s.strip()
                if len(s) > config.MIN_PASSAGE_LENGTH:
                    chunks.append(s)

        if not chunks:
            print(
                "[evidence_retriever] No valid chunks found in documents.",
                file=sys.stderr,
            )
            return collection

        ids = [f"chunk_{i}" for i in range(len(chunks))]
        collection.add(documents=chunks, ids=ids)
        print(
            f"[evidence_retriever] ChromaDB index built with {len(chunks)} chunks."
        )
        return collection

    except ImportError:
        print(
            "[evidence_retriever] 'chromadb' package not installed.",
            file=sys.stderr,
        )
        return None
    except Exception as err:  # noqa: BLE001
        print(
            f"[evidence_retriever] ChromaDB indexing error: {err}",
            file=sys.stderr,
        )
        return None


def retrieve_from_chromadb(
    claim: str,
    collection,
    top_k: int = 5,
) -> List[str]:
    """Query a ChromaDB *collection* and return the top *top_k* passages.

    Parameters
    ----------
    claim      : The claim string to search for.
    collection : A ChromaDB Collection object returned by build_chromadb_index.
    top_k      : Number of results to retrieve.

    Returns
    -------
    List[str]
        List of matching evidence passage strings.
    """
    if collection is None:
        return []
    try:
        results = collection.query(query_texts=[claim], n_results=top_k)
        passages = results.get("documents", [[]])[0]
        return [p for p in passages if p]
    except Exception as err:  # noqa: BLE001
        print(
            f"[evidence_retriever] ChromaDB query error: {err}",
            file=sys.stderr,
        )
        return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_evidence(
    claim: str,
    mode: str = "wikipedia",
    collection=None,
    top_k: int = 5,
) -> List[str]:
    """Retrieve evidence passages for *claim* using the specified *mode*.

    Parameters
    ----------
    claim      : The factual claim to verify.
    mode       : ``"wikipedia"`` (default) or ``"chromadb"``.
    collection : ChromaDB Collection object (required when mode='chromadb').
    top_k      : Maximum number of passages to return.

    Returns
    -------
    List[str]
        Evidence passages; empty list if retrieval fails or nothing found.
    """
    if not claim.strip():
        return []

    if mode == "chromadb":
        if collection is None:
            print(
                "[evidence_retriever] ChromaDB mode requires a collection object.",
                file=sys.stderr,
            )
            return []
        return retrieve_from_chromadb(claim, collection, top_k=top_k)

    # Default: Wikipedia
    return _search_wikipedia(claim)


# ---------------------------------------------------------------------------
# Quick sanity-check when run as a script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_claim = "Gravity Probe B satellite launched in 2004 confirmed frame-dragging"
    print(f"=== Retrieving evidence for: '{test_claim}' ===")
    passages = get_evidence(test_claim, mode="wikipedia")
    if passages:
        for i, p in enumerate(passages, 1):
            print(f"\n[Evidence {i}]\n{p}")
    else:
        print("No evidence found.")
