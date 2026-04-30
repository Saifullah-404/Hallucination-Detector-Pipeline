# src/__init__.py
"""
AI Hallucination Detector — source package.

Modules:
    claim_extractor    — Extract atomic factual claims from text
    evidence_retriever — Retrieve supporting evidence from Wikipedia or ChromaDB
    nli_scorer         — Score claim-evidence pairs using DeBERTa-v3 NLI
    similarity_scorer  — Score semantic similarity using sentence-transformers
    confidence_fusion  — Fuse NLI + similarity scores into a final verdict
    detector           — Main orchestrator pipeline
"""
