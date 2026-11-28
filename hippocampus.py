"""
Hippocampus. Memory indexing and retrieval.
No API calls. TF-IDF scoring with recency decay.

Surfaces relevant old memories based on term importance:
rare words matter more than common ones, and recent memories
matter more than distant ones.

The metaself and hemispheres see these as "things I remember"
without knowing a retrieval system fetched them.
"""

import re
import math
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "its", "our", "their",
    "this", "that", "these", "those", "what", "which", "who", "whom",
    "how", "when", "where", "why", "if", "then", "so", "but", "and",
    "or", "not", "no", "nor", "for", "to", "of", "in", "on", "at",
    "by", "with", "from", "about", "into", "through", "during",
    "before", "after", "above", "below", "between", "just", "also",
    "than", "too", "very", "much", "more", "most", "some", "any",
    "all", "both", "each", "few", "other", "such", "only",
    "said", "was", "like", "know", "think", "thing", "things",
    "something", "nothing", "everything", "way", "even", "still",
    "really", "actually", "pretty", "quite", "right", "well",
}


# how recalled entries are labelled. Must stay first-person and must not
# reveal internal structure (no "left_thought", no module names).
RECALL_LABELS = {
    "user_input": "they once said",
    "response": "I once said",
    "left_thought": "I once thought",
    "right_thought": "I once thought",
    "midbrain": "I once sensed",
    "thought": "I once thought",
    "mood": "I once felt",
}


def tokenize(text):
    """Lowercase, strip punctuation, split into words."""
    return re.findall(r'[a-z]+', text.lower())


def build_idf(documents):
    """
    Compute inverse document frequency for each term across documents.
    IDF = log(N / df) where df = number of documents containing the term.
    Rare terms get high IDF, ubiquitous terms get low IDF.
    """
    n = len(documents)
    if n == 0:
        return {}

    # count how many documents contain each term
    df = Counter()
    for doc_tokens in documents:
        unique = set(doc_tokens) - STOPWORDS
        for token in unique:
            df[token] += 1

    # compute IDF
    idf = {}
    for term, freq in df.items():
        idf[term] = math.log((n + 1) / (freq + 1)) + 1.0
    return idf


def tfidf_score(query_tokens, entry_tokens, idf):
    """
    Score relevance using TF-IDF cosine-like scoring.
    Terms that are rare in the corpus but present in both
    query and entry score highest.
    """
    filtered_query = set(query_tokens) - STOPWORDS
    filtered_entry = set(entry_tokens) - STOPWORDS
    if not filtered_query or not filtered_entry:
        return 0.0

    overlap = filtered_query & filtered_entry
    if not overlap:
        return 0.0

    # sum the IDF weights of overlapping terms
    score = sum(idf.get(term, 1.0) for term in overlap)

    # normalize by query length to avoid bias toward long queries
    score = score / (len(filtered_query) ** 0.5)

    return score


def retrieve(user_input, memory, max_results=2, min_score=1.5):
    """
    Search the narrative for entries relevant to the current input.
    Returns a list of (score, entry_text) tuples.
    Skips the most recent 5 entries (those are already in short-term context).
    """
    query_tokens = tokenize(user_input)
    if not query_tokens:
        return []

    narrative = memory.get("narrative", [])
    consolidated = memory.get("consolidated", [])
    total_entries = len(narrative)

    # build corpus for IDF: all narrative entries + consolidated memories
    corpus = []
    for entry in narrative:
        corpus.append(tokenize(entry.get("content", "")))
    for summary in consolidated:
        corpus.append(tokenize(summary))

    idf = build_idf(corpus)

    # score consolidated memories
    scored = []
    for idx, summary in enumerate(consolidated):
        entry_tokens = tokenize(summary)
        score = tfidf_score(query_tokens, entry_tokens, idf)
        # recency decay: consolidated memories are oldest
        age = total_entries + len(consolidated) - idx
        decay = 1.0 / (1.0 + age * 0.02)
        score *= decay
        if score >= min_score:
            scored.append((score, f"[distant memory] {summary}"))

    # score older narrative entries (skip last 5, short-term)
    older = narrative[:-5] if len(narrative) > 5 else []
    for idx, entry in enumerate(older):
        content = entry.get("content", "")
        entry_tokens = tokenize(content)
        age = total_entries - idx
        decay = 1.0 / (1.0 + age * 0.02)
        score = tfidf_score(query_tokens, entry_tokens, idf)
        score *= decay
        if score >= min_score:
            label = RECALL_LABELS.get(entry.get("type"), "I remember")
            scored.append((score, f"[{label}] {content}"))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:max_results]


def format_retrievals(retrievals):
    """Format retrieved memories for injection into prompts."""
    if not retrievals:
        return ""
    lines = ["Relevant memories surfacing:"]
    for score, text in retrievals:
        if len(text) > 200:
            text = text[:200] + "..."
        lines.append(f"  {text}")
    return "\n".join(lines)
