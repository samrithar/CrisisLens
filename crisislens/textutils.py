"""Tokenisation, sentence splitting and chunking.

Design decisions (report §3.2):
* Lexical tokens: lower-cased, alphanumeric incl. internal '.'/'$' so that "fy2024",
  "q3", "$391.0" and "10-k" survive as exact-match terms. No stemming: financial
  terminology is precise ("income" vs "incomes" rarely matters, but "net sales" vs
  "sales" does, and stemming hurts exact-term queries).
* Stop words removed only for the lexical index (not for embeddings, where
  function words carry meaning for the encoder).
* Chunks are sentence-aligned windows of ~N words with overlap, so that a
  number is never separated from the sentence that names its metric/period.
"""
from __future__ import annotations
import re

STOP = set("""a an the and or of to in on for by with at from as is are was were be been being this that
these those it its we our us they their them he she his her which who whom what when where how than then
there here also not no yes such into over under about between during per vs versus i you your do does did
has have had will would can could may might shall should""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"$]|[a-z]+[A-Z])|\n+")


def tokenize(text: str, remove_stop: bool = True) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    if remove_stop:
        toks = [t for t in toks if t not in STOP]
    return toks


def sentences(text: str) -> list[str]:
    # protect common abbreviations from splitting
    t = re.sub(r"\b(Inc|Corp|Co|Ltd|No|U\.S|vs|approx|e\.g|i\.e|St|Mt|Dr|Gen|Maj|Lt|Col|Jan|Feb|Aug|Sept|Oct|Nov|Dec)\.", lambda m: m.group(0).replace(".", "<DOT>"), text)
    out = []
    for s in _SENT.split(t):
        s = s.replace("<DOT>", ".").strip()
        if len(s) > 2:
            out.append(s)
    return out


def chunk_text(text: str, chunk_words: int = 120, overlap: int = 30) -> list[str]:
    """Greedy sentence packing. Sentences longer than chunk_words are split hard."""
    sents = []
    for s in sentences(text):
        w = s.split()
        if len(w) > chunk_words:
            for i in range(0, len(w), chunk_words):
                sents.append(" ".join(w[i:i + chunk_words]))
        else:
            sents.append(s)
    chunks, cur, cur_len = [], [], 0
    for s in sents:
        n = len(s.split())
        if cur and cur_len + n > chunk_words:
            chunks.append("\n".join(cur))
            # carry over trailing sentences up to `overlap` words
            keep, kl = [], 0
            for prev in reversed(cur):
                pl = len(prev.split())
                if kl + pl > overlap:
                    break
                keep.insert(0, prev); kl += pl
            cur, cur_len = keep, kl
        cur.append(s); cur_len += n
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def normalise_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()
