"""Three retrievers: BM25, TF-IDF, and a hybrid that fuses their rankings."""
import math
from collections import Counter
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer

from .chunking import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def _ranked(chunks, scores, k):
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [Hit(chunks[i], float(scores[i])) for i in order[:k]]


class TfidfRetriever:
    """Cosine similarity over stop-word-filtered TF-IDF vectors (range 0 to 1)."""

    def __init__(self, chunks):
        self.chunks = chunks
        # Character n-grams let "cancel" match "cancelling" without a stemmer.
        self.vectorizer = TfidfVectorizer(
            analyzer=self._features, sublinear_tf=True)
        self._words = TfidfVectorizer(stop_words="english").build_analyzer()
        self.matrix = self.vectorizer.fit_transform(c.searchable for c in chunks)

    def _features(self, text):
        for word in self._words(text):
            padded = f" {word} "
            yield word
            for n in (4, 5):
                for i in range(len(padded) - n + 1):
                    yield padded[i:i + n]

    def search(self, query, k=3):
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        return _ranked(self.chunks, scores, k)


class Bm25Retriever:
    """Okapi BM25, written out so the scoring is easy to follow."""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tokenize = TfidfVectorizer(stop_words="english").build_analyzer()
        self.counts = [Counter(self.tokenize(c.searchable)) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / len(chunks)
        self.doc_freq = Counter(term for c in self.counts for term in c)

    def _score(self, terms, i):
        total = 0.0
        for term in terms:
            tf = self.counts[i][term]
            if not tf:
                continue
            df = self.doc_freq[term]
            idf = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
            norm = 1 - self.b + self.b * self.lengths[i] / self.avg_length
            total += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return total

    def search(self, query, k=3):
        terms = self.tokenize(query)
        return _ranked(self.chunks, [self._score(terms, i) for i in range(len(self.chunks))], k)


class HybridRetriever:
    """Reciprocal rank fusion. Ignores chunks a retriever scored at zero."""

    def __init__(self, chunks, constant=60):
        self.chunks, self.constant = chunks, constant
        self.retrievers = [TfidfRetriever(chunks), Bm25Retriever(chunks)]

    def search(self, query, k=3):
        fused = Counter()
        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(query, len(self.chunks)), 1):
                if hit.score > 0:
                    fused[hit.chunk.id] += 1 / (self.constant + rank)
        return _ranked(self.chunks, [fused[c.id] for c in self.chunks], k)


RETRIEVERS = {"tfidf": TfidfRetriever, "bm25": Bm25Retriever, "hybrid": HybridRetriever}
