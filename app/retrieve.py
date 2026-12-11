"""Finding the chunks that best match a question.

We use TF-IDF, a classic method from information retrieval:
- each chunk becomes a vector with one entry per word,
- a word counts more if it is frequent in that chunk (TF)
  but rare across all chunks (IDF), so "the" counts for ~nothing,
- the question becomes a vector the same way, and we rank chunks by
  cosine similarity: cos(theta) = (q . d) / (|q| |d|).

It needs no extra API or GPU, and every score can be explained.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .ingest import Chunk


class NotesIndex:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._rebuild()

    def remove_document(self, doc_name: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.doc_name != doc_name]
        self._rebuild()
        return before - len(self.chunks)

    def documents(self) -> dict[str, int]:
        """Map of document name -> number of chunks."""
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.doc_name] = counts.get(c.doc_name, 0) + 1
        return counts

    def _rebuild(self) -> None:
        # Rebuilding everything on each upload is simple and fast enough
        # for a few hundred pages. A bigger app would update incrementally.
        if not self.chunks:
            self._vectorizer, self._matrix = None, None
            return
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(c.text for c in self.chunks)

    def search(self, query: str, k: int = 4, min_score: float = 0.05) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, score) pairs, best first, ignoring weak matches."""
        if self._vectorizer is None or not query.strip():
            return []
        q = self._vectorizer.transform([query])
        # TF-IDF vectors are already length-normalised, so a dot product = cosine similarity.
        scores = linear_kernel(q, self._matrix).ravel()
        best = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] >= min_score]
