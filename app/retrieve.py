"""Finding the chunks that best match a question.

We use TF-IDF, a classic method from information retrieval:
- each chunk becomes a vector with one entry per word,
- a word counts more if it is frequent in that chunk (TF)
  but rare across all chunks (IDF), so "the" counts for ~nothing,
- the question becomes a vector the same way, and we rank chunks by
  cosine similarity: cos(theta) = (q . d) / (|q| |d|).

It needs no extra API or GPU, and every score can be explained.
Each class gets its own index, so classes never mix.

Memory: instead of storing a dictionary of every word and word pair in a
textbook, each word is hashed to one of 2^18 slots (HashingVectorizer). The
index then uses a fixed, small amount of memory however big the textbook is.
"""

from typing import Callable

from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.metrics.pairwise import linear_kernel

from .ingest import Chunk


class ClassIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._hasher = HashingVectorizer(stop_words="english", ngram_range=(1, 2), n_features=2**18,
                                         alternate_sign=False, norm=None)
        self._tfidf = None
        self._matrix = None
        if chunks:
            self._tfidf = TfidfTransformer(sublinear_tf=True)
            self._matrix = self._tfidf.fit_transform(self._hasher.transform(c.text for c in chunks))

    def search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.05,
        where: Callable[[Chunk], bool] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, score) pairs, best first.

        `where` limits the search, e.g. to textbook exercises or chosen lectures.
        """
        if self._tfidf is None or not query.strip():
            return []
        q = self._tfidf.transform(self._hasher.transform([query]))
        # TF-IDF vectors are already length-normalised, so a dot product = cosine similarity.
        scores = linear_kernel(q, self._matrix).ravel()
        results = []
        for i in scores.argsort()[::-1]:
            if scores[i] < min_score or len(results) == k:
                break
            if where is None or where(self.chunks[i]):
                results.append((self.chunks[i], float(scores[i])))
        return results
