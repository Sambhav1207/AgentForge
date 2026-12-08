
import re
from pathlib import Path
import tempfile
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader


class DocumentRetriever:
    def __init__(self):
        self.chunks = []
        self.vectorizer = None
        self.matrix = None

    def clear(self):
        self.chunks = []
        self.vectorizer = None
        self.matrix = None

    def add_file(self, uploaded_file):
        name = uploaded_file.name
        suffix = Path(name).suffix.lower()

        if suffix == ".pdf":
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".pdf"
            ) as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_path = tmp.name

            try:
                reader = PdfReader(temp_path)
                text = "\n".join(
                    page.extract_text() or ""
                    for page in reader.pages
                )
            finally:
                os.unlink(temp_path)

        elif suffix in (".txt", ".md"):
            text = uploaded_file.getvalue().decode(
                "utf-8", errors="replace"
            )

        else:
            raise ValueError(
                "Supported formats: PDF, TXT and MD."
            )

        if not text.strip():
            raise ValueError(
                f"No extractable text found in {name}."
            )

        # First split into paragraphs.
        paragraphs = [
            p.strip()
            for p in re.split(r"\n\s*\n", text)
            if p.strip()
        ]

        # If there are no paragraph breaks, split into sentences.
        if len(paragraphs) <= 1:
            sentences = re.split(r"(?<=[.!?])\s+", text.strip())
            paragraphs = []

            current = ""

            for sentence in sentences:
                if len(current) + len(sentence) > 700:
                    if current.strip():
                        paragraphs.append(current.strip())
                    current = sentence
                else:
                    current += " " + sentence

            if current.strip():
                paragraphs.append(current.strip())

        # Split long paragraphs into smaller chunks.
        for paragraph in paragraphs:
            for start in range(0, len(paragraph), 700):
                piece = paragraph[start:start + 700].strip()

                if piece:
                    self.chunks.append({
                        "source": name,
                        "chunk": len(self.chunks) + 1,
                        "text": piece
                    })

        self._fit()

    def _fit(self):
        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            return

        documents = [c["text"] for c in self.chunks]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=12000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.matrix = self.vectorizer.fit_transform(documents)

    def search(self, query, top_k=4):
        if not self.chunks or not query.strip():
            return []

        query_vector = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector, self.matrix
        ).ravel()

        indices = scores.argsort()[::-1][:top_k]

        results = []

        for i in indices:
            if scores[i] > 0:
                results.append({
                    "source": self.chunks[i]["source"],
                    "chunk": self.chunks[i]["chunk"],
                    "score": round(float(scores[i]), 3),
                    "text": self.chunks[i]["text"]
                })

        return results
