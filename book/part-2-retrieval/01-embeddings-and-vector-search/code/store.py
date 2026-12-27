"""What a vector store adds to a matrix: a small one, written out.

search.py keeps the vectors in memory and rebuilds everything on each run.
A store has four more jobs, and each is a few lines here:

  remember    save the vectors with their text and where they came from
  refuse      remember which model made the vectors, and reject any other
  keep up     when pages change, embed only the chunks that changed, and
              remove the chunks that no longer exist
  filter      search only part of the collection

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/store.py
"""

import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

import embed as embedding
from chunking import by_heading
from handbook import Page, load_pages


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Store:
    def __init__(self, model: str = embedding.MODEL):
        self.model = model
        self.rows: dict[str, dict] = {}          # "page#start" -> its record, with the fingerprint of its text
        self.vectors: dict[str, np.ndarray] = {} # fingerprint -> vector, so identical text is embedded once

    # keep up
    def sync(self, pages: list[Page]) -> tuple[int, int, int]:
        """Make the store match the pages. Returns how many chunks were embedded, kept, removed.

        Rows are keyed by where the chunk is, so the same text on two pages is two rows.
        Vectors are keyed by the text's fingerprint, so that text is embedded only once.
        """
        wanted = {}
        for page in pages:
            for chunk in by_heading(page):
                text = chunk.to_embed(with_heading=True)
                wanted[f"{chunk.page}#{chunk.start}"] = {"page": chunk.page, "heading": chunk.heading,
                                                         "text": text, "fingerprint": fingerprint(text)}
        old = {(key, row["fingerprint"]) for key, row in self.rows.items()}
        now = {(key, row["fingerprint"]) for key, row in wanted.items()}
        texts = {row["fingerprint"]: row["text"] for row in wanted.values()}
        new = [f for f in texts if f not in self.vectors]
        if new:
            vectors = embedding.embed([texts[f] for f in new], use_cache=False)
            self.vectors.update(zip(new, vectors))
        for f in set(self.vectors) - set(texts):
            del self.vectors[f]
        self.rows = wanted
        return len(now - old), len(now & old), len(old - now)

    # filter, then search
    def search(self, question: str, k: int = 5, where=lambda row: True,
               model: str = embedding.MODEL) -> list[tuple[float, dict]]:
        if model != self.model:
            raise ValueError(f"these vectors were made by {self.model}, and the question by {model}")
        keys = [key for key, row in self.rows.items() if where(row)]
        if not keys:
            return []
        scores = np.stack([self.vectors[self.rows[key]["fingerprint"]] for key in keys]) @ embedding.embed([question], name=model)[0]
        return [(float(scores[i]), self.rows[keys[i]]) for i in np.argsort(scores)[::-1][:k]]

    # remember
    def save(self, folder: Path) -> None:
        keys = list(self.vectors)
        if not keys:
            raise ValueError("the store is empty: sync some pages before saving")
        np.save(folder / "vectors.npy", np.stack([self.vectors[key] for key in keys]))
        (folder / "rows.json").write_text(json.dumps({"model": self.model, "keys": keys, "rows": self.rows}))

    @classmethod
    def load(cls, folder: Path) -> "Store":
        saved = json.loads((folder / "rows.json").read_text())
        store = cls(saved["model"])
        store.rows = saved["rows"]
        vectors = np.load(folder / "vectors.npy")
        if len(vectors) != len(saved["keys"]):
            raise ValueError(f"{len(vectors)} vectors on disk for {len(saved['keys'])} keys: the files do not match")
        store.vectors = dict(zip(saved["keys"], vectors))
        return store


def show(results) -> None:
    for score, row in results:
        print(f"  {score:.2f}  {row['page']}")


if __name__ == "__main__":
    pages = [page for page in load_pages() if page.path.startswith("license-and-renewals/")]
    store = Store()
    print("first sync (embedded, kept, removed):", store.sync(pages))

    with tempfile.TemporaryDirectory() as folder:
        store.save(Path(folder))
        size = sum(file.stat().st_size for file in Path(folder).iterdir()) / 1_000_000
        store = Store.load(Path(folder))
    print(f"saved and loaded: {len(store.rows):,} chunks, {size:.1f} MB on disk")

    question = "A customer wants their license sent to a different email address. What can we change?"
    print(f"\n{question}")
    show(store.search(question, k=3))

    # One page is edited: a sentence is added at the end.
    target = "license-and-renewals/workflows/self-managed/sending_license_to_different_email.md"
    edited = [replace(p, text=p.text + "\n\nAlways confirm the new address by phone.") if p.path == target else p
              for p in pages]
    print("\nafter editing one page:", store.sync(edited))

    # That page is deleted from the handbook.
    print("after deleting that page:", store.sync([p for p in edited if p.path != target]))
    print(f"\n{question}")
    show(store.search(question, k=3))

    print("\nthe same question, searching only pages about SaaS:")
    show(store.search(question, k=3, where=lambda row: "/saas/" in row["page"]))

    print("\nthe same store, after someone switches the embedding model:")
    try:
        store.search(question, model="sentence-transformers/all-MiniLM-L6-v2")
    except ValueError as error:
        print(f"  refused: {error}")
