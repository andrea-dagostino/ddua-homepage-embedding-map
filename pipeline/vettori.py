"""Dai testi ai numeri della mappa: embedding, vicini, posizioni in 3 dimensioni, gruppi per tag."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from .sorgenti import Article

MODEL = "intfloat/multilingual-e5-large"
PREFIX = "passage: "        # i modelli E5 vogliono questo prefisso davanti a ogni testo
CHUNK_WORDS = 180           # il modello legge un numero limitato di parole alla volta
SEED = 7
NEIGHBOURS = 10
MIN_TAG_POSTS = 2           # i tag con meno articoli finiscono in OTHER_TAG
OTHER_TAG = "Altri tag"


def chunks(text: str) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)] or [text]


def embedding_text(article: Article) -> str:
    return f"{article.title}. {article.description}. {article.text}"


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def center(vectors: np.ndarray) -> np.ndarray:
    """Toglie la media di tutti gli articoli e riporta ogni vettore a lunghezza 1.

    Senza, ogni articolo somiglia molto a ogni altro (parlano tutti di dati, in italiano)
    e le differenze tra argomenti si vedono poco.
    """
    unit = normalize(vectors)
    return normalize(unit - unit.mean(axis=0))


def embed(articles: list[Article], cache_dir: Path) -> np.ndarray:
    """Un vettore per articolo: media degli embedding dei suoi blocchi di testo.

    Ogni vettore è salvato con l'impronta del testo: si ricalcolano solo gli articoli nuovi o modificati.
    """
    store = cache_dir / MODEL.split("/")[-1]
    store.mkdir(parents=True, exist_ok=True)
    model = None
    vectors = []
    used = set()
    for article in articles:
        text = embedding_text(article)
        cached = store / f"{article.slug}-{hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]}.npy"
        if not cached.exists():
            if model is None:
                from fastembed import TextEmbedding  # import pesante: solo se c'è qualcosa da calcolare
                model = TextEmbedding(MODEL)
            np.save(cached, np.mean(list(model.embed([PREFIX + part for part in chunks(text)])), axis=0))
        vectors.append(np.load(cached))
        used.add(cached)
    for stale in set(store.glob("*.npy")) - used:   # vettori di testi modificati o di articoli rimossi
        stale.unlink()
    return center(np.array(vectors))


def nearest(vectors: np.ndarray, count: int = NEIGHBOURS) -> tuple[np.ndarray, np.ndarray]:
    """Per ogni articolo gli indici dei più simili e la loro similarità coseno, dal più simile."""
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -np.inf)
    count = min(count, len(vectors) - 1)
    order = np.argsort(-similarity, axis=1)[:, :count]
    return order, np.take_along_axis(similarity, order, axis=1)


def project(vectors: np.ndarray) -> np.ndarray:
    """UMAP in 3 dimensioni, centrato e scalato dentro la sfera di raggio 1."""
    import umap  # import pesante

    xyz = umap.UMAP(n_components=3, n_neighbors=8, min_dist=0.35, metric="cosine", random_state=SEED).fit_transform(vectors)
    xyz = xyz - xyz.mean(axis=0)
    return xyz / np.linalg.norm(xyz, axis=1).max()


def tag_groups(articles: list[Article]) -> tuple[list[dict], list[int]]:
    """Gruppo di ogni articolo = il suo tag principale; i tag rari confluiscono in OTHER_TAG, che resta ultimo."""
    primary = [article.tags[0] if article.tags else OTHER_TAG for article in articles]
    counts = Counter(primary)
    primary = [tag if counts[tag] >= MIN_TAG_POSTS else OTHER_TAG for tag in primary]
    counts = Counter(primary)
    names = [name for name, _ in counts.most_common() if name != OTHER_TAG] + ([OTHER_TAG] if OTHER_TAG in counts else [])
    topics = [{"id": i, "name": name, "n": counts[name]} for i, name in enumerate(names)]
    return topics, [names.index(tag) for tag in primary]
