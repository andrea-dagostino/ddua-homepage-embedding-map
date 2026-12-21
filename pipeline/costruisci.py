"""Costruisce il file dati della mappa degli articoli.

Uso: python -m pipeline.costruisci --cache .cache --out public/mappa.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import sorgenti, vettori

MIN_ARTICLES = 20          # sotto questo numero qualcosa è andato storto: meglio non pubblicare
MAX_DROP = 0.2             # calo massimo ammesso rispetto al file già pubblicato


def code_version() -> str:
    """Impronta del codice della pipeline: se cambia il modo di costruire la mappa, la mappa va ripubblicata."""
    sources = sorted(Path(__file__).parent.glob("*.py"))
    return hashlib.sha256(b"".join(source.read_bytes() for source in sources)).hexdigest()


def fingerprint(articles: list[sorgenti.Article]) -> str:
    """Impronta di tutto ciò che entra nella mappa (articoli e codice): se non cambia, il file pubblicato è ancora valido."""
    content = [(a.path, a.title, a.tags, vettori.embedding_text(a)) for a in articles]
    return hashlib.sha256(json.dumps([code_version(), content], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def read_json(path: Path) -> dict:
    """Il file già pubblicato, o un dizionario vuoto se manca o non è leggibile (es. prima pubblicazione)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def build(articles: list[sorgenti.Article], vectors, xyz) -> dict:
    topics, labels = vettori.tag_groups(articles)
    neighbours, similarity = vettori.nearest(vectors)
    return {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fingerprint": fingerprint(articles),
        "model": vettori.MODEL,
        "dims": int(vectors.shape[1]),
        "topics": topics,
        "posts": [
            {"t": a.title, "u": a.path, "x": round(float(x), 4), "y": round(float(y), 4), "z": round(float(z), 4), "c": label,
             "n": [int(i) for i in near], "s": [round(float(v), 2) for v in sims]}
            for a, (x, y, z), label, near, sims in zip(articles, xyz, labels, neighbours, similarity)
        ],
    }


def check(count: int, previous: dict) -> None:
    """Ferma la pubblicazione se gli articoli letti sono troppo pochi: il file già pubblicato resta com'è."""
    if count < MIN_ARTICLES:
        raise SystemExit(f"Solo {count} articoli letti (minimo {MIN_ARTICLES}): non pubblico.")
    before = len(previous.get("posts", []))
    if count < before * (1 - MAX_DROP):
        raise SystemExit(f"Articoli scesi da {before} a {count}: non pubblico.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--out", type=Path, default=Path("public/mappa.json"))
    parser.add_argument("--previous", type=Path, help="file già pubblicato: serve a capire se qualcosa è cambiato")
    args = parser.parse_args(argv)

    articles = sorgenti.load_articles(args.cache / "articoli")
    previous = read_json(args.previous or args.out)
    check(len(articles), previous)
    if previous.get("fingerprint") == fingerprint(articles):
        print("Nessun articolo nuovo o modificato: niente da pubblicare.")
        return
    vectors = vettori.embed(articles, args.cache / "vettori")
    data = build(articles, vectors, vettori.project(vectors))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(articles)} articoli -> {args.out} ({args.out.stat().st_size // 1024} KB)")
    for topic in data["topics"]:
        print(f"  {topic['n']:3d}  {topic['name']}")


if __name__ == "__main__":
    main(sys.argv[1:])
