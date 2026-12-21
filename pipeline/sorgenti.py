"""Legge gli articoli pubblici del blog: elenco dalla sitemap, contenuto dal Markdown di ogni articolo.

Ogni articolo è servito anche come Markdown (<url senza barra finale>.md) con in testa titolo,
descrizione e tag. La sitemap dà l'elenco e la data di ultima modifica: un articolo già in
cache viene riscaricato solo se quella data è cambiata.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

SITE = "https://www.diariodiunanalista.it"
SITEMAP = SITE + "/sitemap-posts.xml"
POSTS_PREFIX = "/posts/"          # i digest della newsletter (/newsletter/...) restano fuori dalla mappa
USER_AGENT = "Mozilla/5.0 (compatible; mappa-articoli)"
TIMEOUT_S = 40
ATTEMPTS = 2
RETRY_PAUSE_S = 3
PAUSE_S = 0.3                     # pausa tra due richieste, per non pesare sul sito
MIN_WORDS = 80                    # sotto questa lunghezza un testo non dice abbastanza per essere posizionato
SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}


@dataclass(frozen=True)
class Article:
    slug: str
    path: str                     # percorso sul sito, es. /posts/nome-articolo/
    lastmod: str
    title: str
    description: str
    tags: tuple[str, ...]
    text: str                     # corpo ripulito, senza codice né immagini


def fetch(url: str) -> str:
    """Scarica una pagina; un errore di rete passeggero merita un secondo tentativo."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                return response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(RETRY_PAUSE_S)
    raise AssertionError("irraggiungibile")


def parse_sitemap(xml: str) -> list[tuple[str, str]]:
    """Restituisce (percorso, ultima modifica) degli articoli sotto POSTS_PREFIX."""
    entries = []
    for node in ET.fromstring(xml).findall("sm:url", SITEMAP_NS):
        loc = node.findtext("sm:loc", default="", namespaces=SITEMAP_NS).strip()
        path = urlparse(loc).path
        if path.startswith(POSTS_PREFIX) and path.strip("/") != POSTS_PREFIX.strip("/"):
            entries.append((path, node.findtext("sm:lastmod", default="", namespaces=SITEMAP_NS).strip()))
    return entries


def parse_markdown(markdown: str) -> tuple[str, str, tuple[str, ...], str]:
    """Separa l'intestazione (titolo, descrizione, tag) dal corpo. Restituisce titolo, descrizione, tag, corpo."""
    lines = markdown.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("# ")), None)
    if start is None:
        raise ValueError("Markdown senza titolo")
    title = lines[start][2:].strip()
    meta: dict[str, str] = {}
    body_start = start + 1
    for i in range(start + 1, len(lines)):
        match = re.match(r"- ([A-Za-z ]+): (.*)$", lines[i])
        if not match:
            body_start = i
            break
        meta[match.group(1).strip().lower()] = match.group(2).strip()
    tags = tuple(tag.strip() for tag in meta.get("tags", "").split(",") if tag.strip())
    return title, meta.get("description", ""), tags, "\n".join(lines[body_start:])


def clean(markdown_body: str) -> str:
    """Toglie ciò che non è prosa: blocchi di codice, immagini, URL dei link, segni di formattazione."""
    text = re.sub(r"```.*?```", " ", markdown_body, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>|[#*_`>|]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def read_cached(path: Path) -> Article | None:
    """L'articolo salvato in cache, o None se manca o è illeggibile (verrà riscaricato)."""
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        return Article(**{**stored, "tags": tuple(stored["tags"])})
    except (OSError, ValueError, TypeError, KeyError):
        return None


def load_article(path: str, lastmod: str, cache_dir: Path) -> Article:
    """Articolo dalla cache se la data di modifica coincide, altrimenti scaricato e salvato.

    Se lo scaricamento fallisce ma c'è una copia in cache, si usa quella: meglio un testo
    vecchio di un giorno che un articolo sparito dalla mappa.
    """
    slug = path.strip("/").split("/")[-1]
    cached = cache_dir / (slug + ".json")
    stored = read_cached(cached)
    if stored and stored.lastmod == lastmod:
        return stored
    try:
        title, description, tags, body = parse_markdown(fetch(SITE + path.rstrip("/") + ".md"))
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        if stored is None:
            raise
        print(f"ATTENZIONE: {path} non aggiornato ({error}): uso la copia in cache")
        return stored
    time.sleep(PAUSE_S)
    article = Article(slug=slug, path=path, lastmod=lastmod, title=title, description=description, tags=tags, text=clean(body))
    cached.write_text(json.dumps(asdict(article), ensure_ascii=False), encoding="utf-8")
    return article


def load_articles(cache_dir: Path) -> list[Article]:
    """Tutti gli articoli pubblici abbastanza lunghi. Un articolo che non si riesce a leggere viene saltato e segnalato."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    articles = []
    for path, lastmod in parse_sitemap(fetch(SITEMAP)):
        try:
            article = load_article(path, lastmod, cache_dir)
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            print(f"ATTENZIONE: salto {path}: {error}")
            continue
        if len(article.text.split()) > MIN_WORDS:
            articles.append(article)
    return articles
