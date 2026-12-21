import json

import numpy as np
import pytest

from pipeline import costruisci, sorgenti, vettori
from pipeline.sorgenti import Article

SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">
<url><loc>https://www.diariodiunanalista.it/posts/primo/</loc><lastmod>2026-12-21T08:59:59.000Z</lastmod>
<image:image><image:loc>https://example.com/a.png</image:loc></image:image></url>
<url><loc>https://www.diariodiunanalista.it/newsletter/digest-57/</loc><lastmod>2026-12-01T00:00:00.000Z</lastmod></url>
<url><loc>https://www.diariodiunanalista.it/posts/secondo/</loc></url>
</urlset>"""

MARKDOWN = """> ## Content Index
> Fetch the complete content index at: https://www.diariodiunanalista.it/llms.txt

# Agente locale con Ollama: tool calling in Python
- URL: https://www.diariodiunanalista.it/posts/ollama-tool-calling-python/
- Published: 2026-12-14T17:11:30.000Z
- Description: Un modello locale chiama funzioni Python.
- Tags: LLMs, Python

Primo paragrafo con un [link](https://example.com/pagina).

```python
print("codice da togliere")
```

![figura](https://example.com/img.png)
"""


def article(slug: str, tags: tuple[str, ...] = (), text: str = "testo") -> Article:
    return Article(slug=slug, path=f"/posts/{slug}/", lastmod="", title=slug, description="", tags=tags, text=text)


def test_sitemap_keeps_only_posts_with_their_lastmod():
    assert sorgenti.parse_sitemap(SITEMAP) == [("/posts/primo/", "2026-12-21T08:59:59.000Z"), ("/posts/secondo/", "")]


def test_markdown_header_is_split_from_body():
    title, description, tags, body = sorgenti.parse_markdown(MARKDOWN)

    assert title == "Agente locale con Ollama: tool calling in Python"
    assert description == "Un modello locale chiama funzioni Python."
    assert tags == ("LLMs", "Python")
    assert "Content Index" not in body and "Published" not in body


def test_markdown_without_title_is_rejected():
    with pytest.raises(ValueError):
        sorgenti.parse_markdown("solo testo, nessun titolo")


def test_clean_drops_code_images_and_link_urls_but_keeps_link_text():
    text = sorgenti.clean(sorgenti.parse_markdown(MARKDOWN)[3])

    assert text == "Primo paragrafo con un link."


def test_cached_article_is_reused_when_lastmod_matches(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sorgenti, "fetch", lambda url: calls.append(url) or MARKDOWN)
    monkeypatch.setattr(sorgenti, "PAUSE_S", 0)

    first = sorgenti.load_article("/posts/ollama/", "2026-12-20", tmp_path)
    again = sorgenti.load_article("/posts/ollama/", "2026-12-20", tmp_path)
    changed = sorgenti.load_article("/posts/ollama/", "2026-12-21", tmp_path)

    assert first == again and first.tags == ("LLMs", "Python")
    assert calls == ["https://www.diariodiunanalista.it/posts/ollama.md"] * 2
    assert changed.lastmod == "2026-12-21"


def test_unreadable_article_is_skipped(tmp_path, monkeypatch):
    long_body = MARKDOWN + " parola" * 200

    def fake_fetch(url: str) -> str:
        if url.endswith("sitemap-posts.xml"):
            return SITEMAP
        if "secondo" in url:
            raise TimeoutError("rete lenta")
        return long_body

    monkeypatch.setattr(sorgenti, "fetch", fake_fetch)
    monkeypatch.setattr(sorgenti, "PAUSE_S", 0)

    assert [a.slug for a in sorgenti.load_articles(tmp_path)] == ["primo"]


def test_chunks_split_long_text_and_keep_short_text_whole():
    words = " ".join(str(i) for i in range(vettori.CHUNK_WORDS * 2 + 5))

    assert [len(part.split()) for part in vettori.chunks(words)] == [vettori.CHUNK_WORDS, vettori.CHUNK_WORDS, 5]
    assert vettori.chunks("") == [""]


def test_center_removes_the_shared_direction():
    shared = np.array([10.0, 0.0, 0.0])
    vectors = np.array([shared + [0, 1, 0], shared + [0, -1, 0], shared + [0, 0, 1], shared + [0, 0, -1]])

    centered = vettori.center(vectors)

    assert np.allclose(np.linalg.norm(centered, axis=1), 1)
    assert np.allclose(centered[0], -centered[1]) and abs(centered[0] @ centered[2]) < 1e-9


def test_nearest_orders_by_similarity_and_excludes_self():
    vectors = vettori.normalize(np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]))

    order, similarity = vettori.nearest(vectors, count=2)

    assert order[0].tolist() == [1, 2] and order[2].tolist() == [1, 0]
    assert similarity[0, 0] > similarity[0, 1]


def test_rare_tags_are_folded_into_other_which_comes_last():
    articles = [article("a", ("ML",)), article("b", ("ML", "Python")), article("c", ("Recensioni",)), article("d")]

    topics, labels = vettori.tag_groups(articles)

    assert [(t["name"], t["n"]) for t in topics] == [("ML", 2), (vettori.OTHER_TAG, 2)]
    assert labels == [0, 0, 1, 1]


def test_build_output_has_one_entry_per_article_with_neighbours():
    articles = [article(s, ("ML",)) for s in "abcd"]
    vectors = vettori.normalize(np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]))
    xyz = np.zeros((4, 3))

    data = costruisci.build(articles, vectors, xyz)

    assert [p["u"] for p in data["posts"]] == ["/posts/a/", "/posts/b/", "/posts/c/", "/posts/d/"]
    assert data["posts"][0]["n"][0] == 1 and len(data["posts"][0]["s"]) == 3
    assert data["dims"] == 2 and json.dumps(data)


def test_check_refuses_too_few_articles_or_a_sharp_drop():
    published = {"posts": [{}] * 100}

    with pytest.raises(SystemExit):
        costruisci.check(costruisci.MIN_ARTICLES - 1, {})
    with pytest.raises(SystemExit):
        costruisci.check(70, published)
    costruisci.check(95, published)


def test_fingerprint_changes_only_when_content_changes():
    articles = [article("a", ("ML",)), article("b")]

    same = costruisci.fingerprint([article("a", ("ML",)), article("b")])
    edited = costruisci.fingerprint([article("a", ("ML",)), article("b", text="testo nuovo")])

    assert costruisci.fingerprint(articles) == same != edited


def test_read_json_returns_empty_for_missing_or_broken_file(tmp_path):
    broken = tmp_path / "rotto.json"
    broken.write_text("<html>404</html>", encoding="utf-8")

    assert costruisci.read_json(tmp_path / "assente.json") == {}
    assert costruisci.read_json(broken) == {}


def long_article(slug: str) -> Article:
    return article(slug, ("ML",), text=f"{slug} " * 100)


def test_main_writes_the_map_then_skips_when_nothing_changed(tmp_path, monkeypatch, capsys):
    articles = [long_article(f"articolo-{i}") for i in range(costruisci.MIN_ARTICLES)]
    rng = np.random.default_rng(0)
    monkeypatch.setattr(sorgenti, "load_articles", lambda cache: articles)
    monkeypatch.setattr(vettori, "embed", lambda items, cache: vettori.center(rng.normal(size=(len(items), 8))))
    monkeypatch.setattr(vettori, "project", lambda vectors: vectors[:, :3])
    out = tmp_path / "public" / "mappa.json"

    costruisci.main(["--cache", str(tmp_path), "--out", str(out)])
    first = out.read_text(encoding="utf-8")
    costruisci.main(["--cache", str(tmp_path), "--out", str(out)])

    assert len(json.loads(first)["posts"]) == costruisci.MIN_ARTICLES
    assert out.read_text(encoding="utf-8") == first
    assert "niente da pubblicare" in capsys.readouterr().out


def test_embed_reuses_cached_vectors_and_recomputes_changed_text(tmp_path, monkeypatch):
    calls = []

    class FakeModel:
        def __init__(self, name):
            pass

        def embed(self, parts):
            calls.append(parts)
            return [np.array([float(len(part)), 1.0, 0.0]) for part in parts]

    import fastembed
    monkeypatch.setattr(fastembed, "TextEmbedding", FakeModel)
    articles = [article("a", text="uno"), article("b", text="due parole"), article("c", text="tre parole qui")]

    first = vettori.embed(articles, tmp_path)
    again = vettori.embed(articles, tmp_path)
    vettori.embed([article("a", text="uno cambiato")] + articles[1:], tmp_path)

    assert np.allclose(first, again) and first.shape == (3, 3)
    assert len(list((tmp_path / vettori.MODEL.split("/")[-1]).glob("*.npy"))) == 3
    assert len(calls) == 4 and calls[0][0].startswith(vettori.PREFIX)


def test_failed_refresh_falls_back_to_cached_copy_and_broken_cache_is_refetched(tmp_path, monkeypatch):
    monkeypatch.setattr(sorgenti, "PAUSE_S", 0)
    monkeypatch.setattr(sorgenti, "fetch", lambda url: MARKDOWN)
    first = sorgenti.load_article("/posts/ollama/", "2026-12-20", tmp_path)

    def failing(url: str) -> str:
        raise TimeoutError("rete lenta")

    monkeypatch.setattr(sorgenti, "fetch", failing)
    stale = sorgenti.load_article("/posts/ollama/", "2026-12-21", tmp_path)
    (tmp_path / "ollama.json").write_text("{rotto", encoding="utf-8")

    assert stale == first
    with pytest.raises(TimeoutError):
        sorgenti.load_article("/posts/ollama/", "2026-12-20", tmp_path)


def test_fetch_retries_once_after_a_network_error(monkeypatch):
    attempts = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"ok"

    def fake_urlopen(request, timeout):
        attempts.append(request.full_url)
        if len(attempts) == 1:
            raise TimeoutError("primo tentativo")
        return Response()

    monkeypatch.setattr(sorgenti.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(sorgenti, "RETRY_PAUSE_S", 0)

    assert sorgenti.fetch("https://example.com/a") == "ok" and len(attempts) == 2


def test_fingerprint_changes_when_pipeline_code_changes(monkeypatch):
    articles = [article("a")]
    before = costruisci.fingerprint(articles)
    monkeypatch.setattr(costruisci, "code_version", lambda: "altra versione")

    assert costruisci.fingerprint(articles) != before
