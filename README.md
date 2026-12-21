# Mappa degli articoli

Costruisce il file `mappa.json` che il tema del blog legge per disegnare la mappa 3D degli articoli e i "vicini" nella ricerca.

- **Cosa fa**: legge la sitemap del blog, scarica il testo di ogni articolo, calcola un vettore per articolo (`intfloat/multilingual-e5-large`), i dieci articoli più simili e la posizione in 3 dimensioni (UMAP).
- **Quando**: ogni giorno alle 04:15 UTC (`.github/workflows/mappa.yml`). Se nessun articolo è nuovo o modificato non pubblica nulla e resta online il file precedente.
- **Dove finisce**: GitHub Pages di questo repo, `https://<utente>.github.io/<repo>/mappa.json`. Lo stesso indirizzo va scritto in `default.hbs` del tema (`data-mappa-url`).

## Prima pubblicazione

1. Il repo deve essere pubblico (oppure serve un piano GitHub che permetta Pages sui repo privati).
2. Settings → Pages → Source: **GitHub Actions**.
3. Actions → "Mappa degli articoli" → Run workflow. Il primo giro scarica il modello (2,2 GB) e calcola tutti gli articoli; i successivi ricalcolano solo quelli cambiati.

GitHub sospende i workflow programmati dopo 60 giorni senza attività nel repo e avvisa per email: basta riattivarlo dalla pagina Actions.

## In locale

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m pipeline.costruisci --cache .cache --out public/mappa.json
```
