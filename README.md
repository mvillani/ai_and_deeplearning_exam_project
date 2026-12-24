# ai_and_deeplearning_exam_project
Exam Project for Artificial Intelligence and Deep Learning course (https://datasciencepa.uniroma2.it/public/datasciencepa/files/Syllabus_Deep_Learning_23-24.pdf),  Prof. Roberto Basili Tor Vergata University Rome -  preliminary work for master thesis

# Fanpage URL Recovery Crawler

Script Python per recuperare gli URL mancanti di articoli di `fanpage.it` a partire da un file CSV di checkpoint, interrogando DuckDuckGo tramite snippet deterministici estratti dal testo dell'articolo.

## Caratteristiche principali

- **Elaborazione selettiva:** riprova esclusivamente le righe in cui il campo `url` è vuoto.
- **Salvataggio sicuro (atomico):** aggiorna il checkpoint dopo ogni singola riga tramite file temporaneo, evitando corruzioni in caso di interruzione.
- **Resume automatico:** se il file di output esiste già, riprende esattamente dal punto in cui si era interrotto.
- **Integrità dell'input:** il file CSV originale non viene mai sovrascritto (a meno che non venga indicato lo stesso percorso in `--output`).

## Requisiti e Installazione

Assicurati di avere **Python 3.10+** installato, quindi installa le librerie necessarie:

```bash
pip install pandas ddgs

# Fanpage Classification Dataset Pipeline

Pipeline riproducibile in Python per arricchire un checkpoint di articoli di `fanpage.it` recuperando gli URL mancanti e generare dataset di classificazione stratificati (`train`, `dev`, `test`) con split congelati persistenti.

## Struttura della Pipeline

1. **`retry_crawler.py`** — Recupera gli URL mancanti interrogando DuckDuckGo tramite snippet deterministici estratti dal testo dell'articolo ed estrae la categoria dall'URL (`url_category`).
2. **`prepare_splits.py`** — Pulisce e deduplica il checkpoint, rileva eventuali conflitti di etichettatura e crea gli split stratificati congelando gli ID (`dataset_index`) di `dev` e `test` in un file JSON persistente.

---

## Requisiti e Installazione

Assicurati di avere **Python 3.10+** installato, quindi installa tutte le dipendenze necessarie:

```bash
pip install pandas ddgs scikit-learn
