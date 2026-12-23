# ai_and_deeplearning_exam_project
Exam Project for Artificial Intelligence and Deep Learning course ,  Prof. Roberto Basili Tor Vergata University Rome -  preliminary work for master thesis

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
