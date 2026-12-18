#!/usr/bin/env python3
"""Retry crawler for Fanpage URL recovery.

Reads an existing Fanpage search checkpoint and retries ONLY rows without a URL.
The original checkpoint is never modified unless the user explicitly chooses the
same output path. By default a new checkpoint is written.

Search strategy:
- one DDGS query per eligible row
- short quoted snippet (deterministic)
- site:fanpage.it restriction
- max_results=3
- first Fanpage URL wins
- URL category is extracted from subdomain or first path segment
- no retry inside a single row
- variable pause between rows
- checkpoint saved after every processed row
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from ddgs import DDGS


STOPWORDS = {
    "a", "ad", "al", "alla", "alle", "allo", "ai", "agli", "all",
    "da", "dal", "dalla", "dalle", "dello", "dei", "degli", "delle",
    "di", "e", "ed", "o", "od", "ma", "per", "tra", "fra", "su", "in",
    "con", "che", "del", "della", "dello", "dell", "un", "una", "uno",
    "il", "lo", "la", "i", "gli", "le", "si", "mi", "ti", "ci", "vi",
    "ne", "non", "piu", "più", "come", "anche", "poi", "quindi", "sono",
    "era", "essere", "stato", "dopo", "prima", "nelle", "nella", "nel",
    "sul", "sulla", "sugli", "questo", "questa", "quello", "quella", "perche",
    "perché", "quando", "dove", "oggi", "ieri", "domani", "molto", "solo",
    "tutto", "tutti", "tutte", "tutta", "hanno", "ha", "ha", "aveva", "sono",
}


# Used only to avoid obviously non-article fragments accidentally becoming queries.
BAD_PREFIXES = (
    "var ", "function ", "window.", "document.", "<script", "{", "[",
)


def normalize_text(text: str) -> str:
    """Normalize whitespace and remove obvious HTML/script noise."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_token(token: str) -> str:
    return re.sub(r"[^0-9A-Za-zÀ-ÖØ-öø-ÿ'’-]", "", token)


def build_query(article_text: str, snippet_words: int = 24) -> str:
    """Build one short deterministic quoted query.

    We intentionally do NOT turn the whole article into a bag of words. The
    query is a short phrase preserving the original word order, which proved
    more aligned with normal web search behaviour.
    """
    text = normalize_text(article_text)
    if not text:
        return "site:fanpage.it"

    # Skip a leading script/noise fragment when the source starts with one.
    for marker in BAD_PREFIXES:
        if text.lower().startswith(marker):
            # Try to move to the first alphabetic sentence-like chunk.
            m = re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ][^.!?]{20,}", text)
            if m:
                text = m.group(0).strip()
                break

    raw_words = text.split()

    # Prefer a meaningful early segment, but keep punctuation and word order.
    selected = []
    for w in raw_words:
        cw = clean_token(w)
        if not cw:
            continue
        selected.append(w)
        if len(selected) >= snippet_words:
            break

    snippet = normalize_text(" ".join(selected))

    # Escape quotes so the resulting query remains syntactically safe.
    snippet = snippet.replace('"', " ")
    snippet = re.sub(r"\s+", " ", snippet).strip()

    return f'site:fanpage.it "{snippet}"'


def extract_url_category(url: str) -> str | None:
    """Extract category from Fanpage URL.

    Supports:
      https://donna.fanpage.it/article/... -> donna
      https://www.fanpage.it/politica/...  -> politica
    """
    if not url:
        return None

    try:
        parsed = urlparse(url)
        host = parsed.netloc.lower().split(":")[0]

        parts = host.split(".")
        if len(parts) >= 3 and parts[-2:] == ["fanpage", "it"]:
            subdomain = parts[0]
            if subdomain and subdomain != "www":
                return subdomain

        path = parsed.path.strip("/")
        if path:
            first = path.split("/")[0]
            if first:
                return first
    except Exception:
        return None

    return None


def looks_like_fanpage_url(url: str) -> bool:
    try:
        host = urlparse(url).netloc.lower()
        return host.endswith("fanpage.it")
    except Exception:
        return False


def install_proxy(proxy: str | None) -> None:
    if not proxy:
        return
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[key] = proxy


def search_one(article_text: str, region: str, max_results: int, snippet_words: int) -> tuple[str | None, str, str, int | None]:
    query = build_query(article_text, snippet_words=snippet_words)

    try:
        with DDGS() as ddgs:
            results = list(
                ddgs.text(
                    query,
                    region=region,
                    max_results=max_results,
                )
            )

        for rank, result in enumerate(results, start=1):
            url = (result.get("href") or result.get("url") or "").strip()
            if url and looks_like_fanpage_url(url):
                return url, query, "retry_found", rank

        return None, query, "retry_no_result", None

    except Exception as exc:
        return None, query, f"retry_error:{type(exc).__name__}:{exc}", None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retry Fanpage URL crawler")
    parser.add_argument("--input", required=True, help="Existing checkpoint CSV")
    parser.add_argument("--output", required=True, help="New checkpoint CSV")
    parser.add_argument("--min-delay", type=float, default=2.0, help="Minimum delay between queries")
    parser.add_argument("--max-delay", type=float, default=4.0, help="Maximum delay between queries")
    parser.add_argument("--snippet-words", type=int, default=24, help="Words in the quoted search snippet")
    parser.add_argument("--max-results", type=int, default=3, help="DDGS results to request")
    parser.add_argument("--region", default="it-it", help="DDGS region")
    parser.add_argument("--seed", type=int, default=42, help="Delay RNG seed")
    parser.add_argument("--limit", type=int, default=None, help="Maximum rows to retry in this run")
    parser.add_argument("--proxy", default=None, help="Optional HTTP/HTTPS proxy")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.min_delay < 0 or args.max_delay < args.min_delay:
        print("Errore: intervallo delay non valido.")
        return 2
    if args.snippet_words < 8:
        print("Errore: --snippet-words deve essere >= 8.")
        return 2

    install_proxy(args.proxy)

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("FANPAGE RETRY CRAWLER")
    print("=" * 80)
    print(f"Input checkpoint:   {input_path}")
    print(f"Output checkpoint:  {output_path}")
    print(f"Snippet words:      {args.snippet_words}")
    print(f"DDGS max results:   {args.max_results}")
    print(f"Delay:              {args.min_delay:.1f}-{args.max_delay:.1f}s")
    print(f"Seed:               {args.seed}")
    if args.proxy:
        print(f"Proxy:              {args.proxy}")

    if not input_path.exists():
        print(f"Input file non trovato: {input_path}")
        return 1

    df = pd.read_csv(input_path)
    required = {"dataset_index", "source", "target", "query", "url", "url_category", "rank", "status"}
    missing = sorted(required - set(df.columns))
    if missing:
        print(f"Colonne mancanti: {missing}")
        return 1

    # Never mutate the source dataframe before we know output is healthy.
    work = df.copy()

    missing_url_mask = work["url"].fillna("").astype(str).str.strip().eq("")
    candidates = work.index[missing_url_mask].tolist()

    # Resume from output if it already exists: use its current rows as the state.
    if output_path.exists():
        print("\nOutput checkpoint esistente: resume attivo.")
        prior = pd.read_csv(output_path)
        if len(prior) != len(work) or set(prior["dataset_index"].astype(str)) != set(work["dataset_index"].astype(str)):
            print("Errore: output esistente non corrisponde all'input.")
            return 1
        work = prior.copy()
        missing_url_mask = work["url"].fillna("").astype(str).str.strip().eq("")
        candidates = work.index[missing_url_mask].tolist()

    if args.limit is not None:
        candidates = candidates[: max(0, args.limit)]

    print(f"Record totali checkpoint: {len(work):,}")
    print(f"Record senza URL da riprovare: {missing_url_mask.sum():,}")
    print(f"Record da processare in questa sessione: {len(candidates):,}")

    rng = random.Random(args.seed)
    found = 0
    no_result = 0
    errors = 0

    for pos, idx in enumerate(candidates, start=1):
        row = work.loc[idx]
        dataset_index = row["dataset_index"]
        source = row["source"]

        print("\n" + "-" * 80)
        print(f"[{pos}/{len(candidates)}] dataset_index={dataset_index}")

        url, query, status, rank = search_one(
            source,
            region=args.region,
            max_results=args.max_results,
            snippet_words=args.snippet_words,
        )

        work.at[idx, "query"] = query
        work.at[idx, "status"] = status
        work.at[idx, "rank"] = rank if rank is not None else pd.NA

        if url:
            work.at[idx, "url"] = url
            work.at[idx, "url_category"] = extract_url_category(url) or pd.NA
            found += 1
            print("QUERY:")
            print(query)
            print(f"Status:         {status}")
            print(f"URL:            {url}")
            print(f"URL CATEGORY:   {work.at[idx, 'url_category']}")
            print(f"Rank:           {rank}")
        elif status.startswith("retry_error:"):
            errors += 1
            print("QUERY:")
            print(query)
            print(f"Status:         {status}")
            print("URL:            None")
        else:
            no_result += 1
            print("QUERY:")
            print(query)
            print(f"Status:         {status}")
            print("URL:            None")

        # Atomic-ish checkpoint: write to a temporary file, then replace.
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        work.to_csv(tmp_path, index=False)
        os.replace(tmp_path, output_path)
        print(f"Checkpoint aggiornato: {output_path}")

        if pos < len(candidates):
            delay = rng.uniform(args.min_delay, args.max_delay)
            print(f"Pausa {delay:.1f}s...")
            time.sleep(delay)

    print("\n" + "=" * 80)
    print("RETRY COMPLETATO")
    print("=" * 80)
    print(f"Record totali:                 {len(work):,}")
    print(f"Retry trovati in questa run:   {found:,}")
    print(f"Retry senza risultato:         {no_result:,}")
    print(f"Retry con errore:              {errors:,}")
    print(f"URL presenti nel checkpoint:   {work['url'].fillna('').astype(str).str.strip().ne('').sum():,}")
    print(f"Output:                         {output_path}")

    print("\nNota: i record che avevano già un URL non sono stati interrogati.")
    print("Il checkpoint originale non viene modificato.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
