#!/usr/bin/env python3
"""Prepare a Fanpage classification benchmark with persistent frozen dev/test IDs.

First run:
  * clean/filter/deduplicate the checkpoint
  * create stratified TEST=2000 and DEV=1000 splits (defaults)
  * freeze their dataset_index values in JSON files
  * assign every other eligible example to TRAIN

Later runs:
  * load the frozen TEST/DEV IDs
  * require every frozen ID to still be present and eligible
  * keep exactly the same TEST and DEV examples
  * assign every other eligible/new example to TRAIN

The label source is url_category only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

try:
    from sklearn.model_selection import train_test_split
except ImportError as exc:
    raise SystemExit("scikit-learn is required. Install with: pip install scikit-learn") from exc

MAIN_CATEGORIES = [
    "attualita", "politica", "sport", "design", "diritto", "esteri",
    "scienze", "music", "tech", "cinema", "donna", "cultura", "travel",
    "gossip", "spettacolo", "stile-e-trend", "innovazione", "economia",
]
DEFAULT_TEST_SIZE = 2000
DEFAULT_DEV_SIZE = 1000
DEFAULT_SEED = 42
REQUIRED_COLUMNS = {"dataset_index", "source", "target", "url", "url_category"}


def parse_args():
    p = argparse.ArgumentParser(description="Create/update frozen Fanpage train/dev/test splits.")
    p.add_argument("--input", required=True, help="Input checkpoint CSV")
    p.add_argument("--output-dir", default="fanpage_classification", help="Output directory")
    p.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    p.add_argument("--dev-size", type=int, default=DEFAULT_DEV_SIZE)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--freeze-file",
        default=None,
        help="Frozen split JSON. Default: <output-dir>/frozen_split.json",
    )
    p.add_argument(
        "--reset-frozen-split",
        action="store_true",
        help="DANGEROUS: discard an existing frozen split and create a new one.",
    )
    return p.parse_args()


def clean_text(v):
    if pd.isna(v):
        return ""
    return str(v).strip()


def safe_int(v):
    try:
        return int(v)
    except Exception as exc:
        raise ValueError(f"Invalid dataset_index value: {v!r}") from exc


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"Salvato: {path} ({len(df):,} righe)")


def print_distribution(df, name):
    print("\n" + "=" * 80)
    print(f"DISTRIBUZIONE CATEGORIE - {name}")
    print("=" * 80)
    counts = df["category"].value_counts().rename_axis("category").reset_index(name="count")
    counts["pct"] = (100 * counts["count"] / len(df)).round(2)
    print(counts.to_string(index=False))


def clean_checkpoint(input_path, frozen_test_ids=None, frozen_dev_ids=None, conflict_report_path=None):
    frozen_test_ids = set(frozen_test_ids or [])
    frozen_dev_ids = set(frozen_dev_ids or [])
    frozen_ids = frozen_test_ids | frozen_dev_ids
    df = pd.read_csv(input_path)
    print(f"Record letti: {len(df):,}")
    print(f"Colonne: {list(df.columns)}")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise SystemExit("Missing required columns: " + ", ".join(sorted(missing)))

    initial_len = len(df)
    for col in ["source", "target", "url", "url_category"]:
        df[col] = df[col].map(clean_text)

    df = df[(df.source.str.len() > 0) & (df.url.str.len() > 0) & (df.url_category.str.len() > 0)].copy()
    print(f"Con source/url/url_category non vuoti: {len(df):,}")
    df = df[df["url_category"].isin(MAIN_CATEGORIES)].copy()
    print(f"Dopo filtro main categories: {len(df):,}")
    df["dataset_index"] = df["dataset_index"].map(safe_int)
    df["category"] = df["url_category"]

    print(f"Duplicati dataset_index: {int(df.duplicated(['dataset_index']).sum())}")
    print(f"Duplicati source:        {int(df.duplicated(['source']).sum())}")
    print(f"Duplicati url:           {int(df.duplicated(['url']).sum())}")

    # Report source conflicts before deduplication: identical source mapped to
    # more than one category is a potential false-match that deserves audit.
    source_counts = df.groupby("source", sort=False).agg(
        n_rows=("dataset_index", "size"),
        n_categories=("category", "nunique"),
        categories=("category", lambda x: "|".join(sorted(set(x)))),
        dataset_indices=("dataset_index", lambda x: "|".join(str(int(v)) for v in x)),
        urls=("url", lambda x: "|".join(dict.fromkeys(str(v) for v in x))),
    ).reset_index()
    conflicts = source_counts[(source_counts.n_rows > 1) & (source_counts.n_categories > 1)].copy()
    if conflict_report_path is not None:
        conflict_report_path = Path(conflict_report_path)
        conflict_report_path.parent.mkdir(parents=True, exist_ok=True)
        conflicts.to_csv(conflict_report_path, index=False, encoding="utf-8")
        print(f"Conflitti source/categoria: {len(conflicts):,}")
        print(f"Report conflitti salvato: {conflict_report_path}")
    elif len(conflicts):
        print(f"Conflitti source/categoria rilevati: {len(conflicts):,}")

    # Freeze-aware deduplication. If a source appears more than once, prefer
    # frozen TEST, then frozen DEV, then ordinary records. This prevents a
    # later duplicate from silently displacing a frozen benchmark example.
    df["_frozen_priority"] = df["dataset_index"].map(
        lambda x: 2 if x in frozen_test_ids else (1 if x in frozen_dev_ids else 0)
    )

    # If two frozen examples share the same source, the benchmark is internally
    # inconsistent and must not be silently changed.
    frozen_source_groups = (
        df[df["dataset_index"].isin(frozen_ids)]
        .groupby("source", sort=False)["dataset_index"]
        .agg(list)
    )
    bad_frozen_groups = [vals for vals in frozen_source_groups if len(vals) > 1]
    if bad_frozen_groups:
        preview = [sorted(int(v) for v in vals) for vals in bad_frozen_groups[:10]]
        raise SystemExit(
            "Frozen DEV/TEST contains duplicate source values; cannot preserve all frozen examples. "
            f"Examples={preview}"
        )

    df = df.sort_values(
        ["_frozen_priority", "dataset_index"],
        ascending=[False, True],
        kind="stable",
    )
    df = df.drop_duplicates(subset=["dataset_index"], keep="first")
    df = df.drop_duplicates(subset=["source"], keep="first")
    df = df.sort_values("dataset_index", kind="stable").drop(columns=["_frozen_priority"])
    print(f"Dopo deduplicazione: {len(df):,}")
    print(f"Record rimossi complessivamente: {initial_len - len(df):,}")
    return df.reset_index(drop=True)


def create_frozen_split(df, test_size, dev_size, seed):
    if len(df) <= test_size + dev_size:
        raise SystemExit(
            f"Not enough eligible examples ({len(df):,}) for test={test_size} + dev={dev_size}; "
            "train must contain at least one example."
        )
    try:
        train_dev, test = train_test_split(
            df, test_size=test_size, random_state=seed, stratify=df["category"]
        )
        train, dev = train_test_split(
            train_dev, test_size=dev_size, random_state=seed, stratify=train_dev["category"]
        )
    except ValueError as exc:
        raise SystemExit(f"Stratified split failed: {exc}") from exc

    frozen = {
        "version": 1,
        "seed": seed,
        "test_size": test_size,
        "dev_size": dev_size,
        "label_source": "url_category",
        "main_categories": MAIN_CATEGORIES,
        "test_dataset_index": sorted(int(x) for x in test["dataset_index"]),
        "dev_dataset_index": sorted(int(x) for x in dev["dataset_index"]),
    }
    return frozen


def validate_frozen_metadata(frozen, args):
    if frozen.get("test_size") != args.test_size or frozen.get("dev_size") != args.dev_size:
        raise SystemExit(
            "Existing frozen split has different requested sizes: "
            f"frozen test/dev={frozen.get('test_size')}/{frozen.get('dev_size')}, "
            f"requested={args.test_size}/{args.dev_size}. "
            "Use the original sizes, a different output/freeze file, or --reset-frozen-split intentionally."
        )
    if frozen.get("seed") != args.seed:
        raise SystemExit(
            f"Existing frozen split uses seed={frozen.get('seed')}, requested seed={args.seed}."
        )
    if frozen.get("main_categories") != MAIN_CATEGORIES:
        raise SystemExit("Existing frozen split was created with a different category taxonomy.")


def apply_frozen_split(df, frozen):
    test_ids = set(int(x) for x in frozen["test_dataset_index"])
    dev_ids = set(int(x) for x in frozen["dev_dataset_index"])
    if test_ids & dev_ids:
        raise SystemExit("Frozen split is invalid: test/dev ID overlap detected.")

    eligible_ids = set(int(x) for x in df["dataset_index"])
    missing_test = sorted(test_ids - eligible_ids)
    missing_dev = sorted(dev_ids - eligible_ids)
    if missing_test or missing_dev:
        msg = ["Frozen benchmark IDs are missing from the current eligible master."]
        if missing_test:
            msg.append(f"Missing TEST IDs: {len(missing_test)}; examples={missing_test[:10]}")
        if missing_dev:
            msg.append(f"Missing DEV IDs: {len(missing_dev)}; examples={missing_dev[:10]}")
        msg.append("The script will NOT silently replace frozen examples.")
        raise SystemExit("\n".join(msg))

    test_df = df[df["dataset_index"].isin(test_ids)].copy()
    dev_df = df[df["dataset_index"].isin(dev_ids)].copy()
    train_df = df[~df["dataset_index"].isin(test_ids | dev_ids)].copy()

    if len(test_df) != len(test_ids) or len(dev_df) != len(dev_ids):
        raise SystemExit("Frozen split cardinality mismatch after selection.")
    return train_df, dev_df, test_df


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = Path(args.freeze_file) if args.freeze_file else output_dir / "frozen_split.json"

    if args.test_size <= 0 or args.dev_size <= 0:
        raise SystemExit("test-size and dev-size must be > 0")
    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    print("=" * 80)
    print("FANPAGE CLASSIFICATION DATASET PREPARATION - FROZEN SPLIT")
    print("=" * 80)
    print(f"Input:        {input_path}")
    print(f"Output dir:   {output_dir}")
    print(f"Frozen split: {freeze_path}")
    print(f"Target split: train=ALL_REMAINING, dev={args.dev_size}, test={args.test_size}")
    print(f"Seed:         {args.seed}")

    print("\n" + "=" * 80)
    print("CARICAMENTO E PULIZIA CHECKPOINT")
    print("=" * 80)

    existing_frozen = None
    if freeze_path.exists() and not args.reset_frozen_split:
        existing_frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
        validate_frozen_metadata(existing_frozen, args)

    frozen_test_ids = existing_frozen["test_dataset_index"] if existing_frozen else []
    frozen_dev_ids = existing_frozen["dev_dataset_index"] if existing_frozen else []
    conflict_report_path = output_dir / "category_conflicts.csv"
    df = clean_checkpoint(
        input_path,
        frozen_test_ids=frozen_test_ids,
        frozen_dev_ids=frozen_dev_ids,
        conflict_report_path=conflict_report_path,
    )

    print("\n" + "=" * 80)
    print("CONTROLLO CLASSI")
    print("=" * 80)
    print(df["category"].value_counts().sort_index().to_string())

    if existing_frozen is not None:
        frozen = existing_frozen
        mode = "REUSE_EXISTING_FROZEN_SPLIT"
        print("\nSplit congelato esistente trovato: viene riutilizzato senza modifiche.")
    else:
        if freeze_path.exists() and args.reset_frozen_split:
            print("\nATTENZIONE: --reset-frozen-split richiesto; lo split precedente verra sostituito.")
        frozen = create_frozen_split(df, args.test_size, args.dev_size, args.seed)
        freeze_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        mode = "CREATE_NEW_FROZEN_SPLIT"
        print(f"\nNuovo split congelato creato e salvato: {freeze_path}")

    train_df, dev_df, test_df = apply_frozen_split(df, frozen)
    for x in (train_df, dev_df, test_df):
        x.sort_values("dataset_index", kind="stable", inplace=True)
        x.reset_index(drop=True, inplace=True)
    master_df = df.sort_values("dataset_index", kind="stable").reset_index(drop=True)

    print("\n" + "=" * 80)
    print("SPLIT CONGELATO")
    print("=" * 80)
    print(f"Mode:  {mode}")
    print(f"TRAIN: {len(train_df):,}")
    print(f"DEV:   {len(dev_df):,}")
    print(f"TEST:  {len(test_df):,}")
    print("DEV e TEST sono identificati persistentemente da dataset_index.")
    print("Ogni nuovo esempio eleggibile non congelato confluisce automaticamente nel TRAIN.")

    train_ids = set(train_df.dataset_index)
    dev_ids = set(dev_df.dataset_index)
    test_ids = set(test_df.dataset_index)
    if train_ids & dev_ids or train_ids & test_ids or dev_ids & test_ids:
        raise SystemExit("Split leakage detected.")
    print("Nessuna sovrapposizione train/dev/test rilevata.")

    train_name = f"fanpage_train_{len(train_df)}.csv"
    dev_name = f"fanpage_dev_{len(dev_df)}.csv"
    test_name = f"fanpage_test_{len(test_df)}.csv"
    save_csv(master_df, output_dir / "fanpage_main_categories_master.csv")
    save_csv(train_df, output_dir / train_name)
    save_csv(dev_df, output_dir / dev_name)
    save_csv(test_df, output_dir / test_name)

    dist_frames = []
    for split_name, split_df in [("train", train_df), ("dev", dev_df), ("test", test_df), ("master", master_df)]:
        c = split_df["category"].value_counts().rename_axis("category").reset_index(name="count")
        c["split"] = split_name
        c["pct"] = (100 * c["count"] / len(split_df)).round(2)
        dist_frames.append(c[["split", "category", "count", "pct"]])
    pd.concat(dist_frames, ignore_index=True).to_csv(output_dir / "category_distribution.csv", index=False, encoding="utf-8")

    print_distribution(train_df, "TRAIN")
    print_distribution(dev_df, "DEV")
    print_distribution(test_df, "TEST")

    (output_dir / "main_categories.txt").write_text("\n".join(MAIN_CATEGORIES) + "\n", encoding="utf-8")
    split_info = {
        "mode": mode,
        "seed": args.seed,
        "test_size": len(test_df),
        "dev_size": len(dev_df),
        "train_size": len(train_df),
        "master_size": len(master_df),
        "main_categories": MAIN_CATEGORIES,
        "input_file": str(input_path),
        "freeze_file": str(freeze_path),
        "train_file": train_name,
        "dev_file": dev_name,
        "test_file": test_name,
        "label_column": "category",
        "label_source": "url_category",
        "frozen_by": "dataset_index",
    }
    (output_dir / "split_info.txt").write_text(json.dumps(split_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 80)
    print("COMPLETATO")
    print("=" * 80)
    print(f"Esempi main-category disponibili: {len(master_df):,}")
    print(f"Train: {len(train_df):,}")
    print(f"Dev:   {len(dev_df):,} (CONGELATO)")
    print(f"Test:  {len(test_df):,} (CONGELATO)")
    print(f"Categorie: {len(MAIN_CATEGORIES)}")
    print(f"Frozen split: {freeze_path.resolve()}")
    print(f"Output: {output_dir.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        sys.exit(130)
