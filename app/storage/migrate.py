"""
Bidirectional migration between pickle and SQLite backends.

Safe to re-run: drops and recreates tables (pickle→SQLite) or backs up
existing files before overwriting (SQLite→pickle).

Usage:
    cd app/
    python -m storage.migrate                              # pickle → sqlite
    python -m storage.migrate --direction sqlite-to-pickle # sqlite → pickle
"""

import pickle
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_APP_DIR))

from storage.sqlite_backend import (
    SqliteCorpusStore,
    SqliteClaimStore,
    DEFAULT_DB,
    _CORPUS_SCHEMA,
    _CLAIMS_SCHEMA,
)
from models.claims import Claim


# ------------------------------------------------------------------
# Pickle → SQLite
# ------------------------------------------------------------------

def migrate_pickle_to_sqlite(
    corpus_pkl: str | Path | None = None,
    claims_pkl: str | Path | None = None,
    db_path: str | Path | None = None,
):
    """Import existing pickle data into a SQLite database.

    Args:
        corpus_pkl: Path to coa_manual.pkl (default: app/coa_manual.pkl)
        claims_pkl: Path to claims.pkl (default: app/claims.pkl)
        db_path: Path to the output SQLite DB (default: app/corpus.db)
    """
    if corpus_pkl is None:
        corpus_pkl = _APP_DIR / "coa_manual.pkl"
    if claims_pkl is None:
        claims_pkl = _APP_DIR / "claims.pkl"
    if db_path is None:
        db_path = DEFAULT_DB

    corpus_pkl = Path(corpus_pkl)
    claims_pkl = Path(claims_pkl)
    db_path = Path(db_path)

    print(f"Migration target: {db_path}")
    print()

    # ---- Corpus ----
    if corpus_pkl.exists():
        print(f"Loading corpus from {corpus_pkl} ...")
        with open(corpus_pkl, "rb") as f:
            corpus_data = pickle.load(f)

        if not isinstance(corpus_data, list):
            print(f"  Unexpected format: {type(corpus_data).__name__}. Skipping corpus.")
        else:
            print(f"  Loaded {len(corpus_data)} utterances.")
            store = SqliteCorpusStore(db_path=db_path)
            ok = store.save(corpus_data)
            if ok:
                # Verify round-trip
                loaded = store.load()
                print(f"  Saved to SQLite. Verified: {len(loaded)} utterances.")
                # Spot-check first utterance
                if loaded:
                    u = loaded[0]
                    print(f"  First utterance: surface={u.surface!r:.60}, gloss={u.gloss!r:.60}")
                    if u.stanza and u.stanza.analyses:
                        print(f"    Analyses: {len(u.stanza.analyses)}")
                        a0 = u.stanza.analyses[0]
                        print(f"    First analysis interps: {len(a0.interpretations)}")
                        print(f"    First analysis annotations: {len(a0.annotations)}")
            else:
                print("  ERROR: corpus save failed.")
    else:
        print(f"Corpus pickle not found at {corpus_pkl}. Skipping.")

    print()

    # ---- Claims ----
    if claims_pkl.exists():
        print(f"Loading claims from {claims_pkl} ...")
        with open(claims_pkl, "rb") as f:
            raw = pickle.load(f)

        if isinstance(raw, dict):
            if "claims" in raw:
                claims_data = raw["claims"]
                subcats = raw.get("subcategories", {})
            else:
                claims_data = raw
                subcats = {}
        else:
            print(f"  Unexpected format: {type(raw).__name__}. Skipping claims.")
            claims_data = None
            subcats = {}

        if claims_data is not None:
            claims = {
                k: Claim.from_dict(v) if isinstance(v, dict) else v
                for k, v in claims_data.items()
            }
            print(f"  Loaded {len(claims)} claims.")

            store = SqliteClaimStore(db_path=db_path)

            # Insert subcategories
            for cat, subs in subcats.items():
                sub_list = list(subs) if isinstance(subs, set) else subs
                for sub in sub_list:
                    store.add_subcategory(cat, sub)

            # Insert claims
            added = 0
            for claim in claims.values():
                if store.add(claim):
                    added += 1

            # Verify
            all_claims = store.get_all()
            total_evidence = sum(len(c.evidence) for c in all_claims)
            print(f"  Saved {added} claims to SQLite.")
            print(f"  Verified: {len(all_claims)} claims, {total_evidence} evidence items.")
            if all_claims:
                c0 = all_claims[0]
                print(f"  Most recent: {c0.title!r:.60} ({c0.status})")
    else:
        print(f"Claims pickle not found at {claims_pkl}. Skipping.")

    print()
    print("Migration complete.")


# ------------------------------------------------------------------
# SQLite → Pickle
# ------------------------------------------------------------------

def migrate_sqlite_to_pickle(
    db_path: str | Path | None = None,
    corpus_pkl: str | Path | None = None,
    claims_pkl: str | Path | None = None,
):
    """Export SQLite data to pickle files.

    Args:
        db_path: Path to the source SQLite DB (default: app/corpus.db)
        corpus_pkl: Output path for corpus pickle (default: app/coa_manual.pkl)
        claims_pkl: Output path for claims pickle (default: app/claims.pkl)
    """
    import datetime as _dt
    import shutil

    if db_path is None:
        db_path = DEFAULT_DB
    if corpus_pkl is None:
        corpus_pkl = _APP_DIR / "coa_manual.pkl"
    if claims_pkl is None:
        claims_pkl = _APP_DIR / "claims.pkl"

    db_path = Path(db_path)
    corpus_pkl = Path(corpus_pkl)
    claims_pkl = Path(claims_pkl)

    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return

    print(f"Migration source: {db_path}")
    print()

    # ---- Corpus ----
    print("Exporting corpus ...")
    corpus_store = SqliteCorpusStore(db_path=db_path)
    utterances = corpus_store.load()
    print(f"  Loaded {len(utterances)} utterances from SQLite.")

    if utterances:
        if corpus_pkl.exists():
            stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            bak = _APP_DIR / "backups" / f"{corpus_pkl.name}.{stamp}.bak"
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(corpus_pkl, bak)
            print(f"  Backed up existing {corpus_pkl.name}")

        with open(corpus_pkl, "wb") as f:
            pickle.dump(utterances, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved to {corpus_pkl}")

        # Verify
        with open(corpus_pkl, "rb") as f:
            loaded = pickle.load(f)
        print(f"  Verified: {len(loaded)} utterances.")
    else:
        print("  No utterances found in database. Skipping.")

    print()

    # ---- Claims ----
    print("Exporting claims ...")
    claim_store = SqliteClaimStore(db_path=db_path)
    all_claims = claim_store.get_all()
    print(f"  Loaded {len(all_claims)} claims from SQLite.")

    if all_claims:
        claims_dict = {c.id: c.to_dict() for c in all_claims}

        # Gather subcategories
        subcats = {}
        categories = set(c.category for c in all_claims)
        for cat in categories:
            subs = claim_store.get_subcategories(cat)
            if subs:
                subcats[cat] = subs

        data = {
            "claims": claims_dict,
            "subcategories": subcats,
            "version": "1.0",
            "saved_at": _dt.datetime.now().isoformat(),
        }

        if claims_pkl.exists():
            stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            bak = _APP_DIR / "backups" / f"{claims_pkl.name}.{stamp}.bak"
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(claims_pkl, bak)
            print(f"  Backed up existing {claims_pkl.name}")

        with open(claims_pkl, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved {len(claims_dict)} claims to {claims_pkl}")

        # Verify
        with open(claims_pkl, "rb") as f:
            loaded = pickle.load(f)
        claims_back = loaded.get("claims", loaded)
        print(f"  Verified: {len(claims_back)} claims.")
    else:
        print("  No claims found in database. Skipping.")

    print()
    print("Migration complete.")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Migrate data between storage backends"
    )
    parser.add_argument(
        "--direction",
        choices=["pickle-to-sqlite", "sqlite-to-pickle"],
        default="pickle-to-sqlite",
        help="Migration direction (default: pickle-to-sqlite)",
    )
    args = parser.parse_args()

    if args.direction == "pickle-to-sqlite":
        migrate_pickle_to_sqlite()
    else:
        migrate_sqlite_to_pickle()
