from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv

# -----------------------------
# Pipeline "mots-clés génériques" : réutilise l'infrastructure Swissdox de la
# pipeline principale (client API, nettoyage de texte, mise en forme
# article-level) telle quelle — SwissdoxClient, clean_articles_df,
# build_article_leads, DEFAULT_COLUMNS, DEFAULT_API_BASE_URL n'ont rien de
# spécifique aux mots-clés recherchés, donc aucune raison de les dupliquer.
# Seule la LISTE DE TERMES envoyée à Swissdox change (src/keywords_list_generic.py
# au lieu de src/keywords_list.py) : ni FEDERAL_UNIT_TERMS, ni
# INDEPENDENT_AGENCY_TERMS, ni COUNCILLOR_TERMS — seulement les 2 concepts
# génériques, dans les deux langues.
# -----------------------------
import os
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.download_src import (  # noqa: E402
    DEFAULT_API_BASE_URL,
    DEFAULT_COLUMNS,
    SwissdoxClient,
    _norm_spaces,
    apostrophe_variants,
    build_article_leads,
    clean_articles_df,
)

try:  # src/ sur le sys.path
    from keywords_list_generic import GENERIC_KEYWORDS  # noqa: E402
except ImportError:  # import via le package "src"
    from src.keywords_list_generic import GENERIC_KEYWORDS  # noqa: E402


def _query_terms(terms: List[str]) -> List[str]:
    """Normalise les espaces, ajoute les variantes d'apostrophe, dédoublonne (ordre stable)."""
    return list(dict.fromkeys(
        v for t in terms if _norm_spaces(t) for v in apostrophe_variants(_norm_spaces(t))
    ))


GENERIC_QUERY_TERMS: List[str] = _query_terms([
    form for by_lang in GENERIC_KEYWORDS.values() for forms in by_lang.values() for form in forms
])


def build_query_payload(
    *,
    start_date: str,
    end_date: str,
    languages: List[str],
    sources: List[str],
    max_results: int,
    columns: List[str],
    query_name: str,
    comment: str,
    expiration_date: str,
    version: str = "1.2",
) -> Dict[str, Any]:
    query_block = {
        "sources": sources,
        "dates": [{"from": start_date, "to": end_date}],
        "languages": languages,
        "content": {
            "OR": [
                {"OR": GENERIC_QUERY_TERMS},
            ]
        },
    }
    yaml_payload = {
        "query": query_block,
        "result": {"format": "TSV", "maxResults": max_results, "columns": columns},
        "version": version,
    }
    return {
        "yaml_payload": yaml_payload,
        "meta": {"name": query_name, "comment": comment, "expirationDate": expiration_date},
    }


ARTICLES_FILE = "swissdox_articles_lead.parquet"


def run_pipeline(
    *,
    start_date: str,
    end_date: str,
    languages: List[str],
    sources: List[str],
    max_results: int,
    expiration_date: str,
    query_name: str,
    comment: str,
    out_dir: Path,
    test: bool = False,
    max_wait_s: int = 12 * 60 * 60,
    query_id: str | None = None,
) -> Dict[str, Path]:
    load_dotenv()
    api_key = os.getenv("SWISSDOX_API_KEY")
    api_secret = os.getenv("SWISSDOX_API_SECRET")
    if not api_key or not api_secret:
        raise RuntimeError("Missing SWISSDOX_API_KEY / SWISSDOX_API_SECRET in .env")

    payload = build_query_payload(
        start_date=start_date,
        end_date=end_date,
        languages=languages,
        sources=sources,
        max_results=max_results,
        columns=DEFAULT_COLUMNS,
        query_name=query_name,
        comment=comment,
        expiration_date=expiration_date,
    )

    client = SwissdoxClient(api_key=api_key, api_secret=api_secret, base_url=DEFAULT_API_BASE_URL)
    if query_id:
        qid = str(query_id)
        print("[Swissdox-generic] reprise de la requête existante (pas de nouvelle soumission)")
    else:
        print(f"[Swissdox-generic] requête : {len(GENERIC_QUERY_TERMS)} formes "
              f"(2 concepts génériques, FR+DE)")
        qid = client.submit_query(
            payload["yaml_payload"],
            name=payload["meta"]["name"],
            comment=payload["meta"]["comment"],
            expiration_date=payload["meta"]["expirationDate"],
            test=test,
        )
    print(f"[Swissdox-generic] queryId={qid}")

    url = client.wait_for_download_url(qid, max_wait_s=max_wait_s)
    print(f"[Swissdox-generic] downloadUrl={url}")

    df_raw = client.download_tsv_xz(url)
    print(f"[Swissdox-generic] raw shape={df_raw.shape}")

    if len(df_raw) >= max_results:
        print(
            f"[Swissdox-generic] WARNING: result count ({len(df_raw)}) hit the max-results cap "
            f"({max_results}). Some articles may have been truncated."
        )

    df_articles = clean_articles_df(df_raw)
    print(f"[Swissdox-generic] cleaned articles shape={df_articles.shape}")

    df_leads = build_article_leads(df_articles)
    print(f"[Swissdox-generic] article-level output shape={df_leads.shape}")

    out_dir.mkdir(parents=True, exist_ok=True)

    p_articles_parquet = out_dir / ARTICLES_FILE
    p_articles_csv = out_dir / "swissdox_articles_lead.csv"

    df_leads.to_parquet(p_articles_parquet, index=False)
    df_leads.to_csv(p_articles_csv, index=False)

    return {
        "articles_lead_parquet": p_articles_parquet,
        "articles_lead_csv": p_articles_csv,
    }
