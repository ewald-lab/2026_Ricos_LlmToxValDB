#!/usr/bin/env python3
"""
Collect the per-ontology mapping results into the tables the cross-ontology
figures are drawn from, and cache them so the figures can be redrawn without
re-reading every reasoning JSON.

Tables written to <cache_dir>:
  phrases.parquet      one row per (ontology, phrase): mapped, max_depth
  term_counts.parquet  one row per explicitly accepted (ontology, term): count
  ontologies.json      per ontology: n_terms, max_depth, origin counts

"Explicitly accepted" means a term the LLM accepted in a reasoning summary.
`selected` also carries every ancestor of those terms, so counting `selected`
would pile counts onto the roots.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gen_mapping_success_depth import (  # noqa: E402
    analyze_mapping_metrics,
    build_depth_map,
    build_ontology_graph,
    iter_json_object_items,
)

REPO_ROOT = SCRIPT_DIR.parents[3]
MODEL = "Qwen3.6-35B-A3B-FP8"
PREPARE_ROOT = REPO_ROOT / "00.data_preparation" / "modules" / "02.prepare_ontologies"
DEFAULT_MAPPING_DIR = REPO_ROOT / "01.phenowalk" / "modules" / "00.phenowalk_toxvaldb" / "outputs"

# Graph-walk hop bins used by the origin donuts; RAG hits are hop 0.
HOP_BINS = ["RAG", "1", "2", "3+"]


def load_config() -> dict:
    with open(REPO_ROOT / "config" / "ontologies.json", encoding="utf-8") as handle:
        return json.load(handle)


def default_ontologies() -> list[str]:
    """Every ontology in the registry: all of them are domain ontologies."""
    return list(load_config()["order"])


def ontology_db(ontology: str) -> Path:
    entry = load_config()["ontologies"][ontology]
    return PREPARE_ROOT / entry["db_dir"] / "qwen" / f"{ontology}.db"


def root_term(ontology: str) -> str:
    return load_config()["ontologies"][ontology]["root_term"]


def reasoning_json(ontology: str, mapping_dir: Path) -> Path:
    return mapping_dir / f"ToxValDB_Reasoning_{ontology}_{MODEL}.json"


def parse_overrides(pairs: list[str]) -> dict[str, Path]:
    """`ont=dir` pairs: read that ontology's reasoning JSON from another directory."""
    overrides = {}
    for pair in pairs:
        ontology, _, directory = pair.partition("=")
        if not directory:
            raise SystemExit(f"--mapping_override expects ont=dir, got '{pair}'")
        overrides[ontology] = Path(directory)
    return overrides


def explicit_accepted(info: dict) -> set[str]:
    accepted = {
        item.get("candidate", "").lower().strip()
        for step in info.get("reasoning", [])
        for item in step.get("summary", [])
        if item.get("decision") == "ACCEPTED"
    }
    selected = {t.split(":", 1)[-1].lower().strip() for t in info.get("selected", [])}
    return selected & accepted


def collect_ontology(ontology: str, json_file: Path) -> tuple[list[dict], list[dict], dict]:
    G, name_to_uri, uri_to_name = build_ontology_graph(ontology_db(ontology))
    n_terms = G.number_of_nodes()  # before build_depth_map may add a synthetic root
    depth_map = build_depth_map(G, name_to_uri, uri_to_name, root_term(ontology))

    phrase_rows = []
    term_counter: Counter[str] = Counter()
    for phrase, info in iter_json_object_items(json_file):
        selected = info.get("selected", [])
        depths = [depth_map.get(t.split(":", 1)[-1].lower().strip(), 0) for t in selected]
        depths = [d for d in depths if d > 0]
        phrase_rows.append({
            "ontology": ontology,
            "phrase": phrase,
            "mapped": bool(selected),
            "max_depth": max(depths) if depths else None,
        })
        term_counter.update(explicit_accepted(info))

    term_rows = [
        {"ontology": ontology, "uri": name_to_uri.get(term), "name": term, "count": count}
        for term, count in term_counter.items()
    ]

    # Origin of each explicitly accepted term: its graph distance from the
    # initial RAG candidates, 0 meaning it was one of them. The donuts instead
    # count every `selected` term by iteration, and propagated ancestors default
    # to iteration 1 there, which makes nearly everything read as RAG.
    _m, _u, _lvl_phrase, lvl_term, _iterations, _depths = analyze_mapping_metrics(
        json_file, G, name_to_uri, depth_map
    )
    hops = Counter(min(level, 3) for level in lvl_term)
    origin = {"RAG": hops.get(0, 0), "1": hops.get(1, 0), "2": hops.get(2, 0), "3+": hops.get(3, 0)}

    meta = {
        "n_terms": n_terms,
        "max_depth": max(depth_map.values()) if depth_map else 0,
        "origin": origin,
        "json_file": str(json_file),
    }
    return phrase_rows, term_rows, meta


def build_cache(ontologies: list[str], mapping_dir: Path, overrides: dict[str, Path], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    phrase_rows, term_rows, metas = [], [], {}
    for ontology in ontologies:
        json_file = reasoning_json(ontology, overrides.get(ontology, mapping_dir))
        if not json_file.exists():
            print(f"WARNING: no merged reasoning JSON for '{ontology}' ({json_file}); skipping.",
                  file=sys.stderr, flush=True)
            continue
        print(f"Collecting {ontology} from {json_file}", flush=True)
        p, t, meta = collect_ontology(ontology, json_file)
        phrase_rows.extend(p)
        term_rows.extend(t)
        metas[ontology] = meta

    pd.DataFrame(phrase_rows).to_parquet(cache_dir / "phrases.parquet", index=False)
    pd.DataFrame(term_rows).to_parquet(cache_dir / "term_counts.parquet", index=False)
    with open(cache_dir / "ontologies.json", "w", encoding="utf-8") as handle:
        json.dump(metas, handle, indent=2)


def load_cache(cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    phrases = pd.read_parquet(cache_dir / "phrases.parquet")
    terms = pd.read_parquet(cache_dir / "term_counts.parquet")
    with open(cache_dir / "ontologies.json", encoding="utf-8") as handle:
        metas = json.load(handle)
    return phrases, terms, metas
