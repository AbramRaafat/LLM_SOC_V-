# scripts/build_mitre_index.py
"""
Technique-centric MITRE ATT&CK FAISS builder with safe artifacts and checksums.
- Filters to current, non-deprecated attack-patterns that have MITRE T-IDs.
- Enriches text so technique name, T-ID, tactics, platforms, description, and detection are prominent.
- Outputs a "safe" bundle: index.faiss, index_to_docstore_id.json, docs.jsonl, manifest.json (with SHA-256).
- Designed for use with the hardened loader in app.py.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import requests
from tqdm import tqdm
import faiss

from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.in_memory import InMemoryDocstore


MITRE_SOURCES = {
    "enterprise": "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json",
    "mobile": "https://raw.githubusercontent.com/mitre/cti/master/mobile-attack/mobile-attack.json",
    "ics": "https://raw.githubusercontent.com/mitre/cti/master/ics-attack/ics-attack.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_json(url: str) -> Dict[str, Any]:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def collect_objects(bundles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    objs: List[Dict[str, Any]] = []
    for b in bundles:
        objs.extend(b.get("objects", []))
    return objs


def is_current(o: Dict[str, Any]) -> bool:
    return not o.get("revoked") and not o.get("x_mitre_deprecated")


def mitre_ids(o: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for ref in o.get("external_references", []) or []:
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            out.append(ref["external_id"])
    return out


def mitre_tactics(o: Dict[str, Any]) -> List[str]:
    t: List[str] = []
    for p in o.get("kill_chain_phases", []) or []:
        if p.get("phase_name"):
            t.append(p["phase_name"])
    # Ensure uniqueness and stable order
    return sorted(set(t))


def platforms(o: Dict[str, Any]) -> List[str]:
    return o.get("x_mitre_platforms", []) or o.get("x_mitre_platforms_v2", []) or []


def prepare_docs(objs: List[Dict[str, Any]]) -> List[Document]:
    docs: List[Document] = []
    for o in objs:
        # Keep only current, non-deprecated attack-patterns (techniques)
        if o.get("type") != "attack-pattern":
            continue
        if not is_current(o):
            continue

        ext = mitre_ids(o)
        # Require at least one technique T-ID
        if not any(str(x).upper().startswith("T") for x in ext):
            continue

        name = o.get("name", "Unknown")
        tacts = mitre_tactics(o)
        plats = platforms(o)
        desc = o.get("description", "") or ""
        detect = o.get("x_mitre_detection", "") or ""
        tid = ", ".join(ext)

        # Technique-first enriched content helps both retrieval and LLM grounding
        text = (
            f"Technique: {name} ({tid})\n"
            f"Tactics: {', '.join(tacts)}\n"
            f"Platforms: {', '.join(plats)}\n"
            f"Description: {desc}\n"
            f"Detection: {detect}\n"
        )
        metadata = {
            "id": o.get("id"),
            "type": "attack-pattern",
            "domain": o.get("domain", "enterprise-attack"),
            "name": name,
            "external_ids": ext,
            "tactics": tacts,
            "platforms": plats,
        }
        docs.append(Document(page_content=text, metadata=metadata))
    return docs


def save_artifacts(out_dir: Path, db: FAISS, chunks: List[Document], embed_model: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) FAISS index
    index_path = out_dir / "index.faiss"
    faiss.write_index(db.index, str(index_path))

    # 2) Index→docstore mapping
    map_path = out_dir / "index_to_docstore_id.json"
    with map_path.open("w", encoding="utf-8") as f:
        json.dump({int(k): v for k, v in db.index_to_docstore_id.items()}, f)

    # 3) Docstore (safe JSONL export)
    docs_path = out_dir / "docs.jsonl"
    ds = db.docstore
    if not isinstance(ds, InMemoryDocstore):
        raise RuntimeError(f"Unsupported docstore type for export: {type(ds)}")

    with docs_path.open("w", encoding="utf-8") as f:
        for did, d in ds._dict.items():  # type: ignore[attr-defined]
            rec = {"id": did, "page_content": d.page_content, "metadata": d.metadata}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 4) Manifest with checksums for hardened loader
    manifest = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "embed_model": embed_model,
        "counts": {
            "documents": len(chunks),
            "index_vectors": db.index.ntotal,
        },
        "files": {
            "index.faiss": {"sha256": sha256_file(index_path)},
            "index_to_docstore_id.json": {"sha256": sha256_file(map_path)},
            "docs.jsonl": {"sha256": sha256_file(docs_path)},
        },
        "version": 1,
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Build technique-centric MITRE FAISS index (safe bundle)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Base output directory (e.g., indexes/mitre_bge_small_en_v1_5_enriched)")
    ap.add_argument("--sources", nargs="+", default=["enterprise", "mobile", "ics"], choices=["enterprise", "mobile", "ics"])
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--chunk-size", type=int, default=1200)
    ap.add_argument("--chunk-overlap", type=int, default=150)
    ap.add_argument("--release-tag", default="current")
    args = ap.parse_args()

    # Fetch STIX bundles
    bundles = [fetch_json(MITRE_SOURCES[s]) for s in args.sources]
    objs = collect_objects(bundles)

    # Prepare enriched technique documents
    docs = prepare_docs(objs)
    if not docs:
        print("No technique documents after filtering; check sources or filters.", file=sys.stderr)
        sys.exit(2)

    # Chunk for dense retrieval
    splitter = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    chunks = splitter.split_documents(docs)
    if not chunks:
        print("No chunks produced; adjust chunk size/overlap.", file=sys.stderr)
        sys.exit(2)

    # Embeddings and FAISS index
    embeddings = HuggingFaceEmbeddings(
        model_name=args.embed_model,
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )

    db: Optional[FAISS] = None  # type: ignore[name-defined]
    batch = 64
    for i in tqdm(range(0, len(chunks), batch), desc="Indexing FAISS (safe)"):
        chunk = chunks[i:i + batch]
        if db is None:
            db = FAISS.from_documents(chunk, embeddings)
        else:
            db.add_documents(chunk)

    if db is None:
        print("Index not built (no data).", file=sys.stderr)
        sys.exit(2)

    # Versioned output directory: <out-dir>/<release-tag>_<epoch>
    out_dir = args.out_dir / f"{args.release_tag}_{int(time.time())}"
    save_artifacts(out_dir, db, chunks, args.embed_model)
    print(f"Saved safe FAISS artifacts into: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
