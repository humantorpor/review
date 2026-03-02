#!/usr/bin/env python3
"""
ensembl_ortholog_conservation.py

Retrieves amino acid percent identity for torpor-related gene orthologs
across mammalian species using the Ensembl REST API (Compara release 113).
Produces the data underlying Supplementary Table S4.

Usage:
    python ensembl_ortholog_conservation.py [--output OUTPUT_DIR]

Output files (in OUTPUT_DIR, default: current directory):
    ortholog_raw.csv        Raw Ensembl API responses for all gene-species pairs
    ortholog_table_s4.csv   Pivoted table matching Table S4 layout with corrected values
    ortholog_summary.txt    Human-readable summary of corrections and missing data

Requirements:
    Python 3.8+, requests (pip install requests)

Notes:
    - No API key required; the Ensembl REST API is public.
    - Rate-limited to ~15 requests/second per Ensembl policy.
    - Microcebus murinus (gray mouse lemur) is used as the cheirogaleid
      primate representative because the Cheirogaleus medius genome lacks
      annotated protein models in current databases.
    - Where source and target protein lengths differ by >15%, the identity
      measured over the shorter protein (i.e., the higher of the two
      directional percentages) is reported, to avoid deflation from
      isoform-length artifacts.

Authors:  [Your name here]
Date:     [Date here]
License:  MIT
"""

import argparse
import csv
import json
import math
import os
import sys
import time

try:
    import requests
except ImportError:
    sys.exit("Error: 'requests' package required. Install with: pip install requests")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENSEMBL_REST = "https://rest.ensembl.org"
ENSEMBL_RELEASE = 113  # Documented release used for this analysis

# Length-mismatch threshold: if target/human protein length ratio exceeds
# this deviation from 1.0, report max(target_perc_id, source_perc_id).
LENGTH_MISMATCH_THRESHOLD = 0.15

# Genes organized by functional category (matches Table S4 layout)
GENES = {
    "Torpor-Inducing Neurons": [
        ("ADCYAP1", "Pituitary adenylate cyclase-activating polypeptide"),
        ("QRFP",    "Pyroglutamylated RFamide peptide"),
        ("ESR1",    "Estrogen receptor alpha"),
    ],
    "Thermoregulatory Circuitry": [
        ("ADORA1",  "Adenosine A1 receptor"),
        ("TRPM8",   "Transient receptor potential cation channel subfamily M member 8"),
        ("PDYN",    "Prodynorphin"),
    ],
    "Photoperiod & Melatonin Axis": [
        ("GPR50",   "Melatonin-related orphan receptor"),
        ("MTNR1A",  "Melatonin receptor type 1A"),
    ],
    "Metabolic Sensing": [
        ("AGRP",    "Agouti-related peptide"),
        ("TXNIP",   "Thioredoxin-interacting protein"),
        ("FGF21",   "Fibroblast growth factor 21"),
        ("GCK",     "Glucokinase"),
    ],
    "Endogenous Opioid System": [
        ("OPRD1",   "Delta-type opioid receptor"),
        ("OPRK1",   "Kappa-type opioid receptor"),
        ("PENK",    "Proenkephalin-A"),
    ],
    "Cytoprotection & Cellular": [
        ("RBM3",    "RNA-binding motif protein 3"),
        ("CIRBP",   "Cold-inducible RNA-binding protein"),
        ("MAP6",    "Microtubule-associated protein 6"),
        ("UCP1",    "Mitochondrial brown fat uncoupling protein 1"),
    ],
    "Peptidase Targets": [
        ("ADK",     "Adenosine kinase"),
        ("MME",     "Neprilysin"),
        ("THOP1",   "Thimet oligopeptidase"),
        ("ACE",     "Angiotensin-converting enzyme"),
    ],
}

# Target species: (display_name, ensembl_species_name)
SPECIES = [
    ("Mouse",           "mus_musculus"),
    ("Rat",             "rattus_norvegicus"),
    ("Ground Squirrel", "ictidomys_tridecemlineatus"),
    ("Syrian Hamster",  "mesocricetus_auratus"),
    ("Black Bear",      "ursus_americanus"),
    ("Mouse Lemur",     "microcebus_murinus"),
    ("Pig",             "sus_scrofa"),
]

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def ensembl_get(endpoint, params=None, retries=3):
    """GET request to Ensembl REST API with retry logic and rate limiting."""
    url = f"{ENSEMBL_REST}{endpoint}"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=30)
            # Respect rate limits
            if resp.status_code == 429:
                wait = float(resp.headers.get("Retry-After", 2))
                print(f"  Rate limited, waiting {wait:.0f}s...", file=sys.stderr)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            if attempt < retries - 1:
                time.sleep(1 * (attempt + 1))
                continue
            raise RuntimeError(f"Ensembl API error for {endpoint}: {e}") from e
    return None


def get_human_protein_length(gene_symbol):
    """Look up the canonical protein length for a human gene."""
    data = ensembl_get(f"/lookup/symbol/homo_sapiens/{gene_symbol}",
                       params={"expand": 1})
    if not data:
        return None
    # Get canonical transcript
    canonical_id = data.get("canonical_transcript")
    if canonical_id:
        # Strip version suffix
        stable_id = canonical_id.split(".")[0]
        tx_data = ensembl_get(f"/lookup/id/{stable_id}",
                              params={"expand": 1})
        if tx_data and "Translation" in tx_data:
            return tx_data["Translation"]["length"]
    return None


def query_orthologs(gene_symbol, target_species):
    """
    Query Ensembl Compara for one-to-one orthologs of a human gene
    in the specified target species.

    Returns a list of ortholog records, each containing:
        type, target_perc_id, source_perc_id,
        target_protein_id, target_protein_length
    """
    endpoint = f"/homology/symbol/homo_sapiens/{gene_symbol}"
    params = {
        "target_species": target_species,
        "type": "orthologues",
        "sequence": "none",
    }
    data = ensembl_get(endpoint, params=params)
    if not data or "data" not in data:
        return []

    results = []
    for entry in data["data"]:
        for homology in entry.get("homologies", []):
            target = homology.get("target", {})
            source = homology.get("source", {})
            results.append({
                "type": homology.get("type", ""),
                "target_perc_id": target.get("perc_id"),
                "source_perc_id": source.get("perc_id"),
                "target_protein_id": target.get("protein_id", ""),
                "target_protein_length": target.get("align_seq", None),
                "target_species": target.get("species", ""),
                # Protein lengths from the Compara alignment metadata
                "source_protein_length": source.get("protein_id", ""),
            })
    return results


# ---------------------------------------------------------------------------
# Correction logic
# ---------------------------------------------------------------------------

def select_best_identity(target_perc_id, source_perc_id,
                         human_length, target_length):
    """
    Select the most appropriate percent identity value.

    Ensembl reports two directional identity percentages:
      - target_perc_id: identical residues / target protein length
      - source_perc_id: identical residues / human protein length

    When protein lengths differ substantially (>15%), the identity over the
    shorter protein better reflects the conservation of the aligned core,
    avoiding deflation from unrelated isoform extensions. This corresponds
    to max(target_perc_id, source_perc_id).

    Returns: (reported_identity, correction_note)
    """
    if target_perc_id is None:
        return None, "no_ortholog"

    if human_length and target_length and human_length > 0 and target_length > 0:
        ratio = target_length / human_length
        if abs(ratio - 1.0) > LENGTH_MISMATCH_THRESHOLD:
            best = max(target_perc_id, source_perc_id)
            if best != target_perc_id:
                return best, f"length_corrected (ratio={ratio:.2f})"
            else:
                return best, f"length_mismatch_kept (ratio={ratio:.2f})"

    return target_perc_id, "direct"


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_analysis(output_dir):
    """Execute the full ortholog retrieval and correction pipeline."""

    all_genes = [(cat, sym, name) for cat, genes in GENES.items()
                 for sym, name in genes]
    total_queries = len(all_genes) * len(SPECIES)

    print(f"Ensembl Compara Ortholog Conservation Analysis")
    print(f"  Genes: {len(all_genes)}  |  Species: {len(SPECIES)}  |  "
          f"Queries: {total_queries}")
    print(f"  Output: {os.path.abspath(output_dir)}")
    print()

    # ---- Phase 1: Retrieve human protein lengths ----
    print("Phase 1: Retrieving human canonical protein lengths...")
    human_lengths = {}
    for _, gene_sym, _ in all_genes:
        length = get_human_protein_length(gene_sym)
        human_lengths[gene_sym] = length
        print(f"  {gene_sym}: {length} aa" if length else
              f"  {gene_sym}: not found", flush=True)
        time.sleep(0.1)
    print()

    # ---- Phase 2: Query orthologs ----
    print("Phase 2: Querying orthologs...")
    raw_rows = []
    query_num = 0
    for category, gene_sym, protein_name in all_genes:
        for sp_display, sp_ensembl in SPECIES:
            query_num += 1
            print(f"  [{query_num}/{total_queries}] {gene_sym} / {sp_display}",
                  end="", flush=True)

            orthologs = query_orthologs(gene_sym, sp_ensembl)
            time.sleep(0.1)  # Polite rate limiting

            if not orthologs:
                print(" -> no ortholog")
                raw_rows.append({
                    "category": category,
                    "gene_symbol": gene_sym,
                    "protein_name": protein_name,
                    "species_display": sp_display,
                    "species_ensembl": sp_ensembl,
                    "ortholog_type": "",
                    "num_orthologs": 0,
                    "target_perc_id": None,
                    "source_perc_id": None,
                    "human_protein_length": human_lengths.get(gene_sym),
                    "target_protein_length": None,
                    "target_protein_id": "",
                    "length_ratio": None,
                    "reported_identity": None,
                    "correction_note": "no_ortholog",
                })
                continue

            # Prefer one2one orthologs; fall back to one2many
            best = None
            for orth in orthologs:
                if orth["type"] == "ortholog_one2one":
                    best = orth
                    break
            if best is None:
                best = orthologs[0]

            # Get target protein length via lookup
            tgt_length = None
            if best.get("target_protein_id"):
                try:
                    tgt_data = ensembl_get(
                        f"/lookup/id/{best['target_protein_id']}",
                        params={"expand": 0, "db_type": "core",
                                "object_type": "translation"})
                    if tgt_data and "length" in tgt_data:
                        tgt_length = tgt_data["length"]
                except Exception:
                    pass
                time.sleep(0.07)

            h_len = human_lengths.get(gene_sym)
            ratio = (tgt_length / h_len) if (h_len and tgt_length) else None

            reported_id, note = select_best_identity(
                best.get("target_perc_id"),
                best.get("source_perc_id"),
                h_len, tgt_length)

            pct = f"{reported_id:.1f}%" if reported_id is not None else "N/A"
            print(f" -> {pct}  ({note})")

            raw_rows.append({
                "category": category,
                "gene_symbol": gene_sym,
                "protein_name": protein_name,
                "species_display": sp_display,
                "species_ensembl": sp_ensembl,
                "ortholog_type": best.get("type", ""),
                "num_orthologs": len(orthologs),
                "target_perc_id": best.get("target_perc_id"),
                "source_perc_id": best.get("source_perc_id"),
                "human_protein_length": h_len,
                "target_protein_length": tgt_length,
                "target_protein_id": best.get("target_protein_id", ""),
                "length_ratio": round(ratio, 3) if ratio else None,
                "reported_identity": (round(reported_id, 1)
                                      if reported_id is not None else None),
                "correction_note": note,
            })

    print(f"\nPhase 2 complete: {len(raw_rows)} records retrieved.\n")

    # ---- Phase 3: Write outputs ----
    os.makedirs(output_dir, exist_ok=True)

    # 3a. Raw CSV
    raw_path = os.path.join(output_dir, "ortholog_raw.csv")
    fieldnames = [
        "category", "gene_symbol", "protein_name",
        "species_display", "species_ensembl",
        "ortholog_type", "num_orthologs",
        "target_perc_id", "source_perc_id",
        "human_protein_length", "target_protein_length",
        "target_protein_id", "length_ratio",
        "reported_identity", "correction_note",
    ]
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_rows)
    print(f"  Wrote {raw_path}")

    # 3b. Pivoted table (matches Table S4 layout)
    table_path = os.path.join(output_dir, "ortholog_table_s4.csv")
    sp_names = [s[0] for s in SPECIES]
    table_header = ["Category", "Gene", "Protein"] + sp_names

    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(table_header)

        for category, genes in GENES.items():
            writer.writerow([category] + [""] * (len(table_header) - 1))
            for gene_sym, protein_name in genes:
                row_vals = [None] * len(sp_names)
                for raw in raw_rows:
                    if raw["gene_symbol"] == gene_sym:
                        sp_idx = sp_names.index(raw["species_display"])
                        val = raw["reported_identity"]
                        if val is not None:
                            row_vals[sp_idx] = f"{val:.0f}"
                        else:
                            row_vals[sp_idx] = ""
                writer.writerow(["", gene_sym, protein_name] + row_vals)
    print(f"  Wrote {table_path}")

    # 3c. Summary report
    summary_path = os.path.join(output_dir, "ortholog_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Ensembl Compara Ortholog Conservation -- Summary Report\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Ensembl release: {ENSEMBL_RELEASE}\n")
        f.write(f"Source species: Homo sapiens (human)\n")
        f.write(f"Genes queried: {len(all_genes)}\n")
        f.write(f"Target species: {len(SPECIES)}\n")
        f.write(f"Total queries: {total_queries}\n\n")

        # Corrections
        corrected = [r for r in raw_rows if "length_corrected" in r["correction_note"]]
        if corrected:
            f.write("LENGTH-CORRECTED VALUES\n")
            f.write("-" * 65 + "\n")
            f.write("The following values were adjusted because the target protein\n")
            f.write("isoform differed in length from the human canonical protein\n")
            f.write("by >15%. The identity over the shorter protein is reported.\n\n")
            for r in corrected:
                f.write(f"  {r['gene_symbol']:<10s} {r['species_display']:<18s} "
                        f"target_perc_id={r['target_perc_id']:.1f}%  "
                        f"source_perc_id={r['source_perc_id']:.1f}%  "
                        f"-> reported={r['reported_identity']:.0f}%  "
                        f"({r['correction_note']})\n")
            f.write("\n")

        # Missing orthologs
        missing = [r for r in raw_rows if r["correction_note"] == "no_ortholog"]
        if missing:
            f.write("MISSING ORTHOLOGS (no entry in Ensembl Compara)\n")
            f.write("-" * 65 + "\n")
            for r in missing:
                f.write(f"  {r['gene_symbol']:<10s} {r['species_display']}\n")
            f.write("\n")

        # Species note
        f.write("SPECIES NOTE\n")
        f.write("-" * 65 + "\n")
        f.write("Microcebus murinus (gray mouse lemur) is used as the\n")
        f.write("cheirogaleid primate representative. The fat-tailed dwarf\n")
        f.write("lemur (Cheirogaleus medius) genome (PRJNA399382) lacks\n")
        f.write("annotated protein models, so M. murinus -- a torpor-capable\n")
        f.write("primate in the same family (Cheirogaleidae) with a fully\n")
        f.write("annotated RefSeq genome -- serves as the proxy.\n")
    print(f"  Wrote {summary_path}")

    print(f"\nDone. {len(raw_rows)} records across {len(all_genes)} genes "
          f"x {len(SPECIES)} species.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Retrieve ortholog percent identity from Ensembl Compara "
                    "for torpor-related genes (Supplementary Table S4).")
    parser.add_argument(
        "--output", "-o", default=".",
        help="Output directory for CSV and summary files (default: .)")
    args = parser.parse_args()
    run_analysis(args.output)


if __name__ == "__main__":
    main()
