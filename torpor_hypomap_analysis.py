#!/usr/bin/env python3
"""
torpor_hypomap_analysis.py

Single-nucleus transcriptomic analysis of torpor-associated gene expression
in the human hypothalamus using the HYPOMAP atlas.

This script interrogates the HYPOMAP single-nucleus RNA-seq dataset
(Tadross et al., Nature 2025; 433,369 hypothalamic nuclei, 452 cell types)
for expression and co-expression of 39 genes implicated in mammalian torpor
and hibernation circuitry.

Analyses performed:
    1. Per-cluster detection frequency and expression statistics for all
       39 torpor-associated genes across all 452 HYPOMAP cell clusters
    2. Pairwise co-expression analysis for 16 functionally relevant gene
       pairs, quantifying the number of nuclei co-expressing each pair
       and the top clusters in which co-expression occurs

Outputs:
    expression_summary.csv    — Per-cluster expression statistics (gene,
                                cluster, N nuclei, % expressing, mean
                                expression, max expression)
    coexpression_results.csv  — Pairwise co-expression counts and
                                percentages for 16 gene pairs

Citation:
    Davies NA, et al. Human Hypothalamic Torpor Circuitry: Single-Nucleus
    Transcriptomic Evidence and a Translational Framework for Perioperative
    Organ Protection. [Journal] (2026).

Data source:
    Tadross JA, Steuernagel L, Goncalves Magalhaes S, et al. A comprehensive
    map of the human hypothalamus in health and metabolic disease. Nature
    (2025). PMID: 39910307.

    HYPOMAP h5ad file downloaded from:
    https://cellxgene.cziscience.com/collections/d5a67a8e-0e7d-404f-a801-5faafc498f6c

Requirements:
    python >= 3.9
    scanpy >= 1.9
    anndata >= 0.8
    pandas >= 1.5
    numpy >= 1.23
    matplotlib >= 3.6

Usage:
    python torpor_hypomap_analysis.py <hypomap.h5ad> [--output_dir ./results]

    The input h5ad file should be the HYPOMAP dataset downloaded from
    CZ CELLxGENE Discover (see URL above). The script expects the
    following metadata columns in adata.obs:
        - 'cell_type': HYPOMAP cluster labels (452 unique cell types)
    And standard gene symbols in adata.var_names (e.g., 'ADCYAP1').

    To adapt for other hypothalamic snRNA-seq datasets, modify the
    CLUSTER_COL variable and, if necessary, the REGION_COL and
    HYPOTHALAMUS_KEYWORDS for spatial filtering.

License: MIT
Version: 1.0.0
"""

__version__ = "1.0.0"

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import anndata
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

matplotlib.use("Agg")


# ====================================================================
# CONFIGURATION
# ====================================================================

# Metadata column containing cell type / cluster labels.
# For HYPOMAP: 'cell_type' contains the 452 cluster identifiers.
CLUSTER_COL = "cell_type"

# Optional: column for brain region (used only if spatial filtering is
# needed for non-HYPOMAP datasets; HYPOMAP is already hypothalamus-only).
REGION_COL = "region"

# Keywords for hypothalamic cell filtering (case-insensitive).
# Not required for HYPOMAP (the entire dataset is hypothalamic) but
# included for portability to whole-brain atlases.
HYPOTHALAMUS_KEYWORDS = [
    "hypothal", "preopt", "arcuat", "paraven", "ventromedial",
    "dorsomedial", "suprachiasm", "supraopt", "lateral hypothal",
    "tuber", "mammill", "median eminence", "infundib",
]


# ====================================================================
# GENE LISTS
# ====================================================================
#
# 39 genes organized by functional category in the torpor circuit.
# Gene symbols follow HGNC nomenclature.

TORPOR_GENES = {
    "Torpor-inducing neuron markers": [
        "ADCYAP1",      # PACAP; marks Hrvatin torpor neurons
        "QRFP",         # Marks Takahashi Q neurons
        "ESR1",         # Estrogen receptor alpha; MPA torpor neurons
        "OXT",          # Oxytocin; PVN torpor modulators
    ],
    "Torpor neuron co-markers": [
        "SLC17A6",      # VGLUT2; glutamatergic marker
        "SLC32A1",      # VGAT; GABAergic marker
        "GAD2",         # GAD65; GABAergic marker
        "ADCYAP1R1",    # PAC1 receptor for PACAP
    ],
    "Thermoregulatory circuitry": [
        "ADORA1",       # Adenosine A1 receptor; TI trigger
        "PDYN",         # Prodynorphin; TI effector via KOR
        "OPRK1",        # Kappa opioid receptor; TI in DMH
        "TRPM8",        # Cold receptor
    ],
    "Photoperiod and melatonin signaling": [
        "GPR50",        # Melatonin-related receptor; torpor brake
        "MTNR1A",       # MT1 melatonin receptor
        "MTNR1B",       # MT2 melatonin receptor
        "DIO2",         # Type 2 deiodinase; tanycyte T4->T3
        "DIO3",         # Type 3 deiodinase; tanycyte T3 inactivation
    ],
    "Metabolic sensing": [
        "AGRP",         # Agouti-related peptide; ARC orexigenic
        "NPY",          # Neuropeptide Y; ARC orexigenic
        "LEPR",         # Leptin receptor
        "TXNIP",        # Thioredoxin-interacting protein; glucose sensor
        "GCK",          # Glucokinase; tanycyte glucose sensor
        "FGF21",        # Fibroblast growth factor 21; hepatokine
        "KLB",          # Beta-Klotho; FGF21 co-receptor
    ],
    "Endogenous opioid system": [
        "OPRD1",        # Delta opioid receptor; hibernation maintenance
        "PENK",         # Proenkephalin
    ],
    "Cytoprotection and cellular resilience": [
        "RBM3",         # Cold-shock RNA-binding protein
        "CIRBP",        # Cold-inducible RNA-binding protein
        "MAP6",         # Microtubule-associated protein 6 (STOP)
    ],
    "Adenosine metabolism and ectonucleotidases": [
        "ADK",          # Adenosine kinase
        "NT5E",         # CD73; ecto-5'-nucleotidase
        "ENTPD1",       # CD39; ectonucleoside triphosphate diphosphohydrolase
        "SLC29A1",      # ENT1; equilibrative nucleoside transporter
    ],
    "Peptidase targets": [
        "MME",          # Neprilysin (CD10)
        "THOP1",        # Thimet oligopeptidase
        "ACE",          # Angiotensin-converting enzyme
    ],
    "Tau phosphorylation / energy sensing": [
        "PRKAA1",       # AMPK alpha-1 catalytic subunit
        "PRKAA2",       # AMPK alpha-2 catalytic subunit
        "PPP2CA",       # PP2A catalytic subunit alpha
    ],
}

# Pairwise co-expression analysis: 16 functionally motivated gene pairs.
# Each pair tests a specific biological hypothesis about torpor circuit
# organization in the human hypothalamus.
COEXPRESSION_PAIRS = [
    # Circuit identity pairs
    ("ADCYAP1", "SLC17A6"),    # Torpor neurons are glutamatergic
    ("ADCYAP1", "QRFP"),      # Two torpor populations are distinct
    ("ADCYAP1", "ESR1"),       # PACAP + estrogen receptor overlap
    ("ADCYAP1", "ADCYAP1R1"), # Autocrine/paracrine PACAP signaling
    ("ESR1", "SLC32A1"),       # ESR1+ neurons are GABAergic (MPA)
    ("ESR1", "GAD2"),          # ESR1+ neurons are GABAergic (GAD65)
    ("OXT", "SLC17A6"),        # OXT neurons are glutamatergic
    ("AGRP", "NPY"),           # ARC metabolic neurons (positive control)
    # Cytoprotection
    ("RBM3", "CIRBP"),         # Cold-shock co-expression breadth
    ("RBM3", "ADCYAP1"),       # Cold-shock in torpor neurons
    # Adenosine metabolism
    ("NT5E", "ENTPD1"),        # CD73 + CD39 ectonucleotidase co-expression
    # Cross-modality segregation (expected low/zero)
    ("GPR50", "DIO2"),         # GPR50 in deiodinase-expressing tanycytes
    ("GPR50", "ADCYAP1"),      # GPR50 (tanycyte) vs torpor neuron
    ("LEPR", "AGRP"),          # Leptin receptor on ARC neurons
    ("LEPR", "GPR50"),         # ARC metabolic vs tanycyte torpor gate
    ("KLB", "FGF21"),          # Hypothalamic receiver vs hepatic signal
]


# ====================================================================
# ANALYSIS FUNCTIONS
# ====================================================================

def find_metadata_columns(adata):
    """Auto-detect metadata column names and print a diagnostic summary."""
    obs_cols = adata.obs.columns.tolist()

    print("\n=== Available metadata columns ===")
    for col in obs_cols:
        n_unique = adata.obs[col].nunique()
        print(f"  {col}: {n_unique} unique values")
        if n_unique <= 10:
            print(f"    Values: {adata.obs[col].unique().tolist()}")

    cluster_candidates = [
        c for c in obs_cols
        if any(x in c.lower() for x in ["cell_type", "cluster", "subclass", "supertype"])
    ]
    region_candidates = [
        c for c in obs_cols
        if any(x in c.lower() for x in ["region", "tissue", "dissect", "area", "structure"])
    ]

    print(f"\n  Auto-detected cluster columns: {cluster_candidates}")
    print(f"  Auto-detected region columns:  {region_candidates}")

    return cluster_candidates, region_candidates


def filter_hypothalamus(adata, region_col):
    """Filter for hypothalamic cells based on region annotations.

    Not required for HYPOMAP (already hypothalamus-only) but included
    for portability to whole-brain datasets.
    """
    if region_col not in adata.obs.columns:
        print(f"\n  Region column '{region_col}' not found.")
        print("  Proceeding with all cells (appropriate for HYPOMAP).")
        return adata

    mask = adata.obs[region_col].str.contains(
        "|".join(HYPOTHALAMUS_KEYWORDS), case=False, na=False
    )
    n_hyp = mask.sum()
    print(f"\n  Hypothalamic cells: {n_hyp:,} / {len(adata):,} ({100*n_hyp/len(adata):.1f}%)")

    if n_hyp == 0:
        print("  No hypothalamic cells found; proceeding with all cells.")
        return adata

    return adata[mask].copy()


def check_genes(adata):
    """Check which torpor genes are present in the dataset.

    Returns:
        available: list of gene symbols found in adata.var_names
        missing:   list of gene symbols not found
    """
    all_genes = [g for genes in TORPOR_GENES.values() for g in genes]
    available = [g for g in all_genes if g in adata.var_names]
    missing = [g for g in all_genes if g not in adata.var_names]

    print(f"\n=== Gene availability ===")
    print(f"  Found:   {len(available)} / {len(all_genes)}")
    if missing:
        print(f"  Missing: {', '.join(missing)}")
        print("  (Missing genes may use alternate symbols — inspect adata.var_names)")

    return available, missing


def expression_summary(adata, genes, cluster_col, output_dir):
    """Compute per-cluster expression statistics for each torpor gene.

    For each gene-cluster combination, computes:
        - N_cells:           total nuclei in cluster
        - Pct_expressing:    % of nuclei with expression > 0
        - Mean_expr_all:     mean expression across all nuclei
        - Mean_expr_positive: mean expression in expressing nuclei only
        - Max_expr:          maximum expression value

    Also stores per-nucleus binary expression flags in adata.obs for
    downstream co-expression analysis.
    """
    results = []

    for gene in genes:
        if gene not in adata.var_names:
            continue

        # Extract expression vector
        expr = adata[:, gene].X
        if hasattr(expr, "toarray"):
            expr = expr.toarray().flatten()
        else:
            expr = np.array(expr).flatten()

        # Store in obs for co-expression analysis
        adata.obs[f"_expr_{gene}"] = expr
        adata.obs[f"_pos_{gene}"] = expr > 0

        # Per-cluster statistics
        for cluster in adata.obs[cluster_col].unique():
            mask = adata.obs[cluster_col] == cluster
            cluster_expr = expr[mask]

            results.append({
                "Gene": gene,
                "Cluster": cluster,
                "N_cells": int(mask.sum()),
                "Pct_expressing": 100 * (cluster_expr > 0).mean(),
                "Mean_expr_all": float(cluster_expr.mean()),
                "Mean_expr_positive": (
                    float(cluster_expr[cluster_expr > 0].mean())
                    if (cluster_expr > 0).any()
                    else 0.0
                ),
                "Max_expr": float(cluster_expr.max()),
            })

    df = pd.DataFrame(results)
    outpath = os.path.join(output_dir, "expression_summary.csv")
    df.to_csv(outpath, index=False)
    print(f"\n  Saved: {outpath}")

    # Print top-expressing clusters per gene
    print(f"\n=== Top expressing clusters per gene ===")
    for gene in genes:
        if gene not in adata.var_names:
            continue
        gene_df = df[df["Gene"] == gene].sort_values("Pct_expressing", ascending=False)
        top = gene_df.head(5)
        total_pos = int(gene_df["N_cells"].values * (gene_df["Pct_expressing"].values / 100))
        total_pos_actual = int(adata.obs[f"_pos_{gene}"].sum())
        if len(top) > 0 and top.iloc[0]["Pct_expressing"] > 0:
            print(f"\n  {gene} ({total_pos_actual:,} nuclei total):")
            for _, row in top.iterrows():
                if row["Pct_expressing"] > 1:
                    print(
                        f"    {row['Cluster']}: {row['Pct_expressing']:.1f}% "
                        f"(n={row['N_cells']:,})"
                    )
        else:
            print(f"\n  {gene}: No significant expression detected")

    return df


def coexpression_analysis(adata, cluster_col, output_dir):
    """Pairwise co-expression analysis for 16 torpor circuit gene pairs.

    For each pair (gene1, gene2), computes:
        - N_gene1_pos:     nuclei expressing gene1
        - N_gene2_pos:     nuclei expressing gene2
        - N_coexpressing:  nuclei expressing both
        - Pct_of_gene1:    % of gene1+ nuclei that co-express gene2
        - Pct_of_gene2:    % of gene2+ nuclei that co-express gene1

    Also reports the top 5 clusters by co-expression count.
    """
    print(f"\n=== Co-expression analysis ({len(COEXPRESSION_PAIRS)} pairs) ===")

    coexpr_results = []

    for gene1, gene2 in COEXPRESSION_PAIRS:
        if gene1 not in adata.var_names or gene2 not in adata.var_names:
            print(f"\n  {gene1} + {gene2}: SKIPPED (gene not in dataset)")
            continue

        col1 = f"_pos_{gene1}"
        col2 = f"_pos_{gene2}"

        if col1 not in adata.obs or col2 not in adata.obs:
            print(f"\n  {gene1} + {gene2}: SKIPPED (expression not computed)")
            continue

        pos1 = adata.obs[col1]
        pos2 = adata.obs[col2]
        both = pos1 & pos2

        n_gene1 = int(pos1.sum())
        n_gene2 = int(pos2.sum())
        n_both = int(both.sum())

        pct1 = 100 * n_both / n_gene1 if n_gene1 > 0 else 0.0
        pct2 = 100 * n_both / n_gene2 if n_gene2 > 0 else 0.0

        print(f"\n  {gene1}+ : {n_gene1:,} nuclei")
        print(f"  {gene2}+ : {n_gene2:,} nuclei")
        print(f"  Both    : {n_both:,} nuclei ({pct1:.1f}% of {gene1}+)")

        if n_both > 0:
            cluster_dist = adata.obs[both][cluster_col].value_counts().head(5)
            for cluster, count in cluster_dist.items():
                print(f"    {cluster}: {count:,}")

        coexpr_results.append({
            "Gene1": gene1,
            "Gene2": gene2,
            "N_gene1_pos": n_gene1,
            "N_gene2_pos": n_gene2,
            "N_coexpressing": n_both,
            "Pct_of_gene1": round(pct1, 4),
            "Pct_of_gene2": round(pct2, 4),
        })

    if coexpr_results:
        df = pd.DataFrame(coexpr_results)
        outpath = os.path.join(output_dir, "coexpression_results.csv")
        df.to_csv(outpath, index=False)
        print(f"\n  Saved: {outpath}")
        return df

    return None


# ====================================================================
# MAIN
# ====================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze human hypothalamic snRNA-seq data for torpor-associated "
            "gene expression. Designed for the HYPOMAP atlas (Tadross et al., "
            "Nature 2025) but adaptable to other h5ad datasets."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python torpor_hypomap_analysis.py hypomap.h5ad\n"
            "  python torpor_hypomap_analysis.py hypomap.h5ad --output_dir ./results\n"
            "  python torpor_hypomap_analysis.py other_atlas.h5ad --cluster_col subclass\n"
        ),
    )
    parser.add_argument(
        "input",
        help="Path to h5ad file (HYPOMAP or compatible snRNA-seq atlas)",
    )
    parser.add_argument(
        "--output_dir",
        default="./torpor_results",
        help="Output directory for CSV results (default: ./torpor_results)",
    )
    parser.add_argument(
        "--cluster_col",
        default=None,
        help=(
            f"Metadata column for cell type clusters "
            f"(default: '{CLUSTER_COL}' for HYPOMAP)"
        ),
    )
    parser.add_argument(
        "--skip_hyp_filter",
        action="store_true",
        help=(
            "Skip hypothalamus region filtering. Use this for HYPOMAP "
            "(already hypothalamus-only) or if your dataset lacks region annotations."
        ),
    )

    args = parser.parse_args()

    # Validate input
    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print(f"Loading: {args.input}")
    adata = sc.read_h5ad(args.input)
    print(f"Dataset: {adata.shape[0]:,} nuclei x {adata.shape[1]:,} genes")

    # ------------------------------------------------------------------
    # Detect / validate metadata columns
    # ------------------------------------------------------------------
    cluster_cands, region_cands = find_metadata_columns(adata)

    cluster_col = args.cluster_col or (
        cluster_cands[0] if cluster_cands else CLUSTER_COL
    )

    if cluster_col not in adata.obs.columns:
        print(f"\nERROR: Cluster column '{cluster_col}' not found.")
        print(f"Available: {adata.obs.columns.tolist()}")
        print("Re-run with --cluster_col <column_name>")
        sys.exit(1)

    n_clusters = adata.obs[cluster_col].nunique()
    print(f"\nUsing cluster column: '{cluster_col}' ({n_clusters} clusters)")

    # ------------------------------------------------------------------
    # Optional region filtering (not needed for HYPOMAP)
    # ------------------------------------------------------------------
    if not args.skip_hyp_filter:
        adata = filter_hypothalamus(adata, REGION_COL)

    # ------------------------------------------------------------------
    # Check gene availability
    # ------------------------------------------------------------------
    available_genes, missing_genes = check_genes(adata)

    if not available_genes:
        print("\nERROR: No torpor genes found. Check gene symbol format.")
        print(f"Example var_names: {adata.var_names[:10].tolist()}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Run analyses
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("RUNNING ANALYSES")
    print("=" * 60)

    # 1. Per-cluster expression statistics
    expr_df = expression_summary(adata, available_genes, cluster_col, args.output_dir)

    # 2. Pairwise co-expression
    coexpr_df = coexpression_analysis(adata, cluster_col, args.output_dir)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"  Total nuclei analyzed:  {len(adata):,}")
    print(f"  Cell clusters:          {n_clusters}")
    print(f"  Torpor genes queried:   {len(available_genes) + len(missing_genes)}")
    print(f"  Torpor genes found:     {len(available_genes)}")
    if missing_genes:
        print(f"  Torpor genes missing:   {len(missing_genes)} ({', '.join(missing_genes)})")
    print(f"  Co-expression pairs:    {len(COEXPRESSION_PAIRS)}")
    print(f"\nOutputs saved to: {args.output_dir}/")
    print(f"  expression_summary.csv   — per-cluster expression for {len(available_genes)} genes")
    print(f"  coexpression_results.csv — {len(COEXPRESSION_PAIRS)} pairwise co-expression tests")


if __name__ == "__main__":
    main()
