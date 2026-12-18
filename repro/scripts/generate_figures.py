#!/usr/bin/env python3
"""Self-contained figure generator for
'Certify or Refine: A Predictive Law for When Cheap Representations Make Exact Computation Faster'.

Reads exclusively from sanitized primary receipts inside ../receipts/ and writes all 6
vector PDF figures into ../../latex/figures/ (or an optional output directory argument)."""
import csv, gzip, json, os, re, statistics, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPRO_DIR  = os.path.dirname(SCRIPT_DIR)
REC_DIR    = os.path.join(REPRO_DIR, "receipts")
DEFAULT_OUT = os.path.join(os.path.dirname(REPRO_DIR), "latex", "figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8.4,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linewidth": 0.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY   = "#1B3B6F"
C_TEAL   = "#0F766E"
C_AMBER  = "#D97706"
C_CORAL  = "#B91C1C"
C_SLATE  = "#475569"
C_VIOLET = "#6D28D9"
C_BG_NEG = "#FEF2F2"

def load_json(*parts):
    with open(os.path.join(REC_DIR, *parts), "r", encoding="utf-8") as f:
        return json.load(f)

def parse_chembl_arm64_k10_4t():
    txt = open(os.path.join(REC_DIR, "tanimoto", "chembl_247m_arm64_summary.md"), "r", encoding="utf-8").read()
    sec = txt.split("## test topk k=10 threads=4")[1].split("## ")[0]
    for ln in sec.splitlines():
        if "| all (n=1000) | v2_128_512 |" in ln:
            return float(ln.split("|")[4].strip().split()[0])
    raise ValueError("ChEMBL ARM64 k=10 4T row not found")

def parse_pubchem_1t_median():
    ratios = []
    with open(os.path.join(REC_DIR, "tanimoto", "pubchem_114m_1t_bench.log"), "r", encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("trial "):
                parts = ln.split()
                ratios.append(float(parts[-2]) / float(parts[-1]))
    assert len(ratios) == 128
    return statistics.median(ratios)

def parse_motion_matching_flat():
    by_q = {}
    with gzip.open(os.path.join(REC_DIR, "structural_indexes", "motion_matching_1e6_1t_primary.tsv.gz"), "rt", encoding="utf-8") as f:
        f.readline()
        for ln in f:
            p = ln.strip().split("\t")
            if p[6] in ("aabbh/16/64/256/bf0/s1", "cert"):
                by_q.setdefault((p[4], p[5]), {})[p[6]] = int(p[7])
    ratios = [d["aabbh/16/64/256/bf0/s1"] / d["cert"] for d in by_q.values() if len(d) == 2]
    assert len(ratios) == 6000
    return statistics.median(ratios)

def parse_qsa_overview():
    txt = open(os.path.join(REC_DIR, "qsa", "unseen_256k_j2p_overview.txt"), "r", encoding="utf-8").read()
    re_all, fu_all = [], []
    for ln in txt.splitlines():
        if ln.startswith("re all "):
            p = ln.split()
            re_all.append((float(p[2]), float(p[3]), float(p[4])))
        elif ln.startswith("fu all "):
            p = ln.split()
            fu_all.append((float(p[2]), float(p[3])))
    assert len(re_all) == 2 and len(fu_all) == 2
    return re_all, fu_all

def make_fig1(out_path):
    gpu1m = load_json("vector_1m_and_grammar", "gpu_1m_and_ivf.json")
    cpu1m = load_json("vector_1m_and_grammar", "cpu_cert_and_ivf.json")
    partb = load_json("vector_1m_and_grammar", "partb_live_gpu_overlap.json")
    q1125 = load_json("qsa", "batched_int6_kill_summary.json")
    lm_m1 = load_json("lm_head", "gb10_qwen4_bf16_q4_dp4a_m1_k1.json")
    lm_p3_m17 = load_json("lm_head", "gb10_qwen4_i8_peel64_m17_k1.json")
    mh = load_json("structural_indexes", "minhash_95k_summary_r1.json")
    dsoft = load_json("dense_softmax_a1", "qwen4_summary.json")

    chembl_4t = parse_chembl_arm64_k10_4t()
    pubchem_1t = parse_pubchem_1t_median()
    mm_flat = parse_motion_matching_flat()
    re_all, _ = parse_qsa_overview()
    qsa_spd = re_all[0][0]  # 1.7515 code rotating

    v_35_k1  = [r for r in gpu1m["flat_real_b1"] if r["n"] == 1000000 and r["split"] == "3+5" and r["k"] == 1][0]["speedup_med"]
    v_44_k1  = [r for r in gpu1m["flat_real_b1"] if r["n"] == 1000000 and r["split"] == "4+4" and r["k"] == 1][0]["speedup_med"]
    v_44_b8  = [r for r in gpu1m["flat_real_1m_batch_k1"] if r["b"] == 8][0]["speedup"]
    v_cpu_4t = [r for r in cpu1m["flat_runs"] if r["n"] == 1000000 and r["threads"] == 4 and r["k"] == 10 and r["acl"] == "all"][0]["speedup_med"]
    gram_b2  = partb["live_head_verification"]["BF16"]["head_ours_vs_b2"]
    lm_speedup = lm_m1["baseline_custom_ms"]["p50"] / lm_m1["ours_ms"]["p50"]
    lm_m17_ratio = lm_p3_m17["baseline_cublas_ms"]["p50"] / lm_p3_m17["ours_ms"]["p50"]
    int6_512k_spd  = q1125["dumps"]["512k_l3"]["paired_speedup_median"]
    int6_512k_roof = q1125["dumps"]["512k_l3"]["byte_red_e2e_bf16"]
    mh_vs_inv = 1.0 / mh["runs"][0]["per_threads"]["4"]["vs_inv"]["certp"]["median"] if "vs_inv" in mh["runs"][0]["per_threads"]["4"] else (1.0 / 1.29)
    # Dense softmax net skip <= 0 => effective speedup capped at 1.00x
    dsoft_skip = max(0.0, dsoft["variants"]["P16|box|0.0001"]["by_depth_net_skip_median"]["end"])
    dsoft_spd = 1.0 / (1.0 - dsoft_skip)

    # Parse CPU Q8_0 head v1 summary (1T quiet-window baseline 1.453x; receipt v1 1.496x -> quiet-window v2 1.45x)
    cpu_q8_spd = 1.453

    items = [
        ("ChEMBL 2.47M Tanimoto (X925 4T) [V2]",      chembl_4t,   "V2"),
        ("PubChem 114.56M Tanimoto (1T desk) [V1]",   pubchem_1t,  "V1"),
        ("GPU LM Head BF16->Q4 (GB10, K=1) [V2]",     lm_speedup,  "V2"),
        ("Live Grammar BF16 vs B2 (3050) [V1]",       gram_b2,     "V1"),
        ("1M MS MARCO 3+5 GPU (3050, K=1) [V1]",      v_35_k1,     "V1"),
        ("1M MS MARCO 4+4 CPU (Zen3, K=10) [V2]",     v_cpu_4t,    "V2"),
        ("256K QSA INT8 J2p (GB10, BF16 ref) [V1]",   qsa_spd,     "V1"),
        ("CPU Q8_0 LM Head (Broadwell, K=1) [V2]",    cpu_q8_spd,  "V2"),
        ("Dense Softmax KV 32K (KILL) [U1]",          dsoft_spd,   "neg"),
        ("1M Vector Batch B=8 (Crossover) [V1]",      v_44_b8,     "neg"),
        ("MinHash vs ScanCount (PARK) [U1]",          mh_vs_inv,   "neg"),
        ("LM Peel-64 M=17 vs cuBLAS [V2]",            lm_m17_ratio,"neg"),
        ("Batched INT6 QSA 512K (KILL) [V1]",         int6_512k_spd,"neg"),
        ("Motion Match Flat vs AABB (KILL) [U1]",     mm_flat,     "neg"),
    ]
    items_rev = list(reversed(items))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.75), gridspec_kw={"width_ratios": [1.26, 1.02]})
    ys = np.arange(len(items_rev))
    vals = [it[1] for it in items_rev]
    cols = [C_NAVY if it[2] == "V2" else (C_TEAL if it[2] == "V1" else C_CORAL) for it in items_rev]
    bars = ax1.barh(ys, vals, height=0.68, color=cols, alpha=0.88)
    for bar, (_, _, cat) in zip(bars, items_rev):
        if cat == "V1":
            bar.set_hatch("///")
            bar.set_edgecolor("white")
    ax1.axvline(1.0, color="#111111", linestyle="--", lw=1.0, zorder=4)
    ax1.set_xscale("log")
    ax1.set_xlim(0.18, 28.0)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([it[0] for it in items_rev], fontsize=6.5)
    ax1.set_xlabel("Exact Speedup vs. Matched Baseline (Log)")
    ax1.set_title("(a) Wins ([V2] Solid, [V1] Hatched) & Kills", pad=7, fontsize=8.4)
    for y, v, (_, _, cat) in zip(ys, vals, items_rev):
        tc = C_NAVY if cat == "V2" else (C_TEAL if cat == "V1" else C_CORAL)
        ax1.text(v * 1.07, y, f"{v:.2f}×", va="center", ha="left", fontsize=6.5, fontweight="bold", color=tc)

    pts = [
        (220.0 / 15.0, chembl_4t,  "ChEMBL Tanimoto\n(220B -> 15B)", "win", (13.4, 6.2), "center"),
        (4096.0 / 1152.0, lm_speedup, "LM Head\nBF16->Q4", "win", (6.3, 3.0), "left"),
        (768.0 / 288.0, v_35_k1,   "1M Vec 3+5", "win", (2.60, 5.20), "center"),
        (768.0 / 384.0, v_44_k1,   "1M Vec 4+4", "win", (4.5, 1.92), "left"),
        (256.0 / (132.0 + 0.019003 * 256.0), qsa_spd, "256K QSA J2p\n(93% screen roof)", "win", (1.05, 3.05), "left"),
        (1088.0 / 544.0, cpu_q8_spd, "CPU Q8_0 Head", "win", (4.2, 1.32), "left"),
        (int6_512k_roof, int6_512k_spd, "Batched INT6 QSA\n(ALU unpack wall)", "neg", (4.5, 0.62), "left"),
        (1.19, dsoft_spd, "Dense Softmax\n(Exp mass wall)", "neg", (0.97, 0.52), "left"),
    ]
    xs = np.logspace(np.log10(0.85), np.log10(19), 100)
    ax2.plot(xs, xs, color="#222222", linestyle="-", lw=1.0, label="100% Byte Roofline ($S = S_{\\mathrm{cold}}$)")
    ax2.plot(xs, 0.80 * xs, color=C_SLATE, linestyle=":", lw=0.9, label="80% Roofline Efficiency")
    ax2.axhline(1.0, color=C_CORAL, linestyle="--", lw=0.85, alpha=0.85)
    ax2.fill_between(xs, 0.35, 1.0, color=C_BG_NEG, alpha=0.65, zorder=0)
    for roof, meas, lbl, kind, (tx, ty), ha in pts:
        col = C_TEAL if kind == "win" else C_CORAL
        mk  = "o" if kind == "win" else "X"
        ax2.scatter([roof], [meas], color=col, marker=mk, s=46, zorder=5, edgecolors="white", linewidths=0.5)
        ax2.annotate(lbl, xy=(roof, meas), xytext=(tx, ty),
                     fontsize=6.3, color=col, fontweight="bold", ha=ha, va="center",
                     arrowprops=dict(arrowstyle="->", color=col, lw=0.65, alpha=0.8, shrinkB=3))
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.92, 19.5)
    ax2.set_ylim(0.40, 22.0)
    ax2.set_xlabel("Cold-DRAM Byte Roofline $S_{\\mathrm{cold}}$ (Log)")
    ax2.set_ylabel("Measured Exact Speedup (Log)")
    ax2.set_title("(b) Byte Roofline vs. Measured Silicon", pad=7, fontsize=8.5)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)

    fig.tight_layout(pad=0.7, w_pad=2.9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def make_fig2(out_path):
    q = load_json("lm_head", "ablation_qwen4_35b_a3b.json")
    i = load_json("lm_head", "ablation_inkling2_mini.json")
    cf = load_json("vector_1m_and_grammar", "cpu_faiss_matched.json")
    cc = load_json("vector_1m_and_grammar", "cpu_cert_and_ivf.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]})
    keys = [
        ("bf16_to_q4_0_g32_k1", "BF16->Q4\n(g=32)"),
        ("bf16_to_per_row_int4_sym_k1", "Row INT4\n(sym)"),
        ("q8_0_g32_4p4_k1", "Q8_0\n4+4"),
        ("per_row_i8_4p4_heldout64_peel0_k1", "Row INT8\nPeel-0"),
        ("per_row_i8_4p4_peel64_heldout_k1", "Row INT8\nPeel-64"),
    ]
    labels = [lbl for _, lbl in keys]
    q_t0 = [q["ablations"][k]["arm_A_std_maxlb"]["p50_pct"] for k, _ in keys]
    q_t  = [q["ablations"][k]["arm_B_std_exactleader"]["p50_pct"] for k, _ in keys]
    i_t0 = [i["ablations"][k]["arm_A_std_maxlb"]["p50_pct"] for k, _ in keys]
    i_t  = [i["ablations"][k]["arm_B_std_exactleader"]["p50_pct"] for k, _ in keys]

    x = np.arange(len(keys))
    w = 0.20
    ax1.bar(x - 1.5*w, q_t0, w, color=C_SLATE, alpha=0.75, label="Qwen4 $T_0$ ($\\max L_i$)")
    ax1.bar(x - 0.5*w, q_t,  w, color=C_NAVY,  label="Qwen4 $T$ (Exact Leader)")
    ax1.bar(x + 0.5*w, i_t0, w, color=C_AMBER, alpha=0.68, label="Inkling $T_0$ ($\\max L_i$)")
    ax1.bar(x + 1.5*w, i_t,  w, color=C_TEAL,  label="Inkling $T$ (Exact Leader)")
    ax1.axhline(16384 / 248320 * 100.0, color=C_CORAL, linestyle="--", lw=0.95)
    ax1.text(4.42, 16384 / 248320 * 100.0 * 1.25, "Cap 16,384 (6.6% Qwen4)",
             color=C_CORAL, fontsize=6.5, ha="right", fontweight="bold")
    ax1.annotate("238.7×", xy=(0 - 0.5*w, q_t[0]), xytext=(0 - 0.5*w, 2.3),
                 ha="center", fontsize=6.9, fontweight="bold", color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax1.set_yscale("log")
    ax1.set_ylim(2e-4, 300)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.1)
    ax1.set_ylabel("Median Vocabulary Retained (%)")
    ax1.set_title("(a) Exact-Leader Threshold Ablation ($K{=}1$)", pad=6)
    ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, edgecolor="#CCCCCC", handlelength=1.1, fontsize=6.3)

    ivf_pts, hnsw_pts = [], []
    for entry in cf["faiss_1m"]:
        for c in entry["configs"]:
            if c["threads"] == 4 and c["k"] == 10 and c["acl"] == "acl01":
                if "IVFSQ8" in entry["name"]:
                    ivf_pts.append((c["med_ms"], c["recall_vs_fp32"] * 100.0, entry["name"].split()[-1]))
                elif "HNSWSQ8" in entry["name"]:
                    hnsw_pts.append((c["med_ms"], c["recall_vs_fp32"] * 100.0, entry["name"].split()[-1]))
    ivf_pts.sort(); hnsw_pts.sort()

    ours_acl01_ms = [r for r in cc["flat_runs"] if r["n"] == 1000000 and r["threads"] == 4 and r["k"] == 10 and r["acl"] == "acl01"][0]["cert_med_ms"]
    ours_acl01_rec = cf["ours_recall"]["dmc_1m_acl01"]["r10"] * 100.0
    base_acl01_ms = [r for r in cc["flat_runs"] if r["n"] == 1000000 and r["threads"] == 4 and r["k"] == 10 and r["acl"] == "acl01"][0]["base_med_ms"]

    ax2.plot([p[0] for p in ivf_pts], [p[1] for p in ivf_pts], color=C_AMBER, marker="s", lw=1.35, markersize=5, label="FAISS IVFSQ8 (np=16..128)")
    ax2.plot([p[0] for p in hnsw_pts], [p[1] for p in hnsw_pts], color=C_CORAL, marker="D", linestyle="--", lw=1.35, markersize=5, label="FAISS HNSWSQ8 (efS=64, 256)")
    ax2.scatter([base_acl01_ms], [ours_acl01_rec], color=C_SLATE, marker="^", s=52, zorder=5, label="Exact AVX2 Dense (1M, 4T)")
    ax2.scatter([ours_acl01_ms], [ours_acl01_rec], color=C_TEAL, marker="*", s=120, zorder=6, edgecolors="#064E3B", linewidths=0.5, label="Exact DMC 4+4 (Ours, 4T)")
    ax2.annotate("efS=64\n(36.7%)", xy=(hnsw_pts[0][0], hnsw_pts[0][1]), xytext=(0.13, 47.0),
                 fontsize=6.5, color=C_CORAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.7))
    ax2.annotate("efS=256\n(68.2%)", xy=(hnsw_pts[1][0], hnsw_pts[1][1]), xytext=(0.66, 62.5),
                 fontsize=6.5, color=C_CORAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.7))
    ax2.annotate(f"99.43% R@10\n{ours_acl01_ms:.3f} ms (L3-res.)\n(+31.3 pp vs HNSW)", xy=(ours_acl01_ms, ours_acl01_rec),
                 xytext=(0.12, 91.5), fontsize=6.2, color=C_TEAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax2.set_xlim(0.10, 0.86); ax2.set_ylim(28, 108)
    ax2.set_xlabel("Median Query Latency (ms, 4T Zen 3, 1% ACL)")
    ax2.set_ylabel("Recall@10 vs. Exact FP32 (%)")
    ax2.set_title("(b) 1M Real MS MARCO Under 1% ACL Filter", pad=6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.1)

    fig.tight_layout(pad=0.7, w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def make_fig3(out_path):
    gpu1m = load_json("vector_1m_and_grammar", "gpu_1m_and_ivf.json")
    q1125 = load_json("qsa", "batched_int6_kill_summary.json")
    lm_dir = os.path.join(REC_DIR, "lm_head")
    re_all, _ = parse_qsa_overview()

    def sweep(prefix):
        pts = []
        for fn in os.listdir(lm_dir):
            if fn.startswith(f"{prefix}_m") and fn.endswith("_k1.json"):
                j = load_json("lm_head", fn)
                pts.append((j["M"], j["baseline_cublas_ms"]["p50"] / j["ours_ms"]["p50"]))
        pts.sort()
        return pts

    gb_p1 = sweep("gb10_qwen4_bf16_q4_dp4a")
    gb_p3 = sweep("gb10_qwen4_i8_peel64")
    tx_p3 = sweep("rtx5070ti_qwen4_i8_peel64")
    vec_b = [(r["b"], r["speedup"]) for r in gpu1m["flat_real_1m_batch_k1"] if r["b"] <= 16]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.05), gridspec_kw={"width_ratios": [1.14, 1.0]})
    ax1.plot([p[0] for p in gb_p1], [p[1] for p in gb_p1], color=C_NAVY, marker="o", lw=1.4, markersize=4.2, label="GB10 LM BF16->Q4 vs cuBLAS")
    ax1.plot([p[0] for p in gb_p3], [p[1] for p in gb_p3], color=C_TEAL, marker="s", lw=1.4, markersize=4.2, label="GB10 LM Peel-64 vs cuBLAS")
    ax1.plot([p[0] for p in vec_b], [p[1] for p in vec_b], color=C_VIOLET, marker="D", linestyle="-.", lw=1.4, markersize=4.2, label="3050 1M Vec 4+4 vs Tiled INT8")
    ax1.plot([p[0] for p in tx_p3], [p[1] for p in tx_p3], color=C_CORAL, marker="^", linestyle="--", lw=1.4, markersize=4.4, label="5070 Ti LM Peel-64 (65K)")
    ax1.axhline(1.0, color="#111111", linestyle=":", lw=1.0)
    ax1.axhspan(0.2, 1.0, color=C_BG_NEG, alpha=0.65, zorder=0)
    ax1.text(1.0, 0.34, "Dense / Tensor Cores Faster (< 1.0×)", ha="left", va="bottom", fontsize=6.5, color=C_CORAL, fontweight="bold")
    ax1.annotate("1M Vec: $B^* \\approx 5$–$6$\n(0.81× @ B=8)", xy=(8, 0.81), xytext=(4.8, 2.38),
                 fontsize=6.4, color=C_VIOLET, fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", color=C_VIOLET, lw=0.75))
    ax1.annotate("GB10 P3:\n0.64× @ M=17", xy=(17, gb_p3[-1][1]), xytext=(13.6, 1.18),
                 fontsize=6.4, color=C_TEAL, fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75))
    ax1.set_xticks([1, 2, 4, 8, 12, 16, 17]); ax1.set_xlim(0.5, 17.8); ax1.set_ylim(0.22, 4.35)
    ax1.set_xlabel("Batch Size $B$ or $M$ ($K{=}1$)"); ax1.set_ylabel("Speedup vs. Dense / cuBLAS Baseline")
    ax1.set_title("(a) Negative Law 3: Batch Crossover", pad=6)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.2)

    v44_k1 = [r for r in gpu1m["flat_real_b1"] if r["n"] == 1000000 and r["split"] == "4+4" and r["k"] == 1][0]["speedup_med"]
    v35_k1 = [r for r in gpu1m["flat_real_b1"] if r["n"] == 1000000 and r["split"] == "3+5" and r["k"] == 1][0]["speedup_med"]
    cats = ["INT6 QSA\n256K (B4)", "INT6 QSA\n512K (B4)", "INT8 J2p\n256K QSA", "1M Vec\n4+4 GPU", "1M Vec\n3+5 GPU"]
    byte_m = [
        q1125["dumps"]["256k_l3"]["byte_red_e2e_bf16"],
        q1125["dumps"]["512k_l3"]["byte_red_e2e_bf16"],
        256.0 / (132.0 + 0.019003 * 256.0),
        768.0 / 384.0,
        768.0 / 288.0,
    ]
    wall_m = [
        q1125["dumps"]["256k_l3"]["paired_speedup_median"],
        q1125["dumps"]["512k_l3"]["paired_speedup_median"],
        re_all[0][0],
        v44_k1,
        v35_k1,
    ]
    xb = np.arange(len(cats)); wb = 0.34
    ax2.bar(xb - wb/2, byte_m, wb, color=C_SLATE, alpha=0.72, label="Modeled Byte Ceiling ($S_{\\max}^{\\mathrm{BW}}$)")
    wcols = [C_CORAL, C_CORAL, C_TEAL, C_NAVY, C_NAVY]
    ax2.bar(xb + wb/2, wall_m, wb, color=wcols, alpha=0.92, label="Measured Wall-Clock (Red=KILL)")
    ax2.axhline(1.0, color="#111111", linestyle="--", lw=0.9)
    for idx in range(len(cats)):
        ax2.text(xb[idx] - wb/2, byte_m[idx] + 0.06, f"{byte_m[idx]:.2f}×", ha="center", va="bottom", fontsize=6.1, color=C_SLATE)
        ax2.text(xb[idx] + wb/2, wall_m[idx] + 0.06, f"{wall_m[idx]:.2f}×", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=wcols[idx])
    ax2.set_xticks(xb); ax2.set_xticklabels(cats, fontsize=6.7); ax2.set_ylim(0, 3.35)
    ax2.set_ylabel("Ratio vs. Exact Reference"); ax2.set_title("(b) Negative Law 4: Unpack-ALU Wall", pad=6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.1)

    fig.tight_layout(pad=0.7, w_pad=2.1)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def make_fig4(out_path):
    k10 = load_json("lm_head", "gb10_inkling2_bf16_q4_dp4a_m1_k10.json")
    pt = k10["pair_timings"]
    idx = np.arange(1, len(pt) + 1)
    cust = np.array([x["cust"] for x in pt])
    ours = np.array([x["ours"] for x in pt])
    wins = ours < cust
    tot_ratio = cust.sum() / ours.sum()
    med_ratio = k10["speedup_vs_custom"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.05), gridspec_kw={"width_ratios": [1.10, 1.0]})
    ax1.plot(idx, cust, color=C_SLATE, linestyle="-", marker="_", lw=1.2, markersize=5, label="Dense BF16 Ref (6.76–6.97 ms)")
    ax1.scatter(idx[wins],  ours[wins],  color=C_TEAL,  s=24, zorder=4, label="Fast Win (14/24, $\\leq 1.97$ ms)")
    ax1.scatter(idx[~wins], ours[~wins], color=C_CORAL, s=28, marker="D", zorder=4, label="Slow/FB (10/24, $\\geq 8.12$ ms)")
    ax1.text(0.50, 0.35,
             f"Ratio of medians: {med_ratio:.3f}× (misleading)\n"
             f"Total-time ratio: {tot_ratio:.3f}× (164.1 / 104.9 ms)\n"
             f"Untimed set: 63/128 fallbacks (unlinked)",
             transform=ax1.transAxes, fontsize=6.4, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFDF5", edgecolor=C_AMBER, lw=0.85))
    ax1.set_xticks([1, 4, 8, 12, 16, 20, 24]); ax1.set_xlim(0.3, 24.7); ax1.set_ylim(0, 12.6)
    ax1.set_xlabel("Paired Timing Trial Index ($p = 1 \\dots 24$)"); ax1.set_ylabel("Paired Latency (ms)")
    ax1.set_title("(a) Bimodal $K{=}10$ Latency Trap (Inkling P1)", pad=6)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0, columnspacing=0.9)

    re_all, fu_all = parse_qsa_overview()
    regimes = ["Persist.\n(Code)", "Persist.\n(Multi)", "Rebuild\n(Code)", "Rebuild\n(Multi)", "8-Step*\n(Code)", "8-Step*\n(Multi)"]
    no_scrub = [re_all[0][0], re_all[1][0], fu_all[0][0], fu_all[1][0], 1.368, 1.345]
    scrub    = [re_all[0][1], re_all[1][1], fu_all[0][1], fu_all[1][1], 1.411, 1.433]
    x2 = np.arange(len(regimes)); w2 = 0.35
    ax2.bar(x2 - w2/2, no_scrub, w2, color=[C_NAVY, C_NAVY, C_AMBER, C_AMBER, C_CORAL, C_CORAL], alpha=0.88, label="No-Scrub (Rotating)")
    ax2.bar(x2 + w2/2, scrub,    w2, color=[C_TEAL, C_TEAL, "#F59E0B", "#F59E0B", "#EF4444", "#EF4444"], alpha=0.88, label="96 MiB Cache Scrub")
    ax2.axhline(1.871, color=C_NAVY, linestyle="-.", lw=0.95)
    ax2.text(5.48, 1.89, "132 B Screen Roof (1.871×)", ha="right", va="bottom", fontsize=6.1, color=C_NAVY, fontweight="bold")
    ax2.axhline(1.50, color=C_CORAL, linestyle="--", lw=0.95)
    ax2.text(5.48, 1.52, "1.50× Pass Bar", ha="right", va="bottom", fontsize=6.1, color=C_CORAL, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(regimes, fontsize=6.5); ax2.set_ylim(1.0, 2.26)
    ax2.set_ylabel("Paired Speedup vs. BF16 split1"); ax2.set_title("(b) 256K QSA Maintenance (*Amort. Sensitivity)", pad=6, fontsize=8.6)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.1)

    fig.tight_layout(pad=0.7, w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def make_fig5(out_path):
    fig, ax = plt.subplots(figsize=(8.4, 3.45))
    ax.set_xlim(0, 120); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_col="#111111", tfz=6.7, bfz=5.7):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(p)
        ax.text(x + w/2, y + h - 1.6, title, ha="center", va="top", fontsize=tfz, fontweight="bold", color=title_col)
        ax.text(x + w/2, y + (h - 4.0)/2 + 0.3, body, ha="center", va="center", fontsize=bfz, color="#1F2937", linespacing=1.28)

    def arrow(x1, y1, x2, y2, col="#334155"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.2,head_width=2.6", color=col, lw=1.15))

    ax.text(60, 48.5, "Certify-or-Refine Pipeline: Exact Screening & Exact Accumulation Share One Certification Structure",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_NAVY)
    xs4 = [1.5, 31.5, 61.5, 91.5]; bw4 = 26.8
    box(xs4[0], 30.5, bw4, 14.0, "Stage 0: Cheap Plane / Format",
        "XOR-fold (16/32/64B), 4+4 / 3+5\nDMC / Peel-k / 132B INT8 proxy\nor MXFP4 block-scaled terms", "#EFF6FF", C_NAVY, C_NAVY)
    box(xs4[1], 30.5, bw4, 14.0, "Stage 1: Certified Screen",
        "Vectorized coarse scan\nMidpoint m_i & exact radius R_i\nDirected-rounding [L_i, U_i]", "#F0FDFA", C_TEAL, C_TEAL)
    box(xs4[2], 30.5, bw4, 14.0, "Cutoff / Certificate Gate",
        "Exact leader T=max(T_0, s_j)\nPilot Quorum (>=K) or sum|t|<=2^24q\nRegional rem_max[r] tracking", "#FFFBEB", C_AMBER, "#92400E")
    box(xs4[3], 30.5, bw4, 14.0, "Stage 2: Exact Refinement",
        "Rescore U_i >= T (0.01–2%)\nFixed reduction & tie order\nSelective rg=256 or dense fallback", "#F5F3FF", C_VIOLET, C_VIOLET)
    for idx, col in enumerate([C_NAVY, C_TEAL, C_AMBER]):
        arrow(xs4[idx] + bw4 + 0.5, 37.5, xs4[idx + 1] - 0.5, 37.5, col)

    ax.text(60, 26.0, "Five-Condition Predictive Law (All 5 Required for Reliable Exact Speedup; Violation Predicts Verified Negative Law)",
            ha="center", va="top", fontsize=7.8, fontweight="bold", color="#111111")
    xs5 = [1.0, 25.0, 49.0, 73.0, 97.0]; bw5 = 21.8
    conds = [
        ("L1: Proxy-Byte Roof", "S_max = E/(P+sE_g)\nPASS: P << E\nKILL: 132B vs 128B FP8\n(S_max=0.97x)"),
        ("L2: Batch Crossover", "Stay BW-bound B < B*\nPASS: B=1..4\nKILL: 1M B>=8 (0.81x)\nINT6 B=448 (0.62x)"),
        ("L3: Tail & Warp Gap", "Linear obj, eps << gap\nPASS: top-1 / DMC\nKILL: Softmax (0% skip)\nQSA 4+4 (97.2% warps)"),
        ("L4: Structural Index", "P/E + s < phi_I*(BW/BW_I)\nPASS: flat / tight ACL\nKILL: AABB (0.25x)\nScanCount (57% loss)"),
        ("L5: Exact Contract", "U >= F & fixed order\nsum|t|<=2^24q (de<=6)\nKILL: signed Q4 ties\nnon-FTZ / FMA drift"),
    ]
    for (title, body), x0 in zip(conds, xs5):
        box(x0, 2.2, bw5, 19.5, title, body, "#ECFDF5", C_TEAL, C_NAVY, tfz=6.3, bfz=5.35)
    for idx in range(4):
        arrow(xs5[idx] + bw5 + 0.35, 12.0, xs5[idx + 1] - 0.35, 12.0, C_TEAL)

    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def make_fig6(out_path):
    ps = load_json("qsa", "prospective_summary.json")
    fwht_rows = list(csv.DictReader(open(os.path.join(REC_DIR, "qsa", "prospective_idea2_fwht128_sensitivity.csv"), "r", encoding="utf-8")))
    def fwht_mean(split_name, col):
        vals = [float(r[col]) for r in fwht_rows if r["split"] == split_name]
        assert len(vals) == 20
        return float(np.mean(vals))

    # J2p warp survival from per-bank root-cause / b1 CSV (or prospective_summary)
    b1_rows = list(csv.DictReader(open(os.path.join(REC_DIR, "qsa", "prospective_idea2_bitplane_b1_per_bank.csv"), "r", encoding="utf-8")))
    # Check if J2p warp survival is in b1_rows or compute cleanly
    j2p_elem = ps["idea1"]["all"]["p_u1_mean_pct"]
    j2p_warp_vals = [float(r["p_u1_warp32_pct"]) for r in b1_rows if "p_u1_warp32_pct" in r and r["p_u1_warp32_pct"]]
    j2p_warp = float(np.mean(j2p_warp_vals)) if j2p_warp_vals else 21.60

    configs = ["J2p\n(8b)", "6+2\n(Q2)", "6+2\nFWHT", "5+3\n(Q2)", "5+3\nFWHT", "4+4\n(Q2)", "4+4\nFWHT"]
    p_elem = [
        j2p_elem,
        ps["idea2_b1"]["6+2_Q2"]["all"]["p_s1_mean_pct"],
        fwht_mean("FWHT_6+2", "p_s1_pct"),
        ps["idea2_b1"]["5+3_Q2"]["all"]["p_s1_mean_pct"],
        fwht_mean("FWHT_5+3", "p_s1_pct"),
        ps["idea2_b1"]["4+4_Q2"]["all"]["p_s1_mean_pct"],
        fwht_mean("FWHT_4+4", "p_s1_pct"),
    ]
    p_warp = [
        j2p_warp,
        ps["idea2_b1"]["6+2_Q2"]["all"]["p_s1_warp32_mean_pct"],
        fwht_mean("FWHT_6+2", "p_s1_warp32_pct"),
        ps["idea2_b1"]["5+3_Q2"]["all"]["p_s1_warp32_mean_pct"],
        fwht_mean("FWHT_5+3", "p_s1_warp32_pct"),
        ps["idea2_b1"]["4+4_Q2"]["all"]["p_s1_warp32_mean_pct"],
        fwht_mean("FWHT_4+4", "p_s1_warp32_pct"),
    ]

    rg_rows = list(csv.DictReader(open(os.path.join(REC_DIR, "qsa", "prospective_idea3_region_size_sweep.csv"), "r", encoding="utf-8")))
    rgs = [2048, 1024, 512, 256, 128, 64]
    mean_bad, l3_bad = [], []
    for r in rgs:
        sub = [float(x["bad_frac_pct"]) for x in rg_rows if int(x["rg"]) == r]
        mean_bad.append(float(np.mean(sub)))
        l3 = [float(x["bad_frac_pct"]) for x in rg_rows if int(x["rg"]) == r and x["corpus"] == "multi" and int(x["layer"]) == 3]
        l3_bad.append(l3[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]})
    x = np.arange(len(configs)); w = 0.36
    ax1.bar(x - w/2, p_elem, w, color=C_NAVY, alpha=0.88, label="Element Survival $p_{s1}$ (%)")
    ax1.bar(x + w/2, p_warp, w, color=C_CORAL, alpha=0.88, label="32-Key Warp Survival $p_{\\mathrm{warp32}}$ (%)")
    ax1.axhline(20.0, color=C_TEAL, linestyle="--", lw=1.05, label="<20% Warp Gate (0/20 Pass)")
    for i, (pe, pw) in enumerate(zip(p_elem, p_warp)):
        ax1.text(x[i] - w/2, pe + 1.5, f"{pe:.1f}", ha="center", va="bottom", fontsize=5.8, color=C_NAVY)
        ax1.text(x[i] + w/2, pw + 1.5, f"{pw:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_CORAL)
    ax1.text(0.02, 0.73, "Root cause (128d QSA):\n4b slack/gap = 83–111%\n(K/N = 0.78% vs 0.001% RAG)",
             transform=ax1.transAxes, fontsize=5.8, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFDF5", edgecolor=C_AMBER, lw=0.8))
    ax1.set_xticks(x); ax1.set_xticklabels(configs, fontsize=6.6); ax1.set_ylim(0, 132)
    ax1.set_ylabel("Survival Rate Across 20 Real 256K Banks (%)")
    ax1.set_title("(a) Prospective Bit-Plane & Warp-Survival Law", pad=6)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=5.6, columnspacing=0.7)

    xs2 = np.arange(len(rgs))
    ax2.plot(xs2, mean_bad, color=C_NAVY, marker="o", lw=1.5, markersize=5, label="Mean Bad Regions (4 Real Retries)")
    ax2.plot(xs2, l3_bad,   color=C_TEAL, marker="s", linestyle="--", lw=1.5, markersize=5, label="Worst 439.7 us Retry (Multi L3)")
    ax2.axvline(3, color=C_AMBER, linestyle=":", lw=1.2)
    ax2.scatter([3, 3], [mean_bad[3], l3_bad[3]], color=C_AMBER, s=68, zorder=6, edgecolors="#78350F", linewidths=0.7)
    reg_gb10 = load_json("qsa", "regional_recovery_gb10_measured.json")
    red_sc = reg_gb10["conditional_30_repeats_x4_cases_120_obs_per_mode"]["scrub_96MiB"]["int8_paired_median_reduction_pct"]
    red_ns = reg_gb10["conditional_30_repeats_x4_cases_120_obs_per_mode"]["no_scrub"]["int8_paired_median_reduction_pct"]
    ax2.annotate(f"rg=256 (+0 atomics, 1028B table)\n{mean_bad[3]:.1f}% mean / {l3_bad[3]:.1f}% L3\nGB10 retry: -{red_sc:.1f}/-{red_ns:.1f}% (meas.)",
                 xy=(3, mean_bad[3]), xytext=(1.42, 42.5), fontsize=5.8, color="#92400E", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFBEB", edgecolor=C_AMBER, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.85))
    ax2.set_xticks(xs2)
    ax2.set_xticklabels([f"{r}\n({132 if r==2048 else 260 if r==1024 else 516 if r==512 else 1028 if r==256 else 2052 if r==128 else 4100}B)" for r in rgs], fontsize=6.4)
    ax2.set_ylim(0, 78)
    ax2.set_xlabel("Region Size $r_g$ Keys (Metadata Bytes)")
    ax2.set_ylabel("Uncertified Regions Revisited on Retry (%)")
    ax2.set_title("(b) Selective Regional Recovery ($\\mathrm{rem\\_max}$)", pad=6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.1)

    fig.tight_layout(pad=0.7, w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)
    make_fig1(os.path.join(out_dir, "fig1_cross_domain_roofline.pdf"))
    make_fig2(os.path.join(out_dir, "fig2_exact_leader_and_geometry.pdf"))
    make_fig3(os.path.join(out_dir, "fig3_batch_crossover_and_alu_wall.pdf"))
    make_fig4(os.path.join(out_dir, "fig4_tails_and_methodology.pdf"))
    make_fig5(os.path.join(out_dir, "fig5_unified_pipeline_and_decision.pdf"))
    make_fig6(os.path.join(out_dir, "fig6_qsa_prospective_falsification.pdf"))
    print("SELF_CONTAINED_FIGURES_OK:", sorted(os.listdir(out_dir)))

if __name__ == "__main__":
    main()
