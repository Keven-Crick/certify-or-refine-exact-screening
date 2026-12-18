#!/usr/bin/env python3
"""Self-contained independent verification suite for
'Certify or Refine: A Predictive Law for When Cheap Representations Make Exact Computation Faster'.

Uses Python standard library only. Verifies all primary receipts, all 5 Lean 4 proof modules
and verification logs, analytical theorems/counterexamples, and SHA256SUMS manifest."""
import csv, gzip, hashlib, json, math, os, random, re, statistics, struct

ROOT = os.path.dirname(os.path.abspath(__file__))
REC  = os.path.join(ROOT, "receipts")
LEAN = os.path.join(ROOT, "lean")

def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]

def f32_hex(x):
    return f"{struct.unpack('<I', struct.pack('<f', float(x)))[0]:08x}"

def f32_add(a, b):
    return f32(f32(a) + f32(b))

def check_tanimoto():
    txt_arm = open(os.path.join(REC, "tanimoto/chembl_247m_arm64_summary.md"), encoding="utf-8").read()
    assert "| all (n=1000) | v2_128_512 | 0.968 | 11.48 " in txt_arm
    assert "| all (n=1000) | v2_128_512 | 1.505 | 11.33 " in txt_arm
    txt_x86 = open(os.path.join(REC, "tanimoto/chembl_247m_x86_summary.md"), encoding="utf-8").read()
    assert "10.54" in txt_x86 and "7.89" in txt_x86
    cf = json.loads(open(os.path.join(REC, "tanimoto/chemfp_50k_test_summary.json"), encoding="utf-8").read())
    assert cf["exact"]["v2_128_512"] == [70000, 70000]
    ratios = []
    for ln in open(os.path.join(REC, "tanimoto/pubchem_114m_1t_bench.log"), encoding="utf-8"):
        if ln.startswith("trial "):
            p = ln.split()
            ratios.append(float(p[-2]) / float(p[-1]))
    assert len(ratios) == 128 and abs(statistics.median(ratios) - 2.9038) < 1e-3
    print("[PASS] Tanimoto: ChEMBL 2.47M (11.48x 4T / 11.33x 1T ARM64; 10.54x/7.89x x86), chemfp 5.2, PubChem 114.56M 1T (2.904x across 128 trials)")

def check_lm_head():
    lm = os.path.join(REC, "lm_head")
    ret_c = exc_c = ret_n = exc_n = ret_f = exc_f = 0
    for fn in sorted(os.listdir(lm)):
        if fn.startswith("audit_cuda_") and fn.endswith(".json"):
            j = json.loads(open(os.path.join(lm, fn), encoding="utf-8").read())
            assert j["violations_lower"] == 0 and j["violations_upper"] == 0 and j["fallback_queries"] == 0
            if "_ggml_" in fn:
                exc_f += 1; exc_n += j["N_queries"]; exc_c += j["total_rows_checked"]
            else:
                ret_f += 1; ret_n += j["N_queries"]; ret_c += j["total_rows_checked"]
    assert (ret_f, ret_n, ret_c) == (12, 2816, 631316224)
    assert (exc_f, exc_n, exc_c) == (2, 1024, 229569536)
    assert ret_c + exc_c == 860885760

    aq = json.loads(open(os.path.join(lm, "ablation_qwen4_35b_a3b.json"), encoding="utf-8").read())
    a0 = aq["ablations"]["bf16_to_q4_0_g32_k1"]["arm_A_std_maxlb"]["p50"]
    a1 = aq["ablations"]["bf16_to_q4_0_g32_k1"]["arm_B_std_exactleader"]["p50"]
    assert a0 == 182814.5 and a1 == 766.0 and abs(a0 / a1 - 238.6612) < 1e-3

    s3 = json.loads(open(os.path.join(lm, "specpilot_3way_qwen4_m1_cap16384.json"), encoding="utf-8").read())
    raw = s3["arms"]["grouped_q4_exact_leader"]["raw_survivor_counts"]
    samp = [int(p * 512 / 24) for p in range(24)]
    assert len(raw) == 512 and max(raw) == 31458 and raw.index(31458) == 422 and max(raw[i] for i in samp) == 456

    k10 = json.loads(open(os.path.join(lm, "gb10_inkling2_bf16_q4_dp4a_m1_k10.json"), encoding="utf-8").read())
    pt = k10["pair_timings"]
    wins = [x for x in pt if x["ours"] < x["cust"]]
    slow = [x for x in pt if x["ours"] >= x["cust"]]
    tot_ratio = sum(x["cust"] for x in pt) / sum(x["ours"] for x in pt)
    assert len(wins) == 14 and len(slow) == 10
    assert abs(tot_ratio - 1.5643) < 1e-3 and abs(k10["speedup_vs_custom"] - 3.8287) < 1e-3
    assert k10["fallbacks"] == 63 and k10["eval_tokens"] == 128

    g17 = json.loads(open(os.path.join(lm, "gb10_qwen4_i8_peel64_m17_k1.json"), encoding="utf-8").read())
    t8  = json.loads(open(os.path.join(lm, "rtx5070ti_qwen4_i8_peel64_m8_k1.json"), encoding="utf-8").read())
    assert g17["ours_ms"]["p50"] > g17["baseline_cublas_ms"]["p50"]
    assert t8["ours_ms"]["p50"]  > t8["baseline_cublas_ms"]["p50"]
    assert abs(t8["speedup_vs_cublas"] - 0.9052) < 1e-3

    tie = json.loads(open(os.path.join(lm, "v100_tie_bug_and_v101_regression_summary.json"), encoding="utf-8").read())
    assert tie["v1_0_0_original_bug_repro"]["v992_ordered_pair_matrix_x32_queries"]["upper_bound_violations"] == 496
    assert tie["v1_0_1_candidate_regression"]["total_pass_markers"] == 78 and tie["v1_0_1_candidate_regression"]["total_failures"] == 0

    modes = ["bf16_absmax7_dp4a.json", "bf16_absmax7_fp32.json", "bf16_ggml_dp4a.json", "bf16_ggml_fp32.json"]
    for m in modes:
        a = json.loads(open(os.path.join(REC, "lm_head_candidate/sm121_gb10", m), encoding="utf-8").read())
        b = json.loads(open(os.path.join(REC, "lm_head_candidate/sm120_rtx5070ti", m), encoding="utf-8").read())
        assert a["sm"] == "sm_121" and b["sm"] == "sm_120"
        assert a["total_rows_checked"] == 131072 and b["total_rows_checked"] == 131072
        assert a["violations_lower"] == 0 and a["violations_upper"] == 0
        assert b["violations_lower"] == 0 and b["violations_upper"] == 0
        assert a["min_lower_slack"] == b["min_lower_slack"] and a["min_upper_slack"] == b["min_upper_slack"]

    cpu_e2e = open(os.path.join(REC, "cpu_q8_0_lm_head/e2e_summary.txt"), encoding="utf-8").read()
    assert "identical generated sequences in 52 / 52 pairs" in cpu_e2e
    print("[PASS] LM-Head (GPU & CPU Q8_0): 631.3M/229.6M audits, 238.7x ablation, K=10 1.564x vs 3.829x, 78/78 reg, sm_120/sm_121 fixtures")

def check_vector_and_grammar():
    vd = os.path.join(REC, "vector_1m_and_grammar")
    g = json.loads(open(os.path.join(vd, "gpu_1m_and_ivf.json"), encoding="utf-8").read())
    assert g["audit_pairs_each"] == 50000000 and g["audit_viol_44"] == 0 and g["audit_viol_35"] == 0
    r35 = [r for r in g["flat_real_b1"] if r["n"] == 1000000 and r["split"] == "3+5" and r["k"] == 1][0]
    r44 = [r for r in g["flat_real_b1"] if r["n"] == 1000000 and r["split"] == "4+4" and r["k"] == 1][0]
    b8  = [r for r in g["flat_real_1m_batch_k1"] if r["b"] == 8][0]
    assert abs(r35["speedup_med"] - 2.4112) < 1e-3 and abs(r44["speedup_med"] - 1.9192) < 1e-3
    assert b8["speedup"] < 1.0 and abs(b8["speedup"] - 0.8099) < 1e-3

    cf = json.loads(open(os.path.join(vd, "cpu_faiss_matched.json"), encoding="utf-8").read())
    cc = json.loads(open(os.path.join(vd, "cpu_cert_and_ivf.json"), encoding="utf-8").read())
    acl01_cert = [r for r in cc["flat_runs"] if r["n"] == 1000000 and r["threads"] == 4 and r["k"] == 10 and r["acl"] == "acl01"][0]
    assert abs(acl01_cert["cert_med_ms"] - 0.4334) < 1e-3 and abs(cf["ours_recall"]["dmc_1m_acl01"]["r10"] - 0.9943) < 1e-4

    pb = json.loads(open(os.path.join(vd, "partb_live_gpu_overlap.json"), encoding="utf-8").read())
    bf16 = pb["live_head_verification"]["BF16"]
    assert pb["edge_suite_fails"] == 0 and bf16["bitmask_mismatches"] == 0
    assert bf16["tok_mismatches_ours"] == 0 and bf16["logit_bit_mismatches_ours"] == 0
    assert abs(bf16["head_ours_vs_b2"] - 2.81) < 1e-2

    gb_gram = json.loads(open(os.path.join(REC, "constrained_grammar/gb10_v2_results_abba.json"), encoding="utf-8").read())
    assert all(x["interval_violations"] == 0 and x["mis_vs_full"] == 0 for x in gb_gram["suite2_q80_44"])
    cpu_gram = open(os.path.join(REC, "constrained_grammar/cpu_6193_steps_summary.txt"), encoding="utf-8").read()
    assert "TOTAL masked mismatches: 0 / 6193" in cpu_gram
    print("[PASS] 1M MS MARCO & Constrained Grammar (GB10 V2 + RTX 3050 live V1): 0/100M viol, 2.411x 3+5, B=8 0.81x, 0/6193 CPU")

def check_negative_domains():
    ds = json.loads(open(os.path.join(REC, "dense_softmax_a1/qwen4_summary.json"), encoding="utf-8").read())
    assert all(v == 0 for v in ds["checks"]["score_bound_violations"].values())
    assert ds["variants"]["P16|box|0.0001"]["by_depth_net_skip_median"]["end"] <= 0.0

    mh = json.loads(open(os.path.join(REC, "structural_indexes/minhash_95k_summary_r1.json"), encoding="utf-8").read())
    assert mh["runs"][0]["per_threads"]["4"]["ms"]["inv"] < mh["runs"][0]["per_threads"]["4"]["ms"]["certp"]

    by_q = {}
    with gzip.open(os.path.join(REC, "structural_indexes/motion_matching_1e6_1t_primary.tsv.gz"), "rt", encoding="utf-8") as f:
        f.readline()
        for ln in f:
            p = ln.strip().split("\t")
            if p[6] in ("aabbh/16/64/256/bf0/s1", "cert"):
                by_q.setdefault((p[4], p[5]), {})[p[6]] = int(p[7])
    mm_flat = statistics.median(d["aabbh/16/64/256/bf0/s1"] / d["cert"] for d in by_q.values() if len(d) == 2)
    assert abs(mm_flat - 0.25) < 0.01
    print("[PASS] Negative Domains: Dense Softmax A1 (0 viol, <=0% net skip), MinHash vs ScanCount, Motion Matching flat vs AABB (0.25x)")

def check_qsa():
    qd = os.path.join(REC, "qsa")
    b4 = json.loads(open(os.path.join(qd, "batched_int6_kill_summary.json"), encoding="utf-8").read())
    assert b4["verdict"] == "KILL"
    assert abs(b4["dumps"]["256k_l3"]["paired_speedup_median"] - 0.701) < 1e-3
    assert abs(b4["dumps"]["512k_l3"]["paired_speedup_median"] - 0.6241) < 1e-3
    assert abs(b4["dumps"]["512k_l3"]["byte_red_e2e_bf16"] - 2.084) < 1e-3

    det = json.loads(open(os.path.join(qd, "unseen_256k_j2p_details.json"), encoding="utf-8").read())
    assert len(det["code"]["b12x_swaps"]) == 8 and len(det["multi"]["b12x_swaps"]) == 4

    rg = list(csv.DictReader(open(os.path.join(qd, "prospective_idea3_region_size_sweep.csv"), encoding="utf-8")))
    rg256 = [float(r["bad_frac_pct"]) for r in rg if int(r["rg"]) == 256]
    assert len(rg256) == 4 and abs(sum(rg256) / 4.0 - 18.12) < 0.1

    br2 = json.loads(open(os.path.join(qd, "real_trace_bounds_audit_r2.json"), encoding="utf-8").read())
    assert br2["verdict"] == "PASS"
    r_real = {k: v["mean_surv"] for k, v in br2["summary"].items() if isinstance(v, dict) and "mean_surv" in v}
    assert r_real["cpl"] < r_real["gram_b4_l1.00"] < r_real["min_j_gram1"] < r_real["j"] < r_real["gram_b1_l1.00"] < r_real["sep_dosa_eq7"] < r_real["sep_posgram"] < r_real["ph"]

    tl = json.loads(open(os.path.join(qd, "tail_law_pilot_predictive_r1.json"), encoding="utf-8").read())
    assert tl["verdict"] == "PASS" and tl["summary"]["n_queries"] == 160
    assert tl["summary"]["P4"]["gate20_agreement"] == 1.0 and tl["summary"]["P8"]["gate20_agreement"] == 1.0
    assert abs(tl["summary"]["P8"]["lin_median_abs_rel_err"] - 0.04055) < 1e-3
    assert abs(tl["summary"]["P4"]["int_median_abs_rel_err"] - 0.00857) < 1e-3

    tl2 = json.loads(open(os.path.join(qd, "tail_law_pilot_predictive_r2.json"), encoding="utf-8").read())
    assert tl2["verdict"] == "PASS" and tl2["summary"]["n_queries"] == 112
    assert tl2["summary"]["P4"]["gate20_agreement"] == 1.0 and tl2["summary"]["P8"]["gate20_agreement"] == 1.0
    assert abs(tl2["summary"]["P8"]["lin_median_abs_rel_err"] - 0.03610) < 1e-3
    assert abs(tl2["summary"]["P4"]["int_median_abs_rel_err"] - 0.01292) < 1e-3

    ab = json.loads(open(os.path.join(qd, "cleanroom_ablation_and_e2e_summary.json"), encoding="utf-8").read())
    assert ab["audit_totals"]["timed_canonical_id_diffs"] == 0 and ab["audit_totals"]["regular_bound_violations"] == 0
    assert abs(ab["e2e_40layer_bf16_eager_decoder_nogo"]["ctx_256k_code"]["paired_gain_pct"] - 5.72) < 1e-3

    rm = json.loads(open(os.path.join(qd, "regional_recovery_gb10_measured.json"), encoding="utf-8").read())
    assert rm["exactness_audit"]["canonical_id_diffs"] == 0 and rm["exactness_audit"]["bound_violations"] == 0
    assert abs(rm["conditional_30_repeats_x4_cases_120_obs_per_mode"]["no_scrub"]["int8_paired_median_reduction_pct"] - 71.14) < 1e-2
    assert abs(rm["conditional_30_repeats_x4_cases_120_obs_per_mode"]["scrub_96MiB"]["int8_paired_median_reduction_pct"] - 70.28) < 1e-2
    print("[PASS] QSA: INT6 KILL, 256K J2p, Bounds r2 hierarchy, Tail-law 1/32 pilot (100% gate, 4.06%/0.86% err), Clean-room ablation & E2E +5.72% NO-GO")

def check_mxfp4_and_witnesses():
    mx = json.loads(open(os.path.join(REC, "mxfp4_simulation/mxfp4_binary32_sim_result.json"), encoding="utf-8").read())
    assert mx["verdict"] == "PASS" and mx["theorem_sweep"]["de_6"]["orders_disagree_rows"] == 0
    assert mx["theorem_sweep"]["de_7"]["orders_disagree_rows"] == 784
    assert mx["theorem_sweep"]["de_7"]["LR_max_ulp_vs_rne"] == 16
    assert mx["real"]["totals"]["dots"] == 1310720 and mx["real"]["totals"]["cert_worst"] == 1310720
    assert mx["real"]["totals"]["orders_disagree"] == 0
    w_b16_de7 = [w for w in mx["witness_tables"] if w["B"] == 16 and w["de"] == 7][0]
    w_b32_de7 = [w for w in mx["witness_tables"] if w["B"] == 32 and w["de"] == 7][0]
    assert w_b16_de7["LR_vs_REV_ulp"] == 8 and w_b16_de7["LR"]["bits"] == "0x470dc000" and w_b16_de7["REV"]["bits"] == "0x470dc008"
    assert w_b32_de7["LR_vs_REV_ulp"] == 16 and w_b32_de7["LR"]["bits"] == "0x470b8000" and w_b32_de7["REV"]["bits"] == "0x470b8010"

    mx3 = json.loads(open(os.path.join(REC, "mxfp4_simulation/mxfp4_r3_qwen05b_k896_sim.json"), encoding="utf-8").read())
    assert mx3["verdict"] == "PASS"

    # IEEE-754 binary32 accumulation-order transfer witness (2 strict + 2 tie-break flips)
    e, h = f32(2.0 ** -24), f32(2.0 ** -25)
    assert f32_hex(e) == "33800000" and f32_hex(h) == "33000000" and f32_hex(0.0) == "00000000"
    for (a, b, c), exp_src_id, exp_sc_id in [
        ((1.0,  e, -1.0), 0, 1),
        ((1.0, -1.0,  e), 1, 0),
        ((1.0,  h, -1.0), 0, 1),
        ((1.0, -1.0,  h), 1, 0),
    ]:
        s_src = f32_add(f32_add(a, c), b)
        s_sc  = f32_add(f32_add(a, b), c)
        assert (0 if s_src >= h else 1) == exp_src_id and (0 if s_sc >= h else 1) == exp_sc_id

    # Odd-cycle Gram frustration gap: unnormalized sqrt(2) < E_DoSA(Eq7)=sqrt(3) < L_pG=sqrt(6) < 3*sqrt(2)
    u = [(1.0, -1.0, 0.0), (0.0, 1.0, -1.0), (-1.0, 0.0, 1.0)]
    def norm(v): return math.sqrt(sum(x*x for x in v))
    def dot(a, b): return sum(x*y for x, y in zip(a, b))
    A_exact = max(norm([sum(u[i][j] for i in range(3) if (m >> i) & 1) for j in range(3)]) for m in range(8))
    L_pG    = math.sqrt(sum(dot(u[i], u[i]) + sum(max(0.0, dot(u[i], u[j])) for j in range(3) if j != i) for i in range(3)))
    sum_u   = [sum(u[i][j] for i in range(3)) for j in range(3)]
    E_eq7   = 0.5 * (norm(sum_u) + math.sqrt(sum(abs(dot(u[i], u[j])) for i in range(3) for j in range(3))))
    Indep   = sum(norm(x) for x in u)
    assert abs(A_exact - math.sqrt(2)) < 1e-12
    assert abs(E_eq7   - math.sqrt(3)) < 1e-12
    assert abs(L_pG    - math.sqrt(6)) < 1e-12
    assert abs(Indep   - 3*math.sqrt(2)) < 1e-12

    # Non-monotone joint-bound counterexample: g(x)=[x1]_+ * [x2]_+, F(k_hat+r) - g(k_hat,k_hat) = 2*k_hat*r + r^2 -> inf
    for kh in (1.0, 10.0, 100.0):
        assert (kh + 1.0)**2 - kh**2 == 2.0 * kh + 1.0

    # All 5 Lean 4 proof modules & unified verification logs
    lean_mods = ("CertifyOrRefine.lean", "ExactLeader.lean", "GramAffine.lean", "PilotQuorum.lean", "E2M1Dequant.lean")
    for fn in lean_mods + ("lean_verify_all.log", "lean_verify_all.json", "exact_leader_verify.log"):
        p = os.path.join(LEAN, fn)
        assert os.path.isfile(p) and os.path.getsize(p) > 400, f"Missing Lean artifact: {fn}"
    lv = json.loads(open(os.path.join(LEAN, "lean_verify_all.json"), encoding="utf-8").read())
    for fn in lean_mods:
        assert lv["modules"][fn]["exit_code"] == 0
        sha = hashlib.sha256(open(os.path.join(LEAN, fn), "rb").read()).hexdigest()
        assert lv["modules"][fn]["sha256"] == sha, f"SHA mismatch for {fn}"
        txt = open(os.path.join(LEAN, fn), encoding="utf-8").read()
        no_block = re.sub(r"/-[\s\S]*?-/", "", txt)
        code_lines = [re.sub(r"--.*$", "", ln) for ln in no_block.splitlines()]
        assert not any(re.search(r"\bsorry\b|\bnative_decide\b", ln) for ln in code_lines), f"sorry/native_decide in {fn}"
    print("[PASS] MXFP4 (r2 + r3 K=896), IEEE-754 witness, cyclic sqrt(2)<sqrt(3)<sqrt(6)<3sqrt(2), monotone witness, 5 Lean 4 modules verified")

def check_gram_affine_majorant():
    rng = random.Random(20261216)
    reductions = {}
    for H, d, trials in [(4, 32, 60), (8, 32, 40), (32, 32, 15), (64, 32, 8)]:
        tot_slack_pg = 0.0
        tot_slack_aff = 0.0
        for _ in range(trials):
            Q = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(H)]
            E = [[rng.gauss(0.0, 0.05) for _ in range(d)] for _ in range(H)]
            Gq = [[sum(Q[i][c]*Q[j][c] for c in range(d)) for j in range(H)] for i in range(H)]
            Ge = [[sum(E[i][c]*E[j][c] for c in range(d)) for j in range(H)] for i in range(H)]
            dq = [Gq[i][i] + sum(max(0.0, Gq[i][j]) for j in range(H) if j != i) for i in range(H)]
            de = [Ge[i][i] + sum(max(0.0, Ge[i][j]) for j in range(H) if j != i) for i in range(H)]
            Lq = math.sqrt(sum(dq)); Le = math.sqrt(sum(de))
            a0 = 0.5 * Lq; a = [v / (2.0 * Lq) for v in dq]
            b0 = 0.5 * Le; b_vec = [v / (2.0 * Le) for v in de]
            assert abs(a0 + sum(a) - Lq) < 1e-11 and abs(b0 + sum(b_vec) - Le) < 1e-11
            for _ in range(20):
                k  = [rng.gauss(0.0, 1.0) for _ in range(d)]
                kh = [x + rng.gauss(0.0, 0.15) for x in k]
                r  = math.sqrt(sum((x - y) ** 2 for x, y in zip(k, kh)))
                b  = math.sqrt(sum(x * x for x in kh))
                Qh = [[Q[h][c] - E[h][c] for c in range(d)] for h in range(H)]
                C  = [sum(Qh[h][c] * kh[c] for c in range(d)) for h in range(H)]
                F  = sum(max(0.0, sum(Q[h][c] * k[c] for c in range(d))) for h in range(H))
                U_aff = r * a0 + b * b0 + sum(max(0.0, C[h] + r * a[h] + b * b_vec[h]) for h in range(H))
                U_pG  = sum(max(0.0, C[h]) for h in range(H)) + r * Lq + b * Le
                assert F <= U_aff + 1e-9 and U_aff <= U_pG + 1e-9
                tot_slack_pg  += (U_pG - F)
                tot_slack_aff += (U_aff - F)
        red_pct = 100.0 * (1.0 - tot_slack_aff / tot_slack_pg)
        reductions[H] = red_pct
        assert 20.0 <= red_pct <= 27.0, f"Unexpected slack reduction at H={H}: {red_pct:.2f}%"
    summary = ", ".join(f"H={h}: {v:.1f}%" for h, v in reductions.items())
    print(f"[PASS] O(H) Gram Affine Majorant verified across H in {{4,8,32,64}} (b>0, 0 violations; excess slack reduction vs U_pG: {summary})")

def check_sha256sums():
    manifest = os.path.join(ROOT, "SHA256SUMS")
    assert os.path.isfile(manifest), "Missing repro/SHA256SUMS manifest"
    checked = 0
    for ln in open(manifest, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        expected, rel = ln.split("  ", 1)
        fp = os.path.join(ROOT, rel)
        assert os.path.isfile(fp), f"Missing file in SHA256SUMS: {rel}"
        actual = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {rel}"
        checked += 1
    assert checked >= 50
    print(f"[PASS] SHA256SUMS verified ({checked}/{checked} files OK)")

if __name__ == "__main__":
    check_tanimoto()
    check_lm_head()
    check_vector_and_grammar()
    check_negative_domains()
    check_qsa()
    check_mxfp4_and_witnesses()
    check_gram_affine_majorant()
    check_sha256sums()
    print("ALL_PAPER_REPRO_CHECKS_PASSED")
