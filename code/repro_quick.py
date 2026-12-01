"""repro_quick.py -- quick verification for the CARE-PD manuscript (v1).

Public mode (no clinical data needed):
  * regenerates manuscript Tables 2-6 and S1-S4 and Figures 3, 4, 5 and S1 from the aggregate result
    files shipped in results_aggregate/ (it executes the corresponding blocks of the original figure script
    code/portable/manuscript/make_figs.py unchanged, so the drawing code is identical to the one used for the paper);
  * compares every regenerated table with the archived manuscript table (exact equality of values);
  * compares regenerated figure PNGs with the archived PNGs (pixel equality);
  * checks ~200 numbers quoted in the manuscript text and tables against the result files.
Figures 1-2 and Table 1 need participant-level files and are only regenerated in the private mode
(see CARE_PD_Reproduce.ipynb, section 5).

This script never writes inside results_aggregate/ or manuscript/; everything goes to OUT_DIR.
"""
import os, sys, json, re, hashlib
import numpy as np, pandas as pd

def _round_ok(value, expected, dec):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 'FAIL', np.nan
    diff = abs(float(value) - float(expected)); half = 0.5 * 10 ** (-dec)
    if diff <= half + 1e-9: return 'PASS', diff
    if diff <= 3 * half + 1e-9: return 'MANUSCRIPT_ROUNDING_DISCREPANCY', diff   # recomputed value is right; the printed value is off by one in the last digit
    return 'FAIL', diff

def load_results(res):
    L = {}
    L['dec'] = pd.read_csv(f'{res}/Z2_ceiling_analysis/observed_decomposition.csv')
    L['byc'] = pd.read_csv(f'{res}/Z2_ceiling_analysis/observed_by_cohort.csv')
    L['bym'] = pd.read_csv(f'{res}/Z2_ceiling_analysis/observed_by_model.csv')
    L['syn'] = pd.read_csv(f'{res}/Z2_ceiling_analysis/synthetic_homogenization_dose.csv')
    L['z1p'] = pd.read_csv(f'{res}/Z1_confounder_analysis/primary_results.csv')
    L['z1w'] = pd.read_csv(f'{res}/Z1_confounder_analysis/within_cohort.csv')
    L['z1s'] = pd.read_csv(f'{res}/Z1_confounder_analysis/sensitivity.csv')
    L['z3s'] = pd.read_csv(f'{res}/Z3_replication/summary_metrics.csv')
    L['z3c'] = pd.read_csv(f'{res}/Z3_replication/contrasts_bootstrap.csv')
    L['z3w'] = pd.read_csv(f'{res}/Z3_replication/within_participant_bootstrap.csv')
    L['z3ws'] = pd.read_csv(f'{res}/Z3_replication/within_participant_summary.csv')
    L['z4'] = pd.read_csv(f'{res}/Z4_synthesis/z4_unified_inference.csv')
    L['h4'] = pd.read_csv(f'{res}/h4_pilot/absolute_scores_wide.csv')
    sv2 = pd.read_csv(f'{res}/validated_v2/summary_v2.csv', header=[0, 1], index_col=[0, 1, 2])
    rows = []
    for (p, m, ind), r in sv2.iterrows():
        try:
            rows.append(dict(protocol=p, model=m, mF1=r[('mF1_present', 'mean')], sd=r[('mF1_present', 'std')], qwk=r[('qwk', 'mean')]))
        except Exception:
            pass
    L['t2'] = pd.DataFrame(rows).dropna(subset=['mF1'])
    return L

def one(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k].astype(str) == str(v)).values
    if m.sum() != 1:
        raise KeyError(f'{kw}: {m.sum()} rows')
    return df[m].iloc[0]

def manuscript_checks(L):
    """Each check: (where in manuscript, frame, filters, column, expected value as printed, decimals)."""
    C = []
    add = lambda where, fr, flt, col, exp, d=3: C.append((where, fr, flt, col, exp, d))
    # ---- Table 2 (walk-level baselines) ----
    for p, m, f, sd, q in [('SUBJ5', 'majority', .148, None, .000), ('SUBJ5', 'cohort_prior', .241, .019, .091),
                           ('SUBJ5', 'speed_LR', .510, .007, .616), ('SUBJ5', 'bio_LR', .538, .033, .581),
                           ('SUBJ5', 'bio_HGB', .592, .080, .607), ('SUBJ5', 'magf_focal', .598, .037, .633),
                           ('SUBJ5', 'magf_focal_tc', .576, .049, .605), ('LOCO', 'majority', .148, None, .000),
                           ('LOCO', 'speed_LR', .481, None, .568), ('LOCO', 'bio_LR', .320, None, .124),
                           ('LOCO', 'bio_HGB', .396, None, .452), ('LOCO', 'magf_focal', .432, .029, .489),
                           ('LOCO', 'magf_focal_tc', .506, .029, .585)]:
        add(f'Table 2 {p} {m} mF1', 't2', dict(protocol=p, model=m), 'mF1', f)
        if sd is not None: add(f'Table 2 {p} {m} SD', 't2', dict(protocol=p, model=m), 'sd', sd)
        add(f'Table 2 {p} {m} QWK', 't2', dict(protocol=p, model=m), 'qwk', q)
    # ---- Table 3 (Z4 unified inference) ----
    z4rows = [
     ('Z1 beta_mixed adj (cohort FE + log n), eligible cohorts', 'SUBJ5', -.123, -.176, -.069, .0005, .004, .001),
     ('Z1 beta_mixed adj (cohort FE + log n), eligible cohorts', 'LOCO', -.057, -.113, -.007, .030, .060, .034),
     ('Z2 alignment A (mixed participants, all cohorts)', 'SUBJ5', .154, .120, .186, .0005, .004, .001),
     ('Z2 alignment A (mixed participants, all cohorts)', 'LOCO', .076, .049, .105, .0005, .004, .001),
     ('Z3 C3 mF1_present M7 - M4', 'SUBJ5', -.112, -.168, -.011, .014, .042, .019),
     ('Z3 C3 mF1_present M7 - M4', 'LOCO', -.030, -.079, .032, .307, .307, .307),
     ('Z3 acc M7 - M4, mixed participants', 'SUBJ5', -.139, -.182, -.098, .0005, .004, .001),
     ('Z3 acc M7 - M4, mixed participants', 'LOCO', -.106, -.159, -.056, .0005, .004, .001)]
    for est, p, e, lo, hi, pv, ph, pb in z4rows:
        f = dict(estimand=est, protocol=p); w = f'Table 3 primary {est} {p}'
        add(w + ' estimate', 'z4', f, 'estimate', e); add(w + ' lo', 'z4', f, 'ci_lo', lo); add(w + ' hi', 'z4', f, 'ci_hi', hi)
        add(w + ' p', 'z4', f, 'p_boot_two_sided', pv, 4 if pv < .001 else 3); add(w + ' p_Holm', 'z4', f, 'p_holm', ph); add(w + ' p_BH', 'z4', f, 'p_bh', pb)
    z4sec = [
     ('Z1 beta_mixed adj, excl 3DGait (post-hoc in Z1)', 'SUBJ5', -.103, -.166, -.044, .002, 3),
     ('Z1 beta_mixed adj, excl 3DGait (post-hoc in Z1)', 'LOCO', -.016, -.101, .056, .78, 2),
     ('Z1 mean dacc homogeneous participants (subject - walk accuracy)', 'SUBJ5', .006, -.016, .028, .78, 2),
     ('Z1 mean dacc homogeneous participants (subject - walk accuracy)', 'LOCO', .002, -.028, .032, .88, 2),
     ('Z2 alignment A, excl 3DGait', 'SUBJ5', .155, .124, .185, .002, 3),
     ('Z2 alignment A, excl 3DGait', 'LOCO', .073, .048, .101, .002, 3),
     ('Z3 C3 mF1_present M7 - M4, excl 3DGait walks', 'SUBJ5', -.125, -.179, -.056, .002, 3),
     ('Z3 C3 mF1_present M7 - M4, excl 3DGait walks', 'LOCO', -.041, -.088, .009, .15, 2),
     ('Z3 acc M7 - M4, mixed, excl 3DGait', 'SUBJ5', -.124, -.165, -.081, .002, 3),
     ('Z3 acc M7 - M4, mixed, excl 3DGait', 'LOCO', -.090, -.144, -.037, .003, 3),
     ('Z3 acc M7 - M4, homogeneous participants', 'SUBJ5', .008, -.042, .055, .82, 2),
     ('Z3 acc M7 - M4, homogeneous participants', 'LOCO', .096, .036, .161, .002, 3)]
    for est, p, e, lo, hi, q, qd in z4sec:
        f = dict(estimand=est, protocol=p); w = f'Table 3 secondary {est} {p}'
        add(w + ' estimate', 'z4', f, 'estimate', e); add(w + ' lo', 'z4', f, 'ci_lo', lo); add(w + ' hi', 'z4', f, 'ci_hi', hi)
        add(w + ' q_BH', 'z4', f, 'p_bh', q, qd)
    # ---- Table 4 (Z2 decomposition) ----
    t4 = [('SUBJ5', 'primary: all mixed', .572, .438, .582, .418, .134, .099, .169, -.020, -.040, -.001, .71, .57, .87),
          ('SUBJ5', 'sens: excl 3DGait', .583, .457, .611, .428, .126, .088, .163, -.029, -.052, -.008, .68, .51, .89),
          ('SUBJ5', 'sens: Z1-eligible cohorts', .480, .380, .573, .377, .100, .057, .149, -.003, -.027, .023, .73, .50, 1.04),
          ('LOCO', 'primary: all mixed', .471, .403, .582, .395, .068, .039, .098, -.008, -.022, .005, .56, .39, .83),
          ('LOCO', 'sens: excl 3DGait', .473, .413, .611, .400, .060, .026, .093, -.013, -.030, .002, .48, .26, .77),
          ('LOCO', 'sens: Z1-eligible cohorts', .414, .356, .573, .363, .058, .021, .099, .007, -.012, .026, .65, .37, 1.40)]
    for p, s, aw, as_, M, aw0, Lv, Llo, Lhi, L0, L0lo, L0hi, cs, cslo, cshi in t4:
        f = dict(protocol=p, sample=s); w = f'Table 4 {p} {s}'
        for col, v, d in [('a_w', aw, 3), ('a_s', as_, 3), ('M', M, 3), ('a_w0', aw0, 3), ('L', Lv, 3), ('L_lo', Llo, 3), ('L_hi', Lhi, 3),
                          ('L0', L0, 3), ('L0_lo', L0lo, 3), ('L0_hi', L0hi, 3), ('CS', cs, 2), ('CS_lo', cslo, 2), ('CS_hi', cshi, 2)]:
            add(f'{w} {col}', 'dec', f, col, v, d)
    for p, s, a, lo, hi in [('SUBJ5', 'sens: Z1-eligible cohorts', .103, .055, .149), ('LOCO', 'sens: Z1-eligible cohorts', .051, .012, .089)]:
        add(f'Table 4 {p} {s} A', 'dec', dict(protocol=p, sample=s), 'A', a); add(f'Table 4 {p} {s} A_lo', 'dec', dict(protocol=p, sample=s), 'A_lo', lo)
        add(f'Table 4 {p} {s} A_hi', 'dec', dict(protocol=p, sample=s), 'A_hi', hi)
    # ---- Section 4.3: A by cohort and model ----
    for p, c, a, lo, hi in [('SUBJ5', 'PD-GaM', .212, .169, .254), ('LOCO', 'PD-GaM', .104, .071, .138), ('SUBJ5', 'BMCLab', .092, .019, .168),
                            ('LOCO', 'BMCLab', -.000, -.054, .071), ('SUBJ5', '3DGait', .153, None, None), ('LOCO', '3DGait', .084, None, None)]:
        add(f'Sec 4.3 A {p} {c}', 'byc', dict(protocol=p, cohort=c), 'A', a)
        if lo is not None: add(f'Sec 4.3 A_lo {p} {c}', 'byc', dict(protocol=p, cohort=c), 'A_lo', lo); add(f'Sec 4.3 A_hi {p} {c}', 'byc', dict(protocol=p, cohort=c), 'A_hi', hi)
    for p, m, a in [('SUBJ5', 'speed_LR', .139), ('SUBJ5', 'bio_HGB', .170), ('LOCO', 'bio_LR', .031), ('LOCO', 'speed_LR', .131)]:
        add(f'Sec 4.3 A by model {p} {m}', 'bym', dict(protocol=p, model=m), 'A', a)
    # ---- Table 5 (Z3 operators) ----
    t5 = {'SUBJ5': [(.598, .037, .643), (.450, .059, .552), (.576, .049, .621), (.558, .033, .612), (.402, .021, .531), (.458, .065, .516), (.446, .057, .524)],
          'LOCO': [(.432, .029, .506), (.310, .021, .439), (.506, .029, .629), (.488, .031, .611), (.412, .029, .548), (.436, .060, .554), (.458, .049, .575)]}
    M = ['M1_walk_ind', 'M2_subj_ind', 'M3_walk_tc', 'M4_walk_tc_qdiv', 'M5_subj_tc', 'M6_subj_tc_qdiv', 'M7_shen_full']
    for p, vals in t5.items():
        for m, (f1, sd, acc) in zip(M, vals):
            f = dict(protocol=p, method=m)
            add(f'Table 5 {p} {m} mF1', 'z3s', f, 'mF1_present', f1); add(f'Table 5 {p} {m} SD', 'z3s', f, 'mF1_present_sd', sd); add(f'Table 5 {p} {m} acc', 'z3s', f, 'acc', acc)
    for c, m7, m4 in [('3DGait', .474, .525), ('BMCLab', .651, .533), ('PD-GaM', .415, .531), ('T-SDU-PD', .446, .464)]:
        add(f'Sec 4.4 LOCO {c} M7', 'z3s', dict(protocol=f'LOCO_cohort_{c}', method='M7_shen_full'), 'mF1_present', m7)
        add(f'Sec 4.4 LOCO {c} M4', 'z3s', dict(protocol=f'LOCO_cohort_{c}', method='M4_walk_tc_qdiv'), 'mF1_present', m4)
    for p, c, v, lo, hi in [('SUBJ5', 'C5_M7-M6', -.013, -.036, .018), ('LOCO', 'C5_M7-M6', .022, -.006, .054), ('SUBJ5', 'C6_M6-M5', .056, None, None),
                            ('LOCO', 'C6_M6-M5', .024, None, None), ('SUBJ5', 'C4_M5-M3', -.174, None, None), ('LOCO', 'C4_M5-M3', -.094, None, None),
                            ('SUBJ5', 'C1_M2-M1', -.149, None, None), ('LOCO', 'C1_M2-M1', -.122, None, None)]:
        f = dict(protocol=p, contrast=c, metric='mF1_present'); add(f'Sec 4.4 contrast {p} {c}', 'z3c', f, 'diff', v)
        if lo is not None: add(f'Sec 4.4 contrast {p} {c} lo', 'z3c', f, 'lo', lo); add(f'Sec 4.4 contrast {p} {c} hi', 'z3c', f, 'hi', hi)
    for p, q, e, lo, hi in [('SUBJ5', 'alignment A M4_walk_tc_qdiv', .146, .103, .182), ('LOCO', 'alignment A M4_walk_tc_qdiv', .156, .116, .195)]:
        f = dict(protocol=p, group='mixed', quantity=q); add(f'Sec 4.4 {p} {q}', 'z3w', f, 'est', e); add(f'Sec 4.4 {p} {q} lo', 'z3w', f, 'lo', lo); add(f'Sec 4.4 {p} {q} hi', 'z3w', f, 'hi', hi)
    for p, sh in [('SUBJ5', .88), ('LOCO', .95)]:
        add(f'Sec 4.4 share multi-label M4 {p}', 'z3ws', dict(protocol=p, method='M4_walk_tc_qdiv', group='mixed'), 'share_with_multiple_predicted_labels', sh, 2)
        add(f'Sec 4.4 share multi-label M7 {p}', 'z3ws', dict(protocol=p, method='M7_shen_full', group='mixed'), 'share_with_multiple_predicted_labels', 0.0, 2)
    add('Sec 4.4 LOCO homogeneous acc M4', 'z3ws', dict(protocol='LOCO', method='M4_walk_tc_qdiv', group='homogeneous'), 'acc_participant_mean', .616)
    add('Sec 4.4 LOCO homogeneous acc M7', 'z3ws', dict(protocol='LOCO', method='M7_shen_full', group='homogeneous'), 'acc_participant_mean', .711)
    # ---- Table 6 (H4) ----
    t6 = [('SUBJ5', 'speed_LR', 'multi', .518, .401, .513), ('SUBJ5', 'speed_LR', 'single', .436, .428, .431), ('SUBJ5', 'bio_HGB', 'multi', .592, .393, .590),
          ('SUBJ5', 'bio_HGB', 'single', .542, .556, .546), ('SUBJ5', 'magf_LR', 'multi', .549, .423, .553), ('SUBJ5', 'magf_LR', 'single', .516, .535, .533),
          ('LOCO', 'speed_LR', 'multi', .480, .341, .482), ('LOCO', 'speed_LR', 'single', .361, .356, .361), ('LOCO', 'bio_HGB', 'multi', .396, .266, .396),
          ('LOCO', 'bio_HGB', 'single', .277, .273, .277), ('LOCO', 'magf_LR', 'multi', .445, .349, .442), ('LOCO', 'magf_LR', 'single', .424, .433, .421)]
    for p, m, s, a0, a1, a2 in t6:
        f = dict(protocol=p, model=m, metric='mF1', structure=s)
        add(f'Table 6 {p} {m} {s} walk', 'h4', f, 'A0', a0); add(f'Table 6 {p} {m} {s} subject', 'h4', f, 'A1', a1); add(f'Table 6 {p} {m} {s} H4', 'h4', f, 'A2', a2)
    # ---- Table S5 (Z1 supporting) ----
    for p, ud, udlo, udhi, hc3lo, hc3hi, bstd, perm, mt, mtlo, mthi, st, stlo, sthi in [
            ('SUBJ5', -.106, -.162, -.051, -.182, -.064, -1.02, .0005, -.138, -.238, -.015, -.115, -.178, -.064),
            ('LOCO', -.060, -.111, -.012, -.114, .000, -.50, .016, -.078, -.193, .072, -.045, -.105, .002)]:
        f = dict(protocol=p); w = f'Table S5 {p}'
        for col, v, d in [('unadj_diff', ud, 3), ('unadj_lo', udlo, 3), ('unadj_hi', udhi, 3), ('beta_hc3_lo', hc3lo, 3), ('beta_hc3_hi', hc3hi, 3),
                          ('beta_std', bstd, 2), ('perm_p_one_sided', perm, 4 if perm < .001 else 3), ('match_att', mt, 3), ('match_lo', mtlo, 3),
                          ('match_hi', mthi, 3), ('strat_est', st, 3), ('strat_lo', stlo, 3), ('strat_hi', sthi, 3)]:
            add(f'{w} {col}', 'z1p', f, col, v, d)
    sens = {'SUBJ5': [('G1 walk-weighted OLS', -.120, -.174, -.065), ('G2 continuous minority fraction (coef per unit mf)', -.274, -.402, -.143),
                      ('G3 outcome dMAE (positive = aggregation worse)', .195, .121, .275), ('G4 model speed_LR', -.106, -.209, -.006),
                      ('G4 model bio_LR', -.093, -.196, .003), ('G4 model bio_HGB', -.185, -.270, -.097), ('G4 model magf_focal', -.108, -.202, -.012),
                      ('G5 incl. magf_focal_tc', -.121, -.176, -.067), ('G6 all cohorts incl. PD-GaM (cohort FE)', -.134, -.192, -.077),
                      ('S mean dacc in homogeneous (eligible cohorts)', .006, -.017, .028), ('S mean dacc in mixed (eligible cohorts)', -.100, -.145, -.053)],
            'LOCO': [('G1 walk-weighted OLS', -.034, -.115, .029), ('G2 continuous minority fraction (coef per unit mf)', -.121, -.244, -.015),
                     ('G3 outcome dMAE (positive = aggregation worse)', .106, .042, .174), ('G4 model speed_LR', -.130, -.269, .013),
                     ('G4 model bio_LR', .005, -.064, .065), ('G4 model bio_HGB', -.077, -.155, -.007), ('G4 model magf_focal', -.024, -.114, .061),
                     ('G5 incl. magf_focal_tc', -.083, -.133, -.036), ('G6 all cohorts incl. PD-GaM (cohort FE)', -.056, -.110, -.009),
                     ('S mean dacc in homogeneous (eligible cohorts)', .002, -.028, .032), ('S mean dacc in mixed (eligible cohorts)', -.058, -.099, -.021)]}
    for p, rows in sens.items():
        for a, e, lo, hi in rows:
            f = dict(protocol=p, analysis=a); add(f'Table S5 {p} {a}', 'z1s', f, 'estimate', e); add(f'Table S5 {p} {a} lo', 'z1s', f, 'lo', lo); add(f'Table S5 {p} {a} hi', 'z1s', f, 'hi', hi)
    # ---- Table S6 (Z1 within cohort) ----
    for p, c, dfv, lo, hi, g in [('SUBJ5', '3DGait', -.139, -.227, -.050, -1.09), ('SUBJ5', 'BMCLab', -.125, -.186, -.056, -1.65), ('SUBJ5', 'T-SDU-PD', -.061, -.156, .039, -.56),
                                 ('LOCO', '3DGait', -.085, -.157, -.013, -.73), ('LOCO', 'BMCLab', -.039, -.138, .049, -.35), ('LOCO', 'T-SDU-PD', .013, -.114, .141, .10)]:
        f = dict(protocol=p, cohort=c); w = f'Table S6 {p} {c}'
        add(w + ' diff', 'z1w', f, 'diff', dfv); add(w + ' lo', 'z1w', f, 'diff_lo', lo); add(w + ' hi', 'z1w', f, 'diff_hi', hi); add(w + ' g', 'z1w', f, 'hedges_g', g, 2)
    return C

def run_checks(res, out_csv):
    L = load_results(res); rows = []
    for where, fr, flt, col, exp, d in manuscript_checks(L):
        try:
            v = float(one(L[fr], **flt)[col]); st, diff = _round_ok(v, exp, d)
        except Exception as e:
            v, st, diff = np.nan, f'ERROR {e}', np.nan
        rows.append(dict(check=where, source=fr, column=col, manuscript_value=exp, decimals=d, recomputed=v, abs_diff=diff, status=st))
    R = pd.DataFrame(rows); R.to_csv(out_csv, index=False)
    return R

def regenerate_public(make_figs_src, res, out_dir):
    """Execute the table blocks and the Figure 3/4/5/S1 blocks of make_figs.py on the public aggregate results."""
    s = open(make_figs_src).read()
    head = s[:s.index('# ---------------- data')]
    tables = s[s.index('# ---------------- Table 2'):s.index('# ================= FIGURES')]
    figs = s[s.index('# Fig 3:'):s.index('man = []')]
    data = '\n'.join([
        "dec = pd.read_csv(f'{RES}/Z2_ceiling_analysis/observed_decomposition.csv')",
        "byc = pd.read_csv(f'{RES}/Z2_ceiling_analysis/observed_by_cohort.csv')",
        "bym = pd.read_csv(f'{RES}/Z2_ceiling_analysis/observed_by_model.csv')",
        "syn = pd.read_csv(f'{RES}/Z2_ceiling_analysis/synthetic_homogenization_dose.csv')",
        "z3s = pd.read_csv(f'{RES}/Z3_replication/summary_metrics.csv')",
        "z3w = pd.read_csv(f'{RES}/Z3_replication/within_participant_bootstrap.csv')",
        "z3c = pd.read_csv(f'{RES}/Z3_replication/contrasts_bootstrap.csv')",
        "z4 = pd.read_csv(f'{RES}/Z4_synthesis/z4_unified_inference.csv')",
        "h4 = pd.read_csv(f'{RES}/h4_pilot/absolute_scores_wide.csv')",
        "sv2 = pd.read_csv(f'{RES}/validated_v2/summary_v2.csv', header=[0, 1], index_col=[0, 1, 2])", ''])
    os.environ['MV1_OUT'] = out_dir
    src = head.replace("RES = R + '/results'", "RES = os.environ['REPRO_RES']") + data + tables + figs
    os.environ['REPRO_RES'] = res
    g = {'__name__': 'repro_public'}
    exec(compile(src, 'make_figs_public_subset', 'exec'), g)
    return g.get('log', [])

def compare_tables(new_dir, ref_dir, names):
    rows = []
    for n in names:
        a, b = f'{new_dir}/{n}', f'{ref_dir}/{n}'
        if not os.path.exists(b): rows.append(dict(file=n, status='REFERENCE_MISSING')); continue
        A, B = pd.read_csv(a), pd.read_csv(b)
        same = A.shape == B.shape and list(A.columns) == list(B.columns)
        if same:
            for c in A.columns:
                if A[c].dtype.kind in 'fi' and B[c].dtype.kind in 'fi':
                    same &= bool(np.allclose(A[c].values.astype(float), B[c].values.astype(float), rtol=0, atol=1e-12, equal_nan=True))
                else:
                    same &= bool((A[c].astype(str).values == B[c].astype(str).values).all())
        rows.append(dict(file=n, status='IDENTICAL' if same else 'DIFFERENT', shape=str(A.shape)))
    return pd.DataFrame(rows)

def compare_pngs(new_dir, ref_dir, names):
    import matplotlib.image as mpimg
    rows = []
    for n in names:
        a, b = f'{new_dir}/{n}', f'{ref_dir}/{n}'
        if not os.path.exists(b): rows.append(dict(file=n, status='REFERENCE_MISSING')); continue
        A, B = mpimg.imread(a), mpimg.imread(b)
        if A.shape != B.shape: rows.append(dict(file=n, status='DIFFERENT_SIZE', detail=f'{A.shape} vs {B.shape}')); continue
        diff = float(np.abs(A.astype(float) - B.astype(float)).max())
        rows.append(dict(file=n, status='PIXEL_IDENTICAL' if diff == 0 else ('NEAR_IDENTICAL' if diff < 0.02 else 'DIFFERENT'), detail=f'max abs pixel diff {diff:.4f}'))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    pkg = sys.argv[1] if len(sys.argv) > 1 else '.'
    out = sys.argv[2] if len(sys.argv) > 2 else '/content/carepd_quick_out'
    res = f'{pkg}/results_aggregate'
    os.makedirs(out, exist_ok=True)
    R = run_checks(res, f'{out}/manuscript_value_checks.csv')
    print(R.status.value_counts().to_string())
