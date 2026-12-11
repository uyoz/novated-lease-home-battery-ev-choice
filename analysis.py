import csv
import datetime
import hashlib
import math
import os
import platform
import sys
import traceback
import warnings

import numpy as np
import pandas as pd

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "2_EVS_2025_STATA_100340.dta"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
M_IMP = 20
CYCLES = 10
SEED = 20251123
MIN_CELL = 5
MIN_LEVEL = 20
Z95 = 1.959963984540054

COLUMNS = [
    "type", "sample_group", "p_b_pur_fueltype", "cons_bev", "cons_phev", "cons_hev", "f_e3_likely",
    "owns_bev", "b_pur_purchase", "h_technology",
    "dh_infrastructure_1", "dh_infrastructure_2", "dh_infrastructure_5", "dh_infrastructure_96",
    "dh_infrastructure_98",
    "di_age_group", "di_gender_group", "dh_household_income_group", "dh_ownership", "di_employ_group",
    "b_rep_fueltype", "b_replacement_what_group", "p_b_pur_new", "dh_dwelling", "suit_parking_offstreet",
    "d2_incentives_2", "d2_incent_influen_2",
]

MESSAGES = []


class RunStop(Exception):
    pass


def say(t=""):
    print(t)
    MESSAGES.append(t)


def read_source(path):
    if not os.path.exists(path):
        raise RunStop("Data file not found: " + path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pd.read_stata(path, iterator=True, convert_categoricals=False, convert_missing=False) as rd:
            present = list(rd.variable_labels())
            absent = [c for c in COLUMNS if c not in present]
            if absent:
                raise RunStop("The data file does not hold these variables: " + ", ".join(absent))
            return rd.read(columns=COLUMNS)


def num(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def text(s):
    return s.map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip())


def selected(s):
    def one(v):
        if isinstance(v, (int, float)) and not pd.isna(v):
            return np.nan if v == -99 else float(v != 0)
        t = "" if v is None else str(v).strip()
        if t in ("", "-99", "nan"):
            return np.nan
        return 0.0 if t == "0" else 1.0
    return s.map(one).astype(float)


def shown_selected(s):
    t = text(s)
    out = pd.Series(np.nan, index=s.index)
    out[t == "0"] = 0.0
    out[~t.isin(["", "0", "-99", "nan"])] = 1.0
    return out


def code(s, ones, zeros):
    x = num(s)
    out = pd.Series(np.nan, index=s.index)
    out[x.isin(ones)] = 1.0
    out[x.isin(zeros)] = 0.0
    return out


def recode(s, mapping):
    x = num(s)
    return x.map(lambda v: mapping.get(v, np.nan) if not pd.isna(v) else np.nan).astype(float)


def build(raw):
    d = pd.DataFrame(index=raw.index)
    d["stream"] = raw["type"].astype(str).str.strip().str.lower()
    d["primary"] = num(raw["sample_group"]) == 1

    d["fuel4"] = recode(raw["p_b_pur_fueltype"], {1: 0, 2: 0, 6: 0, 3: 1, 4: 2, 5: 3})
    for name, k in (("bought_bev", 1), ("bought_phev", 2), ("bought_hev", 3)):
        d[name] = np.where(d["fuel4"].isna(), np.nan, (d["fuel4"] == k).astype(float))
    for v in ("cons_bev", "cons_phev", "cons_hev", "owns_bev"):
        d[v] = num(raw[v])
    d["likely_bev"] = code(raw["f_e3_likely"], [4, 5], [1, 2, 3])

    d["fingrp"] = recode(raw["b_pur_purchase"], {1: 1, 7: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 5})
    d["fin_savings"] = num(raw["b_pur_purchase"]) == 1

    unsure = selected(raw["dh_infrastructure_98"])
    for name, col in (("battery", "dh_infrastructure_2"), ("hems", "dh_infrastructure_5"),
                      ("solar", "dh_infrastructure_1")):
        sel = selected(raw[col])
        x = sel.copy()
        x[(sel == 0) & (unsure == 1)] = np.nan
        d[name] = x

    d["age"] = recode(raw["di_age_group"], {1: 1, 2: 2, 3: 3})
    d["gender"] = recode(raw["di_gender_group"], {1: 1, 2: 2, 3: 3, 5: 3, 4: 4})
    d["income"] = recode(raw["dh_household_income_group"], {1: 1, 2: 2, 3: 3, 4: 4})
    d["owner"] = recode(raw["dh_ownership"], {1: 1, 2: 1, 3: 2, 4: 3, 5: 3})
    d["employ"] = recode(raw["di_employ_group"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5})
    d["tech"] = code(raw["h_technology"], [1], [2, 3, 4])
    d["house"] = code(raw["dh_dwelling"], [1], [2, 3, 4])
    d["offstreet"] = num(raw["suit_parking_offstreet"])
    d["new"] = code(raw["p_b_pur_new"], [1], [2, 3, 4])

    rf = num(raw["b_rep_fueltype"])
    d["rep_conv"] = rf.isin([1, 2])
    d["rep_known_conv"] = rf.isin([1, 2, 5])
    d["rep_plugin"] = code(raw["b_rep_fueltype"], [3, 4], [1, 2])
    d["rep_hev"] = code(raw["b_rep_fueltype"], [5], [1, 2])

    d["fbt_aware"] = shown_selected(raw["d2_incentives_2"])
    d["fbt_influence"] = shown_selected(raw["d2_incent_influen_2"])
    return d


CAT = {"fuel4": [0, 1, 2, 3], "age": [1, 2, 3], "gender": [1, 2, 3, 4], "income": [1, 2, 3, 4],
       "owner": [1, 2, 3], "employ": [1, 2, 3, 4, 5], "fingrp": [1, 2, 3, 4, 5]}
BIN = ["cons_bev", "cons_phev", "cons_hev", "owns_bev", "tech", "solar", "battery", "hems", "house",
       "offstreet", "new"]
IMPUTE = {"past": ["fuel4", "age", "gender", "income", "owner", "employ", "tech", "solar", "battery",
                   "hems", "house", "offstreet", "fingrp", "new"],
          "future": ["cons_bev", "cons_phev", "cons_hev", "owns_bev", "age", "gender", "income", "owner",
                     "employ", "tech", "solar", "battery", "hems", "house", "offstreet", "fingrp"]}
CTL = ["age", "gender", "income", "owner"]
LABEL = {
    "age": {1: "under 35", 2: "35 to 64", 3: "65 and over"},
    "gender": {1: "woman", 2: "man", 3: "another gender", 4: "prefer not to say"},
    "income": {1: "up to $105,000", 2: "$105,001 to $190,000", 3: "above $190,000", 4: "not disclosed"},
    "owner": {1: "owner", 2: "renter", 3: "other arrangement"},
    "employ": {1: "full time", 2: "self employed", 3: "part time or casual", 4: "retired", 5: "other"},
    "fingrp": {1: "outright", 2: "new loan", 3: "novated lease", 4: "company car", 5: "other or not sure"},
}


def derive(f):
    f = f.copy()
    f["novated_out"] = np.where(f["fingrp"] == 3, 1.0, np.where(f["fingrp"] == 1, 0.0, np.nan))
    f["novated_loan"] = np.where(f["fingrp"] == 3, 1.0, np.where(f["fingrp"] == 2, 0.0, np.nan))
    sav = f["obs_fin_savings"].astype(bool)
    f["novated_sav"] = np.where(f["fingrp"] == 3, 1.0, np.where((f["fingrp"] == 1) & sav, 0.0, np.nan))
    f["novated_any"] = np.where(f["fingrp"] == 3, 1.0, np.where(f["fingrp"].isin([1, 2, 4]), 0.0, np.nan))
    f["employee"] = f["employ"].isin([1, 3]).astype(float)
    if "fuel4" in f:
        for name, k in (("bought_bev", 1), ("bought_phev", 2), ("bought_hev", 3)):
            f[name] = (f["fuel4"] == k).astype(float)
    return f


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def logit_fit(y, X, firth=False, ridge=0.0, max_iter=100):
    n, k = X.shape
    b = np.zeros(k)
    conv = False
    eye = np.eye(k)
    for _ in range(max_iter):
        p = sigmoid(X @ b)
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * eye + 1e-10 * eye
        if firth:
            Hinv = np.linalg.inv(H)
            h = W * np.einsum("ij,jk,ik->i", X, Hinv, X)
            U = X.T @ (y - p + h * (0.5 - p))
        else:
            U = X.T @ (y - p) - ridge * b
        step = np.linalg.solve(H, U)
        big = np.max(np.abs(step))
        if big > 3:
            step *= 3 / big
        b += step
        if big < 1e-8:
            conv = True
            break
    p = sigmoid(X @ b)
    W = p * (1 - p)
    H = X.T @ (X * W[:, None]) + ridge * eye + 1e-10 * eye
    bread = np.linalg.inv(H)
    resid = y - p
    if firth:
        h = W * np.einsum("ij,jk,ik->i", X, bread, X)
        resid = resid + h * (0.5 - p)
    return {"beta": b, "bread": bread, "scores": X * resid[:, None], "p": p, "conv": conv,
            "maxb": float(np.max(np.abs(b[1:]))) if k > 1 else 0.0, "firth": firth}


def careful_logit(y, X):
    r = logit_fit(y, X)
    extreme = float(np.mean((r["p"] < 1e-6) | (r["p"] > 1 - 1e-6)))
    if (not r["conv"]) or r["maxb"] > 10 or extreme > 0:
        r = logit_fit(y, X, firth=True)
        r["refit"] = True
    else:
        r["refit"] = False
    return r


def softmax_ref(eta):
    m = np.maximum(eta.max(axis=1, keepdims=True), 0)
    e = np.exp(eta - m)
    e0 = np.exp(-m)
    den = e0 + e.sum(axis=1, keepdims=True)
    return np.hstack([e0 / den, e / den])


def mlogit_fit(y, X, K, ridge=1e-6, max_iter=200):
    n, k = X.shape
    J = K - 1
    B = np.zeros((k, J))
    Y = np.eye(K)[y.astype(int)][:, 1:]
    conv = False
    for _ in range(max_iter):
        P = softmax_ref(X @ B)[:, 1:]
        g = np.concatenate([X.T @ (Y[:, j] - P[:, j]) - ridge * B[:, j] for j in range(J)])
        H = np.block([[X.T @ (X * (P[:, j] * ((j == l) - P[:, l]))[:, None]) for l in range(J)] for j in range(J)])
        H += ridge * np.eye(k * J) + 1e-10 * np.eye(k * J)
        step = np.linalg.solve(H, g)
        big = np.max(np.abs(step))
        if big > 3:
            step *= 3 / big
        B += step.reshape(J, k).T
        if big < 1e-8:
            conv = True
            break
    P = softmax_ref(X @ B)[:, 1:]
    H = np.block([[X.T @ (X * (P[:, j] * ((j == l) - P[:, l]))[:, None]) for l in range(J)] for j in range(J)])
    H += ridge * np.eye(k * J) + 1e-10 * np.eye(k * J)
    bread = np.linalg.inv(H)
    S = np.hstack([X * (Y[:, j] - P[:, j])[:, None] for j in range(J)])
    return {"B": B, "bread": bread, "scores": S, "conv": conv, "maxb": float(np.max(np.abs(B[1:])))}


def betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < 1e-14:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * betacf(b, a, 1 - x) / b


def t_p(t, df):
    if not np.isfinite(df) or df > 1e6:
        return math.erfc(abs(t) / math.sqrt(2))
    return betainc(df / 2, 0.5, df / (df + t * t))


def t_q(df):
    if not np.isfinite(df) or df > 1e6:
        return Z95
    lo, hi = 1.9, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if t_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def f_p(F, d1, d2):
    if F <= 0:
        return 1.0
    return betainc(d2 / 2, d1 / 2, d2 / (d2 + d1 * F))


def make_merges(frame, covars):
    merges, notes = {}, []
    for c in covars:
        if c not in CAT and not c.endswith("__mc"):
            continue
        base = c.replace("__mc", "")
        obs = frame["obs_" + base] if "obs_" + base in frame else frame[base]
        if c.endswith("__mc"):
            obs = obs.fillna(99)
        counts = obs.dropna().value_counts()
        levels = sorted(set(CAT.get(base, [])) | set(counts.index))
        if c.endswith("__mc"):
            levels = sorted(set(levels) | {99})
        mapping = {lv: lv for lv in levels}
        sparse = [lv for lv in levels if counts.get(lv, 0) < MIN_LEVEL]
        if sparse and len(sparse) < len(levels):
            pool_n = sum(counts.get(lv, 0) for lv in sparse)
            target = "pooled"
            if pool_n < MIN_LEVEL:
                rest = [lv for lv in levels if lv not in sparse]
                target = min(rest, key=lambda lv: counts.get(lv, 0))
            for lv in sparse:
                mapping[lv] = target
            names = ", ".join(LABEL.get(base, {}).get(lv, "missing" if lv == 99 else str(lv)) for lv in sparse)
            tgt = target if target == "pooled" else LABEL.get(base, {}).get(target, str(target))
            notes.append(f"{base}: {names} grouped with {tgt}")
        groups = {}
        for lv, g in mapping.items():
            groups[g] = groups.get(g, 0) + counts.get(lv, 0)
        ref = max(groups, key=lambda g: groups[g])
        merges[c] = (mapping, [g for g in groups if g != ref])
    return merges, notes


def design(frame, exposure, covars, merges):
    cols = [np.ones(len(frame)), frame[exposure].values.astype(float)]
    for c in covars:
        if c in merges:
            mapping, others = merges[c]
            src = frame[c.replace("__mc", "")]
            if c.endswith("__mc"):
                src = src.fillna(99)
            g = src.map(mapping)
            for lv in others:
                cols.append((g == lv).astype(float).values)
        elif c.endswith("__mi"):
            cols.append(frame[c[:-4]].isna().astype(float).values)
        else:
            cols.append(frame[c].fillna(0).values.astype(float))
    X = np.column_stack(cols)
    keep = [0, 1] + [j for j in range(2, X.shape[1]) if X[:, j].std() > 0]
    return X[:, keep]


def predictors(cur, exclude, cols):
    parts = [np.ones(len(cur))]
    for c in cols:
        if c == exclude:
            continue
        if c in CAT:
            for lv in CAT[c][1:]:
                parts.append((cur[c].values == lv).astype(float))
        else:
            parts.append(cur[c].values.astype(float))
    X = np.column_stack(parts)
    keep = [0] + [j for j in range(1, X.shape[1]) if X[:, j].std() > 0]
    return X[:, keep]


def draw_params(est, cov, rng):
    try:
        L = np.linalg.cholesky(cov + 1e-10 * np.eye(len(est)))
        return est + L @ rng.standard_normal(len(est))
    except np.linalg.LinAlgError:
        return est


def impute(frame, cols, M, cycles, rng):
    miss = {c: frame[c].isna().values for c in cols}
    todo = [c for c in cols if miss[c].any()]
    sets = []
    for m in range(M):
        cur = frame[cols].copy()
        for c in todo:
            pool = frame[c].dropna().values
            cur.loc[miss[c], c] = rng.choice(pool, int(miss[c].sum()))
        for _ in range(cycles):
            for c in todo:
                X = predictors(cur, c, cols)
                o, mi = ~miss[c], miss[c]
                if c in CAT:
                    lv = CAT[c]
                    y = cur[c].values[o]
                    present = [v for v in lv if (y == v).any()]
                    idx = {v: i for i, v in enumerate(present)}
                    if len(present) == 1:
                        cur.loc[mi, c] = present[0]
                        continue
                    r = mlogit_fit(np.array([idx[v] for v in y]), X[o], len(present), ridge=1e-3)
                    k, J = X.shape[1], len(present) - 1
                    vec = draw_params(r["B"].T.ravel(), r["bread"], rng)
                    P = softmax_ref(X[mi] @ vec.reshape(J, k).T)
                    u = rng.random(int(mi.sum()))[:, None]
                    pick = (P.cumsum(axis=1) < u).sum(axis=1)
                    cur.loc[mi, c] = np.array(present)[np.minimum(pick, len(present) - 1)]
                else:
                    r = logit_fit(cur[c].values[o].astype(float), X[o], ridge=1e-3)
                    beta = draw_params(r["beta"], r["bread"], rng)
                    cur.loc[mi, c] = (rng.random(int(mi.sum())) < sigmoid(X[mi] @ beta)).astype(float)
        sets.append(cur)
    return sets


def estimate(frame, items, merges):
    fits, theta, G = [], [], []
    for exposure, outcome, covars in items:
        X = design(frame, exposure, covars, merges)
        r = careful_logit(frame[outcome].values.astype(float), X)
        X1, X0 = X.copy(), X.copy()
        X1[:, 1], X0[:, 1] = 1.0, 0.0
        p1, p0 = sigmoid(X1 @ r["beta"]), sigmoid(X0 @ r["beta"])
        theta += [p1.mean(), p0.mean()]
        G.append(np.vstack([(X1 * (p1 * (1 - p1))[:, None]).mean(0), (X0 * (p0 * (1 - p0))[:, None]).mean(0)]))
        fits.append(r)
    q = len(theta)
    V = np.zeros((q, q))
    for a in range(len(fits)):
        for b in range(len(fits)):
            meat = fits[a]["scores"].T @ fits[b]["scores"]
            V[2 * a:2 * a + 2, 2 * b:2 * b + 2] = G[a] @ fits[a]["bread"] @ meat @ fits[b]["bread"].T @ G[b].T
    checks = {"converged": all(r["conv"] for r in fits), "firth": any(r["refit"] for r in fits),
              "max_coef": max(r["maxb"] for r in fits)}
    return np.array(theta), V, checks


def contrast_matrix(n_items, contrasts):
    rows, labels = [], []
    for label, terms in contrasts:
        L = np.zeros(2 * n_items)
        for coef, i in terms:
            L[2 * i] += coef
            L[2 * i + 1] -= coef
        rows.append(L)
        labels.append(label)
    return np.array(rows), labels


def pool(Qs, Us, dfc):
    Qs, Us = np.array(Qs), np.array(Us)
    M = len(Qs)
    qbar = Qs.mean(0)
    ubar = Us.mean(0)
    out = []
    for i in range(len(qbar)):
        u = ubar[i, i]
        b = Qs[:, i].var(ddof=1) if M > 1 else 0.0
        T = u + (1 + 1 / M) * b
        if M > 1 and b > 0:
            lam = (1 + 1 / M) * b / T
            nu_old = (M - 1) / lam ** 2
            nu_obs = (dfc + 1) / (dfc + 3) * dfc * (1 - lam)
            df = 1 / (1 / nu_old + 1 / nu_obs)
            fmi = lam
        else:
            df, fmi = float(dfc), 0.0
        se = math.sqrt(max(T, 0))
        tq = t_q(df)
        p = t_p(qbar[i] / se, df) if se > 0 else float("nan")
        out.append({"est": qbar[i], "se": se, "low": qbar[i] - tq * se, "high": qbar[i] + tq * se,
                    "p": p, "df": df, "fmi": fmi})
    return out


def d1_test(Qs, Us):
    Qs, Us = np.array(Qs), np.array(Us)
    M, k = Qs.shape
    qbar, ubar = Qs.mean(0), Us.mean(0)
    Uinv = np.linalg.pinv(ubar)
    if M == 1:
        F = float(qbar @ Uinv @ qbar) / k
        return F, f_p(F, k, 1e6)
    B = np.cov(Qs.T, ddof=1).reshape(k, k)
    r = (1 + 1 / M) * np.trace(B @ Uinv) / k
    F = float(qbar @ Uinv @ qbar) / (k * (1 + r))
    t = k * (M - 1)
    if t > 4:
        v = 4 + (t - 4) * (1 + (1 - 2 / t) / r) ** 2 if r > 0 else 1e6
    else:
        v = t * (1 + 1 / k) * (1 + 1 / r) ** 2 / 2 if r > 0 else 1e6
    return F, f_p(F, k, v)


def mlogit_standardised(frame, exposure, covars, merges):
    X = design(frame, exposure, covars, merges)
    y = frame["fuel4"].values.astype(int)
    r = mlogit_fit(y, X, 4)
    k, J = X.shape[1], 3
    X1, X0 = X.copy(), X.copy()
    X1[:, 1], X0[:, 1] = 1.0, 0.0

    def stat(vec):
        B = vec.reshape(J, k).T
        P1, P0 = softmax_ref(X1 @ B).mean(0), softmax_ref(X0 @ B).mean(0)
        d = P1 - P0
        return np.array([d[1], d[2], d[3], d[1] - d[3]])

    vec = r["B"].T.ravel()
    base = stat(vec)
    Jac = np.zeros((4, len(vec)))
    for j in range(len(vec)):
        e = np.zeros(len(vec))
        e[j] = 1e-6
        Jac[:, j] = (stat(vec + e) - stat(vec - e)) / 2e-6
    Vb = r["bread"] @ (r["scores"].T @ r["scores"]) @ r["bread"]
    return base, Jac @ Vb @ Jac.T, {"converged": r["conv"], "firth": False, "max_coef": r["maxb"]}


AUDIT = []


def cells_ok(frame, exposure, outcomes):
    for o in outcomes:
        f = frame[[exposure, o]].dropna()
        t = pd.crosstab(f[exposure], f[o]).reindex(index=[0.0, 1.0], columns=[0.0, 1.0], fill_value=0)
        if t.values.min() < MIN_CELL:
            return False
    return True


def safe_count(n):
    return n if (n == 0 or n >= MIN_CELL) else "fewer than 5"


def safe_table(counts, label):
    rows = []
    for col in counts.columns:
        c = counts[col].astype(int)
        n = int(c.sum())
        if n < MIN_CELL:
            rows.append({"table": label, "group": col, "category": "all", "n": "suppressed", "percent": ""})
            AUDIT.append({"item": label, "group": col, "category": "all", "action": "column suppressed",
                          "reason": "column total under 5"})
            continue
        hide = set(c[(c > 0) & (c < MIN_CELL)].index)
        primary = set(hide)
        if len(hide) == 1:
            rest = c[(c > 0) & (~c.index.isin(hide))]
            if len(rest):
                hide.add(rest.idxmin())
        for cat, v in c.items():
            shown = cat not in hide
            rows.append({"table": label, "group": col, "category": cat, "n": n,
                         "percent": round(100 * v / n, 1) if shown else "suppressed"})
            if not shown:
                AUDIT.append({"item": label, "group": col, "category": cat, "action": "cell suppressed",
                              "reason": "count 1 to 4" if cat in primary else "complementary"})
    return rows


def item_list(exposure, outcomes, covars):
    return [(exposure, o, covars) for o in outcomes]


SHORT = {"bought_bev": "BEV", "bought_phev": "PHEV", "bought_hev": "HEV",
         "cons_bev": "BEV", "cons_phev": "PHEV", "cons_hev": "HEV", "likely_bev": "likely BEV"}


def std_contrasts(outcomes):
    cs = [(SHORT[o], [(1, i)]) for i, o in enumerate(outcomes)]
    names = [SHORT[o] for o in outcomes]
    if "BEV" in names and "HEV" in names:
        cs.append(("BEV minus HEV", [(1, names.index("BEV")), (-1, names.index("HEV"))]))
    if "PHEV" in names and "HEV" in names:
        cs.append(("PHEV minus HEV", [(1, names.index("PHEV")), (-1, names.index("HEV"))]))
    return cs


OUTS = {"past": ["bought_bev", "bought_phev", "bought_hev"], "future": ["cons_bev", "cons_phev", "cons_hev"]}
NOVATED_EXTRA = ["solar", "battery", "tech"]
BATTERY_EXTRA = ["novated_any", "solar", "tech"]


def specs():
    S = []

    def add(**kw):
        kw.setdefault("covars", CTL)
        kw.setdefault("restrict", None)
        kw.setdefault("methods", ("mi",))
        kw.setdefault("family", "")
        S.append(kw)

    for st in ("past", "future"):
        add(study="novated lease", id=f"novated main {st}", role="main" if st == "past" else "secondary", stream=st,
            exposure="novated_out", outcomes=OUTS[st], methods=("mi", "cc", "mc"),
            family="novated lease, BEV minus HEV in both streams (Holm)")
    for st in ("past", "future"):
        add(study="novated lease", id=f"novated new loan reference {st}", role="sensitivity", stream=st, exposure="novated_loan",
            outcomes=OUTS[st])
        add(study="novated lease", id=f"novated savings only reference {st}", role="sensitivity", stream=st, exposure="novated_sav",
            outcomes=OUTS[st])
        add(study="novated lease", id=f"novated employees only {st}", role="sensitivity", stream=st, exposure="novated_out",
            outcomes=OUTS[st], restrict="employee")
        add(study="novated lease", id=f"novated known conventional replacement {st}", role="sensitivity", stream=st,
            exposure="novated_out", outcomes=OUTS[st], restrict="rep_known_conv")
        add(study="novated lease", id=f"novated home energy and technology ladder {st}", role="sensitivity", stream=st,
            exposure="novated_out", outcomes=OUTS[st], ladder=NOVATED_EXTRA)
    add(study="novated lease", id="novated new cars only past", role="sensitivity", stream="past", exposure="novated_out",
        outcomes=OUTS["past"], restrict="new")
    add(study="novated lease", id="novated multinomial past", role="sensitivity", stream="past", exposure="novated_out",
        outcomes=["fuel4"], multinomial=True)
    add(study="novated lease", id="novated likelihood among BEV considerers future", role="optional", stream="future",
        exposure="novated_out", outcomes=["likely_bev"], restrict="bev_considerer")
    for st in ("past", "future"):
        add(study="novated lease", id=f"novated vehicle history {st}", role="description", stream=st, exposure="novated_out",
            outcomes=["rep_plugin", "rep_hev"], history=True)

    for st in ("past", "future"):
        add(study="home battery", id=f"battery main {st}", role="main" if st == "future" else "secondary", stream=st,
            exposure="battery", outcomes=OUTS[st], methods=("mi", "cc", "mc"),
            family="home battery, future BEV minus HEV and PHEV minus HEV (Holm)" if st == "future" else "")
        add(study="home battery", id=f"energy management system {st}", role="secondary", stream=st, exposure="hems", outcomes=OUTS[st])
        add(study="home battery", id=f"solar {st}", role="secondary", stream=st, exposure="solar", outcomes=OUTS[st])
        add(study="home battery", id=f"battery within solar households {st}", role="secondary", stream=st,
            exposure="battery", outcomes=OUTS[st], restrict="solar_household")
        add(study="home battery", id=f"battery finance, solar and technology ladder {st}", role="sensitivity", stream=st,
            exposure="battery", outcomes=OUTS[st], ladder=BATTERY_EXTRA, restrict="finance_known")
        add(study="home battery", id=f"battery separate house and off street parking {st}", role="sensitivity", stream=st,
            exposure="battery", outcomes=OUTS[st], covars=CTL + ["house", "offstreet"])
        add(study="home battery", id=f"battery known conventional replacement {st}", role="sensitivity", stream=st,
            exposure="battery", outcomes=OUTS[st], restrict="rep_known_conv")
        for e in ("battery", "hems"):
            add(study="home battery", id=f"{e} vehicle history {st}", role="description", stream=st, exposure=e,
                outcomes=["rep_plugin", "rep_hev"], history=True)
    add(study="home battery", id="battery households without a BEV future", role="sensitivity", stream="future",
        exposure="battery", outcomes=OUTS["future"], restrict="no_bev_owned")
    add(study="home battery", id="battery multinomial past", role="sensitivity", stream="past", exposure="battery",
        outcomes=["fuel4"], multinomial=True)
    return S


FAMILIES = {
    "novated lease, BEV minus HEV in both streams (Holm)": [("novated main past", "BEV minus HEV"), ("novated main future", "BEV minus HEV")],
    "home battery, future BEV minus HEV and PHEV minus HEV (Holm)": [("battery main future", "BEV minus HEV"),
                                                                    ("battery main future", "PHEV minus HEV")],
}

SUBGROUPS = [("income", [1, 2, 3]), ("age", [1, 2, 3]), ("gender", [1, 2]), ("owner", [1, 2])]
SUBGROUP_TARGETS = [("novated main past", "novated_out", "past", "bought_bev", "BEV"),
                    ("novated main future", "novated_out", "future", "cons_bev", "BEV"),
                    ("battery main future", "battery", "future", ("cons_bev", "cons_hev"), "BEV minus HEV"),
                    ("battery main future", "battery", "future", ("cons_phev", "cons_hev"), "PHEV minus HEV"),
                    ("battery main past", "battery", "past", "bought_bev", "BEV")]


def population(f, stream, spec):
    m = f["obs_primary"].astype(bool) & (f["obs_stream"] == stream)
    for o in spec["outcomes"]:
        base = "fuel4" if o.startswith("bought_") else o
        if base in ("rep_plugin", "rep_hev", "likely_bev"):
            continue
        m &= f["obs_" + base].notna()
    e = spec["exposure"]
    if e in ("novated_out", "novated_loan", "novated_sav"):
        if e == "novated_out":
            m &= f["obs_fingrp"].isin([1, 3])
        elif e == "novated_loan":
            m &= f["obs_fingrp"].isin([2, 3])
        else:
            m &= (f["obs_fingrp"] == 3) | f["obs_fin_savings"].astype(bool)
    r = spec.get("restrict")
    if r == "employee":
        m &= f["obs_employ"].isin([1, 3])
    elif r == "rep_known_conv":
        m &= f["obs_rep_known_conv"].astype(bool)
    elif r == "new":
        m &= f["obs_new"] == 1
    elif r == "bev_considerer":
        m &= (f["obs_cons_bev"] == 1) & f["obs_likely_bev"].notna()
    elif r == "solar_household":
        m &= f["obs_solar"] == 1
    elif r == "finance_known":
        m &= f["obs_fingrp"].isin([1, 2, 3, 4])
    elif r == "no_bev_owned":
        m &= f["obs_owns_bev"] == 0
    return m


def method_frame(f, method, covars, exposure, outcomes):
    g = f.copy()
    used = list(dict.fromkeys(covars + [exposure]))
    if method in ("cc", "mc"):
        for c in IMPUTE_ALL:
            if c in g and "obs_" + c in g:
                g[c] = g["obs_" + c]
        g = derive(g)
        g = g[g[exposure].notna()]
        for o in outcomes:
            g = g[g[o].notna()]
        if method == "cc":
            g = g[g[[c for c in covars]].notna().all(axis=1)]
            return g, covars
        new_cov = []
        for c in covars:
            if c in CAT:
                new_cov.append(c + "__mc")
            elif g[c].isna().any():
                new_cov += [c, c + "__mi"]
            else:
                new_cov.append(c)
        return g, new_cov
    return g, covars


IMPUTE_ALL = sorted(set(IMPUTE["past"]) | set(IMPUTE["future"]))


def fmt(x, k=1):
    return round(100 * x, k)


def run_spec(spec, imps, d_obs):
    rows = []
    st = spec["stream"]
    e = spec["exposure"]
    obs = derive(d_obs[st])
    for c in IMPUTE_ALL:
        if c in obs and "obs_" + c in obs:
            obs[c] = obs["obs_" + c]
    obs = derive(obs)
    pop = population(obs, st, spec)
    po = obs[pop]
    base = {"study": spec["study"], "analysis": spec["id"], "role": spec["role"], "stream": st, "exposure": e}
    if spec.get("history"):
        return run_history(spec, po, base)
    outs = spec["outcomes"]
    oc = ["fuel4"] if spec.get("multinomial") else outs
    cell_outs = ["bought_bev", "bought_phev", "bought_hev"] if spec.get("multinomial") else outs
    if len(po) == 0 or not cells_ok(po, e, cell_outs):
        AUDIT.append({"item": spec["id"], "group": "", "category": "", "action": "model not reported",
                      "reason": "an exposure by outcome cell under 5"})
        return [dict(base, status="thin")]
    covars = list(spec["covars"])
    ladder = spec.get("ladder")
    n_exp = int((po[e] == 1).sum())
    n_mis_e = int(po[e].isna().sum())
    for method in spec["methods"]:
        Qs, Us, chk_all, labels, n_used = [], [], [], None, None
        frames = imps[st] if method == "mi" else [None]
        merges_notes = []
        for fi in frames:
            f = derive(fi) if method == "mi" else obs.copy()
            f = f[population(f, st, spec)]
            f, cv = method_frame(f, method, covars, e, oc)
            if method == "mi":
                f = f[f[e].notna()]
            merges, notes = make_merges(f, cv + (ladder or []))
            merges_notes = notes
            if spec.get("multinomial"):
                Q, U, chk = mlogit_standardised(f, e, cv, merges)
                labels = ["BEV", "PHEV", "HEV", "BEV minus HEV"]
            else:
                items = item_list(e, outs, cv)
                cons = std_contrasts(outs)
                if ladder:
                    items += item_list(e, outs, cv + ladder)
                    k = len(outs)
                    cons = [(lab + " base", t) for lab, t in std_contrasts(outs)] + \
                           [(lab + " adjusted", [(c, i + k) for c, i in t]) for lab, t in std_contrasts(outs)] + \
                           [(lab + " change", [(c, i + k) for c, i in t] + [(-c, i) for c, i in t])
                            for lab, t in std_contrasts(outs)]
                theta, V, chk = estimate(f, items, merges)
                L, labels = contrast_matrix(len(items), cons)
                comps = []
                for i in range(len(outs)):
                    comps.append((theta[2 * i], theta[2 * i + 1]))
                Q, U = L @ theta, L @ V @ L.T
                chk["components"] = comps
            Qs.append(Q)
            Us.append(U)
            chk_all.append(chk)
            n_used = len(f)
        dfc = max(n_used - 25, 10)
        pooled = pool(Qs, Us, dfc)
        conv = all(c["converged"] for c in chk_all)
        firth = any(c["firth"] for c in chk_all)
        maxc = max(c["max_coef"] for c in chk_all)
        comps = None
        if "components" in chk_all[0]:
            comps = np.mean([c["components"] for c in chk_all], axis=0)
        for j, lab in enumerate(labels):
            r = pooled[j]
            row = dict(base, status="estimated", method={"mi": "multiple imputation", "cc": "complete case",
                                                         "mc": "missing category"}[method],
                       term=lab, n=n_used, n_exposed=n_exp, exposure_imputed=safe_count(n_mis_e) if method == "mi" else 0,
                       points=fmt(r["est"]), low=fmt(r["low"]), high=fmt(r["high"]), p_raw=r["p"],
                       detectable=fmt(2.8 * r["se"]), fmi=round(r["fmi"], 2), converged=conv, firth=firth,
                       max_coef=round(maxc, 1), grouping="; ".join(merges_notes))
            if comps is not None and lab in [SHORT[o] for o in outs]:
                i = [SHORT[o] for o in outs].index(lab)
                row["prob_exposed"], row["prob_reference"] = fmt(comps[i][0]), fmt(comps[i][1])
            rows.append(row)
        if method == "mi" and spec["id"] == "battery main future":
            pick = [labels.index("BEV minus HEV"), labels.index("PHEV minus HEV")]
            F, p = d1_test([q[pick] for q in Qs], [u[np.ix_(pick, pick)] for u in Us])
            rows.append(dict(base, status="estimated", method="multiple imputation",
                             term="joint test, BEV minus HEV and PHEV minus HEV (D1)", n=n_used,
                             n_exposed=n_exp, p_raw=p, note=f"F {F:.2f}"))
    return rows


def run_history(spec, po, base):
    rows = []
    e = spec["exposure"]
    for o in spec["outcomes"]:
        f = po[[e, o] + CTL].dropna()
        lab = "replaced car plug in against petrol or diesel" if o == "rep_plugin" else \
            "replaced car non plug in hybrid against petrol or diesel"
        if len(f) == 0 or not cells_ok(f, e, [o]):
            AUDIT.append({"item": spec["id"] + " " + lab, "group": "", "category": "", "action": "model not reported",
                          "reason": "an exposure by outcome cell under 5"})
            rows.append(dict(base, status="thin", term=lab))
            continue
        merges, notes = make_merges(f, CTL)
        theta, V, chk = estimate(f, [(e, o, CTL)], merges)
        d = theta[0] - theta[1]
        se = math.sqrt(max(V[0, 0] + V[1, 1] - 2 * V[0, 1], 0))
        rows.append(dict(base, status="estimated", method="complete case", term=lab, n=len(f),
                         n_exposed=int((f[e] == 1).sum()), points=fmt(d), low=fmt(d - Z95 * se),
                         high=fmt(d + Z95 * se), p_raw=t_p(d / se, 1e9) if se > 0 else float("nan"),
                         prob_exposed=fmt(theta[0]), prob_reference=fmt(theta[1]), converged=chk["converged"],
                         firth=chk["firth"], max_coef=round(chk["max_coef"], 1), grouping="; ".join(notes)))
    return rows


def run_subgroups(imps, d_obs):
    rows = []
    for aid, e, st, outc, lab in SUBGROUP_TARGETS:
        outs = list(outc) if isinstance(outc, tuple) else [outc]
        spec = {"exposure": e, "outcomes": outs, "restrict": None}
        for var, levels in SUBGROUPS:
            est = {}
            for lv in levels:
                Qs, Us, n_used, ok = [], [], 0, True
                obs = derive(d_obs[st])
                for c in IMPUTE_ALL:
                    if c in obs and "obs_" + c in obs:
                        obs[c] = obs["obs_" + c]
                obs = derive(obs)
                po = obs[population(obs, st, spec) & (obs["obs_" + var] == lv)]
                if len(po) == 0 or not cells_ok(po, e, outs):
                    ok = False
                if ok:
                    cv = [c for c in CTL if c != var]
                    for fi in imps[st]:
                        f = derive(fi)
                        f = f[population(f, st, spec) & (f["obs_" + var] == lv)]
                        f = f[f[e].notna()]
                        merges, _ = make_merges(f, cv)
                        theta, V, _ = estimate(f, item_list(e, outs, cv), merges)
                        cons = [(lab, [(1, 0)] if len(outs) == 1 else [(1, 0), (-1, 1)])]
                        L, _ = contrast_matrix(len(outs), cons)
                        Qs.append(L @ theta)
                        Us.append(L @ V @ L.T)
                        n_used = len(f)
                    r = pool(Qs, Us, max(n_used - 20, 10))[0]
                    est[lv] = (Qs, Us, r)
                    rows.append({"study": "novated lease" if aid.startswith("novated") else "home battery", "analysis": aid + " subgroup",
                                 "role": "subgroup", "stream": st, "exposure": e, "status": "estimated",
                                 "method": "multiple imputation", "term": f"{lab}, {var} {LABEL[var][lv]}",
                                 "n": n_used, "points": fmt(r["est"]), "low": fmt(r["low"]), "high": fmt(r["high"]),
                                 "p_raw": r["p"], "detectable": fmt(2.8 * r["se"])})
                else:
                    AUDIT.append({"item": f"{aid} subgroup {var} {LABEL[var][lv]}", "group": "", "category": "",
                                  "action": "model not reported", "reason": "an exposure by outcome cell under 5"})
                    rows.append({"study": "novated lease" if aid.startswith("novated") else "home battery", "analysis": aid + " subgroup",
                                 "role": "subgroup", "stream": st, "exposure": e, "status": "thin",
                                 "term": f"{lab}, {var} {LABEL[var][lv]}"})
            keys = sorted(est)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a, b = est[keys[i]], est[keys[j]]
                    Qd = [qa - qb for qa, qb in zip(a[0], b[0])]
                    Ud = [ua + ub for ua, ub in zip(a[1], b[1])]
                    r = pool(Qd, Ud, 100)[0]
                    rows.append({"study": "novated lease" if aid.startswith("novated") else "home battery", "analysis": aid + " subgroup difference",
                                 "role": "subgroup", "stream": st, "exposure": e, "status": "estimated",
                                 "method": "multiple imputation",
                                 "term": f"{lab}, {var} {LABEL[var][keys[i]]} minus {LABEL[var][keys[j]]}",
                                 "points": fmt(r["est"]), "low": fmt(r["low"]), "high": fmt(r["high"]),
                                 "p_raw": r["p"], "detectable": fmt(2.8 * r["se"])})
    return rows


def support_checks(d_obs):
    rows = []
    for e, study in (("novated_out", "novated lease"), ("battery", "home battery"), ("hems", "home battery")):
        for st in ("past", "future"):
            obs = derive(d_obs[st])
            for c in IMPUTE_ALL:
                if c in obs and "obs_" + c in obs:
                    obs[c] = obs["obs_" + c]
            obs = derive(obs)
            po = obs[population(obs, st, {"exposure": e, "outcomes": OUTS[st]})]
            f = po[[e] + CTL].dropna()
            if f[e].sum() < MIN_CELL or (1 - f[e]).sum() < MIN_CELL:
                continue
            merges, _ = make_merges(f, CTL)
            X = design(f, e, CTL, merges)
            Xp = np.delete(X, 1, axis=1)
            r = logit_fit(f[e].values.astype(float), Xp)
            ps = r["p"]
            ex, rf = ps[f[e].values == 1], ps[f[e].values == 0]
            lo, hi = max(ex.min(), rf.min()), min(ex.max(), rf.max())
            outside = int(((ps < lo) | (ps > hi)).sum())
            rows.append({"study": study, "analysis": "support check", "role": "check", "stream": st, "exposure": e,
                         "status": "estimated", "term": "respondents outside common propensity range",
                         "n": len(f), "note": "none" if outside == 0 else (
                             "fewer than 5" if outside < MIN_CELL else str(outside)),
                         "points": "", "low": round(100 * lo, 1), "high": round(100 * hi, 1)})
    return rows


def holm(rows):
    for fam, members in FAMILIES.items():
        chosen = [r for r in rows if (r.get("analysis"), r.get("term")) in members
                  and r.get("method") == "multiple imputation" and r.get("status") == "estimated"]
        chosen.sort(key=lambda r: r["p_raw"])
        running, m = 0.0, len(members)
        for i, r in enumerate(chosen):
            running = max(running, min(1.0, (m - i) * r["p_raw"]))
            r["p_holm"] = running
            r["family"] = fam


def descriptive_tables(d_obs):
    T = []
    for st in ("past", "future"):
        obs = derive(d_obs[st])
        for c in IMPUTE_ALL:
            if c in obs and "obs_" + c in obs:
                obs[c] = obs["obs_" + c]
        obs = derive(obs)
        prim = obs[obs["obs_primary"].astype(bool) & (obs["obs_stream"] == st)]
        chan = prim["fingrp"].map({1: "outright", 2: "new loan", 3: "novated lease"})
        batt = prim["battery"].map({0.0: "no battery", 1.0: "battery"})
        for var in ("age", "gender", "income", "owner", "employ"):
            vals = prim[var].map(LABEL[var]).fillna("no valid response")
            ok = chan.notna()
            T += safe_table(pd.crosstab(vals[ok], chan[ok]), f"novated lease, {var} by finance channel, {st}")
            ok = batt.notna()
            T += safe_table(pd.crosstab(vals[ok], batt[ok]), f"home battery, {var} by battery, {st}")
        for var, lab in (("tech", "early technology adopter"), ("solar", "solar"), ("battery", "home battery"),
                         ("hems", "energy management system"), ("house", "separate house"),
                         ("offstreet", "off street parking")):
            vals = prim[var].map({0.0: "no", 1.0: lab}).fillna("not sure or no valid response")
            ok = chan.notna()
            T += safe_table(pd.crosstab(vals[ok], chan[ok]), f"novated lease, {lab} by finance channel, {st}")
            if var != "battery":
                ok = batt.notna()
                T += safe_table(pd.crosstab(vals[ok], batt[ok]), f"home battery, {lab} by battery, {st}")
        outs = OUTS[st]
        for o in outs:
            vals = prim[o].map({0.0: "no", 1.0: SHORT[o]})
            ok = chan.notna() & vals.notna()
            T += safe_table(pd.crosstab(vals[ok], chan[ok]), f"Raw outcome shares, {SHORT[o]} by finance channel, {st}")
            ok = batt.notna() & vals.notna()
            T += safe_table(pd.crosstab(vals[ok], batt[ok]), f"Raw outcome shares, {SHORT[o]} by battery, {st}")
        aw = prim["fbt_aware"]
        ok = chan.notna() & aw.notna()
        T += safe_table(pd.crosstab(aw[ok].map({0.0: "not selected", 1.0: "aware of FBT exemption"}), chan[ok]),
                        f"novated lease, FBT exemption awareness among those shown the question, {st}")
        inf = prim["fbt_influence"]
        ok = chan.notna() & inf.notna() & (aw == 1)
        T += safe_table(pd.crosstab(inf[ok].map({0.0: "not selected", 1.0: "FBT exemption influential"}), chan[ok]),
                        f"novated lease, FBT exemption influence among those aware, {st}")
        s = prim[["battery", "hems", "solar"]].dropna()
        T += safe_table(pd.crosstab(s["hems"].map({0.0: "no HEMS", 1.0: "HEMS"}),
                                    s["battery"].map({0.0: "no battery", 1.0: "battery"})),
                        f"home battery, energy management system by battery, complete answers, {st}")
        T += safe_table(pd.crosstab(s["solar"].map({0.0: "no solar", 1.0: "solar"}),
                                    s["battery"].map({0.0: "no battery", 1.0: "battery"})),
                        f"home battery, solar by battery, complete answers, {st}")
        rc = np.where(prim["obs_rep_plugin"] == 1, "plug in", np.where(prim["obs_rep_hev"] == 1, "non plug in hybrid",
                      np.where(prim["obs_rep_conv"].astype(bool), "petrol or diesel", None)))
        rc = pd.Series(rc, index=prim.index)
        ok = rc.notna() & chan.notna()
        T += safe_table(pd.crosstab(rc[ok], chan[ok]), f"Vehicle history, replaced car by finance channel, {st}")
        ok = rc.notna() & batt.notna()
        T += safe_table(pd.crosstab(rc[ok], batt[ok]), f"Vehicle history, replaced car by battery, {st}")
        flow = pd.DataFrame({"n": [len(prim), int(chan.notna().sum()), int(batt.notna().sum())]},
                            index=["primary stream", "finance channel outright, loan or novated", "battery coded"])
        for k, v in flow["n"].items():
            T.append({"table": f"Sample flow, {st}", "group": "", "category": k, "n": safe_count(int(v)), "percent": ""})
    return T


FIELDS = ["study", "analysis", "role", "family", "stream", "exposure", "method", "term", "status", "n",
          "n_exposed", "exposure_imputed", "prob_exposed", "prob_reference", "points", "low", "high", "p",
          "p_holm", "detectable", "fmi", "converged", "firth", "max_coef", "grouping", "note"]


def finish(rows):
    for r in rows:
        if "p_raw" in r and r["p_raw"] == r["p_raw"]:
            r["p"] = float(f"{r['p_raw']:.3g}")
        if "p_holm" in r:
            r["p_holm"] = float(f"{r['p_holm']:.3g}")
    return rows


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def main():
    started = datetime.datetime.now()
    os.makedirs(OUT, exist_ok=True)
    outcome = "failed"
    try:
        say(f"Script sha256 {sha(os.path.abspath(__file__))}")
        say(f"Imputations {M_IMP}, cycles {CYCLES}, seed {SEED}.")
        say("Reading the data file.")
        raw = read_source(SOURCE)
        d = build(raw)
        for c in list(d.columns):
            d["obs_" + c] = d[c]
        rng = np.random.default_rng(SEED)
        imps, d_obs = {}, {}
        for st in ("past", "future"):
            s = d[d["primary"] & (d["stream"] == st)].copy()
            d_obs[st] = s
            cols = IMPUTE[st]
            say(f"Imputing the {st} stream ({len(cols)} variables).")
            sets = impute(s, cols, M_IMP, CYCLES, rng)
            imps[st] = []
            for m in sets:
                f = s.copy()
                f[cols] = m[cols].values
                imps[st].append(f)
        rows = []
        for spec in specs():
            say("Analysis: " + spec["id"])
            for r in run_spec(spec, imps, d_obs):
                r.setdefault("family", spec.get("family", ""))
                if r.get("term") not in ("BEV minus HEV", "PHEV minus HEV"):
                    r["family"] = ""
                rows.append(r)
        say("Subgroups.")
        rows += run_subgroups(imps, d_obs)
        rows += support_checks(d_obs)
        holm(rows)
        for r in rows:
            if r.get("family") and "p_holm" not in r:
                r["family"] = ""
        finish(rows)
        tables = descriptive_tables(d_obs)

        write_csv(os.path.join(OUT, "results.csv"), rows, FIELDS)
        write_csv(os.path.join(OUT, "tables.csv"), tables, ["table", "group", "category", "n", "percent"])
        write_csv(os.path.join(OUT, "audit.csv"), AUDIT, ["item", "group", "category", "action", "reason"])
        say(f"Finished. {len(rows)} result rows, {len(tables)} table rows.")
        outcome = "finished"
    except RunStop as e:
        say(str(e))
    except Exception:
        say("Unexpected error:")
        say(traceback.format_exc(limit=4))
    finally:
        with open(os.path.join(OUT, "run-log.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"analysis.py {outcome}\nstarted {started.isoformat(timespec='seconds')}\n"
                     f"finished {datetime.datetime.now().isoformat(timespec='seconds')}\n"
                     f"data file {os.path.basename(SOURCE)}\npython {platform.python_version()} "
                     f"pandas {pd.__version__} numpy {np.__version__}\n\n")
            fh.write("\n".join(MESSAGES))
    return 0 if outcome == "finished" else 1


if __name__ == "__main__":
    sys.exit(main())
