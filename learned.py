"""Learned minutes, SILENT TEST (Joe OK 2026-12-25): a correction to our projected minutes learned from
the 2024-25 and 2025-26 seasons. Runs beside the live projections and never changes them:
project.py calls shadow() after its own files are written, the result goes to
output/<date>/learned_<HHMM>.csv, and grade.py compares the two every morning.

  data/learned_minutes.npz   the trained trees (made by research/learned_minutes_fit.py; box scores only)
"""
import numpy as np
import pandas as pd

from config import DATA, PARAMS, SCORING

MODEL = DATA / "learned_minutes.npz"
NAMES = ["proj", "start", "rank", "n_act", "tot", "pos", "rest", "last_margin", "out_min", "new_out", "back_min",
         "out_pos", "back_pos", "ahead_pos", "next_pos", "avg3", "avg5", "avg10", "season", "n_season", "played10",
         "sd10", "max10", "dnp5", "start5", "gap", "days", "newteam", "left_hurt", "trend", "m1", "m2", "m3", "m4", "m5"]


def features(R, pg):
    """One row of inputs per row of R (columns: day = days since 1970, team, player_id, proj_min,
    starter_tonight), using only games in pg before that day. R holds everyone available that night."""
    pg = pg.sort_values(["game_date", "game_id"])
    dn = pd.Series(pg["game_date"].values.astype("datetime64[D]").astype(int), index=pg.index)
    pg = pg.assign(dn=dn)
    H = {p: (d["dn"].values, d["status"].values, d["min"].values.astype(float), d["starter"].values.astype(bool),
             d["team"].values, d["season"].values, d["left_hurt"].values.astype(bool), float(d["pos"].iloc[-1]))
         for p, d in pg.groupby("player_id", sort=False)}
    TG = {t: (d["dn"].values, d["game_id"].values) for t, d in pg.drop_duplicates(["team", "game_id"]).groupby("team")}
    who = pg[pg["status"] == "played"].groupby(["game_id", "team"])["player_id"].apply(list).to_dict()
    margin = pg.drop_duplicates(["game_id", "team"]).set_index(["game_id", "team"])["margin"].to_dict()

    def past(p, day):
        h = H.get(p)
        if h is None:
            return None
        n = np.searchsorted(h[0], day)
        return [x[:n] for x in h[:7]] + [h[7]]

    def usual(h):                              # average of the last 10 games he was available for
        if h is None:
            return 0.0
        m = h[2][(h[1] != "out") & ~h[6]][-10:]
        return float(m.mean()) if len(m) else 0.0

    mean = lambda a: a.mean() if len(a) else 0
    R = R.assign(_i=range(len(R)))
    F = np.zeros((len(R), len(NAMES)))
    for (day, tm), g in R.groupby(["day", "team"], sort=False):
        days, gids = TG.get(tm, (np.array([]), np.array([])))
        n = np.searchsorted(days, day)
        prev, pday = gids[max(0, n - 10):n], days[max(0, n - 10):n]
        act = set(g["player_id"])
        hs = {p: past(p, day) for p in act}
        bs = {p: usual(h) for p, h in hs.items()}
        rec = set().union(*[who.get((x, tm), []) for x in prev])
        ob = {p: usual(past(p, day)) for p in rec - act}                       # out tonight: usual minutes
        last = set(who.get((prev[-1], tm), [])) if len(prev) else set()
        newout = sum(m for p, m in ob.items() if p in last)
        back = {p: bs[p] for p in act if p not in last and bs[p] >= 15}        # regulars coming back
        tot, nact = g["proj_min"].sum(), len(g)
        lm = abs(margin.get((prev[-1], tm), 0)) if len(prev) else 0
        rest = day - pday[-1] if len(prev) else 9
        rank = g["proj_min"].rank(ascending=False, method="first")
        mates = list(zip(g["player_id"], g["proj_min"]))
        for i, p, pm, st, rk in zip(g["_i"], g["player_id"], g["proj_min"], g["starter_tonight"], rank):
            h = hs[p]
            pos = h[7] if h else 3.0
            near = lambda q: abs((H[q][7] if q in H else 3.0) - pos) <= 1
            f = [pm, float(bool(st)), rk, nact, tot, pos, rest, lm, sum(ob.values()), newout,
                 sum(v for q, v in back.items() if q != p),
                 sum(v for q, v in ob.items() if near(q)),
                 sum(v for q, v in back.items() if q != p and near(q)),
                 sum(1 for q, m in mates if q != p and m > pm and near(q)),
                 max([m for q, m in mates if q != p and m <= pm and near(q)], default=0)]
            L = [-1.0] * 5
            if h is not None and len(h[0]):
                a, played = h[1] != "out", h[1] == "played"
                av, sv, pl = h[2][a], h[2][a & (h[5] == h[5][-1])], h[2][played][-10:]
                z = np.where(a, h[2], -1.0)[-5:][::-1]
                L[:len(z)] = list(z)
                gap = int((pday > h[0][played][-1]).sum()) if played.any() else 10
                f += [mean(av[-3:]), mean(av[-5:]), mean(av[-10:]), mean(sv), len(sv), mean(pl),
                      pl.std() if len(pl) else 0, pl.max() if len(pl) else 0,
                      (av[-5:] == 0).mean() if len(av) else 1, h[3][a][-5:].mean() if a.any() else 0,
                      gap, day - h[0][-1], float(h[4][-1] != tm), float(h[6][-1]),
                      av[-1] - av[-6:-1].mean() if len(av) > 5 else 0]
            else:
                f += [0] * 10 + [10, 30, 1, 0, 0]
            F[i] = f + L
    return F


def save_model(models, note):
    """models: research/_gbt.GBT fits (same depth); predictions are their average."""
    np.savez_compressed(MODEL, note=note, names=NAMES, n_models=len(models),
                        **{f"m{i}_edges": np.concatenate(m.E) for i, m in enumerate(models)},
                        **{f"m{i}_edge_n": [len(e) for e in m.E] for i, m in enumerate(models)},
                        **{f"m{i}_feat": np.array([np.concatenate([f for f, _ in t]) for t, _ in m.T], np.int16) for i, m in enumerate(models)},
                        **{f"m{i}_cut": np.array([np.concatenate([c for _, c in t]) for t, _ in m.T], np.int16) for i, m in enumerate(models)},
                        **{f"m{i}_leaf": np.array([L for _, L in m.T]) for i, m in enumerate(models)})


def predict(X):
    """Minutes to add to (or take from) our projection."""
    z = np.load(MODEL)
    if list(z["names"]) != NAMES:
        raise ValueError("learned_minutes.npz was trained on different inputs: retrain it")
    out = np.zeros(len(X))
    for i in range(int(z["n_models"])):
        E = np.split(z[f"m{i}_edges"], np.cumsum(z[f"m{i}_edge_n"])[:-1])
        B = np.stack([np.searchsorted(e, X[:, j], side="right") for j, e in enumerate(E)], 1)
        feat, cut, leaf = z[f"m{i}_feat"], z[f"m{i}_cut"], z[f"m{i}_leaf"]
        rows, depth = np.arange(len(X)), int(np.log2(leaf.shape[1]))
        for f, c, v in zip(feat, cut, leaf):
            node = np.zeros(len(X), int)
            for d in range(depth):             # level d's splits sit at 2^d-1 .. 2^(d+1)-2
                k = node + 2 ** d - 1
                node = node * 2 + ((f[k] >= 0) & (B[rows, np.maximum(f[k], 0)] > c[k]))
            out += v[node]
    return out / int(z["n_models"])


def shadow(allp, pg, date):
    """What tonight's numbers would be with learned minutes. Returns a new table; allp is not touched."""
    a = allp[(allp["Status"].fillna("") != "OUT") & allp["proj_min"].notna() & allp["games"].notna()].reset_index(drop=True)
    a = a.assign(player_id=a["player_id"].astype(int), day=int(np.datetime64(date, "D").astype(int)))
    add = predict(np.nan_to_num(features(a[["day", "team", "player_id", "proj_min", "starter_tonight"]], pg)))
    pm = a["proj_min"]
    new = (pm + add).clip(0, 40)
    held = a["override"].fillna("").ne("") | a["restriction_note"].fillna("").ne("")
    new = new.where(~held, np.minimum(new, pm))                # never lift a player on a minutes limit / override
    new = new.where(pm > 0, 0.0)
    out = a[["player_id", "name", "team", "Status", "starter_tonight", "proj_min", "fp_DK", "fp_FD", "tip"]].copy()
    out["learned_min"] = new.round(2)
    mult = np.where(pm > 2, new / pm.clip(lower=0.1), 1.0)
    w = PARAMS.get("props_blend", 0.0)
    for site in ("DK", "FD"):
        base = a[f"model_fp_{site}"] if f"model_fp_{site}" in a else a[f"fp_{site}"]
        fp = np.where(pm > 2, base * mult, base + (new - pm) * 0.8)            # points move with the minutes ...
        for s in ("pts", "reb", "ast", "fg3m"):                                # ... then the same props blend as live
            if f"prop_{s}" in a and f"model_{s}" in a:
                fp = fp + w * SCORING[site][s] * (a[f"prop_{s}"] - a[f"model_{s}"] * mult).fillna(0).where(a["fp_DK"] > 0, 0)
        out[f"learned_{site}"] = np.maximum(fp, 0).round(3)
    return out
