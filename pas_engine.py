"""pas_engine.py -- engine of the DPBAOR experiment, written by the notebook `short fam 1 (article)`.

Implements the method of the article "Advances in healthcare optimization models and resolution of the dynamic patient bed
assignment with operating room constraints": random-key encoding, scoring heuristic, repair, DBO / EDBO (horizontal and vertical
crossovers), SA with the composite neighbourhood of Ceschia & Schaerf, warm start from the previous day, admission gate with
rollback, idle-resource anticipation EDBO-SA+I(gamma), validator-exact cost (Python port of the C++ validator).
The numerical kernels (instance parser, incremental cost engine, repair, SA) come from the validated notebook
`or_pas_dept2_short00`; the warm start, the gate / re-solve / rollback and the anticipation are new.

DBO area bounds follow the ORIGINAL DBO (Xue & Shen 2022): Lb* = max(X*(1-R), Lb) and Ub* = min(X*(1+R), Ub)
(same for Lbb / Ubb with the global best Xb).  Table 3 of the article prints (1-R) for Ub*, Ubb: that is a typo.
"""
import os, sys, math, time, re, copy, subprocess, shutil, traceback, datetime as dt, xml.etree.ElementTree as ET
import numpy as np, pandas as pd

GENDER_PROP = os.environ.get("PAS_GENDER_PROP", "1") == "1"   # True: article (50 x min(#M,#F) per D room-day); False: validator-source reading
# a separate numba cache per gender switch (numba freezes global constants inside the compiled code)
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.abspath(f"numba_cache_gp{int(GENDER_PROP)}"))
try:
    from numba import njit as _numba_njit
    HAVE_NUMBA = True
    def njit(f): return _numba_njit(cache=True)(f)
except Exception:                                   # pure Python fallback (very slow)
    HAVE_NUMBA = False
    def njit(f): return f
_GENDER_PROP_I = 1 if GENDER_PROP else 0

VW = dict(prop=20, pref_cap=10, partial=20, gender_fixed=50, gender_same=50, transfer=100, delay=5, risk=1,
          idle_or=10, idle_room=20, overtime=3, adm_ot_per_slot=30, adm_ot_day=60, default_pref_cap=6)
# penalties used ONLY inside the search to steer towards feasibility (never part of the reported cost)
LAM_RC, LAM_OR = 1000.0, 20.0           # per excess bed-day / per excess OR minute

# ---- parameters of the article (Section 4.2 "Differences in our implementation", Table 6, Section 5.2.3) ----
P_ARTICLE = dict(
    N=60, T_max=100, roles=(12, 12, 14, 22),                 # configuration A1 retained in Section 5.2.3 (N = 60, roles 12/12/14/22)
    k=0.2, b=0.2, S=0.1, lam_sel=0.1, p_dance=0.1,           # DBO constants
    p_cx_h=0.8, p_cx_v=0.8, cx_select="per_beetle", cx_replace="thesis",   # EDBO: unconditional replacement of the first parent
    init_noise=20.0, init_delay_prob=0.1,                    # scoring heuristic
    warm_frac=0.5, warm_keep=0.8,                            # warm start: 50 % of the population around yesterday's plan, keep prob. 0.8
    T0=155.0, T0_warm=25.0, Tmin=1.5, per_temp=2000, sa_max_iters=2_000_000,   # SA: N = 2000 moves / temperature, M = 2e6 moves / daily solve
    sa_moves=dict(CR=0.49, SR=0.35, ShA=0.01, SwA=0.15),
    gamma=0.0, ant_decay=0.95, ant_days=None,                # idle-resource anticipation (None = first H days of the daily plan)
    gate=True, theta0=1.0, theta_max=8.0, max_rollbacks=8, rollback_base=8, lam_resolve=20.0,
    use_edbo=True, use_sa=True, cx_on=True)

POL = {"Any": 0, "MaleOnly": 1, "FemaleOnly": 2, "SameGender": 3}      # 3 = "D" room of the thesis

class Pat:
    __slots__ = ("idx name age male spec reg A disc L risk M pref_cap r0 initial elective has_surg soff ulen needed preferred").split()

class Instance:
    def __init__(self, path):
        self.path = path; root = ET.parse(path).getroot()
        hz = root.find("descriptor/Horizon")
        self.start = dt.date.fromisoformat(hz.get("start_day")); self.H = int(hz.get("num_days"))
        H = self.H
        def day(s): return (dt.date.fromisoformat(s) - self.start).days
        self.day = day
        # validator horizon: REPEAT·H days with REPEAT = 2.  If a stay ends later than that (as Pat_67 of test_instance.xml does) the
        # original validator aborts on `assert(d >= 0)`; we then extend the repetition factor (MSS still repeated with period H).
        last = max([day(e.get("discharge")) for e in root.find("patients")] + [day(e.get("max_admission")) for e in root.find("patients") if e.get("max_admission")] + [0])
        self.repeat = max(2, math.ceil(last / H)); self.ND = ND = self.repeat * H
        self.name = root.get("name")
        self.specs = [e.text for e in root.find("specialisms")]; self.sidx = {s: i for i, s in enumerate(self.specs)}; self.S = len(self.specs)
        self.feats = [e.text for e in root.find("features")]; self.fidx = {f: i for i, f in enumerate(self.feats)}
        dep = {}
        for e in root.find("departments"):
            main = {x.text for x in (e.find("main_specialisms") if e.find("main_specialisms") is not None else [])}
            aux = {x.text for x in (e.find("aux_specialisms") if e.find("aux_specialisms") is not None else [])}
            dep[e.get("name")] = dict(main=main, aux=aux, min_age=int(e.get("min_age") or 0), max_age=int(e.get("max_age") or 120))
        self.rooms = []
        for i, e in enumerate(root.find("rooms")):
            fe = e.find("features")
            self.rooms.append(dict(idx=i, name=e.get("name"), cap=int(e.get("capacity")), dept=e.get("department"),
                                   pol=POL.get(e.get("gender_policy"), 0), feats=frozenset(x.text for x in fe) if fe is not None else frozenset()))
        self.R = len(self.rooms); self.ridx = {r["name"]: r["idx"] for r in self.rooms}
        self.cap = np.array([r["cap"] for r in self.rooms], np.int64); self.pol = np.array([r["pol"] for r in self.rooms], np.int64)
        self.beds = int(self.cap.sum())
        tr = {t.get("name"): (t.get("specialism"), int(t.get("surgery") or 0), int(t.get("length") or 0)) for t in root.find("treatments")}
        self.tr = tr
        # MSS in minutes, repeated with period H over 2H days (validator: RepeatMSS)
        ors = root.find("or_slots"); self.slot_len = int(ors.get("slot_length"))
        base = np.zeros((self.S, ND), np.int64)
        for d in ors:
            k = day(d.get("name"))
            for sa in d: base[self.sidx[sa.get("name")], k] = int(sa.get("number_or_slots")) * self.slot_len
        self.mss = base.copy()
        for t in range(H, ND): self.mss[:, t] = self.mss[:, t % H]
        self.admot = (self.mss // self.slot_len) * VW["adm_ot_per_slot"]          # admitted overtime per specialism/day
        self.tot = self.mss.sum(0)                                                  # total OR minutes per day
        self.total_or_slots = int(self.mss[:, :H].sum())
        pats = []
        for i, e in enumerate(root.find("patients")):
            p = Pat(); p.idx = i; p.name = e.get("name"); p.age = int(e.get("age")); p.male = e.get("gender") == "Male"
            spec, surg, ulen = tr[e.get("treatment")]; p.spec = self.sidx[spec]
            p.reg, p.A, p.disc = day(e.get("registration")), day(e.get("admission")), day(e.get("discharge")); p.L = p.disc - p.A
            assert p.A >= p.reg >= 0 and p.disc > p.A, p.name
            p.risk = int(e.get("variability") or 0) != 0
            p.M = day(e.get("max_admission")) if e.get("max_admission") else ND - p.L
            p.pref_cap = int(e.get("preferred_capacity")) if e.get("preferred_capacity") else VW["default_pref_cap"]
            p.initial = e.get("room") is not None; p.r0 = self.ridx[e.get("room")] if p.initial else -1
            p.elective = not (p.reg == p.A and p.M == p.A)
            sd = e.get("surgery_day"); p.has_surg = sd is not None; p.soff = (day(sd) - p.A) if sd else -1; p.ulen = ulen if sd else 0
            p.needed = frozenset(r.get("name") for r in e.find("room_properties") if r.get("type") == "needed")
            p.preferred = frozenset(r.get("name") for r in e.find("room_properties") if r.get("type") != "needed")
            pats.append(p)
        self.pat = pats; self.n = len(pats)
        # patient x room cost (validator ComputePreprocessing); -1 = unavailable (hard)
        W = np.zeros((self.n, self.R), np.int64)
        for p in pats:
            sname = self.specs[p.spec]
            for r in self.rooms:
                d_ = dep[r["dept"]]; c = 0; ok = True
                if p.needed - r["feats"]: ok = False
                c += VW["prop"] * len(p.preferred - r["feats"])
                if p.pref_cap < r["cap"]: c += VW["pref_cap"]
                if sname in d_["main"]: pass
                elif sname in d_["aux"]: c += VW["partial"]
                else: ok = False
                if d_["min_age"] != 0 and p.age < d_["min_age"]: ok = False
                if d_["max_age"] != 0 and p.age > d_["max_age"]: ok = False
                if (r["pol"] == 1 and not p.male) or (r["pol"] == 2 and p.male): c += VW["gender_fixed"]
                W[p.idx, r["idx"]] = c if ok else -1
        self.W = W
        for p in pats:
            assert (W[p.idx] >= 0).any(), f"{p.name}: no available room (validator prints 'Infeasible')"
            assert p.A + p.L <= ND

    def known(self, d): return [p for p in self.pat if p.reg <= d]
    def total_room_requests(self, pats):      # validator: patient-days inside the ORIGINAL horizon [0,H)
        return sum(max(0, min(p.disc, self.H) - max(p.A, 0)) for p in pats)
    def total_or_requests(self, pats):        # validator: every patient with a surgery_day, urgent or not
        return sum(p.ulen for p in pats if p.has_surg)


C_L, C_MALE, C_RISK, C_ADM, C_SOFF, C_ULEN, C_EL, C_SPEC, C_A, C_DMIN, C_DMAX, C_PREV = range(12)

@njit
def _cell_room(r, t, occ, gm, gf, rl, cap, pol, H, lamrc, aw):
    o = occ[r, t]; c = cap[r]; v = 0.0
    if pol[r] == 3 and gm[r, t] > 0 and gf[r, t] > 0:
        if _GENDER_PROP_I == 1: v += 50.0 * min(gm[r, t], gf[r, t])      # article: proportional to the smaller population
        else: v += 50.0                                                   # validator reading of v2
    pot = o + rl[r, t]
    if t >= 1 and pot > c: v += 1.0 * (pot - c)      # validator loops d = 1..ND-1 for the overcrowd-risk term
    if t < H and o <= c: v -= 20.0 * o
    if o > c: v += lamrc * (o - c)
    if aw[t] > 0.0: v -= aw[t] * 20.0 * (o if o < c else c)          # anticipation bonus (search only)
    return v

@njit
def _cell_spec(s, t, orel, mss, admot, H, lamor, aw):
    e = orel[s, t]; m = mss[s, t]; ao = admot[s, t]; v = 0.0
    if e > m:
        x = e - m
        v += 3.0 * (x if x < ao else ao)
        if x > ao: v += lamor * (x - ao)
    if t < H: v -= 10.0 * (e if e < m else m)
    if aw[t] > 0.0: v -= aw[t] * 10.0 * (e if e < m else m)          # anticipation bonus (search only)
    return v

@njit
def _cell_day(t, oral, tot, lamor):
    a = oral[t]; m = tot[t]; v = 0.0
    if a > m:
        x = a - m
        v += 3.0 * (x if x < 60 else 60)
        if x > 60: v += lamor * (x - 60)
    return v

@njit
def _apply(i, sg, r, y, PI, SCI, occ, gm, gf, rl, orel, oral):
    d0 = SCI[0]; ND = SCI[1]
    fs = y if y > d0 else d0; e = y + PI[i, C_L]
    for t in range(fs, e):
        occ[r, t] += sg
        if PI[i, C_MALE] == 1: gm[r, t] += sg
        else: gf[r, t] += sg
    if PI[i, C_RISK] == 1 and e < ND: rl[r, e] += sg
    if PI[i, C_ADM] == 0 and PI[i, C_SOFF] >= 0:
        t = y + PI[i, C_SOFF]
        oral[t] += sg * PI[i, C_ULEN]
        if PI[i, C_EL] == 1: orel[PI[i, C_SPEC], t] += sg * PI[i, C_ULEN]

@njit
def _pcost(i, r, y, PI, Wf, SCI):
    d0 = SCI[0]; fs = y if y > d0 else d0; e = y + PI[i, C_L]
    v = float(Wf[i, r] * (e - fs)); pv = PI[i, C_PREV]
    if pv >= 0 and r != pv: v += 100.0
    if PI[i, C_ADM] == 0: v += 5.0 * (y - PI[i, C_A])
    return v

@njit
def _cells(i, r, y, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD):
    cap, pol, mss, admot, tot, aw = IN
    d0 = SCI[0]; ND = SCI[1]; H = SCI[2]
    fs = y if y > d0 else d0; e = y + PI[i, C_L]; v = 0.0
    for t in range(fs, e):
        if stR[r, t] != st:
            stR[r, t] = st; v += _cell_room(r, t, occ, gm, gf, rl, cap, pol, H, LAM[0], aw)
    if PI[i, C_RISK] == 1 and e < ND:
        if stR[r, e] != st:
            stR[r, e] = st; v += _cell_room(r, e, occ, gm, gf, rl, cap, pol, H, LAM[0], aw)
    if PI[i, C_ADM] == 0 and PI[i, C_SOFF] >= 0:
        t = y + PI[i, C_SOFF]; s = PI[i, C_SPEC]
        if stS[s, t] != st:
            stS[s, t] = st; v += _cell_spec(s, t, orel, mss, admot, H, LAM[1], aw)
        if stD[t] != st:
            stD[t] = st; v += _cell_day(t, oral, tot, LAM[1])
    return v

@njit
def _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral):
    cap, pol, mss, admot, tot, aw = IN
    n = PI.shape[0]; R = occ.shape[0]; ND = occ.shape[1]; S = orel.shape[0]; H = SCI[2]
    v = 0.0
    for i in range(n): v += _pcost(i, room[i], PI[i, C_A] + delta[i], PI, Wf, SCI)
    rcv = 0.0; orv = 0.0
    for r in range(R):
        for t in range(ND):
            v += _cell_room(r, t, occ, gm, gf, rl, cap, pol, H, LAM[0], aw)
            if occ[r, t] > cap[r]: rcv += occ[r, t] - cap[r]
    for s in range(S):
        for t in range(ND):
            v += _cell_spec(s, t, orel, mss, admot, H, LAM[1], aw)
            x = orel[s, t] - mss[s, t] - admot[s, t]
            if x > 0: orv += x
    for t in range(ND):
        v += _cell_day(t, oral, tot, LAM[1])
        x = oral[t] - tot[t] - 60
        if x > 0: orv += x
    return v, rcv, orv

@njit
def _feasible(i, r, y, PI, IN, SCI, occ, orel, oral):
    cap, pol, mss, admot, tot, aw = IN
    d0 = SCI[0]; fs = y if y > d0 else d0; e = y + PI[i, C_L]
    for t in range(fs, e):
        if occ[r, t] >= cap[r]: return False
    if PI[i, C_ADM] == 0 and PI[i, C_SOFF] >= 0:
        t = y + PI[i, C_SOFF]; u = PI[i, C_ULEN]
        if oral[t] + u > tot[t] + 60: return False
        if PI[i, C_EL] == 1 and orel[PI[i, C_SPEC], t] + u > mss[PI[i, C_SPEC], t] + admot[PI[i, C_SPEC], t]: return False
    return True

@njit
def _order(PI, delta):
    n = PI.shape[0]; key = np.empty(n)
    for i in range(n):
        y = PI[i, C_A] + delta[i]
        key[i] = (0.0 if PI[i, C_ADM] == 1 else 1e7) + (0.0 if PI[i, C_DMAX] == PI[i, C_DMIN] else 1e6) + y * 1e3 + i
    return np.argsort(key)

@njit
def _repair_eval(room, delta, PI, Wf, CA, NC, IN, SCI, LAM, B):
    """Sequential insertion that keeps the decoded choice whenever it is feasible and otherwise moves the patient
    to the best feasible room / (later) admission day.  Returns [cost, rc violation, or violation]; room/delta are modified in place."""
    occ = B[0].copy(); gm = B[1].copy(); gf = B[2].copy(); rl = B[3].copy(); orel = B[4].copy(); oral = B[5].copy()
    n = PI.shape[0]
    for idx in _order(PI, delta):
        i = idx; r0 = room[i]; d0_ = delta[i]; placed = False
        lo = PI[i, C_DMIN]; hi = PI[i, C_DMAX]
        for dd in range(d0_, hi + 1):
            y = PI[i, C_A] + dd
            if _feasible(i, r0, y, PI, IN, SCI, occ, orel, oral):
                room[i] = r0; delta[i] = dd; placed = True; break
            for k in range(NC[i]):
                rr = CA[i, k]
                if rr != r0 and _feasible(i, rr, y, PI, IN, SCI, occ, orel, oral):
                    room[i] = rr; delta[i] = dd; placed = True; break
            if placed: break
        if not placed:
            for dd in range(lo, d0_):
                y = PI[i, C_A] + dd
                for k in range(NC[i]):
                    rr = CA[i, k]
                    if _feasible(i, rr, y, PI, IN, SCI, occ, orel, oral):
                        room[i] = rr; delta[i] = dd; placed = True; break
                if placed: break
        _apply(i, 1, room[i], PI[i, C_A] + delta[i], PI, SCI, occ, gm, gf, rl, orel, oral)
    tv, rcv, orv = _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral)
    out = np.empty(3); out[0] = tv; out[1] = rcv; out[2] = orv
    return out

@njit
def _decode_eval(u, room, delta, PI, Wf, CA, NC, CP, IN, SCI, LAM, B):
    n = PI.shape[0]
    for i in range(n):
        k = int(u[i] * NC[i]); k = NC[i] - 1 if k > NC[i] - 1 else k
        room[i] = CA[i, k]
        span = PI[i, C_DMAX] - PI[i, C_DMIN] + 1
        kd = int(u[n + i] * span); kd = span - 1 if kd > span - 1 else kd
        delta[i] = PI[i, C_DMIN] + kd
    out = _repair_eval(room, delta, PI, Wf, CA, NC, IN, SCI, LAM, B)
    for i in range(n):                                   # Lamarckian write-back of the repaired solution
        span = PI[i, C_DMAX] - PI[i, C_DMIN] + 1
        u[i] = (CP[i, room[i]] + 0.5) / NC[i]
        u[n + i] = (delta[i] - PI[i, C_DMIN] + 0.5) / span
    return out

@njit
def _scoring(noise, p_delay, seed, PI, Wf, CA, NC, IN, SCI, B, fixr, fixd):
    """Scoring heuristic of the article (Section 4.3): score = 100 - w_PRC - 20 pi_r/c_r, -1000 if the room is full, -50 if a D room already
    hosts the other gender, -100 if an admitted patient would leave its room, + Gaussian noise (std `noise`); admitted patients first, then by
    admission day.  Patients with fixr >= 0 are PRE-PLACED (warm start: room fixr, admission delay fixd); the others are placed around them."""
    cap, pol, mss, admot, tot, aw = IN
    np.random.seed(seed)
    occ = B[0].copy(); gm = B[1].copy(); gf = B[2].copy()
    n = PI.shape[0]; room = np.zeros(n, np.int64); delta = np.zeros(n, np.int64); done = np.zeros(n, np.bool_)
    d0 = SCI[0]
    for i in range(n):
        delta[i] = PI[i, C_DMIN]
        if fixr[i] >= 0:
            room[i] = fixr[i]; delta[i] = fixd[i]; done[i] = True
            y = PI[i, C_A] + delta[i]; fs = y if y > d0 else d0; e = y + PI[i, C_L]
            for t in range(fs, e):
                occ[room[i], t] += 1
                if PI[i, C_MALE] == 1: gm[room[i], t] += 1
                else: gf[room[i], t] += 1
    if p_delay > 0:
        for i in range(n):
            if (not done[i]) and PI[i, C_DMAX] > PI[i, C_DMIN] and np.random.random() < p_delay:
                delta[i] = PI[i, C_DMIN] + int(np.random.random() * (PI[i, C_DMAX] - PI[i, C_DMIN] + 1))
    key = np.empty(n)
    for i in range(n):
        key[i] = (0.0 if PI[i, C_ADM] == 1 else 1e7) + (PI[i, C_A] + delta[i]) * 1e3 + (np.random.random() if noise > 0 else 0.0) * 10 + i * 1e-3
    for i in np.argsort(key):
        if done[i]: continue
        y = PI[i, C_A] + delta[i]; fs = y if y > d0 else d0; e = y + PI[i, C_L]
        best = -1e18; br = CA[i, 0]
        for k in range(NC[i]):
            r = CA[i, k]; peak = 0
            for t in range(fs, e):
                if occ[r, t] > peak: peak = occ[r, t]
            s = 100.0 - Wf[i, r] - 20.0 * peak / cap[r]
            if peak >= cap[r]: s -= 1000.0
            if pol[r] == 3:
                for t in range(fs, e):
                    if (gf[r, t] > 0 if PI[i, C_MALE] == 1 else gm[r, t] > 0):
                        s -= 50.0; break
            if PI[i, C_PREV] >= 0 and r != PI[i, C_PREV]: s -= 100.0
            if noise > 0: s += np.random.normal() * noise
            if s > best: best = s; br = r
        room[i] = br
        for t in range(fs, e):
            occ[br, t] += 1
            if PI[i, C_MALE] == 1: gm[br, t] += 1
            else: gf[br, t] += 1
    return room, delta

@njit
def _sa(room, delta, PI, Wf, CA, NC, CP, IN, SCI, LAM, B, prm, seed):
    """Simulated annealing with the Ceschia-Schaerf neighbourhood (CR, SR, ShA, SwA) and delta evaluation.
    prm = [T0, Tmin, alpha, per_temp, max_iters, pCR, pSR, pShA]. Returns best room/delta, best cost, current cost, iterations, accepted, accepted-worse."""
    np.random.seed(seed)
    cap, pol, mss, admot, tot, aw = IN
    n = PI.shape[0]; R = B[0].shape[0]; ND = B[0].shape[1]; S = B[4].shape[0]; d0 = SCI[0]
    occ = B[0].copy(); gm = B[1].copy(); gf = B[2].copy(); rl = B[3].copy(); orel = B[4].copy(); oral = B[5].copy()
    stR = np.zeros((R, ND), np.int64); stS = np.zeros((S, ND), np.int64); stD = np.zeros(ND, np.int64); st = 0
    for i in range(n): _apply(i, 1, room[i], PI[i, C_A] + delta[i], PI, SCI, occ, gm, gf, rl, orel, oral)
    cur, _a, _b = _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral)
    best = cur; broom = room.copy(); bdelta = delta.copy()
    pend = np.where(PI[:, C_ADM] == 0)[0]; npend = len(pend)
    T = prm[0]; it = 0; acc = 0; accw = 0; max_it = int(prm[4]); per = int(prm[3])
    pCR = prm[5]; pSR = prm[5] + prm[6]; pSh = prm[5] + prm[6] + prm[7]
    while T > prm[1] and it < max_it:
        for _rep in range(per):
            if it >= max_it: break
            it += 1
            mv = np.random.random(); typ = -1
            i = int(np.random.random() * n); j = -1
            ri = room[i]; yi = PI[i, C_A] + delta[i]; rj = 0; yj = 0
            nri = ri; nyi = yi; nrj = 0; nyj = 0
            if mv < pCR:                                                    # CR: change room
                if NC[i] >= 2:
                    k = int(np.random.random() * (NC[i] - 1)); cp = CP[i, ri]
                    if k >= cp: k += 1
                    nri = CA[i, k]; typ = 0
            elif mv < pSR:                                                  # SR: swap rooms of two overlapping patients
                j = int(np.random.random() * n)
                if j != i:
                    rj = room[j]; yj = PI[j, C_A] + delta[j]
                    fsi = yi if yi > d0 else d0; fsj = yj if yj > d0 else d0
                    if rj != ri and fsi < yj + PI[j, C_L] and fsj < yi + PI[i, C_L] and CP[i, rj] >= 0 and CP[j, ri] >= 0:
                        nri = rj; nrj = ri; nyi = yi; nyj = yj; typ = 1
            elif mv < pSh:                                                  # ShA: shift admission day
                if npend > 0:
                    i = pend[int(np.random.random() * npend)]; ri = room[i]; yi = PI[i, C_A] + delta[i]; nri = ri
                    span = PI[i, C_DMAX] - PI[i, C_DMIN] + 1
                    if span >= 2:
                        k = int(np.random.random() * (span - 1)); cd = delta[i] - PI[i, C_DMIN]
                        if k >= cd: k += 1
                        nyi = PI[i, C_A] + PI[i, C_DMIN] + k; typ = 2
            else:                                                           # SwA: swap admission days (and rooms)
                if npend >= 2:
                    i = pend[int(np.random.random() * npend)]; j = pend[int(np.random.random() * npend)]
                    if i != j:
                        ri = room[i]; rj = room[j]; yi = PI[i, C_A] + delta[i]; yj = PI[j, C_A] + delta[j]
                        di = yj - PI[i, C_A]; dj = yi - PI[j, C_A]
                        if yi != yj and PI[i, C_DMIN] <= di <= PI[i, C_DMAX] and PI[j, C_DMIN] <= dj <= PI[j, C_DMAX] and CP[i, rj] >= 0 and CP[j, ri] >= 0:
                            nri = rj; nrj = ri; nyi = yj; nyj = yi; typ = 3
            if typ < 0: continue
            two = typ == 1 or typ == 3
            st += 1
            before = _cells(i, ri, yi, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            before += _cells(i, nri, nyi, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            dp = _pcost(i, nri, nyi, PI, Wf, SCI) - _pcost(i, ri, yi, PI, Wf, SCI)
            if two:
                before += _cells(j, rj, yj, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
                before += _cells(j, nrj, nyj, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
                dp += _pcost(j, nrj, nyj, PI, Wf, SCI) - _pcost(j, rj, yj, PI, Wf, SCI)
            _apply(i, -1, ri, yi, PI, SCI, occ, gm, gf, rl, orel, oral); _apply(i, 1, nri, nyi, PI, SCI, occ, gm, gf, rl, orel, oral)
            if two:
                _apply(j, -1, rj, yj, PI, SCI, occ, gm, gf, rl, orel, oral); _apply(j, 1, nrj, nyj, PI, SCI, occ, gm, gf, rl, orel, oral)
            st += 1
            after = _cells(i, ri, yi, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            after += _cells(i, nri, nyi, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            if two:
                after += _cells(j, rj, yj, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
                after += _cells(j, nrj, nyj, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            dE = dp + (after - before)
            if dE <= 0.0 or np.random.random() < math.exp(-dE / T):
                room[i] = nri; delta[i] = nyi - PI[i, C_A]
                if two: room[j] = nrj; delta[j] = nyj - PI[j, C_A]
                cur += dE; acc += 1
                if dE > 0: accw += 1
                if cur < best - 1e-9:
                    best = cur; broom[:] = room; bdelta[:] = delta
            else:
                _apply(i, -1, nri, nyi, PI, SCI, occ, gm, gf, rl, orel, oral); _apply(i, 1, ri, yi, PI, SCI, occ, gm, gf, rl, orel, oral)
                if two:
                    _apply(j, -1, nrj, nyj, PI, SCI, occ, gm, gf, rl, orel, oral); _apply(j, 1, rj, yj, PI, SCI, occ, gm, gf, rl, orel, oral)
        T *= prm[2]
    chk, _a, _b = _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral)
    return broom, bdelta, best, cur, chk, it, acc, accw, T

@njit
def _full_eval_plan(room, delta, PI, Wf, IN, SCI, LAM, B):
    """Evaluate an arbitrary (room, delta) assignment without repair (used by the fidelity tests)."""
    occ = B[0].copy(); gm = B[1].copy(); gf = B[2].copy(); rl = B[3].copy(); orel = B[4].copy(); oral = B[5].copy()
    for i in range(PI.shape[0]): _apply(i, 1, room[i], PI[i, C_A] + delta[i], PI, SCI, occ, gm, gf, rl, orel, oral)
    out = np.empty(3)
    tv, rcv, orv = _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral)
    out[0] = tv; out[1] = rcv; out[2] = orv
    return out
class SubProblem:
    """Sub-problem solved on day d: the whole 2H-day plan of the patients known on day d.
    Frozen part (past days of every patient) -> baseline arrays; free part -> variables (room, delay) of the patients that can still move."""
    def __init__(self, inst, d, state, hist, lam=(LAM_RC, LAM_OR), known=None, gamma=0.0, ant_decay=0.95, ant_days=None):
        self.inst, self.day = inst, d
        R, S, ND, H = inst.R, inst.S, inst.ND, inst.H
        occ0 = np.zeros((R, ND), np.int64); gm0 = np.zeros((R, ND), np.int64); gf0 = np.zeros((R, ND), np.int64); rl0 = np.zeros((R, ND), np.int64)
        orel0 = np.zeros((S, ND), np.int64); oral0 = np.zeros(ND, np.int64)
        const = 0.0; var = []; known = inst.known(d) if known is None else known
        for p in known:
            st = state[p.idx]; h = hist[p.idx]
            if st["status"] == "admitted":
                y = st["y"]; e = y + p.L
                for t in range(y, min(e, d)):
                    r = h[t]; occ0[r, t] += 1; (gm0 if p.male else gf0)[r, t] += 1; const += inst.W[p.idx, r]
                    prev = h[t - 1] if t > y else (p.r0 if (p.initial and t == 0) else -1)
                    if prev >= 0 and prev != r: const += VW["transfer"]
                const += VW["delay"] * (y - p.A)
                if p.has_surg:
                    s_ = y + p.soff; oral0[s_] += p.ulen
                    if p.elective: orel0[p.spec, s_] += p.ulen
                if e <= d:
                    if p.risk and e < ND: rl0[h[e - 1], e] += 1
                else: var.append(p)
            else: var.append(p)
        self.var = var; n = self.n = len(var)
        self.const = const + VW["idle_room"] * min(inst.total_room_requests(known), inst.beds * H) + VW["idle_or"] * min(inst.total_or_requests(known), inst.total_or_slots)
        PI = np.zeros((n, 12), np.int64); cands = []
        for k, p in enumerate(var):
            st = state[p.idx]; adm = st["status"] == "admitted"
            if adm:
                dmin = dmax = st["y"] - p.A; prev = hist[p.idx][d - 1] if (d - 1) in hist[p.idx] and d - 1 >= st["y"] else (p.r0 if p.initial else -1)
            else:
                dmin = max(0, d - p.A); dmax = min(p.M, ND - p.L) - p.A; dmax = max(dmax, dmin); dmax = min(dmax, ND - p.L - p.A); dmin = min(dmin, dmax); prev = -1
            PI[k] = [p.L, int(p.male), int(p.risk), int(adm), p.soff if p.has_surg else -1, p.ulen, int(p.elective), p.spec, p.A, dmin, dmax, prev]
            ok = np.where(inst.W[p.idx] >= 0)[0]
            cands.append(sorted(ok.tolist(), key=lambda r: (inst.W[p.idx, r], r)))       # best rooms first -> index = quality rank
        K = max([len(c) for c in cands] + [1])
        CA = np.zeros((n, K), np.int64); NC = np.zeros(n, np.int64); CP = -np.ones((n, R), np.int64)
        for k, c in enumerate(cands):
            NC[k] = len(c); CA[k, :len(c)] = c; CA[k, len(c):] = c[0]
            for q, r in enumerate(c): CP[k, r] = q
        self.PI, self.CA, self.NC, self.CP = PI, CA, NC, CP
        self.Wf = inst.W[[p.idx for p in var]] if n else np.zeros((0, R), np.int64)
        aw = np.zeros(ND, np.float64)                         # idle-resource anticipation: gamma * decay^(t-d) over the first days of the daily plan
        if gamma > 0:
            for t in range(d, min(ND, d + (ant_days or H))): aw[t] = gamma * ant_decay ** (t - d)
        self.IN = (inst.cap, inst.pol, inst.mss, inst.admot, inst.tot, aw)
        # ---- warm start: yesterday's plan (kind 1 = admitted patient keeps its room, kind 2 = pending patient keeps its planned room and day)
        self.wkind = np.zeros(n, np.int64); self.wroom = np.zeros(n, np.int64); self.wdelta = np.zeros(n, np.int64)
        for k, p in enumerate(var):
            st = state[p.idx]
            if PI[k, C_ADM] == 1:
                if PI[k, C_PREV] >= 0 and CP[k, PI[k, C_PREV]] >= 0: self.wkind[k], self.wroom[k], self.wdelta[k] = 1, PI[k, C_PREV], PI[k, C_DMIN]
            elif st.get("plan") is not None and CP[k, st["plan"][1]] >= 0:
                y_, r_ = st["plan"]; self.wkind[k], self.wroom[k] = 2, r_
                self.wdelta[k] = min(max(y_ - p.A, PI[k, C_DMIN]), PI[k, C_DMAX])
        self.has_warm = bool(d > 0 and (self.wkind > 0).any())
        self.SCI = np.array([d, ND, H, R, S], np.int64); self.LAM = np.array(lam, np.float64)
        self.B = (occ0, gm0, gf0, rl0, orel0, oral0)
        self.pid = np.array([p.idx for p in var], np.int64)
        self.A = PI[:, C_A]; self.adm = PI[:, C_ADM] == 1
        self.free = np.concatenate([NC > 1, PI[:, C_DMAX] > PI[:, C_DMIN]]) if n else np.zeros(0, bool)
        self.nev = 0; self._room = np.zeros(n, np.int64); self._delta = np.zeros(n, np.int64)

    # --- helpers --------------------------------------------------------------------------------------------
    def y(self, delta): return self.A + delta
    def encode(self, room, delta):
        n = self.n; u = np.empty(2 * n)
        u[:n] = (self.CP[np.arange(n), room] + .5) / self.NC
        u[n:] = (delta - self.PI[:, C_DMIN] + .5) / (self.PI[:, C_DMAX] - self.PI[:, C_DMIN] + 1)
        return u
    def eval_u(self, u):
        """decode -> repair -> evaluate; u is rewritten with the repaired solution (Lamarckian). Returns the validator-cost (+penalties if infeasible)."""
        self.nev += 1
        out = _decode_eval(u, self._room, self._delta, self.PI, self.Wf, self.CA, self.NC, self.CP, self.IN, self.SCI, self.LAM, self.B)
        return out[0] + self.const
    def decode(self, u):
        room = np.zeros(self.n, np.int64); delta = np.zeros(self.n, np.int64)
        _decode_eval(u.copy(), room, delta, self.PI, self.Wf, self.CA, self.NC, self.CP, self.IN, self.SCI, self.LAM, self.B)
        return room, delta
    def warm_fix(self, keep_pend, rng):
        """pre-placed part of a warm beetle: every admitted patient keeps its room; a pending patient keeps its planned (room, day) with probability keep_pend."""
        n = self.n; fixr = -np.ones(n, np.int64); fixd = np.zeros(n, np.int64)
        for k in range(n):
            kd = self.wkind[k]
            if kd == 1 or (kd == 2 and (keep_pend >= 1.0 or rng.random() < keep_pend)): fixr[k] = self.wroom[k]; fixd[k] = self.wdelta[k]
        return fixr, fixd
    def scoring(self, noise, p_delay, seed, fixr=None, fixd=None):
        if fixr is None: fixr = -np.ones(self.n, np.int64); fixd = np.zeros(self.n, np.int64)
        return _scoring(noise, p_delay, seed, self.PI, self.Wf, self.CA, self.NC, self.IN, self.SCI, self.B, fixr, fixd)
    def plan_eval(self, room, delta):
        out = _full_eval_plan(np.asarray(room, np.int64), np.asarray(delta, np.int64), self.PI, self.Wf, self.IN, self.SCI, self.LAM, self.B)
        return out[0] + self.const, out[1], out[2]
    def sa(self, room, delta, Pp, seed):
        """SA of Section 4.4 / 5.1: T0 = 155 on day 0, T0w = 25 afterwards (warm start); alpha = (Tmin/T0)^(N/M) so that Tmin is reached exactly at the end of the budget."""
        m = Pp["sa_moves"]; tot = sum(m.values())
        T0 = Pp["T0_warm"] if self.has_warm else Pp["T0"]
        alpha = (Pp["Tmin"] / T0) ** (Pp["per_temp"] / Pp["sa_max_iters"])
        prm = np.array([T0, Pp["Tmin"], alpha, Pp["per_temp"], Pp["sa_max_iters"], m["CR"] / tot, m["SR"] / tot, m["ShA"] / tot], np.float64)
        br, bd, best, cur, chk, it, acc, accw, T = _sa(np.array(room, np.int64), np.array(delta, np.int64), self.PI, self.Wf, self.CA, self.NC, self.CP,
                                                  self.IN, self.SCI, self.LAM, self.B, prm, seed)
        assert abs(cur - chk) < 1e-6 * max(1, abs(chk)), f"delta-evaluation drift: {cur} vs {chk}"
        return br, bd, best + self.const, dict(iters=it, accepted=acc, accepted_worse=accw, T_end=T)
def dbo_area_bounds(X, R):
    """ORIGINAL DBO (Xue & Shen 2022): Lb = max(X (1 - R), Lb_box), Ub = min(X (1 + R), Ub_box); the search box is [0, 1].
    Used for the spawning area (X = X*, local best) and the foraging area (X = Xb, global best).  Table 3 of the article prints (1 - R) for Ub: typo."""
    return np.maximum(X * (1.0 - R), 0.0), np.minimum(X * (1.0 + R), 1.0)

def edbo(sp, Pp, rng, seed0):
    n, D, N = sp.n, 2 * sp.n, Pp["N"]; free = sp.free; log = dict(cx_h=0, cx_v=0, gens=0)
    n_warm = int(round(Pp["warm_frac"] * N)) if sp.has_warm else 0
    def build(j):                                    # warm beetles (first half): beetle 0 = yesterday's plan without noise; cold beetles: scoring heuristic
        fixr = fixd = None
        if j < n_warm: fixr, fixd = sp.warm_fix(1.0 if j == 0 else Pp["warm_keep"], rng)
        r, dl = sp.scoring(0.0 if j == 0 else Pp["init_noise"], 0.0 if j == 0 else Pp["init_delay_prob"], seed0 + j, fixr, fixd)
        return sp.encode(r, dl)
    if not Pp["use_edbo"] or not free.any():         # SA only: scoring heuristic (warm plan from day 1) -> SA
        u = build(0); f = sp.eval_u(u); return sp.decode(u) + (f, dict(f_init=f, nev=sp.nev, **log))
    pop = np.empty((N, D)); fit = np.empty(N)
    for j in range(N):
        u = build(j); fit[j] = sp.eval_u(u); pop[j] = u
    gi = int(np.argmin(fit)); Xg, fg = pop[gi].copy(), fit[gi]; f_init = fg
    cnt = np.array(Pp["roles"], float)
    cnt = cnt.astype(int) if int(cnt.sum()) == N else np.floor(cnt / cnt.sum() * N + 1e-9).astype(int)
    cnt[3] += N - cnt.sum()
    b1, b2, b3 = cnt[0], cnt[0] + cnt[1], cnt[0] + cnt[1] + cnt[2]
    roll, brood, small, thief = range(0, b1), range(b1, b2), range(b2, b3), range(b3, N)
    prev = pop.copy()
    def clip(u, ref): return np.where(free, np.clip(u, 0.0, 1.0), ref)
    def ev(u):                                       # evaluates (and repairs) u in place, tracks best-so-far
        nonlocal Xg, fg
        f = sp.eval_u(u)
        if f < fg: Xg, fg = u.copy(), f
        return f
    def dbo_move(j, u):                              # a beetle moves only if its new position improves its fitness
        u = clip(u, pop[j]); f = ev(u)
        if f < fit[j]: pop[j], fit[j] = u, f
    for t in range(Pp["T_max"]):
        Rt = 1 - t / Pp["T_max"]; Xl = pop[int(np.argmin(fit))].copy(); Xw = pop[int(np.argmax(fit))].copy(); cur = pop.copy()
        for j in roll:                                                                 # ball-rolling beetles (Algorithm 1 + 2)
            if rng.random() < 1 - Pp["p_dance"]:
                al = 1.0 if rng.random() > Pp["lam_sel"] else -1.0
                u = cur[j] + al * Pp["k"] * prev[j] + Pp["b"] * np.abs(cur[j] - Xw)
            else:
                th = rng.uniform(0, np.pi); u = cur[j] + np.tan(th) * np.abs(cur[j] - prev[j]) if th not in (0.0, np.pi / 2, np.pi) else cur[j]
            dbo_move(j, u)
        lb, ub = dbo_area_bounds(Xl, Rt)                                               # brood balls: spawning area around X*
        for j in brood: dbo_move(j, Xl + rng.normal() * (cur[j] - lb) + rng.random(D) * (cur[j] - ub))
        lbb, ubb = dbo_area_bounds(Xg, Rt)                                             # small beetles: foraging area around Xb
        for j in small: dbo_move(j, cur[j] + rng.normal() * (cur[j] - lbb) + rng.random(D) * (cur[j] - ubb))
        for j in thief: dbo_move(j, Xg + Pp["S"] * rng.normal(size=D) * (np.abs(cur[j] - Xl) + np.abs(cur[j] - Xg)))   # thieves
        prev = cur
        if Pp["cx_on"]:
            # ---------- horizontal crossover (Eq. 24-25) ----------
            if Pp["cx_select"] == "sequential": firsts = [next((j for j in range(N) if rng.random() <= Pp["p_cx_h"]), None)]
            else: firsts = [j for j in range(N) if rng.random() <= Pp["p_cx_h"]]
            for p1 in firsts:
                if p1 is None: continue
                p2 = int(rng.choice([j for j in range(N) if j != p1])); A_, B_ = pop[p1], pop[p2]
                e1, e2, c1, c2 = rng.random(4)
                m1, m2 = rng.random(D) < .5, rng.random(D) < .5
                o1 = np.where(m1, e1 * A_ + (1 - e1) * B_ + c1 * (A_ - B_), A_); o2 = np.where(m2, e2 * B_ + (1 - e2) * A_ + c2 * (B_ - A_), B_)
                o1, o2 = clip(o1, A_), clip(o2, B_); f1, f2 = ev(o1), ev(o2); log["cx_h"] += 1
                bo, bf = (o1, f1) if f1 <= f2 else (o2, f2)
                if Pp["cx_replace"] == "thesis" or bf < fit[p1]: pop[p1], fit[p1] = bo, bf      # unconditional replacement of p1
            # ---------- vertical crossover (Eq. 26, two components of the same kind) ----------
            if Pp["cx_select"] == "sequential": firsts = [next((j for j in range(N) if rng.random() <= Pp["p_cx_v"]), None)]
            else: firsts = [j for j in range(N) if rng.random() <= Pp["p_cx_v"]]
            kinds = [np.where(free[:n])[0], n + np.where(free[n:])[0]]; kinds = [k for k in kinds if len(k) >= 2]
            for j in firsts:
                if j is None or not kinds: continue
                kd = kinds[int(rng.integers(len(kinds)))]; k1, k2 = rng.choice(kd, 2, replace=False)
                u = pop[j].copy(); e = rng.random(); u[k1] = e * u[k1] + (1 - e) * u[k2]; u = clip(u, pop[j]); f = ev(u); log["cx_v"] += 1
                if Pp["cx_replace"] == "thesis" or f < fit[j]: pop[j], fit[j] = u, f
        log["gens"] += 1
    return sp.decode(Xg) + (fg, dict(f_init=f_init, nev=sp.nev, **log))

def init_state(inst):
    state = {p.idx: dict(status="admitted", y=p.A) if p.initial else dict(status="pending", y=None) for p in inst.pat}
    return state, {p.idx: {} for p in inst.pat}

class Commitments:
    """Beds / OR minutes already committed by the ADMITTED patients (used by the admission gate), plus the expected load of future emergencies."""
    def __init__(self, inst, state, d):
        self.inst, self.d = inst, d; ND, S = inst.ND, inst.S
        self.occ = np.zeros(ND); self.orday = np.zeros(ND); self.orspec = np.zeros((S, ND))
        for p in inst.pat:
            st = state[p.idx]
            if st["status"] == "admitted": self.add(p, st["y"])
        U = [p for p in inst.known(d) if (not p.elective) and (not p.initial)]            # emergencies observed so far
        self.rate = len(U) / (d + 1.0)
        self.mean_L = float(np.mean([p.L for p in U])) if U else 0.0
        sg = [p.ulen for p in U if p.has_surg]
        self.surg_frac = len(sg) / len(U) if U else 0.0; self.mean_or = float(np.mean(sg)) if sg else 0.0
    def add(self, p, y):
        ND = self.inst.ND; self.occ[y:min(ND, y + p.L)] += 1
        if p.has_surg and y + p.soff < ND:
            t = y + p.soff; self.orday[t] += p.ulen
            if p.elective: self.orspec[p.spec, t] += p.ulen
    def exp_beds(self, t): return self.rate * min(t - self.d, self.mean_L) if t > self.d else 0.0
    def exp_or(self, t): return self.rate * self.surg_frac * self.mean_or if t > self.d else 0.0
    def exceeds(self, p, y, theta):
        """would admitting p on day y exceed the total number of beds on some day of its stay, or the OR capacity (+ allowed overtime) on its surgery day,
        once theta x (expected load of future emergencies) is added?"""
        inst = self.inst; ND = inst.ND
        for t in range(y, min(ND, y + p.L)):
            if self.occ[t] + 1 + theta * self.exp_beds(t) > inst.beds + 1e-9: return True
        if p.has_surg and y + p.soff < ND:
            t = y + p.soff
            if self.orday[t] + p.ulen + theta * self.exp_or(t) > inst.tot[t] + VW["adm_ot_day"] + 1e-9: return True
            if p.elective and self.orspec[p.spec, t] + p.ulen > inst.mss[p.spec, t] + inst.admot[p.spec, t] + 1e-9: return True
        return False

def run_dynamic(inst, Pp, seed=0, verbose=True, max_days=None):
    """Algorithm 5 / 6 with the safeguards of Section 4.3: daily solve of all known patients over the extended horizon, admission of the patients planned
    for day d (gate for the flexible electives), re-solve with violation penalties x20 if the plan still violates a hard constraint, then rollback."""
    rng = np.random.default_rng(seed); state, hist = init_state(inst); logs = []; snaps = {}
    t0 = time.time(); _cpu0 = time.process_time(); last = None
    theta = Pp["theta0"]; nrb = 0
    acc = dict(cpu_edbo=0.0, cpu_sa=0.0, edbo_evals=0, sa_iters=0, sa_acc=0, sa_acc_worse=0, cx_h=0, cx_v=0, solves=0, resolves=0, deferred=0, rollbacks=0, rollback_log=[], unresolved_days=[])
    H_run = inst.H if max_days is None else max_days
    d = 0
    while d < H_run:
        snaps[d] = (copy.deepcopy(state), copy.deepcopy(hist), len(logs)); ts = time.time()
        sp = None; attempt = 0; lam_mult = 1.0; viol = 0.0
        while True:                                                                    # ---- Solve(d), at most two attempts
            sp = SubProblem(inst, d, state, hist, lam=(LAM_RC * lam_mult, LAM_OR * lam_mult), gamma=Pp["gamma"], ant_decay=Pp["ant_decay"], ant_days=Pp["ant_days"])
            if sp.n == 0: break
            sd = seed * 100003 + d * 1009 + 17 * attempt + 1000003 * nrb
            _c0 = time.process_time(); room, delta, f1, info = edbo(sp, Pp, rng, sd); _c1 = time.process_time()
            if Pp["use_sa"] and free_any(sp): room2, delta2, f2, sinfo = sp.sa(room, delta, Pp, seed * 7919 + d + 17 * attempt + 1000003 * nrb)
            else: room2, delta2, f2, sinfo = room, delta, f1, dict(iters=0, accepted=0, accepted_worse=0, T_end=Pp["T0"])
            _c2 = time.process_time()
            if f2 > f1: room2, delta2, f2 = room, delta, f1
            acc["cpu_edbo"] += _c1 - _c0; acc["cpu_sa"] += _c2 - _c1; acc["edbo_evals"] += info["nev"]; acc["sa_iters"] += sinfo["iters"]
            acc["sa_acc"] += sinfo["accepted"]; acc["sa_acc_worse"] += sinfo["accepted_worse"]; acc["cx_h"] += info["cx_h"]; acc["cx_v"] += info["cx_v"]; acc["solves"] += 1
            _, rcv, orv = sp.plan_eval(room2, delta2); viol = rcv + orv
            if viol <= 1e-9 or not Pp["gate"] or attempt >= 1: break
            attempt += 1; lam_mult = Pp["lam_resolve"]; acc["resolves"] += 1             # re-solve with the violation penalties multiplied by 20
        if sp.n == 0:
            logs.append(dict(day=d, known=len(inst.known(d)), variable=0, cost=np.nan, edbo_cost=np.nan, sec=0)); d += 1; continue
        if viol > 1e-9 and Pp["gate"] and nrb < Pp["max_rollbacks"] and d > 0:           # ---- rollback
            back = Pp["rollback_base"] + nrb; nrb += 1; acc["rollbacks"] += 1
            theta = min(Pp["theta_max"], Pp["theta0"] * (1 + 0.5 * nrb))
            d_new = max(0, d - back); acc["rollback_log"].append((d, d_new, theta))
            if verbose: print(f"  day {d}: hard violation ({viol:.0f}) after re-solve -> rollback #{nrb} to day {d_new}, theta = {theta:.2f}")
            st_, hi_, nl_ = snaps[d_new]; state, hist = copy.deepcopy(st_), copy.deepcopy(hi_); logs = logs[:nl_]; last = None; d = d_new; continue
        if viol > 1e-9: acc["unresolved_days"].append(d)
        # ---- UpdateSolution(d): admissions of the day, with the gate for the flexible electives ----
        today = []
        for k, pid in enumerate(sp.pid):
            p = inst.pat[pid]; st = state[pid]; y = int(sp.A[k] + delta2[k]); r = int(room2[k])
            if st["status"] == "admitted": hist[pid][d] = r
            elif y == d: today.append((p, r))
            else: st["plan"] = (y, r)
        cm = Commitments(inst, state, d); ndef = 0
        musts = [(p, r) for p, r in today if (not Pp["gate"]) or d == inst.H - 1 or (not p.elective) or d >= min(p.M, inst.ND - p.L)]
        flex = sorted([(p, r) for p, r in today if (p, r) not in musts], key=lambda x: (x[0].reg, x[0].idx))
        for p, r in musts: cm.add(p, d)
        for p, r in musts: state[p.idx].update(status="admitted", y=d); hist[p.idx][d] = r
        for p, r in flex:
            if cm.exceeds(p, d, theta): state[p.idx]["plan"] = (d + 1, r); ndef += 1          # deferred: re-planned the next day
            else: cm.add(p, d); state[p.idx].update(status="admitted", y=d); hist[p.idx][d] = r
        acc["deferred"] += ndef
        logs.append(dict(day=d, known=len(inst.known(d)), variable=sp.n, init_cost=info["f_init"], edbo_cost=f1, cost=f2, edbo_evals=info["nev"], cx_h=info["cx_h"], cx_v=info["cx_v"],
                         sa_iters=sinfo["iters"], sa_acc=sinfo["accepted"], sa_acc_worse=sinfo["accepted_worse"], cpu_edbo=_c1 - _c0, cpu_sa=_c2 - _c1, sec=time.time() - ts,
                         attempts=attempt + 1, violation=viol, theta=theta, deferred=ndef, admitted_today=len(today) - ndef))
        if verbose: print(f"day {d:2d}: known={logs[-1]['known']:3d} movable={sp.n:3d}  init={info['f_init']:10.1f}  EDBO={f1:10.1f}  SA={f2:10.1f}  admitted={len(today)-ndef:3d} deferred={ndef:2d} viol={viol:.0f}  ({logs[-1]['sec']:.1f}s)")
        last = (sp, room2, delta2, f2)
        if d == inst.H - 1:                                         # write the tail of the plan (days >= d) from the last solution
            for k, pid in enumerate(sp.pid):
                p = inst.pat[pid]; y = int(sp.A[k] + delta2[k]); r = int(room2[k]); st = state[pid]
                if st["status"] != "admitted": st.update(status="admitted", y=y)
                for t in range(max(y, d), y + p.L): hist[pid][t] = r
        d += 1
    plan = {}
    for p in inst.pat:
        st = state[p.idx]; plan[p.idx] = dict(y=st["y"], rooms=dict(hist[p.idx]))
    return plan, dict(last=last, logs=pd.DataFrame(logs), seconds=time.time() - t0, cpu=time.process_time() - _cpu0,
                      final_cost=(last[3] if last else float("nan")), acc=acc)

def free_any(sp): return bool(sp.free.any())
def plan_to_DA(inst, plan):
    DA = -np.ones((inst.n, inst.ND), np.int64)
    for p in inst.pat:
        for t, r in plan[p.idx]["rooms"].items(): DA[p.idx, t] = r
    return DA

def export_solution_xml(inst, plan, path, current_day=None):
    cd = inst.H - 1 if current_day is None else current_day
    iso = lambda d: (inst.start + dt.timedelta(days=int(d))).isoformat()
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<OrPasu_main_out xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.diegm.uniud.it/ceschia/uploads/VRCLP/XML/OrPasu_main_out.xsd" name="sol-{inst.name}" instance="{inst.name}">',
           '  <planning_horizon>', f'    <start_day>{inst.start.isoformat()}</start_day>', f'    <num_days>{inst.ND}</num_days>',
           f'    <current_day>{iso(cd)}</current_day>', '  </planning_horizon>', '  <patients_scheduling>']
    for p in inst.pat:
        pl = plan[p.idx]; y = pl["y"]; end = y + p.L
        status = "discharged" if end <= cd else "arrived" if y <= cd else "registered"
        out.append(f'    <patient name="{p.name}" status="{status}">')
        for t in range(y, end): out.append(f'      <stay day="{iso(t)}" room="{inst.rooms[pl["rooms"][t]]["name"]}"/>')
        out.append('    </patient>')
    out += ['  </patients_scheduling>', '</OrPasu_main_out>']
    with open(path, "w", encoding="utf-8") as f: f.write("\n".join(out) + "\n")
    return path

def parse_solution_xml(inst, path):
    """Same reading rules as PASU_Manager::ReadSolution: day_assignment[p][d] = room, -1 elsewhere."""
    root = ET.parse(path).getroot(); DA = -np.ones((inst.n, inst.ND), np.int64); pidx = {p.name: p.idx for p in inst.pat}; first = {}
    for e in root.find("patients_scheduling"):
        i = pidx[e.get("name")]
        for k, s in enumerate(e.findall("stay")):
            t = inst.day(s.get("day")); assert 0 <= t < inst.ND, "stay outside the validator horizon"
            assert DA[i, t] == -1, f"{e.get('name')}: two rooms on day {t}"
            DA[i, t] = inst.ridx[s.get("room")]
            if k == 0: first[i] = t
    return DA, first

def validator_py(inst, DA, first=None):
    """Line-by-line port of PASU_Manager::ComputeCost (unsigned arithmetic checked for wrap-around)."""
    n, R, S, H, ND = inst.n, inst.R, inst.S, inst.H, inst.ND; Wn = VW
    if first is None: first = {i: int(np.argmax(DA[i] >= 0)) for i in range(n) if (DA[i] >= 0).any()}
    arrived = {p.idx: (p.initial or first.get(p.idx, -1) == 0) for p in inst.pat}
    planned = {p.idx: (0 if arrived[p.idx] else (first[p.idx] if p.idx in first else 0)) for p in inst.pat}
    V = dict(unavailable=0, capacity=0, or_room=0, max_adm=0)
    prc = props = pref = dept = fixg = 0
    dept_level = {}
    for p in inst.pat:
        for t in range(ND):
            r = DA[p.idx, t]
            if r < 0: continue
            if inst.W[p.idx, r] < 0: V["unavailable"] += 1
            else: prc += inst.W[p.idx, r]
            room = inst.rooms[r]; props += len(p.preferred - room["feats"])
            pref += int(p.pref_cap < room["cap"])
            if inst.W[p.idx, r] >= 0 and (inst.W[p.idx, r] - Wn["prop"] * len(p.preferred - room["feats"]) - (Wn["pref_cap"] if p.pref_cap < room["cap"] else 0) - (Wn["gender_fixed"] if ((room["pol"] == 1 and not p.male) or (room["pol"] == 2 and p.male)) else 0)) == Wn["partial"]: dept += 1
            fixg += int((room["pol"] == 1 and not p.male) or (room["pol"] == 2 and p.male))
    occ = np.zeros((R, ND), np.int64)
    for p in inst.pat:
        for t in range(ND):
            if DA[p.idx, t] >= 0: occ[DA[p.idx, t], t] += 1
    for r in range(R):
        for t in range(ND):
            if occ[r, t] > inst.cap[r]: V["capacity"] += occ[r, t] - inst.cap[r]
    or_occ = np.zeros((ND, S), np.int64); day_or = np.zeros(ND, np.int64)
    for p in inst.pat:
        if not p.has_surg or p.idx not in first: continue
        t = first[p.idx] + p.soff; assert t < ND
        if p.elective: or_occ[t, p.spec] += p.ulen
        day_or[t] += p.ulen
    overtime = 0
    for t in range(ND):
        for s in range(S):
            m, ao = inst.mss[s, t], inst.admot[s, t]
            if or_occ[t, s] > m + ao: V["or_room"] += or_occ[t, s] - m - ao
            if or_occ[t, s] > m: overtime += ao if or_occ[t, s] > m + ao else or_occ[t, s] - m
        if day_or[t] > inst.tot[t] + Wn["adm_ot_day"]: V["or_room"] += day_or[t] - inst.tot[t] - Wn["adm_ot_day"]
        if day_or[t] > inst.tot[t]: overtime += Wn["adm_ot_day"] if day_or[t] > inst.tot[t] + Wn["adm_ot_day"] else day_or[t] - inst.tot[t]
    overtime *= Wn["overtime"]
    gender = 0
    for t in range(ND):
        for r in range(R):
            if inst.pol[r] == 3:
                m_ = sum(1 for p in inst.pat if DA[p.idx, t] == r and p.male); f_ = sum(1 for p in inst.pat if DA[p.idx, t] == r and not p.male)
                if min(m_, f_) >= 1: gender += 1
    gender *= Wn["gender_same"]
    transfer = 0
    for p in inst.pat:
        for t in range(ND):
            r1 = p.r0 if t == 0 else DA[p.idx, t - 1]; r2 = DA[p.idx, t]
            if r1 != -1 and r2 != -1 and r1 != r2: transfer += 1
    transfer *= Wn["transfer"]
    delay = sum(planned[p.idx] - p.A for p in inst.pat if planned[p.idx] > p.A) * Wn["delay"]
    for p in inst.pat:
        if planned[p.idx] > p.M: V["max_adm"] += planned[p.idx] - p.M
    risk = 0
    for r in range(R):
        for t in range(1, ND):
            pot = occ[r, t] + sum(1 for p in inst.pat if p.risk and DA[p.idx, t - 1] == r and DA[p.idx, t] == -1)
            if pot > inst.cap[r]: risk += pot - inst.cap[r]
    risk *= Wn["risk"]
    ios = min(inst.total_or_requests(inst.pat), inst.total_or_slots)
    for t in range(H):
        for s in range(S): ios -= min(or_occ[t, s], inst.mss[s, t])
    assert ios >= 0; ios *= Wn["idle_or"]
    ir = min(inst.total_room_requests(inst.pat), inst.beds * H)
    for t in range(H):
        for r in range(R):
            if occ[r, t] <= inst.cap[r]: ir -= occ[r, t]
    assert ir >= 0; ir *= Wn["idle_room"]
    comps = dict(PRC=int(prc), Gender_D=int(gender), Transfer=int(transfer), Delay=int(delay), Risk=int(risk), IdleRoom=int(ir), IdleOR=int(ios), Overtime=int(overtime))
    viol = int(V["unavailable"] + V["capacity"] + V["or_room"] + V["max_adm"])
    return dict(total=sum(comps.values()), violations=viol, comps=comps, detail=dict(feat_viol=props, cap_pref_viol=pref, partial_viol=dept, fixed_gender_viol=fixg, **{k: int(v) for k, v in V.items()}))


validator_py_orig = validator_py                      # validator-source reading (50 once per room-day with both genders)

def gender_cost_prop(pol, male, DA, w=50):
    """w x sum over D rooms (pol==3) and days of min(#males, #females).  DA[i,t] = room or -1."""
    n, ND = DA.shape; tot = 0
    for r in np.where(np.asarray(pol) == 3)[0]:
        inr = (DA == r)
        m = (inr & male[:, None]).sum(0); f = (inr & ~male[:, None]).sum(0)
        tot += int(np.minimum(m, f).sum())
    return w * tot

def validator_py(inst, DA, first=None):
    out = validator_py_orig(inst, DA, first)
    if GENDER_PROP:
        male = np.array([p.male for p in inst.pat], dtype=bool)
        g = gender_cost_prop(inst.pol, male, DA, VW["gender_same"])
        out["total"] += g - out["comps"]["Gender_D"]; out["comps"]["Gender_D"] = int(g)
    return out


# ======================================================================================================================
#  Added for the parallel experiment
# ======================================================================================================================
def find_file(name, dirs=(".",)):
    for base in dirs:
        p = os.path.join(base, name)
        if os.path.exists(p): return p
    return None

def instance_info(inst):
    """One row of descriptive features of an instance (sheet `instances`)."""
    pats = inst.pat; H = inst.H
    return dict(instance=inst.name, patients=inst.n, rooms=inst.R, beds=inst.beds, specialisms=inst.S, horizon_H=H, validator_horizon=inst.ND,
                or_minutes_original_horizon=inst.total_or_slots, slot_length_min=inst.slot_len,
                initial_patients=sum(p.initial for p in pats), registered_after_day0=sum(p.reg > 0 for p in pats),
                urgent=sum(not p.elective for p in pats), elective=sum(p.elective for p in pats),
                with_surgery=sum(p.has_surg for p in pats), with_overstay_risk=sum(p.risk for p in pats),
                mean_LoS=round(float(np.mean([p.L for p in pats])), 2),
                room_demand_over_capacity=round(inst.total_room_requests(pats) / (inst.beds * H), 3),
                or_demand_over_capacity=round(inst.total_or_requests(pats) / max(1, inst.total_or_slots), 3))

_INST_CACHE = {}
def get_instance(path):
    if path not in _INST_CACHE: _INST_CACHE[path] = Instance(path)
    return _INST_CACHE[path]

def warmup(inst):
    """Compiles (or loads from the numba cache) scoring / repair / EDBO / SA / warm start once, so that no run pays for it in its CPU time."""
    Pw = dict(P_ARTICLE, N=6, T_max=1, sa_max_iters=300, per_temp=10, gamma=0.5)
    run_dynamic(inst, Pw, seed=0, verbose=False, max_days=2)

def run_one(inst, algo, P, seed, sol_dir=None, verbose=False):
    """One run of one algorithm on one instance -> (row, daily DataFrame, plan)."""
    plan, res = run_dynamic(inst, P, seed=seed, verbose=verbose)
    L = res["logs"].dropna(subset=["cost"]).copy(); acc = res["acc"]; H = inst.H
    DA = plan_to_DA(inst, plan)
    v = validator_py(inst, DA)                       # article reading of the gender cost (proportional to the smaller group)
    v0 = validator_py_orig(inst, DA)                 # validator-source reading (50 once per room-day)
    xml = None
    if sol_dir:
        os.makedirs(sol_dir, exist_ok=True)
        xml = export_solution_xml(inst, plan, os.path.join(sol_dir, f"sol-{inst.name}-{algo.replace(' ', '_').replace('(', '').replace(')', '')}-s{seed}.xml"))
    ys = [(plan[p.idx]["y"] - p.A) for p in inst.pat if not p.initial]
    row = dict(instance=inst.name, algo=algo, seed=seed, cost=v["total"], cost_valsrc=v0["total"], violations=v["violations"], feasible=v["violations"] == 0,
               cpu_s=res["cpu"], cpu_edbo_s=acc["cpu_edbo"], cpu_sa_s=acc["cpu_sa"], wall_s=res["seconds"],
               engine_cost=res["final_cost"], cost_match=bool(abs(res["final_cost"] - v["total"]) < 1e-6) if P["gamma"] == 0 and v["violations"] == 0 else None,
               edbo_evals=acc["edbo_evals"], sa_iters=acc["sa_iters"], sa_accepted=acc["sa_acc"], sa_accepted_worse=acc["sa_acc_worse"], cx_h=acc["cx_h"], cx_v=acc["cx_v"],
               solves=acc["solves"], resolves=acc["resolves"], rollbacks=acc["rollbacks"], deferred_admissions=acc["deferred"],
               n_delayed=int(sum(d > 0 for d in ys)), delay_days=int(sum(d for d in ys if d > 0)), max_delay=int(max(ys + [0])),
               n_transfers=int(v["comps"]["Transfer"] // VW["transfer"]), room_occupancy_pct=round(100.0 * float((DA[:, :H] >= 0).sum()) / (inst.beds * H), 2),
               **v["comps"], Gender_D_valsrc=v0["comps"]["Gender_D"],
               **{("viol_" + k): int(val) for k, val in v["detail"].items() if k in ("unavailable", "capacity", "or_room", "max_adm")})
    L["algo"], L["seed"] = algo, seed
    return row, L, plan, xml

# ---- optional: original C++ validator (needs g++ and libxml++-2.6) ----
def get_cpp_validator(src_candidates=("or_pas_validator_noschema.cc", "or_pas_validator.cc"), dirs=(".",)):
    exe = find_file("or_pas_validator", dirs)
    if exe: return os.path.abspath(exe)
    cc = next((find_file(s, dirs) for s in src_candidates if find_file(s, dirs)), None)
    if cc and shutil.which("g++") and shutil.which("pkg-config"):
        try:
            flags = subprocess.run(["pkg-config", "libxml++-2.6", "--cflags", "--libs"], capture_output=True, text=True, check=True).stdout.split()
            out = os.path.abspath("or_pas_validator")
            r = subprocess.run(["g++", cc, "-o", out, "-std=c++11", "-O1"] + flags, capture_output=True, text=True)
            if r.returncode == 0: return out
        except Exception: pass
    return None

def run_cpp(cpp, inst, instance_path, sol_path):
    env = dict(os.environ, OR_PAS_REPEAT=str(inst.repeat))
    r = subprocess.run([cpp, instance_path, sol_path], capture_output=True, text=True, env=env); o = r.stdout
    m = re.search(r"Total Violations: (\d+), Total Cost: (\d+)", o)
    return dict(total=int(m.group(2)), violations=int(m.group(1))) if m else dict(error=(o + r.stderr)[:300])
