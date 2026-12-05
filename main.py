#!/usr/bin/env python3
"""Undervisited Radar v2 - rank the next Roblox breakout.

Reads one JSON snapshot of game records and writes a ranked shortlist of
game ids (total visits < 25000) most likely to pass 100,000 visits within
the 30 days after the snapshot.

I/O contract (file based): the grader mounts one case at /input/<id>.in
and expects the answer at /output/<id>.out. For convenience this program
also accepts explicit argv paths (main.py <in> <out>) and falls back to
stdin -> stdout when /input/ holds no .in file.

Method (designed from the kit rules + the 12 public practice snapshots):
  1. Fading-spike filter: a game whose daily visits after its peak day
     average under half the peak never breaks out in practice (0 of 321
     such games), so it is never picked.
  2. Per-game features: spike-robust log-linear growth slope on the
     calendar indices of active days (peak day winsorized), step change
     between the halves of the active window, decay-weighted recent level
     with each day capped at 2x the 7-day median (one day can never
     dominate), a 30-day projection that lets growth run at most 10 days
     then flattens, the gap to 100k expressed as a required daily rate,
     and engagement (favorites share, session length) as z-scores against
     this snapshot's median, with extra terms for new launches (<=4 active
     days) and flat games. A game with at most 3 active days has no
     measurable slope, so its 30-day projection runs at the snapshot's
     median established slope instead of flat (shrinkage toward the
     snapshot baseline: slope unmeasured, not zero).
  3. A gradient-boosted stump ensemble (logistic loss, fitted in-session
     on the 12 practice snapshots: 2325 eligible games, 68 breakouts)
     turns the features into P(breakout); games rank by that probability.
  4. Week-kind calibration: the platform drift of the ineligible (>=25k)
     games plus the median eligible growth slope decides whether the week
     looks like a no-breakout week (answer: empty list); the count of
     games with P > 0.25 sets the pick count (k = that count, clamped to
     1..10; 5 when none clears the bar) -- extra picks past the breakout
     count only enlarge the score denominator, so a short list beats a
     long guess on a quiet week.
  5. Hard gates: visits < 25000 only, at most 10 picks, fully
     deterministic (score desc, visits desc, id asc), offline, stdlib only.

Names, creators, ids and snapshot dates are random and carry no signal;
none of them is used as a ranking signal.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted model: gradient-boosted stumps (logistic loss).
# Trained in-session on the 12 public practice snapshots (2325 eligible
# games, 68 breakouts). Each stump is (feature_index, threshold,
# left_value, right_value); score = BASE + LR * sum(values); P = sigmoid.
# Feature order:
FEAT = ['logL3', 'logmed4', 'logdw', 'logvis', 'slope7', 'lslope', 'step',
        'conv', 'hold', 'favz', 'sessz', 'spike', 'sdecay', 'decay', 'stab',
        'logdays', 'active', 'favz_new', 'sessz_new', 'favz_flat',
        'sessz_flat', 'projr', 'reqratio', 'eng']
BASE = -3.5022840716414287
LR = 0.15
STUMPS = [
    (21, -0.590675, -0.432994, 6.3809),
    (21, -0.974337, -0.535333, 2.44377),
    (8, 0.394366, -0.711527, 1.71111),
    (13, 0.875, -0.636473, 1.30809),
    (22, -2.58805, -0.832136, 0.854154),
    (5, 0.0951677, -0.523414, 1.18935),
    (13, 0.721116, -0.902473, 0.593514),
    (23, 1.09828, -0.568444, 0.865713),
    (22, -2.58805, -0.792843, 0.583809),
    (13, 0.721116, -0.88143, 0.462687),
    (8, 0.394366, -0.592657, 0.610022),
    (23, 1.09828, -0.529123, 0.658025),
    (22, -2.58805, -0.752621, 0.43252),
    (13, 0.721116, -0.849622, 0.348013),
    (5, 0.0951677, -0.436743, 0.658691),
    (23, 1.09828, -0.489771, 0.525362),
    (13, 0.721116, -0.824609, 0.290999),
    (22, -2.58805, -0.708029, 0.334043),
    (15, 4.25701, 0.216677, -0.960798),
    (15, 4.25701, 0.179879, -0.945807),
    (23, 1.09828, -0.451564, 0.427467),
    (13, 0.721116, -0.780898, 0.221906),
    (21, -1.38644, -0.433699, 0.428191),
    (5, -0.00993282, -0.92638, 0.14769),
    (15, 4.25701, 0.146188, -0.925883),
    (9, 0.396989, -0.38607, 0.394117),
    (22, -2.58805, -0.625351, 0.22223),
    (13, 0.721116, -0.7328, 0.172261),
    (6, 1.02927, -0.231586, 0.639923),
    (23, -1.13737, -0.674542, 0.182311),
    (15, 4.25701, 0.121623, -0.903629),
    (5, -0.00993282, -0.902465, 0.118409),
    (13, 0.559711, -0.920873, 0.10835),
    (23, 1.09828, -0.375214, 0.298771),
    (22, -2.58805, -0.575733, 0.181542),
    (5, -0.00993282, -0.88302, 0.0996477),
    (13, 0.559711, -0.902873, 0.0940809),
    (6, 1.02927, -0.210214, 0.556768),
    (15, 4.25701, 0.0982636, -0.876323),
    (1, 1.60944, 1.11247, -0.0817217),
    (23, -1.13737, -0.615621, 0.149473),
    (0, 4.16615, -0.861123, 0.0927419),
    (13, 0.559711, -0.8864, 0.0877749),
    (6, 1.02927, -0.191858, 0.503728),
    (13, 0.559711, -0.872602, 0.0816793),
    (5, -0.00993282, -0.850503, 0.0812901),
    (15, 4.25701, 0.0778057, -0.843821),
    (9, -0.697487, -0.685521, 0.106939),
    (0, 4.16615, -0.837169, 0.0743081),
    (1, 1.60944, 1.00235, -0.0792091),
    (3, 6.62246, -0.738691, 0.0881556),
    (5, -0.00993282, -0.829931, 0.0714077),
    (13, 0.559711, -0.845217, 0.0670617),
    (6, 1.02927, -0.177453, 0.455811),
    (23, 1.09828, -0.31709, 0.235573),
    (15, 4.25701, 0.0677585, -0.816683),
    (1, 1.60944, 0.891856, -0.0729289),
    (3, 6.62246, -0.720821, 0.0847085),
    (13, 0.559711, -0.828745, 0.0642938),
    (9, -0.697487, -0.635249, 0.0928789),
    (21, -1.38644, -0.295166, 0.236564),
    (5, -0.00993282, -0.802132, 0.0618706),
    (0, 4.16615, -0.7913, 0.0582286),
    (1, 1.60944, 0.870449, -0.0734588),
    (13, 0.559711, -0.80712, 0.0580308),
    (6, 1.02927, -0.16042, 0.416776),
    (10, 0.82, -0.23729, 0.279266),
    (15, 4.25701, 0.0579858, -0.780395),
    (3, 6.62246, -0.682232, 0.0710212),
    (13, 0.559711, -0.792452, 0.0524407),
    (1, 1.60944, 0.784325, -0.0691614),
    (5, -0.00993282, -0.772541, 0.0548991),
    (9, -0.697487, -0.597571, 0.0828262),
    (0, 4.16615, -0.765192, 0.0515384),
    (13, 0.559711, -0.765733, 0.0446674),
    (6, 1.02927, -0.152564, 0.388744),
    (3, 6.62246, -0.652674, 0.0617423),
    (1, 1.60944, 0.74565, -0.0673203),
    (19, 0.387201, -0.0577761, 0.766153),
    (15, 4.25701, 0.0523429, -0.749305),
    (5, -0.00993282, -0.746287, 0.0494532),
    (10, 0.82, -0.213369, 0.239241),
    (21, -0.974337, -0.198161, 0.255986),
    (13, 0.559711, -0.75196, 0.0465649),
    (0, 4.16615, -0.728665, 0.0444971),
    (22, -0.926944, 0.0801045, -0.527368),
    (9, -0.697487, -0.561227, 0.0721843),
    (11, 2.87364, -0.0826574, 0.569569),
    (6, 1.02927, -0.137518, 0.358382),
    (3, 6.62246, -0.627047, 0.0596847),
    (13, 0.559711, -0.732536, 0.0420191),
    (5, -0.00993282, -0.713551, 0.0401107),
    (15, 4.25701, 0.0387413, -0.712067),
    (19, 0.387201, -0.0593281, 0.699907),
    (1, 1.60944, 0.637843, -0.0596012),
    (0, 4.16615, -0.70187, 0.0417874),
    (9, -0.697487, -0.526481, 0.066999),
    (19, -0.422929, 0.744867, -0.0319441),
    (5, 0.0951677, -0.200088, 0.213188),
    (13, 0.559711, -0.705071, 0.0403913),
    (3, 6.62246, -0.594787, 0.0527542),
    (1, 1.60944, 0.63008, -0.0588006),
    (10, 0.82, -0.193228, 0.21512),
    (5, -0.00993282, -0.684754, 0.0393957),
    (15, 4.25701, 0.037395, -0.683032),
    (19, 0.387201, -0.0538224, 0.640611),
    (19, -0.422929, 0.716096, -0.0290446),
    (21, -0.974337, -0.174801, 0.230411),
    (22, -0.926944, 0.0764704, -0.48151),
    (11, 2.87364, -0.0709204, 0.502623),
    (6, 1.02927, -0.119906, 0.32757),
    (13, 0.559711, -0.684044, 0.0401585),
    (0, 4.16615, -0.669203, 0.0381004),
    (9, -0.697487, -0.501769, 0.0634874),
    (3, 6.62246, -0.571199, 0.0480193),
    (13, 0.559711, -0.662388, 0.0309446),
    (21, -0.590675, -0.12614, 0.294486),
    (19, -0.422929, 0.690927, -0.0311278),
    (11, 2.87364, -0.070463, 0.48077),
    (22, -0.926944, 0.07102, -0.45946),
]

DECAY_CUTOFF = 0.5      # post-peak mean / peak below this: never pick
STRONG_P = 0.25
CAP_VISITS = 25000
TARGET_VISITS = 100000

# ---------------------------------------------------------------------------
# helpers

def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _sigmoid(z):
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _features(g, medfav, medsess, medsl=0.0):
    """Feature vector in FEAT order. Mirrors the fitting code exactly."""
    raw = g.get('daily_visits') or []
    dv = [max(0.0, float(v)) for v in raw]
    if len(dv) < 14:
        dv = [0.0] * (14 - len(dv)) + dv
    n = len(dv)
    act = [i for i, v in enumerate(dv) if v > 0]
    active = len(act)
    avals = [dv[i] for i in act] if active else [0.0]
    L3 = _mean(dv[-3:])
    L7 = _mean(dv[-7:])
    F7 = _mean(dv[:7])
    med4 = _median(dv[-4:])
    med7 = _median(dv[-7:])
    # spike-robust slope on calendar indices of active days
    w = list(avals)
    mx = max(w) if w else 0.0
    if len(w) > 1 and mx > 3 * max(_median(w), 1.0):
        srt = sorted(w)
        w[w.index(mx)] = min(mx, 2 * srt[-2])
    if len(w) >= 4:
        xs = [float(i) for i in act]
        ys = [math.log(v + 1.0) for v in w]
        mxv = _mean(xs)
        myv = _mean(ys)
        den = sum((x - mxv) ** 2 for x in xs)
        sl = (sum((x - mxv) * (y - myv) for x, y in zip(xs, ys)) / den) if den else 0.0
    else:
        sl = 0.0
    # step between the halves of the active window
    if len(w) >= 4:
        h = len(w) // 2
        fh = _mean(w[:h])
        sh = _mean(w[h:])
        step = math.log((sh + 1.0) / (fh + 1.0))
    else:
        step = 0.0
    conv = step
    slope7 = math.log((L7 + 1.0) / (F7 + 1.0)) / 7.0
    hold = math.log((L3 + 1.0) / (_mean(dv[7:11]) + 1.0))
    mi = dv.index(mx) if dv else 0
    post = dv[mi + 1:]
    decay = (_mean(post) / mx) if post and mx > 0 else 1.0
    rest = sorted(dv)[:-1]
    spike = mx / max(_mean(rest) if n > 1 else 1.0, 1.0)
    sdecay = (dv[mi + 1] / mx) if mi < n - 1 and mx > 0 else 1.0
    l3 = dv[-3:]
    stab = (min(l3) / max(l3)) if max(l3) > 0 else 1.0
    visits = g.get('visits', 10 ** 9)
    try:
        visits = float(visits)
    except (TypeError, ValueError):
        visits = float(10 ** 9)
    fav = float(g.get('favorites', 0) or 0) / max(visits, 1.0)
    try:
        sess = float(g.get('avg_session_min', medsess) or 0)
    except (TypeError, ValueError):
        sess = medsess
    try:
        days = float(g.get('days_since_release', 99) or 99)
    except (TypeError, ValueError):
        days = 99.0
    # decay-weighted recent level; one day can never dominate
    cap = max(2.0 * med7, 1.0)
    wts = [0.7 ** (6 - i) for i in range(7)]
    dw = sum(min(v, cap) * wt for v, wt in zip(dv[-7:], wts)) / sum(wts)
    # 30-day projection: growth runs at most 10 days, then flat.
    # A game with <=3 active days has no measurable slope (the log-linear
    # fit needs >=4 points), so project it at the snapshot's median
    # established slope instead of flat (a shrinkage-toward-baseline
    # prior: slope unmeasured, not zero). Games with >=4 active days
    # keep their measured slope: discarding it demotes genuine risers.
    r = max(-0.05, min(0.30, medsl if active <= 3 else sl * 0.8))
    proj = visits + sum(dw * ((1.0 + r) ** min(t, 10)) for t in range(1, 31))
    req = (TARGET_VISITS - visits) / 30.0
    reqratio = math.log((L3 + 1.0) / max(req, 1.0))
    favz = (fav - medfav) / 0.03
    sessz = (sess - medsess) / 5.0
    isnew = 1.0 if active <= 4 else 0.0
    isflat = 1.0 if abs(sl) < 0.02 and active >= 7 else 0.0
    return {
        'logL3': math.log(L3 + 1.0),
        'logmed4': math.log(med4 + 1.0),
        'logdw': math.log(dw + 1.0),
        'logvis': math.log(visits + 1.0),
        'slope7': slope7,
        'lslope': sl,
        'step': step,
        'conv': conv,
        'hold': hold,
        'favz': favz,
        'sessz': sessz,
        'spike': math.log(spike + 1.0),
        'sdecay': sdecay,
        'decay': decay,
        'stab': stab,
        'logdays': math.log(days) if days > 0 else 0.0,
        'active': float(active),
        'favz_new': favz * isnew,
        'sessz_new': sessz * isnew,
        'favz_flat': favz * isflat,
        'sessz_flat': sessz * isflat,
        'projr': math.log(max(proj, 1.0) / 100000.0),
        'reqratio': reqratio,
        'eng': favz + sessz,
        'isnew': isnew,
        'isflat': isflat,
    }


def _score(feat):
    x = [feat[k] for k in FEAT]
    total = BASE
    for j, t, lv, rv in STUMPS:
        total += LR * (lv if x[j] <= t else rv)
    return _sigmoid(total)


def _week_strength(games):
    """Median eligible slope + platform drift of ineligible games.

    Negative values marked all 3 no-breakout practice weeks and none of
    the 9 breakout weeks.
    """
    elig = [g for g in games if _visits(g) < CAP_VISITS]
    inelig = [g for g in games if _visits(g) >= CAP_VISITS]
    f7 = sum(sum(_daily(g)[:7]) for g in inelig)
    l7 = sum(sum(_daily(g)[7:]) for g in inelig)
    # No ineligible games (or no daily data there): drift is unknown,
    # stay neutral instead of reading it as a collapse.
    drift = (l7 / f7) if f7 > 0 else 1.0
    slopes = []
    for g in elig:
        dv = _daily(g)
        L7 = _mean(dv[-7:])
        F7 = _mean(dv[:7])
        slopes.append(math.log((L7 + 1.0) / (F7 + 1.0)) / 7.0)
    medsl = _median(slopes)
    return medsl + 0.05 * (drift - 1.0)


def _visits(g):
    try:
        return float(g.get('visits', 10 ** 9))
    except (TypeError, ValueError):
        return float(10 ** 9)


def _daily(g):
    raw = g.get('daily_visits') or []
    dv = [max(0.0, float(v)) for v in raw]
    if len(dv) < 14:
        dv = [0.0] * (14 - len(dv)) + dv
    return dv

def rank(snapshot):
    games = snapshot.get('games') or []
    elig = [g for g in games if _visits(g) < CAP_VISITS and isinstance(g.get('id'), str)]
    if not elig:
        return []
    medfav = _median([float(g.get('favorites', 0) or 0) / max(_visits(g), 1.0) for g in elig])
    medsess = _median([float(g.get('avg_session_min', 0) or 0) for g in elig])
    # Snapshot baseline slope (established games only) for the <=3-day
    # projection prior above; clamped to a modest growth rate.
    _est = []
    for g in elig:
        _f = _features(g, medfav, medsess)
        if _f['active'] >= 7:
            _est.append(_f['lslope'])
    medsl = max(0.0, min(0.15, _median(_est))) if _est else 0.0
    scored = []
    for g in elig:
        feat = _features(g, medfav, medsess, medsl)
        if feat['decay'] < DECAY_CUTOFF:
            continue  # fading spike: never broke out in practice
        scored.append((_score(feat), _visits(g), g['id']))
    if not scored:
        return []
    # no-breakout-looking week: the empty list is the only passing answer
    if _week_strength(games) < 0.0:
        return []
    strong = sum(1 for p, _v, _i in scored if p > STRONG_P)
    # Pick count tracks the number of confident games: extra picks past
    # the breakout count only add to the score denominator, so listing
    # five when the model trusts two mostly dilutes. Fall back to 5 when
    # no game clears the bar (ranking is the only signal left).
    k = min(10, strong) if strong >= 1 else 5
    scored.sort(key=lambda s: (-s[0], -s[1], s[2]))
    return [gid for _p, _v, gid in scored[:k]]


# ---------------------------------------------------------------------------
# I/O

def _resolve_paths(argv):
    """Return (in_path, out_path) or (None, None) for stdin/stdout."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    if len(argv) >= 2:
        return argv[1], None
    in_dir = '/input'
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith('.in'))
    except OSError:
        names = []
    if names:
        case = names[0]
        return os.path.join(in_dir, case), os.path.join('/output', case[:-3] + '.out')
    return None, None


def main(argv):
    in_path, out_path = _resolve_paths(argv)
    try:
        if in_path is None:
            text = sys.stdin.read()
        else:
            with open(in_path, 'r', encoding='utf-8') as fh:
                text = fh.read()
        snapshot = json.loads(text)
        ranked = rank(snapshot if isinstance(snapshot, dict) else {})
    except Exception:
        ranked = []
    payload = json.dumps({'ranked': ranked}, separators=(',', ':')) + '\n'
    if out_path is None:
        sys.stdout.write(payload)
    else:
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as fh:
            fh.write(payload)


if __name__ == '__main__':
    main(sys.argv)
