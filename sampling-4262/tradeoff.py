"""Storage tradeoff study for opencost/opencost#4262 (high-frequency sampling).

Takes 1 Hz GPU traces (NVML utilization and power, Tesla T4, vLLM serving), cuts them into
10-minute snapshots like OpenCost's collector buckets, encodes each snapshot several ways,
and scores how well each encoding recovers what the full 1 Hz series says.

Usage:
    python tradeoff.py OUT_DIR LONG_RUN_DIR [LONG_RUN_DIR ...] [--study STUDY_RUN_DIR ...]

LONG_RUN_DIR holds nvml.csv (ts, phase, util, power_w); STUDY_RUN_DIR holds samples_nvml.csv.

Byte model: every stored number costs 2 bytes (uint16 fixed point: 1/65535 for a fraction,
0.01 W for power, plain integer for a count). Variable-size encodings (DDSketch, RLE,
deflate) are encoded for real and their bytes counted. Labels and timestamps are not
counted: they are the same for every encoding. OpenCost itself stores each value as a
float64 (8 bytes), so today's avg+max is 16 bytes there and 4 bytes in this model.
"""

import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

SNAP = 600          # 10-minute snapshot, seconds
HOUR = 3600
OFFSETS = range(0, SNAP, 60)   # bucket alignments: wall-clock aligned, then shifted by 1..9 min
SCRAPE = 30         # OpenCost collector default scrape interval (COLLECTOR_SCRAPE_INTERVAL=30s)
MIN_FILL = 0.98     # a snapshot needs at least 98% of its 1 s samples
POWER_LIMIT_W = 70.0  # T4 board power limit; fixed histogram range is anchored to it
SKIP_PHASES = {"setup", "done"}

# shape classes, fixed before looking at results
IDLE_BELOW = 0.02     # busy fraction below this: idle
STEADY_FROM = 0.95    # busy fraction at or above this: steady
SHORT_RUN_S = 30.0    # bursty snapshots: mean busy run below this is "short bursts"


# ---------------------------------------------------------------- loading

def load_long(d):
    df = pd.read_csv(Path(d) / "nvml.csv")
    df = df[~df.phase.isin(SKIP_PHASES)]
    return df.ts.to_numpy(), df.util.to_numpy(float), df.power_w.to_numpy(float), df.phase.to_numpy(str)


def load_study(d):
    df = pd.read_csv(Path(d) / "samples_nvml.csv")
    df = df[(df.gpu == 0) & ~df.phase.isin(SKIP_PHASES)]
    return df.ts.to_numpy(), df.util_gpu.to_numpy(float), df.power_w.to_numpy(float), df.phase.to_numpy(str)


def windows(ts, length, offset):
    """Yield index arrays of buckets [k*length+offset, (k+1)*length+offset) on wall-clock time."""
    first = math.floor((ts[0] - offset) / length) * length + offset
    start = first
    while start < ts[-1]:
        idx = np.nonzero((ts >= start) & (ts < start + length))[0]
        if len(idx) >= MIN_FILL * length:
            yield start, idx
        start += length


# ---------------------------------------------------------------- truth

def runs(mask):
    """Lengths of maximal True runs."""
    if not mask.any():
        return np.array([], int)
    m = np.concatenate(([0], mask.astype(int), [0]))
    d = np.diff(m)
    return np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]


def q(x, p):
    return float(np.quantile(x, p, method="inverted_cdf"))


def shape(busy_frac, mean_run):
    if busy_frac < IDLE_BELOW:
        return "idle"
    if busy_frac >= STEADY_FROM:
        return "steady"
    if mean_run is None or (isinstance(mean_run, float) and math.isnan(mean_run)):
        return "bursty"
    return "bursty-short" if mean_run < SHORT_RUN_S else "bursty-long"


def truth_util(u):
    r = runs(u > 0)
    busy = float((u > 0).mean())
    mean_run = float(r.mean()) if len(r) else float("nan")
    return {
        "mean": float(u.mean()), "idle_s": float((u == 0).sum()),
        "p95": q(u, 0.95), "bursts": float(len(r)), "mean_run": mean_run,
        "max_run": float(r.max()) if len(r) else 0.0, "busy_frac": busy,
        "shape": shape(busy, mean_run),
    }


def truth_power(p):
    return {"mean": float(p.mean()), "p50": q(p, 0.5), "p95": q(p, 0.95), "max": float(p.max())}


# ---------------------------------------------------------------- encodings (util)
# Each returns (estimates dict, bytes). Missing estimate -> NaN (cannot answer).

NAN = float("nan")


def est_from_avg(avg, mx, n):
    """What avg+max lets you say, assuming the util signal is near binary (it is: 98%)."""
    busy = avg
    return {"mean": avg, "idle_s": n * (1 - avg), "p95": mx if busy > 0.05 else 0.0,
            "bursts": NAN, "mean_run": NAN, "busy_frac": busy}


def enc_today_point(u, phase):
    """Today: collector reads the exporter's latest value every 30 s; avg+max of those."""
    s = u[phase::SCRAPE]
    return est_from_avg(float(s.mean()), float(s.max()), len(u)), 4


def enc_today_interval(u, phase):
    """Same scrape, but each scraped value is the mean of the previous 30 s
    (how NVIDIA documents profiling fields such as GR_ENGINE_ACTIVE; not measured here)."""
    starts = range(phase, len(u) - SCRAPE + 1, SCRAPE)
    s = np.array([u[i:i + SCRAPE].mean() for i in starts])
    return est_from_avg(float(s.mean()), float(s.max()), len(u)), 4


def enc_avgmax_1s(u):
    return est_from_avg(float(u.mean()), float(u.max()), len(u)), 4


def enc_quantiles(u):
    """avg + p50, p90, p95, p99 + max."""
    e = est_from_avg(float(u.mean()), float(u.max()), len(u))
    e["p95"] = q(u, 0.95)
    return e, 12


def enc_runstats(u):
    """avg, max, idle seconds, busy-run count, longest busy run, leading and trailing busy run
    (mean run = busy s / count; lead/trail only matter when merging buckets, see merge_runs)."""
    r = runs(u > 0)
    idle = float((u == 0).sum())
    busy = 1 - idle / len(u)
    mx = float(u.max())
    return {"mean": float(u.mean()), "idle_s": idle, "p95": mx if busy > 0.05 else 0.0,
            "bursts": float(len(r)), "mean_run": float(r.mean()) if len(r) else NAN,
            "busy_frac": busy}, 14


def hist_quantile(counts, lo, hi, p):
    """Linear interpolation inside the bin that holds the p-quantile."""
    n = counts.sum()
    target = p * n
    c = 0.0
    for i, k in enumerate(counts):
        if k and c + k >= target:
            frac = (target - c) / k
            return lo[i] + frac * (hi[i] - lo[i])
        c += k
    return hi[-1]


def enc_hist_util(u, nbins):
    """Zero bin + (nbins-2) equal bins over (0, 0.99] + top bin (0.99, 1]; counts + sum."""
    zero = u == 0
    top = u > 0.99
    mid = ~zero & ~top
    inner_edges = np.linspace(0, 0.99, nbins - 1)       # nbins-2 bins
    mid_counts, _ = np.histogram(u[mid], bins=inner_edges)
    counts = np.concatenate(([zero.sum()], mid_counts, [top.sum()])).astype(float)
    lo = np.concatenate(([0.0], inner_edges[:-1], [0.99]))
    hi = np.concatenate(([0.0], inner_edges[1:], [1.0]))
    idle = float(counts[0])
    busy = 1 - idle / len(u)
    return {"mean": float(u.mean()), "idle_s": idle, "p95": hist_quantile(counts, lo, hi, 0.95),
            "bursts": NAN, "mean_run": NAN, "busy_frac": busy}, 2 * (nbins + 1), counts


# ---------------------------------------------------------------- DDSketch (relative-error quantile sketch)

def varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def zigzag(n):
    return (n << 1) ^ (n >> 63)


class DDSketch:
    """Log-bucket sketch (Masson et al., VLDB 2019): quantiles within relative error alpha,
    exactly mergeable by adding bucket counts. Values <= min_value go to a zero bucket."""

    def __init__(self, alpha, min_value):
        self.alpha = alpha
        self.gamma = (1 + alpha) / (1 - alpha)
        self.lg = math.log(self.gamma)
        self.min_value = min_value
        self.zero = 0
        self.buckets = {}
        self.sum = 0.0
        self.n = 0

    def add_many(self, xs):
        for x in xs:
            self.n += 1
            self.sum += x
            if x <= self.min_value:
                self.zero += 1
            else:
                i = math.ceil(math.log(x) / self.lg)
                self.buckets[i] = self.buckets.get(i, 0) + 1
        return self

    def merge(self, o):
        self.zero += o.zero
        self.n += o.n
        self.sum += o.sum
        for i, k in o.buckets.items():
            self.buckets[i] = self.buckets.get(i, 0) + k
        return self

    def quantile(self, p):
        rank = p * (self.n - 1)
        c = self.zero
        if rank < c:
            return 0.0
        for i in sorted(self.buckets):
            c += self.buckets[i]
            if c > rank:
                return 2 * self.gamma ** i / (self.gamma + 1)
        return 2 * self.gamma ** max(self.buckets) / (self.gamma + 1)

    def nbytes(self):
        # zero count + sum (2 B each in the fixed model), then bucket count,
        # first index zigzag varint, index deltas varint, counts varint
        b = 4 + len(varint(len(self.buckets)))
        prev = None
        for i in sorted(self.buckets):
            b += len(varint(zigzag(i) if prev is None else i - prev))
            b += len(varint(self.buckets[i]))
            prev = i
        return b


def enc_ddsketch_util(u, alpha):
    sk = DDSketch(alpha, 0.0).add_many(u)
    idle = float(sk.zero)
    busy = 1 - idle / len(u)
    return {"mean": sk.sum / sk.n, "idle_s": idle, "p95": sk.quantile(0.95), "bursts": NAN,
            "mean_run": NAN, "busy_frac": busy}, sk.nbytes(), sk


# ---------------------------------------------------------------- downsampled series, full series

def enc_downsample(u, step):
    m = len(u) // step
    b = u[:m * step].reshape(m, step).mean(axis=1)
    r = runs(b > 0)
    # run structure is only seen at `step` resolution; mean busy run = busy seconds / runs seen
    mean = float(b.mean())
    est = {"mean": mean, "idle_s": len(u) * (1 - mean), "p95": q(b, 0.95),
           "bursts": float(len(r)), "mean_run": len(u) * mean / len(r) if len(r) else NAN,
           "busy_frac": mean}
    return est, 2 * m


def rle_bytes(vals_u16):
    if len(vals_u16) == 0:
        return 0
    b = 0
    start = 0
    for i in range(1, len(vals_u16) + 1):
        if i == len(vals_u16) or vals_u16[i] != vals_u16[start]:
            b += 2 + len(varint(i - start))
            start = i
    return b


def deflate_bytes(vals_u16):
    d = np.diff(vals_u16.astype(np.int32), prepend=0).astype(np.int16)
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return len(c.compress(d.tobytes()) + c.flush())


def u16_util(u):
    return np.round(u * 65535).astype(np.uint16)


def u16_power(p):
    return np.round(p * 100).astype(np.uint16)


# ---------------------------------------------------------------- power encodings

def power_edges(nbins):
    return np.linspace(0, 1.6 * POWER_LIMIT_W, nbins + 1)   # 0..112 W; above goes in last bin


def enc_power(p, kind, arg=None, phase=0):
    n = len(p)
    if kind == "today_point":
        s = p[phase::SCRAPE]
        return {"mean": s.mean(), "p50": NAN, "p95": s.max(), "max": s.max()}, 4
    if kind == "avgmax_1s":
        return {"mean": p.mean(), "p50": NAN, "p95": p.max(), "max": p.max()}, 4
    if kind == "quantiles":
        return {"mean": p.mean(), "p50": q(p, .5), "p95": q(p, .95), "max": p.max()}, 12
    if kind == "hist":
        e = power_edges(arg)
        c, _ = np.histogram(np.clip(p, 0, e[-1] - 1e-9), bins=e)
        c = c.astype(float)
        return {"mean": p.mean(), "p50": hist_quantile(c, e[:-1], e[1:], .5),
                "p95": hist_quantile(c, e[:-1], e[1:], .95), "max": NAN}, 2 * (arg + 1)
    if kind == "dds":
        sk = DDSketch(arg, 0.0).add_many(p)
        return {"mean": sk.sum / sk.n, "p50": sk.quantile(.5), "p95": sk.quantile(.95),
                "max": sk.quantile(1.0)}, sk.nbytes()
    if kind == "down":
        m = n // arg
        b = p[:m * arg].reshape(m, arg).mean(axis=1)
        return {"mean": b.mean(), "p50": q(b, .5), "p95": q(b, .95), "max": b.max()}, 2 * m
    if kind == "rle":
        v = u16_power(p)
        return {"mean": p.mean(), "p50": q(p, .5), "p95": q(p, .95), "max": p.max()}, rle_bytes(v)
    if kind == "deflate":
        v = u16_power(p)
        return {"mean": p.mean(), "p50": q(p, .5), "p95": q(p, .95), "max": p.max()}, deflate_bytes(v)
    raise ValueError(kind)


POWER_ENCODINGS = [
    ("today: avg+max of 30 s scrapes", "today_point", None),
    ("avg+max of 1 s samples", "avgmax_1s", None),
    ("avg + p50/p90/p95/p99 + max", "quantiles", None),
    ("histogram 8 bins + sum", "hist", 8),
    ("histogram 16 bins + sum", "hist", 16),
    ("DDSketch a=0.05", "dds", 0.05),
    ("DDSketch a=0.01", "dds", 0.01),
    ("120 s means (5 values)", "down", 120),
    ("60 s means (10 values)", "down", 60),
    ("30 s means (20 values)", "down", 30),
    ("full 1 Hz, run-length", "rle", None),
    ("full 1 Hz, delta+deflate", "deflate", None),
]


# ---------------------------------------------------------------- scoring

UTIL_ENCODINGS = [
    "today: avg+max of 30 s scrapes",
    "today, if scrapes were 30 s means*",
    "avg+max of 1 s samples",
    "avg + p50/p90/p95/p99 + max",
    "run stats: avg, max, idle s, runs, longest, lead, trail",
    "histogram 8 bins + sum",
    "histogram 16 bins + sum",
    "DDSketch a=0.05",
    "DDSketch a=0.01",
    "120 s means (5 values)",
    "60 s means (10 values)",
    "30 s means (20 values)",
    "full 1 Hz, run-length",
    "full 1 Hz, delta+deflate",
]


def util_estimates(u):
    """Yield (encoding name, estimates, bytes). Today's methods are averaged over scrape phases."""
    n = len(u)
    for name, fn in [("today: avg+max of 30 s scrapes", enc_today_point),
                     ("today, if scrapes were 30 s means*", enc_today_interval)]:
        for ph in range(SCRAPE):
            e, b = fn(u, ph)
            yield name, e, b
    e, b = enc_avgmax_1s(u); yield "avg+max of 1 s samples", e, b
    e, b = enc_quantiles(u); yield "avg + p50/p90/p95/p99 + max", e, b
    e, b = enc_runstats(u); yield "run stats: avg, max, idle s, runs, longest, lead, trail", e, b
    e, b, _ = enc_hist_util(u, 8); yield "histogram 8 bins + sum", e, b
    e, b, _ = enc_hist_util(u, 16); yield "histogram 16 bins + sum", e, b
    e, b, _ = enc_ddsketch_util(u, 0.05); yield "DDSketch a=0.05", e, b
    e, b, _ = enc_ddsketch_util(u, 0.01); yield "DDSketch a=0.01", e, b
    for step, name in [(120, "120 s means (5 values)"), (60, "60 s means (10 values)"),
                       (30, "30 s means (20 values)")]:
        e, b = enc_downsample(u, step); yield name, e, b
    t = truth_util(u)
    exact = {k: t[k] for k in ("mean", "idle_s", "p95", "bursts", "mean_run", "busy_frac")}
    v = u16_util(u)
    yield "full 1 Hz, run-length", exact, rle_bytes(v)
    yield "full 1 Hz, delta+deflate", exact, deflate_bytes(v)


def score_util(sets):
    rows = []
    for src, run, off, start, u in sets:
        t = truth_util(u)
        for name, e, b in util_estimates(u):
            pred_shape = shape(e["busy_frac"], e["mean_run"])
            rows.append({
                "source": src, "run": run, "offset": off, "start": start, "encoding": name,
                "bytes": b, "true_shape": t["shape"], "pred_shape": pred_shape,
                "true_mean": t["mean"], "err_mean": e["mean"] - t["mean"],
                "err_idle_s": e["idle_s"] - t["idle_s"],
                "err_p95": e["p95"] - t["p95"],
                "true_bursts": t["bursts"], "err_bursts": e["bursts"] - t["bursts"],
                "true_mean_run": t["mean_run"], "err_mean_run": e["mean_run"] - t["mean_run"],
            })
    return pd.DataFrame(rows)


def coarse(s):
    return "bursty" if s.startswith("bursty") else s


def summarize_util(df):
    out = []
    for name in UTIL_ENCODINGS:
        d = df[df.encoding == name]
        bursty = d[d.true_shape.str.startswith("bursty")]
        has_runs = d.err_bursts.notna().all()
        out.append({
            "encoding": name,
            "bytes_median": float(d.bytes.median()), "bytes_max": float(d.bytes.max()),
            "mean_abs_p95": float(d.err_mean.abs().quantile(.95)),
            "mean_abs_p95_random": float(d[d.periodic_share == 0].err_mean.abs().quantile(.95)),
            "mean_abs_p95_periodic": float(d[d.periodic_share >= .5].err_mean.abs().quantile(.95)),
            "idle_s_abs_p95": float(d.err_idle_s.abs().quantile(.95)),
            "p95_abs_median": float(d.err_p95.abs().median()),
            "bursts_abs_median": float(bursty.err_bursts.abs().median()) if has_runs else NAN,
            "bursts_rel_median": float((bursty.err_bursts.abs() / bursty.true_bursts).median()) if has_runs else NAN,
            "mean_run_rel_median": float((bursty.err_mean_run.abs() / bursty.true_mean_run).median()) if has_runs else NAN,
            "shape3_acc": float((d.true_shape.map(coarse) == d.pred_shape.map(coarse)).mean()),
            "burst_type_acc": float((bursty.true_shape == bursty.pred_shape).mean()) if has_runs else NAN,
        })
    return pd.DataFrame(out)


def score_power(sets):
    rows = []
    for src, run, off, start, p in sets:
        t = truth_power(p)
        for label, kind, arg in POWER_ENCODINGS:
            phases = range(SCRAPE) if kind == "today_point" else [0]
            for ph in phases:
                e, b = enc_power(p, kind, arg, ph)
                rows.append({"source": src, "run": run, "offset": off, "encoding": label, "bytes": b,
                             **{f"err_{k}": float(e[k]) - t[k] for k in t}})
    df = pd.DataFrame(rows)
    out = []
    for label, _, _ in POWER_ENCODINGS:
        d = df[df.encoding == label]
        out.append({"encoding": label, "bytes_median": float(d.bytes.median()),
                    "bytes_max": float(d.bytes.max()),
                    "mean_abs_p95_W": float(d.err_mean.abs().quantile(.95)),
                    "p50_abs_median_W": float(d.err_p50.abs().median()),
                    "p95_abs_median_W": float(d.err_p95.abs().median()),
                    "p95_abs_p95_W": float(d.err_p95.abs().quantile(.95)),
                    "max_abs_median_W": float(d.err_max.abs().median())})
    return df, pd.DataFrame(out)


# ---------------------------------------------------------------- rollup 10 min -> 1 h (mergeability)

def rollup(series, offsets_h=range(0, HOUR, SNAP)):
    """For each 1 h bucket fully made of six 10 min buckets: what each encoding says about the hour
    when only its six 10 min snapshots are kept (OpenCost keeps 10m, 1h and 1d resolutions)."""
    rows = []
    for src, run, ts, u, p, ph_ in series:
        for off in offsets_h:
            for start, idx in windows(ts, HOUR, off):
                parts = [idx[(ts[idx] >= start + k * SNAP) & (ts[idx] < start + (k + 1) * SNAP)]
                         for k in range(6)]
                if any(len(x) < MIN_FILL * SNAP for x in parts):
                    continue
                uh, ph = u[idx], p[idx]
                tu, tp = truth_util(uh), truth_power(ph)
                us = [u[x] for x in parts]
                ps = [p[x] for x in parts]
                rec = {"source": src, "run": run, "offset": off, "start": start,
                       "true_util_bursts": tu["bursts"], "true_util_max_run": tu["max_run"],
                       "true_power_p95": tp["p95"]}
                # power p95: quantiles are not mergeable; best you can do is combine the six p95s
                p95s = [q(x, .95) for x in ps]
                rec["pow_p95_err_quant_maxof"] = max(p95s) - tp["p95"]
                rec["pow_p95_err_quant_meanof"] = float(np.mean(p95s)) - tp["p95"]
                # histogram: add counts, exact merge
                e = power_edges(16)
                c = sum(np.histogram(np.clip(x, 0, e[-1] - 1e-9), bins=e)[0] for x in ps).astype(float)
                rec["pow_p95_err_hist16"] = hist_quantile(c, e[:-1], e[1:], .95) - tp["p95"]
                sk = DDSketch(0.01, 0.0)
                for x in ps:
                    sk.merge(DDSketch(0.01, 0.0).add_many(x))
                rec["pow_p95_err_dds01"] = sk.quantile(.95) - tp["p95"]
                sk5 = DDSketch(0.05, 0.0)
                for x in ps:
                    sk5.merge(DDSketch(0.05, 0.0).add_many(x))
                rec["pow_p95_err_dds05"] = sk5.quantile(.95) - tp["p95"]
                # util run stats: bursts add up, but a burst that crosses a 10 min edge is counted twice
                # and the longest run is cut at the edge
                rs = [runs(x > 0) for x in us]
                rec["util_bursts_err_runstats"] = sum(len(r) for r in rs) - tu["bursts"]
                rec["util_max_run_err_runstats"] = max((r.max() if len(r) else 0) for r in rs) - tu["max_run"]
                # same plus leading/trailing busy runs: merge exactly
                mr = run_summary(us[0])
                for x in us[1:]:
                    mr = merge_runs(mr, run_summary(x))
                rec["util_bursts_err_runedges"] = mr[1] - tu["bursts"]
                rec["util_max_run_err_runedges"] = mr[2] - tu["max_run"]
                rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- mergeable run summary

def run_summary(u):
    """(length, run count, longest run, leading busy run, trailing busy run): 5 small integers.
    The leading/trailing runs make the summary exactly mergeable across adjacent buckets."""
    b = u > 0
    r = runs(b)
    n = len(b)
    lead = int(np.argmin(b)) if not b.all() else n
    trail = int(np.argmin(b[::-1])) if not b.all() else n
    return (n, len(r), int(r.max()) if len(r) else 0, lead, trail)


def merge_runs(a, c):
    """Merge summaries of two adjacent buckets (a before c). Associative, so 10m -> 1h -> 1d works."""
    na, ka, ma, la, ta = a
    nc, kc, mc, lc, tc = c
    join = ta > 0 and lc > 0                       # a busy run crosses the edge
    k = ka + kc - (1 if join else 0)
    m = max(ma, mc, ta + lc if join else 0)
    lead = la + lc if la == na else la             # a fully busy: its run continues into c
    trail = tc + ta if tc == nc else tc
    return (na + nc, k, m, lead, trail)


# ---------------------------------------------------------------- main

def main(argv):
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    long_dirs, study_dirs, cur = [], [], None
    for a in argv[1:]:
        if a == "--study":
            cur = study_dirs
            continue
        (cur if cur is not None else long_dirs).append(a)

    series = []
    for d in long_dirs:
        ts, u, p, ph = load_long(d)
        series.append(("long", "long-" + Path(d).name, ts, u, p, ph))
    for d in study_dirs:
        ts, u, p, ph = load_study(d)
        series.append(("study", "study-" + Path(d).name, ts, u, p, ph))

    usets, psets = [], []
    periodic = {}
    for src, run, ts, u, p, ph in series:
        for off in OFFSETS:
            for start, idx in windows(ts, SNAP, off):
                w = idx[:SNAP] if len(idx) > SNAP else idx
                usets.append((src, run, off, start, u[w]))
                psets.append((src, run, off, start, p[w]))
                # share of the snapshot in the 5 s on / 10 s off periodic load
                periodic[(run, off, start)] = float(np.char.startswith(ph[w].astype(str), "bursty").mean())

    meta = {"snapshots_total": len(usets),
            "snapshots_aligned_offset0": sum(1 for s in usets if s[2] == 0),
            "by_run": {}, "shape_counts_offset0": {}, "shape_counts_all": {}}
    for src, run, off, start, u in usets:
        meta["by_run"][run] = meta["by_run"].get(run, 0) + 1
        sh = truth_util(u)["shape"]
        meta["shape_counts_all"][sh] = meta["shape_counts_all"].get(sh, 0) + 1
        if off == 0:
            meta["shape_counts_offset0"][sh] = meta["shape_counts_offset0"].get(sh, 0) + 1

    udf = score_util(usets)
    udf["periodic_share"] = [periodic[(r, o, s_)] for r, o, s_ in zip(udf.run, udf.offset, udf.start)]
    tp95 = [q(x[4], .95) for x in usets]
    meta["util_true_p95_is_0_or_1"] = float(np.mean([v in (0.0, 1.0) for v in tp95]))
    meta["snapshots_no_periodic"] = int(sum(1 for k, v in periodic.items() if v == 0))
    meta["snapshots_mostly_periodic"] = int(sum(1 for k, v in periodic.items() if v >= 0.5))
    udf.to_csv(out / "util_per_snapshot.csv", index=False)
    us = summarize_util(udf)
    us.to_csv(out / "util_summary.csv", index=False)

    # same summary per source and per run, to see whether results hold across seeds
    per = []
    for (src, run), g in udf.groupby(["source", "run"]):
        s = summarize_util(g)
        s.insert(0, "run", run)
        s.insert(0, "source", src)
        per.append(s)
    pd.concat(per).to_csv(out / "util_summary_by_run.csv", index=False)

    pdf, ps = score_power(psets)
    ps.to_csv(out / "power_summary.csv", index=False)

    rdf = rollup(series)
    rdf.to_csv(out / "rollup_1h.csv", index=False)
    meta["rollup_hours"] = len(rdf)
    meta["rollup_hours_offset0"] = int((rdf.offset == 0).sum()) if len(rdf) else 0
    if len(rdf):
        meta["rollup"] = {
            c: {"median_abs": float(rdf[c].abs().median()), "p95_abs": float(rdf[c].abs().quantile(.95)),
                "max_abs": float(rdf[c].abs().max())}
            for c in rdf.columns if "_err_" in c}
        meta["rollup"]["true_util_bursts_median"] = float(rdf.true_util_bursts.median())
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(meta, indent=2))
    print(us.round(3).to_string(index=False))
    print(ps.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
