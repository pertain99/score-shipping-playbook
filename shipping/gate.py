"""The before-and-after check. No change to the score ships without it.

Run:  python -m shipping.gate --champion champion --candidate candidate
      python -m shipping.gate --champion legacy   --candidate candidate     (first release: replace the legacy score)

Exit code 0 = may ship, 1 = blocked. Warnings do not block, but they must be read: they are
the things lenders and members will notice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cashflow import metrics as M

from . import config as cfg
from . import modeling as md
from . import registry
from .data import load


def _scores(which: str, P):
    """Return (probability of bad, 1-99 score, label, last date the model saw) for an alias, a version, or 'legacy'."""
    if which == "legacy":
        s = P.requests["score_at_request"].to_numpy()
        return 1 - s / 100.0, s, "legacy score", None
    m = registry.load(which)
    p = m.predict_proba(P.X)
    return p, md.to_score(p), f"version {m.meta['version']}", m.meta["valid_end"]


def before_after(P, champion: str, candidate: str, ref: np.ndarray | None = None) -> dict:
    p_old, s_old, n_old, seen_old = _scores(champion, P)
    p_new, s_new, n_new, seen_new = _scores(candidate, P)
    if ref is None:
        # Compare only on loans that NEITHER model was trained or calibrated on. A candidate trained on
        # more recent data must not be graded on that same data.
        seen = max([d for d in (seen_old, seen_new) if d] or ["1900-01-01"])
        ref = P.labelled & (P.requests["requested_at"] >= max(seen, "2026-06-01")).to_numpy()
    y, g = P.y[ref], P.group[ref]
    p_old, s_old, p_new, s_new = p_old[ref], s_old[ref], p_new[ref], s_new[ref]
    gain = M.paired_bootstrap_diff(M.auc, y, p_new, p_old, 400)
    air = lambda p: M.adverse_impact_ratio(p <= np.quantile(p, cfg.APPROVAL_RATE), g)
    bands_new = M.band_table(y, s_new, cfg.SCORE_BANDS, P.requests.loc[ref, "amount"])
    band = lambda s: np.digitize(s, cfg.SCORE_BANDS[1:-1])
    moved = np.abs(band(s_new) - band(s_old))
    # PSI over the fixed score bands lenders see (quantile bins misbehave on a score with few distinct values)
    share = lambda s: np.clip(np.bincount(band(s), minlength=len(cfg.SCORE_BANDS) - 1) / len(s), 1e-4, None)
    score_psi = float(np.sum((share(s_new) - share(s_old)) * np.log(share(s_new) / share(s_old))))
    G = cfg.GATE
    checks = [
        ("rank ordering: AUC gain, 95% lower bound", gain["low"], f">= {G['min_auc_gain_lower_bound']}", gain["low"] >= G["min_auc_gain_lower_bound"], "block"),
        ("calibration: expected calibration error", M.ece(y, p_new), f"<= {G['max_ece']}", M.ece(y, p_new) <= G["max_ece"], "block"),
        ("fairness: adverse impact ratio", air(p_new), f">= {G['min_air']}", air(p_new) >= G["min_air"], "block"),
        ("fairness: change in adverse impact ratio", air(p_new) - air(p_old), f">= -{G['max_air_drop']}", air(p_new) - air(p_old) >= -G["max_air_drop"], "block"),
        ("score bands out of order", int(bands_new["out_of_order"].sum()), f"<= {G['max_band_reversals']}", int(bands_new["out_of_order"].sum()) <= G["max_band_reversals"], "block"),
        ("members whose score moves two bands or more", float((moved >= 2).mean()), f"<= {G['max_share_moving_2_bands']}", (moved >= 2).mean() <= G["max_share_moving_2_bands"], "warn"),
        ("score distribution shift seen by lenders (PSI over bands)", score_psi, f"<= {G['max_score_psi']}", score_psi <= G["max_score_psi"], "warn"),
    ]
    rows = [{"check": c, "value": round(float(v), 4), "rule": r, "ok": bool(ok), "severity": sev} for c, v, r, ok, sev in checks]
    blocked = [r["check"] for r in rows if not r["ok"] and r["severity"] == "block"]
    warned = [r["check"] for r in rows if not r["ok"] and r["severity"] == "warn"]
    return {
        "champion": n_old, "candidate": n_new, "reference_loans": int(ref.sum()),
        "reference_from": str(P.requests.loc[ref, "requested_at"].min().date()),
        "auc": {"champion": M.auc(y, p_old), "candidate": M.auc(y, p_new), **gain},
        "bad_rate_at_approval": {"champion": M.bad_rate_at_approval(y, p_old, cfg.APPROVAL_RATE),
                                 "candidate": M.bad_rate_at_approval(y, p_new, cfg.APPROVAL_RATE)},
        "swap_set": M.swap_set(y, p_old, p_new, cfg.APPROVAL_RATE).round(4).to_dict("records"),
        "band_migration": pd.crosstab(band(s_old), band(s_new)).to_dict(),
        "checks": rows, "blocked_by": blocked, "warnings": warned, "may_ship": not blocked,
    }


def to_markdown(r: dict) -> str:
    lines = [f"# Before-and-after check: {r['candidate']} against {r['champion']}", "",
             f"**Verdict: {'may ship' if r['may_ship'] else 'BLOCKED'}**"
             + (f" with {len(r['warnings'])} warning(s) to read first" if r["may_ship"] and r["warnings"] else ""), "",
             f"Reference period: {r['reference_loans']:,} loans requested from {r['reference_from']}, unseen by either model.", "",
             "| Check | Value | Rule | Result |", "|---|---|---|---|"]
    for c in r["checks"]:
        res = "pass" if c["ok"] else ("**BLOCK**" if c["severity"] == "block" else "**warn**")
        lines.append(f"| {c['check']} | {c['value']} | {c['rule']} | {res} |")
    a, b = r["auc"], r["bad_rate_at_approval"]
    lines += ["", f"AUC {a['champion']:.3f} to {a['candidate']:.3f} (gain {a['diff']:+.3f}, 95% interval {a['low']:+.3f} to {a['high']:+.3f}).",
              f"Bad rate among the safest {cfg.APPROVAL_RATE:.0%}: {b['champion']:.1%} to {b['candidate']:.1%}.", "",
              "## Who moves", "", "| Segment | Loans | Bad rate |", "|---|---|---|"]
    lines += [f"| {s['segment']} | {s['loans']:,} | {s['bad_rate']:.1%} |" for s in r["swap_set"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", default="champion")
    ap.add_argument("--candidate", default="candidate")
    ap.add_argument("--out", default="reports/gate")
    a = ap.parse_args()
    r = before_after(load(), a.champion, a.candidate)
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(r, indent=2, default=float))
    Path(a.out + ".md").write_text(to_markdown(r), encoding="utf-8")
    print(to_markdown(r))
    sys.exit(0 if r["may_ship"] else 1)
