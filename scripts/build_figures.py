"""Build the profile figures from the published RAHAT outputs.

    python scripts/build_figures.py --results ../rahat-baselines/report_results

Writes light/dark and wide/narrow SVGs to assets/. Needs pandas.
"""
import argparse
import math
from html import escape
from pathlib import Path

import pandas as pd

PRIORITY = {"requests_or_urgent_needs", "injured_or_dead_people",
            "displaced_people_and_evacuations", "missing_or_found_people"}
EVENTS = [("2018 Kerala Floods", "2018_kerala_floods"),
          ("2017 Sri Lanka Floods", "2017_sri_lanka_floods"),
          ("2019 Pakistan Earthquake", "2019_pakistan_earthquake")]
MODELS = [("M1 TF-IDF + LR", "Logistic regression", "s1"),
          ("M2 TF-IDF + linear SVM", "Linear SVM", "s2")]
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", sub="#59636e", grid="#d1d9e0", mute="#c3ccd5",
                  s1="#257de0", s2="#f47230"),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", sub="#9198a1", grid="#3d444d", mute="#454d57",
                 s1="#338ced", s2="#e76624"),
}
SERIF = "Charter, 'Iowan Old Style', Georgia, 'Times New Roman', serif"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"


def text(x, y, s, size, fill, anchor="start", weight=400, family="sans"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{family}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')


def svg(w, h, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
            f'<title>{escape(title)}</title><desc>{escape(desc)}</desc>'
            f'<style>.sans{{font-family:{SANS}}}.serif{{font-family:{SERIF}}}</style>'
            + "".join(body) + "</svg>\n")


def ranked(results):
    d = pd.concat(pd.read_csv(results / "predictions" / f"S3_lr_{slug}.csv") for _, slug in EVENTS)
    d = d.sort_values("priority_score", ascending=False, kind="mergesort")
    return d.label.isin(PRIORITY).to_numpy()


def hero(y, t, narrow):
    n, bins = len(y), 50 if narrow else 100
    share = [y[i * n // bins:(i + 1) * n // bins].mean() for i in range(bins)]
    recall = y[:math.ceil(0.2 * n)].sum() / y.sum()
    w, h, pad = (360, 326, 2) if narrow else (880, 330, 2)
    lines = (["Does disaster triage hold up", "on events a model has", "never seen?"] if narrow
             else ["Does disaster triage hold up on", "events a model has never seen?"])
    size, lead, top = (25, 31, 28) if narrow else (40, 48, 42)
    small = 12 if narrow else 14
    b = [text(0, top + i * lead, s, size, t["ink"], family="serif", weight=600) for i, s in enumerate(lines)]
    base, height = h - 52, 130
    step = (w - 2 * pad) / bins
    gap = 2
    cut = pad + step * bins * 0.2
    for i, v in enumerate(share):
        bh = max(v * height, 1)
        r = min(2, bh / 2)
        x, bw = pad + i * step, step - gap
        b.append(f'<path d="M{x:.2f} {base}v{-(bh - r):.2f}q0 {-r:.2f} {r:.2f} {-r:.2f}h{bw - 2 * r:.2f}'
                 f'q{r:.2f} 0 {r:.2f} {r:.2f}v{bh - r:.2f}z" fill="{t["s1"] if i < bins * 0.2 else t["mute"]}"/>')
    b.append(f'<line x1="0" x2="{w}" y1="{base + .5}" y2="{base + .5}" stroke="{t["grid"]}"/>')
    cx = cut - gap / 2
    b.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{base - height}" y2="{base + 8}" stroke="{t["sub"]}"/>')
    ly = base - height + 12
    b.append(text(cx + 10, ly, f"Reading the top 20% finds {recall:.1%}", small + 2, t["ink"], weight=600))
    b.append(text(cx + 10, ly + small + 7, "of priority messages", small + 2, t["ink"], weight=600))
    b.append(text(0, base + 24, "Ranked first", small, t["sub"]))
    b.append(text(w, base + 24, "Ranked last", small, t["sub"], "end"))
    cap = (f"Share of priority messages by rank, {n:,} tweets" if narrow else
           f"Bar height: share of priority messages at each rank. {n:,} tweets from three South Asian "
           "disasters held out of training.")
    b.append(text(0, base + 45, cap, small, t["sub"]))
    desc = (f"{n:,} tweets from three held-out South Asian disasters, ranked by a logistic regression model. "
            f"The top 20% contains {recall:.1%} of the priority messages.")
    return svg(w, h, " ".join(lines), desc, b)


def gap(results, t, narrow):
    g = pd.read_csv(results / "region_gap.csv")
    g = g[g.metric == "macro_f1"].set_index(["south_asian_event", "model"])
    w = 360 if narrow else 880
    x0, x1 = (18, 348) if narrow else (210, 690)
    lo, hi = -0.15, 0.06
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    small = 12 if narrow else 14
    b, lx = [], 0
    for _, name, key in MODELS:
        b.append(f'<circle cx="{lx + 5}" cy="10" r="5" fill="{t[key]}"/>')
        b.append(text(lx + 16, 14.5, name, small, t["ink"]))
        lx += 160
    top, block = (36, 88) if narrow else (36, 66)
    bottom = top + block * len(EVENTS)
    for v in (-0.15, -0.10, -0.05, 0, 0.05):
        zero = v == 0
        # On narrow screens the event names sit in the plot, so grid lines are drawn per block.
        for i in range(len(EVENTS)):
            a = top + i * block + (26 if narrow else 0)
            z = top + (i + 1) * block
            b.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{a}" y2="{z}" '
                     f'stroke="{t["sub"] if zero else t["grid"]}" stroke-width="{1.5 if zero else 1}"/>')
        label = "0" if zero else f"{v:+.2f}".replace("-", "\u2212")
        b.append(text(X(v), bottom + 18, label, small, t["sub"], "middle"))
    for i, (event, _) in enumerate(EVENTS):
        y = top + i * block
        if narrow:
            b.append(text(0, y + 18, event, 13, t["ink"], weight=600))
            rows = (y + 44, y + 68)
        else:
            b.append(text(0, y + block / 2 + 5, event, 15, t["ink"], weight=600))
            rows = (y + 22, y + 45)
        for (model, _, key), ry in zip(MODELS, rows):
            r = g.loc[(event, model)]
            b.append(f'<line x1="{X(r.gap_lo):.1f}" x2="{X(r.gap_hi):.1f}" y1="{ry}" y2="{ry}" '
                     f'stroke="{t[key]}" stroke-width="2" stroke-linecap="round"/>')
            b.append(f'<circle cx="{X(r.gap):.1f}" cy="{ry}" r="6" fill="{t[key]}" stroke="{t["bg"]}" stroke-width="2"/>')
            if not narrow:
                s = f"{r.gap:+.3f} [{r.gap_lo:+.3f}, {r.gap_hi:+.3f}]".replace("-", "\u2212")
                b.append(text(w, ry + 5, s, 13, t["sub"], "end"))
    cap = "Macro-F1 difference from controls, 95% CI" if narrow else "Macro-F1 difference from matched controls, with 95% bootstrap intervals"
    b.append(text(0 if narrow else x0, bottom + 40, cap, small, t["sub"]))
    return svg(w, bottom + 48, "Macro-F1 gap on unseen South Asian events",
               "Gap between each South Asian event and its matched controls, for two models, with 95% intervals.", b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True, help="path to rahat-baselines/report_results")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "assets")
    args = ap.parse_args()
    y = ranked(args.results)
    for theme, t in THEMES.items():
        for narrow in (False, True):
            tail = f"{theme}{'-narrow' if narrow else ''}.svg"
            (args.out / f"ranking-{tail}").write_text(hero(y, t, narrow), encoding="utf-8")
            (args.out / f"region-gap-{tail}").write_text(gap(args.results, t, narrow), encoding="utf-8")


if __name__ == "__main__":
    main()
