"""Self-contained HTML report (inline SVG, zero JS/CSS dependencies)."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np

INK = "#1d2433"
MUTED = "#6b7385"
GRID = "#e6e8ee"
BLUE = "#2f6fdb"
ORANGE = "#e07b39"
GREEN = "#2e9e6b"
RED = "#d1495b"


def _line_chart(xs_list, ys_list, colors, labels, w=560, h=240, xlab="", ylab="") -> str:
    xs_all = np.concatenate([np.asarray(x, float) for x in xs_list])
    ys_all = np.concatenate([np.asarray(y, float) for y in ys_list])
    x0, x1 = float(xs_all.min()), float(xs_all.max())
    y0, y1 = float(ys_all.min()), float(ys_all.max())
    pad = (y1 - y0) * 0.08 or 1.0
    y0, y1 = y0 - pad, y1 + pad
    L, R, T, B = 52, 12, 12, 34

    def sx(x):
        return L + (x - x0) / ((x1 - x0) or 1) * (w - L - R)

    def sy(y):
        return T + (y1 - y) / ((y1 - y0) or 1) * (h - T - B)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for k in range(5):
        yv = y0 + (y1 - y0) * k / 4
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{sy(yv):.1f}" y2="{sy(yv):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{L - 6}" y="{sy(yv) + 4:.1f}" font-size="10" text-anchor="end" fill="{MUTED}">{yv:.2f}</text>')
    for k in range(5):
        xv = x0 + (x1 - x0) * k / 4
        out.append(f'<text x="{sx(xv):.1f}" y="{h - B + 14}" font-size="10" text-anchor="middle" fill="{MUTED}">{xv:.1f}</text>')
    out.append(f'<text x="{(L + w - R) / 2}" y="{h - 4}" font-size="11" text-anchor="middle" fill="{MUTED}">{xlab}</text>')
    out.append(f'<text x="12" y="{T + 8}" font-size="11" fill="{MUTED}">{ylab}</text>')
    for xs, ys, col in zip(xs_list, ys_list, colors):
        pts = " ".join(f"{sx(float(a)):.1f},{sy(float(b)):.1f}" for a, b in zip(xs, ys))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
    lx = L + 8
    for lab, col in zip(labels, colors):
        out.append(f'<rect x="{lx}" y="{T + 2}" width="10" height="3" fill="{col}"/>'
                   f'<text x="{lx + 14}" y="{T + 7}" font-size="11" fill="{INK}">{html.escape(lab)}</text>')
        lx += 14 + 7 * len(lab) + 18
    out.append("</svg>")
    return "".join(out)


def _bar_chart(labels, values, w=560, h=220, color=BLUE, fmt="{:.3f}") -> str:
    vals = np.asarray(values, float)
    vmax = float(np.max(np.abs(vals))) or 1.0
    L, R, T, B = 12, 12, 16, 40
    zero = T + (h - T - B) / 2 if vals.min() < 0 else h - B
    scale = (zero - T) / vmax
    bw = (w - L - R) / len(vals)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">',
           f'<line x1="{L}" x2="{w - R}" y1="{zero:.1f}" y2="{zero:.1f}" stroke="{MUTED}"/>']
    for i, (lab, v) in enumerate(zip(labels, vals)):
        x = L + i * bw + bw * 0.15
        hgt = abs(v) * scale
        y = zero - hgt if v >= 0 else zero
        col = color if v >= 0 else RED
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw * 0.7:.1f}" height="{max(hgt, 0.5):.1f}" fill="{col}" rx="2"/>')
        ty = y - 3 if v >= 0 else y + hgt + 11
        out.append(f'<text x="{x + bw * 0.35:.1f}" y="{ty:.1f}" font-size="10" text-anchor="middle" fill="{INK}">{fmt.format(v)}</text>')
        out.append(f'<text x="{x + bw * 0.35:.1f}" y="{h - B + 14}" font-size="10" text-anchor="middle" fill="{MUTED}">{html.escape(str(lab))}</text>')
    out.append("</svg>")
    return "".join(out)


def write_report(path: Path, summary: dict, accepted, risk, y, curve, explanations) -> None:
    inv = summary["invariants"]
    rej = summary["rejections"]
    tm = summary["timings_ms"]
    kpis = [
        ("Bonds priced", f"{summary['bonds_priced']:,}"),
        ("Quotes rejected", f"{sum(rej.values()):,}"),
        ("Max certified price error", f"{inv['max_certified_abs_price_error']:.1e}" if inv["max_certified_abs_price_error"] else "n/a"),
        ("Yield certificates", f"{inv['yield_certificates_proven']:,} proven / {inv['yield_certificates_failed']} failed"),
        ("Batch yield solve", f"{tm.get('solve_yields', 0):.1f} ms"),
    ]
    zt = np.linspace(float(curve.times[0]), float(curve.times[-1]), 120)
    curve_svg = _line_chart([zt, [float(t) for t in curve.times]],
                            [100 * curve.rate(zt), summary["curve"]["zero_rates_pct"]],
                            [BLUE, ORANGE], ["zero rate (interpolated)", "bootstrapped nodes"],
                            xlab="tenor (years)", ylab="%")
    nodes = summary["portfolio_bp_sensitivity"]["to_par_quotes"]
    krd_svg = _bar_chart(list(nodes.keys()), list(nodes.values()), fmt="{:.2f}")

    # Featured bond: longest duration
    i = int(np.argmax(risk["modified_duration"]))
    b, c, _ = accepted[i]
    from .kernel import Book
    bk = Book.from_compiled([c])
    ys = np.linspace(max(-0.02, y[i] - 0.05), y[i] + 0.05, 80)
    prices = np.array([bk.clean_price(np.array([v]))[0] for v in ys])
    tangent = risk["clean"][i] + risk["dP_dy"][i] * (ys - y[i])
    py_svg = _line_chart([100 * ys, 100 * ys], [prices, tangent], [BLUE, MUTED],
                         ["clean price", "duration tangent"], xlab="yield (%)", ylab="price")
    cf_amts = [float(a) for a in c.amounts]
    cf_svg = _bar_chart([d.year if k % max(1, len(cf_amts) // 12) == 0 else "" for k, d in enumerate(c.pay_dates)],
                        cf_amts, fmt="")

    expl_rows = []
    for a in explanations:
        cells = "".join(f"<td>{a.shapley[k]:+.4f}</td>" for k in a.shapley)
        wf = a.waterfalls
        tf, tl = wf["time-first"]["time"], wf["time-last"]["time"]
        expl_rows.append(f"<tr><td>{html.escape(a.bond_id)}</td><td><b>{a.total:+.4f}</b></td>{cells}"
                         f"<td>{tf:+.4f} / {tl:+.4f}</td></tr>")
    factor_heads = "".join(f"<th>{html.escape(k)}</th>" for k in (explanations[0].shapley if explanations else []))
    rej_rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in sorted(rej.items()))
    tm_rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v:,.1f}</td></tr>" for k, v in tm.items())
    kpi_html = "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{k}</div></div>' for k, v in kpis)

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Bond engine run - {html.escape(summary['as_of'])}</title>
<style>
body{{font-family:Inter,Segoe UI,system-ui,sans-serif;color:{INK};max-width:1180px;margin:32px auto;padding:0 20px;background:#fafbfc}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:15px;margin:28px 0 8px}} .sub{{color:{MUTED};font-size:13px}}
.kpis{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:18px 0}}
.kpi{{background:#fff;border:1px solid {GRID};border-radius:10px;padding:14px}} .kpi .v{{font-size:20px;font-weight:600}}
.kpi .l{{color:{MUTED};font-size:12px;margin-top:4px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} .card{{background:#fff;border:1px solid {GRID};border-radius:10px;padding:14px}}
table{{border-collapse:collapse;width:100%;font-size:12.5px}} td,th{{padding:5px 8px;border-bottom:1px solid {GRID};text-align:right}}
td:first-child,th:first-child{{text-align:left}} th{{color:{MUTED};font-weight:500}}
.note{{color:{MUTED};font-size:12px;margin-top:6px}}
</style></head><body>
<h1>Verifiable bond pricing run</h1>
<div class="sub">as of {html.escape(summary['as_of'])} &middot; {summary['bonds_in_universe']:,} term sheets &middot; every price ships with a proven error bound</div>
<div class="kpis">{kpi_html}</div>
<div class="grid">
 <div class="card"><h2>Bootstrapped zero curve</h2>{curve_svg}</div>
 <div class="card"><h2>Portfolio sensitivity to each par quote (per 1bp, via one adjoint solve)</h2>{krd_svg}
 <div class="note">dP/dq through the bootstrap by the implicit-function theorem; no bump-and-rebuild.</div></div>
 <div class="card"><h2>Price / yield: {html.escape(b.id)} (longest duration)</h2>{py_svg}
 <div class="note">Gap between curve and tangent = convexity ({risk['convexity'][i]:.1f}).</div></div>
 <div class="card"><h2>Cash-flow program: {html.escape(b.id)}</h2>{cf_svg}</div>
</div>
<div class="card" style="margin-top:16px"><h2>Explainable P&amp;L: exact Shapley attribution (30-day scenario: curve twist, +10bp spread)</h2>
<table><tr><th>bond</th><th>total</th>{factor_heads}<th>"time" by waterfall: time-first / time-last</th></tr>{''.join(expl_rows)}</table>
<div class="note">Shapley values sum to the total exactly (rational arithmetic) and do not depend on factor order.
The last column shows how much the order-dependent waterfall changes the same factor's attribution.</div></div>
<div class="grid" style="margin-top:16px">
 <div class="card"><h2>Rejected quotes by reason</h2><table><tr><th>reason</th><th>count</th></tr>{rej_rows}</table></div>
 <div class="card"><h2>Stage timings (ms)</h2><table><tr><th>stage</th><th>ms</th></tr>{tm_rows}</table></div>
</div>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
