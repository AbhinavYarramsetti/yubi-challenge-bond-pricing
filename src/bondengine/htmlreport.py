"""Static, dependency-free HTML report (out/report.html): pricing blotter, rejects, a
price-yield curve per bond (inline SVG), demand fit and benchmark/parity metrics."""
from __future__ import annotations

import html
from datetime import date

import numpy as np

from .pricing import compile_bond, dirty_price


def _svg_curve(k, ytm: float, w: int = 220, h: int = 90) -> str:
    ys = np.linspace(max(ytm - 0.04, -0.01), ytm + 0.04, 40)
    ps = np.array([dirty_price(k, y) - k.accrued for y in ys])
    x = (ys - ys.min()) / (ys.max() - ys.min()) * (w - 10) + 5
    yv = h - 5 - (ps - ps.min()) / max(ps.max() - ps.min(), 1e-12) * (h - 10)
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, yv))
    cx = (ytm - ys.min()) / (ys.max() - ys.min()) * (w - 10) + 5
    cp = dirty_price(k, ytm) - k.accrued
    cy = h - 5 - (cp - ps.min()) / max(ps.max() - ps.min(), 1e-12) * (h - 10)
    return (f'<svg width="{w}" height="{h}" role="img" aria-label="clean price vs yield">'
            f'<polyline fill="none" stroke="#2563eb" stroke-width="1.6" points="{pts}"/>'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="#dc2626"/></svg>')


def render(results: list[dict], bonds: dict, report: dict) -> str:
    rows, rej = [], []
    for r in results:
        if r["status"] == "OK":
            b = bonds[r["bond_id"]]
            k = compile_bond(b, date.fromisoformat(r["settlement"]))
            z = r.get("z_spread_bps")
            rows.append(
                f"<tr><td>{html.escape(r['bond_id'])}</td><td>{r['day_count']}<br><small>{r['yield_convention']}</small></td>"
                f"<td>{r['ytm']*100:.4f}%</td><td>{r['clean']:.6f}</td><td>{r['accrued']:.6f}</td>"
                f"<td>{r['modified_duration']:.3f}</td><td>{r['convexity']:.2f}</td><td>{r['dv01']:.4f}</td>"
                f"<td>{'' if z is None else f'{z:.1f}'}</td><td>{_svg_curve(k, r['ytm'])}</td></tr>")
        else:
            rej.append(f"<tr><td>{r['row']}</td><td>{html.escape(r['bond_id'] or '')}</td>"
                       f"<td>{html.escape(str(r['input']))}</td><td><code>{html.escape(r['reason'])}</code></td></tr>")
    bench = report.get("benchmark", {})
    def kv(d):
        return "".join(f"<tr><td>{html.escape(k)}</td><td>{v:,.4g}</td></tr>" if isinstance(v, float)
                       else f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in d.items())
    dem = report.get("demand", {})
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Bond Engine Report</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;margin:2rem auto;max-width:1200px;color:#111;padding:0 1rem}}
h1{{font-size:1.4rem}}h2{{font-size:1.05rem;margin-top:2rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:.35rem .5rem;border-bottom:1px solid #eee;text-align:left;vertical-align:middle}}
th{{background:#f6f7f9;font-weight:600}}small{{color:#666}}code{{color:#b91c1c}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:2rem}}</style></head><body>
<h1>Bond Pricing Engine: run report</h1>
<p>Red dot = quoted point on each bond's clean-price/yield curve (±400 bp).</p>
<h2>Priced quotes</h2><table><tr><th>Bond</th><th>Convention</th><th>YTM</th><th>Clean</th><th>Accrued</th><th>Mod dur</th><th>Convexity</th><th>DV01</th><th>Z-spread bp</th><th>Price/yield</th></tr>{''.join(rows)}</table>
<h2>Rejected inputs (by design: one row per quote, never a crash)</h2><table><tr><th>CSV row</th><th>Bond</th><th>Input</th><th>Reason</th></tr>{''.join(rej)}</table>
<div class="grid"><div><h2>Benchmark throughput (/s)</h2><table>{kv(bench.get('throughput_per_s', {}))}</table>
<h2>Scalar latency (µs)</h2><table>{kv(bench.get('scalar_latency_us', {}))}</table></div>
<div><h2>Parity &amp; determinism</h2><table>{kv(bench.get('parity', {}))}</table>
<h2>Price elasticity of demand</h2><table>{kv({k: v for k, v in dem.items() if k != 'ci95'})}<tr><td>ci95</td><td>{dem.get('ci95')}</td></tr></table>
<h2>Environment</h2><table>{kv(bench.get('environment', {}))}</table></div></div>
</body></html>"""
