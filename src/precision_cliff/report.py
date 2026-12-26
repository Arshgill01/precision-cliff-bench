"""Report generator: JSONL sweep results -> Markdown table, comp-kit JSON table, and HTML report."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from precision_cliff.schema import RunRecord, load_records


def render_markdown(records: list[RunRecord]) -> str:
    lines = [
        "| Regime | Mode | Shape | tok/s | Roofline % | HBM (GiB) | ΔLoss % | Grad Cos Min | Budget |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in records:
        if r.status != "measured":
            continue
        util = f"{r.roofline_util_pct:.1f}%" if r.roofline_util_pct is not None else "—"
        dl = f"{r.loss_mean_rel_delta_pct:+.4f}%" if r.loss_mean_rel_delta_pct is not None else "—"
        gc = f"{r.grad_cosine_sim_min:.5f}" if r.grad_cosine_sim_min is not None else "—"
        ok = "PASS" if r.within_budget else "CLIFF"
        lines.append(
            f"| `{r.regime}` | `{r.precision_mode}` | `{r.seq_len}x{r.batch_size}` "
            f"| {r.tok_s_median:.1f} | {util} | {r.peak_hbm_gib:.2f} | {dl} | {gc} | {ok} |"
        )
    return "\n".join(lines) + "\n"


def export_comp_table(records: list[RunRecord]) -> dict:
    """Export Day-0 precision table consumable by comp-kit Phase-0 contracts."""
    measured = [r for r in records if r.status == "measured"]
    by_key: dict[str, dict] = {}
    for r in measured:
        k = f"{r.gpu_name}|{r.model_id}|{r.seq_len}x{r.batch_size}|{r.regime}"
        by_key[k] = {
            "gpu_name": r.gpu_name,
            "compute_cap": r.compute_cap,
            "model_id": r.model_id,
            "shape": f"{r.seq_len}x{r.batch_size}",
            "regime": r.regime,
            "precision_mode": r.precision_mode,
            "tok_s_median": r.tok_s_median,
            "peak_hbm_gib": r.peak_hbm_gib,
            "loss_mean_rel_delta_pct": r.loss_mean_rel_delta_pct,
            "grad_cosine_sim_min": r.grad_cosine_sim_min,
            "within_budget": r.within_budget,
            "git_sha": r.git_sha,
        }
    return {"schema_version": 1, "entries": list(by_key.values())}


def render_html(records: list[RunRecord]) -> str:
    measured = [r for r in records if r.status == "measured"]
    rows_html = []
    max_tok = max((r.tok_s_median for r in measured), default=1.0)
    for r in measured:
        pct = min(100.0, (r.tok_s_median / max_tok) * 100.0) if max_tok > 0 else 0.0
        dl = f"{r.loss_mean_rel_delta_pct:+.4f}%" if r.loss_mean_rel_delta_pct is not None else "—"
        gc = f"{r.grad_cosine_sim_min:.5f}" if r.grad_cosine_sim_min is not None else "—"
        status_cls = "pass" if r.within_budget else "cliff"
        status_txt = "PASS" if r.within_budget else "CLIFF"
        rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(r.regime)}</code></td>"
            f"<td><code>{html.escape(r.precision_mode)}</code></td>"
            f"<td><code>{r.seq_len}x{r.batch_size}</code></td>"
            f"<td class='num'>{r.tok_s_median:.1f}<div class='bar'><span style='width:{pct:.1f}%'></span></div></td>"
            f"<td class='num'>{r.peak_hbm_gib:.2f}</td>"
            f"<td class='num'>{dl}</td>"
            f"<td class='num'>{gc}</td>"
            f"<td><span class='tag {status_cls}'>{status_txt}</span></td>"
            f"</tr>"
        )
    body_rows = "\n".join(rows_html)
    meta = (
        f"{measured[0].gpu_name} ({measured[0].compute_cap}) · {measured[0].model_id}"
        if measured
        else "No measured runs"
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>precision-cliff-bench Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px auto; max-width: 920px; padding: 0 16px; background: #0d0f12; color: #e8ecf1; }}
  h1 {{ font-size: 18px; margin: 0 0 4px 0; }}
  p.meta {{ font-family: ui-monospace, monospace; font-size: 12px; color: #8c96a6; margin: 0 0 16px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #222730; text-align: left; }}
  th {{ font-family: ui-monospace, monospace; font-size: 11px; color: #8c96a6; text-transform: uppercase; }}
  td.num, th.num {{ text-align: right; font-family: ui-monospace, monospace; }}
  .bar {{ height: 4px; background: #1d222b; border-radius: 2px; margin-top: 4px; overflow: hidden; }}
  .bar span {{ display: block; height: 100%; background: #4c8dff; }}
  .tag {{ font-family: ui-monospace, monospace; font-size: 10.5px; padding: 2px 6px; border-radius: 4px; }}
  .tag.pass {{ background: #123326; color: #4ade80; }}
  .tag.cliff {{ background: #3b181b; color: #f87171; }}
</style>
</head>
<body>
  <h1>precision-cliff-bench</h1>
  <p class="meta">{html.escape(meta)}</p>
  <table>
    <thead>
      <tr><th>Regime</th><th>Mode</th><th>Shape</th><th class="num">tok/s</th><th class="num">HBM GiB</th><th class="num">ΔLoss %</th><th class="num">Grad Cos Min</th><th>Budget</th></tr>
    </thead>
    <tbody>
      {body_rows}
    </tbody>
  </table>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Generate reports from precision-cliff JSONL")
    p.add_argument("jsonl", type=Path)
    p.add_argument("--md", type=Path, default=None)
    p.add_argument("--html", type=Path, default=None)
    p.add_argument("--comp-table", type=Path, default=None)
    args = p.parse_args()

    records = load_records(args.jsonl)
    md = render_markdown(records)
    if args.md:
        args.md.write_text(md, encoding="utf-8")
    else:
        print(md)
    if args.html:
        args.html.write_text(render_html(records), encoding="utf-8")
    if args.comp_table:
        args.comp_table.write_text(json.dumps(export_comp_table(records), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
