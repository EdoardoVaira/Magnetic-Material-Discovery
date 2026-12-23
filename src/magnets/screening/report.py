"""Write screening outputs: JSON, CSV shortlists and the HTML report."""
from __future__ import annotations

import html
import json
from pathlib import Path

from magnets.data.records import MAGNETIC_ORDERING_CLASSES
from magnets.screening.candidates import (
    GNoMEPrediction,
    GNoMEScreeningConfig,
    _average_atomic_mass_per_atom,
    _build_shortlists,
    _lightweight_score,
    _low_cost_score,
    _promising_score,
    _screening_stats,
    _write_prediction_csv,
)
from magnets.utils import ensure_parent_dir


def write_gnome_report(
    *,
    predictions: list[GNoMEPrediction],
    config: GNoMEScreeningConfig,
    summary: dict[str, object],
) -> dict[str, Path]:
    ensure_parent_dir(config.output_dir / "placeholder.txt")
    all_path = config.output_dir / "screened_candidates.json"
    top_path = config.output_dir / "top_candidates.csv"
    overall_top30_path = config.output_dir / "top30_overall.csv"
    no_rare_earth_top30_path = config.output_dir / "top30_no_rare_earth.csv"
    promising_top30_path = config.output_dir / "top30_most_promising.csv"
    lightweight_top30_path = config.output_dir / "top30_lightweight.csv"
    low_cost_top30_path = config.output_dir / "top30_low_cost.csv"
    report_path = config.output_dir / "report.html"
    summary_path = config.output_dir / "summary.json"

    top_predictions = predictions[: config.top_k]
    shortlists = _build_shortlists(predictions)
    stats = _screening_stats(predictions)
    all_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "predictions": [item.to_dict() for item in predictions],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _write_prediction_csv(top_path, top_predictions)
    _write_prediction_csv(overall_top30_path, shortlists["overall_top30"])
    _write_prediction_csv(no_rare_earth_top30_path, shortlists["rare_earth_free_top30"])
    _write_prediction_csv(promising_top30_path, shortlists["most_promising_top30"])
    _write_prediction_csv(lightweight_top30_path, shortlists["lightweight_top30"])
    _write_prediction_csv(low_cost_top30_path, shortlists["low_cost_top30"])

    summary_path.write_text(
        json.dumps(
            {
                **summary,
                "stats": stats,
                "top_candidate": top_predictions[0].to_dict() if top_predictions else None,
                "shortlists": {
                    key: [item.to_dict() for item in value]
                    for key, value in shortlists.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report_path.write_text(
        _build_report_html(
            top_predictions[: config.report_examples],
            config,
            stats=stats,
            shortlists=shortlists,
        ),
        encoding="utf-8",
    )
    return {
        "all_predictions": all_path,
        "top_candidates_csv": top_path,
        "top30_overall_csv": overall_top30_path,
        "top30_no_rare_earth_csv": no_rare_earth_top30_path,
        "top30_most_promising_csv": promising_top30_path,
        "top30_lightweight_csv": lightweight_top30_path,
        "top30_low_cost_csv": low_cost_top30_path,
        "summary": summary_path,
        "report": report_path,
    }


def _shortlist_table(
    title: str,
    predictions: list[GNoMEPrediction],
    *,
    extra_label: str,
    extra_value_fn,
) -> str:
    rows = []
    for rank, item in enumerate(predictions, start=1):
        tc_text = "n/a" if item.predicted_transition_temperature is None else f"{item.predicted_transition_temperature:.1f}"
        avg_mass = _average_atomic_mass_per_atom(item)
        rows.append(
            f"""
            <tr>
              <td>{rank}</td>
              <td>{html.escape(item.formula)}</td>
              <td>{html.escape(item.material_id)}</td>
              <td>{html.escape(item.predicted_ordering)}</td>
              <td>{item.predicted_moment_per_atom:.3f}</td>
              <td>{tc_text}</td>
              <td>{item.predicted_energy_above_hull:.3f}</td>
              <td>{item.predicted_band_gap:.3f}</td>
              <td>{avg_mass:.1f}</td>
              <td>{item.score:.3f}</td>
              <td>{_promising_score(item):.3f}</td>
              <td>{extra_value_fn(item):.3f}</td>
            </tr>
            """
        )
    return f"""
    <section class="table-card">
      <h2>{html.escape(title)}</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Formula</th>
              <th>Material ID</th>
              <th>Order</th>
              <th>Moment</th>
              <th>Tc/TN (K)</th>
              <th>E hull</th>
              <th>Gap</th>
              <th>Avg mass</th>
              <th>Score</th>
              <th>Promising</th>
              <th>{html.escape(extra_label)}</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>
    </section>
    """


def _build_report_html(
    predictions: list[GNoMEPrediction],
    config: GNoMEScreeningConfig,
    *,
    stats: dict[str, object],
    shortlists: dict[str, list[GNoMEPrediction]],
) -> str:
    cards: list[str] = []
    for rank, item in enumerate(predictions, start=1):
        prob_text = " · ".join(
            f"{label} {item.ordering_probs[label]:.2f}" for label in MAGNETIC_ORDERING_CLASSES
        )
        tc_text = "n/a" if item.predicted_transition_temperature is None else f"{item.predicted_transition_temperature:.1f} K"
        cards.append(
            f"""
            <article class="card candidate-card">
              <div class="meta">
                <div class="rank">Rank {rank}</div>
                <h3>{html.escape(item.formula)}</h3>
                <p>{html.escape(item.material_id)} · {item.num_sites} atoms · {html.escape(item.space_group)}</p>
              </div>
              <div class="metrics">
                <div><span>Pred moment</span><strong>{item.predicted_moment_per_atom:.3f} mu_B/atom</strong></div>
                <div><span>Pred order</span><strong>{html.escape(item.predicted_ordering)}</strong></div>
                <div><span>Pred hull</span><strong>{item.predicted_energy_above_hull:.3f} eV</strong></div>
                <div><span>Pred form E</span><strong>{item.predicted_formation_energy_per_atom:.3f} eV</strong></div>
                <div><span>Pred Tc/TN</span><strong>{tc_text}</strong></div>
                <div><span>Pred gap</span><strong>{item.predicted_band_gap:.3f} eV</strong></div>
                <div><span>Site |mu| mean</span><strong>{item.predicted_site_moment_abs_mean:.3f} mu_B</strong></div>
                <div><span>Moment from sites</span><strong>{0.0 if item.predicted_moment_from_sites is None else item.predicted_moment_from_sites:.3f} mu_B/atom</strong></div>
                <div><span>Avg atomic mass</span><strong>{_average_atomic_mass_per_atom(item):.1f}</strong></div>
                <div><span>Score</span><strong>{item.score:.3f}</strong></div>
              </div>
              <p class="probs">{html.escape(prob_text)}</p>
            </article>
            """
        )
    stats_cards = [
        ("Screened", f"{stats.get('stable_candidates_below_0p05_ev', 0):,} stable<=0.05 eV"),
        ("FM/FiM", f"{stats.get('fm_or_fim_candidates', 0):,} candidates"),
        ("Rare-earth-free", f"{stats.get('rare_earth_free_candidates', 0):,} candidates"),
        ("Room-temp-like", f"{stats.get('room_temperature_magnet_like_candidates', 0):,} candidates"),
    ]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GNoME Magnetic Screening</title>
  <style>
    body {{
      margin: 0;
      font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, sans-serif;
      background: linear-gradient(180deg, #08131f 0%, #10253a 100%);
      color: #f5efe3;
    }}
    main {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }}
    .layout {{
      display: block;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 34px;
    }}
    .subtitle {{
      color: #c6bfaf;
      margin: 0 0 24px;
    }}
    .card {{
      background: rgba(11, 21, 32, 0.84);
      border: 1px solid rgba(245, 239, 227, 0.10);
      border-radius: 20px;
      padding: 18px;
      margin-bottom: 18px;
      box-shadow: 0 16px 48px rgba(0, 0, 0, 0.28);
    }}
    .meta h3 {{
      margin: 4px 0;
      font-size: 24px;
    }}
    .meta p, .probs {{
      color: #c6bfaf;
      margin: 6px 0 0;
    }}
    .rank {{
      font-size: 12px;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: #ffb703;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px;
      margin: 14px 0 10px;
    }}
    .summary-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin: 0 0 22px;
    }}
    .summary-stat {{
      background: rgba(11, 21, 32, 0.84);
      border: 1px solid rgba(245, 239, 227, 0.10);
      border-radius: 16px;
      padding: 14px 16px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.22);
    }}
    .summary-stat span {{
      display: block;
      color: #c6bfaf;
      font-size: 12px;
      margin-bottom: 6px;
    }}
    .summary-stat strong {{
      font-size: 20px;
    }}
    .metrics div {{
      background: rgba(245, 239, 227, 0.05);
      border-radius: 14px;
      padding: 10px 12px;
    }}
    .metrics span {{
      display: block;
      font-size: 12px;
      color: #c6bfaf;
      margin-bottom: 4px;
    }}
    .metrics strong {{
      font-size: 17px;
    }}
    .table-card {{
      background: rgba(11, 21, 32, 0.84);
      border: 1px solid rgba(245, 239, 227, 0.10);
      border-radius: 20px;
      padding: 18px;
      margin-top: 24px;
      box-shadow: 0 16px 48px rgba(0, 0, 0, 0.28);
    }}
    .table-card h2 {{
      margin: 0 0 14px;
      font-size: 22px;
    }}
    .table-wrap {{
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid rgba(245, 239, 227, 0.08);
      white-space: nowrap;
    }}
    th {{
      color: #ffb703;
      font-weight: 700;
      font-size: 12px;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }}
  </style>
</head>
<body>
  <main>
    <h1>GNoME Magnetic Screening</h1>
    <p class="subtitle">Filtered to {("structures containing at least one of " + ", ".join(config.required_elements)) if config.required_elements else "all elements"}{(" and only using elements from " + ", ".join(config.allowed_elements)) if config.allowed_elements else ""}, at most {config.max_sites} atoms, and at most {config.max_elements} elements.</p>
    <section class="summary-strip">
      {"".join(f'<div class="summary-stat"><span>{html.escape(label)}</span><strong>{html.escape(value)}</strong></div>' for label, value in stats_cards)}
    </section>
    <div class="layout">
      <section>
        {"".join(cards)}
      </section>
    </div>
    {_shortlist_table("Top 30 Overall", shortlists["overall_top30"], extra_label="Overall", extra_value_fn=lambda item: item.score)}
    {_shortlist_table("Top 30 Rare-Earth-Free", shortlists["rare_earth_free_top30"], extra_label="Overall", extra_value_fn=lambda item: item.score)}
    {_shortlist_table("Top 30 Most Promising", shortlists["most_promising_top30"], extra_label="Promising", extra_value_fn=_promising_score)}
    {_shortlist_table("Top 30 Lightweight", shortlists["lightweight_top30"], extra_label="Lightweight", extra_value_fn=_lightweight_score)}
    {_shortlist_table("Top 30 Low Cost", shortlists["low_cost_top30"], extra_label="Low-cost", extra_value_fn=_low_cost_score)}
  </main>
</body>
</html>
"""
