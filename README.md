# fuzzy-slo-risk

Code and results for the manuscript

> G. Oz and I. Bayramoglu, *Near-Miss-Aware SLO Risk via Fuzzy Ordering: Monitoring and Counterfactual Component Recommendation from Traces*.

The fuzzy-ordering risk grades how close request latencies are to a fixed target instead of only counting violations. The code compares it with crisp, hinge, smoothing and drift monitors on 280 Train-Ticket traces, and evaluates a rule that recommends which component to speed up.

## Data

The traces are not included. They come from the public [data-dynamo](https://github.com/redhat-performance/data-dynamo) repository:

```bash
git clone --depth 1 https://github.com/redhat-performance/data-dynamo
mkdir -p data && cp -r data-dynamo/data/trainticket data/
```

The anomalous requests in these traces are scattered at random over request order, so the traces contain no incidents. The evaluation therefore builds streams from the recorded requests in which faulty requests fall inside known incident periods. Latencies, component times and labels are recorded; the timing of the incidents is constructed.

## Reproducing the paper

```bash
pip install -r requirements.txt
python incident_experiment.py      # all scenarios, 280 traces, 5 replicates
python summarize_incident.py       # tables and paired bootstrap intervals
python make_incident_figures.py    # Figures 1-4, written to figures/
python generator_experiment.py     # other membership functions, after incident_experiment.py
python paper_checks.py             # window-label counts and recommendation intervals
python theory_check.py             # numerical checks of the theory section
python theory_risk_gap.py          # risk gap by band width
```

Random seeds are fixed.

## Files in `results_incident/`

| File | Content |
|---|---|
| `monitoring.csv` | one row per trace, replicate, scenario, FAR budget and method |
| `band_width.csv` | recall and FAR of the fuzzy and hinge scores for each fixed band width |
| `recommendation.csv` | component recommendations per detected incident |
| `generators.csv`, `generator_recommendation.csv`, `generator_summary.csv` | fuzzy monitor with six membership functions |
| `trace_stats.csv` | target, latency and anomaly-run statistics per trace |
| `summary.csv`, `paired_differences.csv`, `recommendation_summary.csv` | aggregated results reported in the paper |

Scenarios: `q20`, `q50` (primary) and `q100` have a constant faulty share of 0.2, 0.5 and 1.0 within incidents, `ramp` rises from 0 to 1, and `natural` is the recorded order.
