<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/ranking-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="assets/ranking-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/ranking-dark.svg">
  <img src="assets/ranking-light.svg" width="100%" alt="Does disaster triage hold up on events a model has never seen? When 10,502 tweets from three held-out South Asian disasters are ranked by model score, the top 20% contains 85.5% of the priority messages.">
</picture>

I am a Master of Computer Applications student at the Indian Institute of Technology Patna. My minor project studies how well text classifiers find urgent messages in disaster tweets when the disaster, or the whole region, was missing from their training data.

## Research: RAHAT

**Reliable Triage of Humanitarian Requests in Disaster Social Media under Unseen-Event and Regional Shift**<br>
MCA Semester III minor project, supervised by Dr. Ranjan Kumar Behera, IIIT Ranchi

I trained TF-IDF baselines on 16 disasters outside South Asia and tested them on floods in Kerala and Sri Lanka and an earthquake in Pakistan. Each test event is compared with disasters of the same type from other regions.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/region-gap-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="assets/region-gap-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/region-gap-dark.svg">
  <img src="assets/region-gap-light.svg" width="100%" alt="Macro-F1 gap between each South Asian event and its matched controls, with 95% intervals. Logistic regression: Kerala -0.038, Sri Lanka -0.059, Pakistan -0.075, all intervals below zero. Linear SVM: Kerala -0.005 and Sri Lanka -0.004, both intervals crossing zero, and Pakistan -0.102, interval below zero.">
</picture>

- **Classification is weaker on the South Asian events.** With logistic regression, macro-F1 is 0.04 to 0.08 lower than on the controls for all three. With the linear SVM, only the Pakistan gap is clear.
- **Ranking shows no consistent regional gap.** Every interval for the difference in Recall@10% and Recall@20% includes zero.
- **Requests for help are often mislabelled.** On the South Asian events, logistic regression labels 55% of them correctly and puts 22% under rescue or donation. Even so, 77% of requests rank in the top 20% of their event.

[Code and results](https://github.com/itdanndev-eng/rahat-baselines) · [All result tables](https://github.com/itdanndev-eng/rahat-baselines/blob/main/report_results/summary.md) · [HumAID dataset](https://huggingface.co/datasets/QCRI/HumAID-events)

## Coursework: CloudGuard

**Monitoring and automatic recovery for a small service desk API**<br>
Advanced Cloud Computing course project

Prometheus probes the API from outside. When it goes down, Alertmanager calls a recovery service that restarts the container and checks its health. In three local trials the API came back in about 20 seconds each time, and most of that was detection time.

[Code and experiments](https://github.com/itdanndev-eng/cloudguard) · [Measured results](https://github.com/itdanndev-eng/cloudguard/blob/main/docs/presentation-results.md)

## Methods and tools

| Area | Used in these projects |
| :-- | :-- |
| Evaluation | Leave-region-out testing, matched controls, bootstrap confidence intervals, calibration error |
| Machine learning | Python, scikit-learn, pandas, NumPy, SciPy |
| Systems | Docker Compose, Flask, Prometheus, Alertmanager, Grafana |

## What is still open

- **RAHAT:** the leave-one-event-out setting is implemented but has not been run yet.
- **CloudGuard:** everything runs locally. The AWS EC2 deployment is planned.

<sub>This account holds academic work only. The figures above are drawn from the published RAHAT outputs by <a href="scripts/build_figures.py">build_figures.py</a>.</sub>
