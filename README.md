# Credit Scoring: Development and Validation

**Part II — EU consumer credit:** [CCD2 evidence-based gap assessment](reports/ccd2_gap_assessment.md) maps existing research to selected requirements and identifies what cannot be verified from US loan data. It is not a compliance certification.

An exploratory [affordability scenario prototype](docs/affordability_scenarios.md) compares PD-only, affordability-only and combined policies under illustrative assumptions. It needs a user-supplied scored cohort and does not demonstrate regulatory compliance.

🇬🇧 English · 🇷🇺 [Русский](README.ru.md)

A probability-of-default (PD) model for Lending Club consumer loans, **built and then
reviewed in the style of a bank's model validation** (same author, so independence is simulated): a 12-month default target,
an interpretable scorecard against gradient-boosting challengers, and an out-of-time
test on 2017 loans ending in findings and a verdict.

## Quickstart with synthetic loans

Set up the environment, then run the quickstart from the repository root. [Environment setup](#environment)

```bash
python -m scripts.quickstart
```

The demo generates 2,000 seeded synthetic loans, builds features, fits and reloads a
LightGBM model, and scores a 400-loan holdout. It runs three affordability scenarios
on the predictions. No Lending Club data or pretrained models are required.
[Affordability scenarios](docs/affordability_scenarios.md)

The command writes `synthetic_loans.csv`, `holdout_loans.csv`, `lightgbm.txt`,
`predictions.csv`, and `affordability.csv` to `demo_output/`. Use `--output-dir` to choose another directory.

Score the holdout from its input CSV and saved model in a separate process.

```bash
python -m scripts.score_csv --input demo_output/holdout_loans.csv \
  --model demo_output/lightgbm.txt --output demo_output/scored_loans.csv
```

For new rows, supply `annual_inc`, `dti` (percent), `loan_amnt`, `revol_bal`,
`tot_cur_bal`, `total_rev_hi_lim`, and `purpose`. Blank values and unseen purposes
follow the model's missing-value routing. The output preserves input rows and columns
and appends `pd`. Use a new output path. GitHub Actions compares these predictions with
the Quickstart predictions.

Compare two scored CSVs from the same model using the reference-based population stability index (PSI).
This example compares the two copies of the Quickstart holdout, so the PSI is zero.

```bash
python -m scripts.monitor_pd --reference demo_output/predictions.csv \
  --current demo_output/scored_loans.csv --output demo_output/pd_drift.csv
```

The report shows counts, shares and PSI contributions by reference-based risk bin, with
a separate row for missing scores. Loan outcomes are optional and ignored by this check.

For outcome monitoring, supply a scored snapshot with `issue_d` (YYYY-MM-DD), `pd`,
and `default_12m` (0, 1, or blank). Use the outcomes available on the reporting date.

```bash
python -m scripts.monitor_pd_outcomes --input scored_outcomes.csv \
  --as-of 2025-04-01 --output demo_output/pd_outcomes.csv
```

The report gives label coverage, Gini, Brier score, and observed-to-predicted defaults
by issue month and overall. Metrics use rows with a score and an outcome after the 12-month
performance window plus the three-month buffer. Missing labels and scores are counted separately.

Use `--outcomes observed_defaults.csv` when scores and outcomes arrive in separate files.
Use `issue_d` and `pd` in the scored CSV, and `default_12m` in the outcome CSV. Both files
need unique, nonempty `loan_id` values. Use `--id-column` for a different shared key.
Scored loans with no matching ID are retained and counted in `unmatched_mature_loans` when mature.

For historical reporting from a newer export, use `--outcome-date-column available_on`
with the date each label became available (YYYY-MM-DD). Provide it in the CSV containing
the outcome. Labels dated after `--as-of` or with a blank availability date are excluded
from metrics and counted in `withheld_mature_labels` for mature loans. Without the option,
the input labels are assumed to be available on the reporting date.

Add `--by-risk` and use a separate output path for the calibration report. It gives the
observed default rate, mean PD and their difference in up to ten risk groups, formed
within each issue month and again for the full evaluation cohort. Equal PDs stay together.

Use `--risk-bands 0.05 0.15` to compare calibration over the same PD ranges across months.
This example uses `[0, 0.05]`, `(0.05, 0.15]`, and `(0.15, 1]`. The report includes the lower
and upper bounds and retains empty bands with zero loan counts and blank rates.

## Key results

Out-of-time year 2017, 296,484 loans never used in development:

| Model | Gini | vs Lending Club's own grade | PD calibration (observed / predicted) | Verdict |
|---|---|---|---|---|
| **LightGBM, partly monotone** | **0.430** | **+0.019** (significant) | 1.05 | **Conditional champion**, ranking only |
| CatBoost, partly monotone | 0.426 | +0.015 (significant) | 0.99 | Conditional challenger |
| WoE logistic scorecard | 0.340 | −0.071 | 1.19 | Not approved as primary score |
| Lending Club sub-grade (benchmark) | 0.411 | — | — | — |

**Final recommendation.** Use monotone LightGBM only for conditional risk ranking alongside
Lending Club sub-grade. On January–February 2018 loans, recalibration moved observed /
predicted defaults from **0.96 to 0.94**, farther from one even though the result stayed
inside the 0.90–1.10 band. The absolute PD level remains an open finding.
[Validation report](reports/validation_report.md#7-remediation)

![Model comparison: Gini on test and on out-of-time 2017](reports/figures/05_discrimination.png)

"Partly monotone" means constraints on 21 of 78 features. Target: default within 12 months, not over
the 36-month term. A LightGBM fitted on 2013–2014 ranked 2015 loans below the grade on both the
12-month (−0.020 Gini) and lifetime (−0.008) targets, so the lead over the grade depends on the setup.
Boosting's calibration of 1.05 is not better borrower-level calibration: it relies on a period signal
and moved to 0.96 on early 2018. Boosting fails the original train-to-OOT Gini drop limit (9.2–15.8 pp against 5 pp).

**What makes this project different**
- **Bank-standard target:** default = 90+ days past due within 12 months (Basel / CRR Art. 178),
  reconstructed from payment data and checked against a second method (96.3% agreement).
- **Leakage control with an audit trail:** each of 151 raw columns is classified with a
  reason, and every model feature list is checked by `assert_no_leakage` before training. It is an
  allow-list: only origination-time candidates and declared derived features pass, so the grade,
  interest rate and location fail too.
- **Training window chosen by experiment**, on a separate validation slice, never on the
  test year.
- **Honest benchmark:** the scorecard does not beat the lender's own grade, and this is
  reported, along with the fact that every model still adds information to that grade.
- **Validation report:** 13 findings rated High / Medium / Low, including this project's own
  weaknesses, a recommendation per model, a model card and an EU AI Act gap analysis:
  [reports/validation_report.md](reports/validation_report.md).
- **Remediation loop:** recalibration on the most recent matured cohort held up for the scorecard
  (observed / predicted 1.19 → 1.01 on OOT, 0.98 on early 2018), but not for LightGBM (0.96 → 0.94 on
  early 2018), so the champion's PD level remains an open problem.

**Notebooks:** [01 data and target](notebooks/01_data_eda.ipynb) →
[02 time split](notebooks/02_split.ipynb) →
[03 binning and feature selection](notebooks/03_features.ipynb) →
[04 models](notebooks/04_modeling.ipynb) →
[05 validation](notebooks/05_validation.ipynb) →
[06 remediation](notebooks/06_remediation.ipynb) →
[07 business impact](notebooks/07_business_impact.ipynb)

## Problem statement

**Goal:** estimate a borrower's probability of default (PD) at loan origination
and compare the three approaches on performance, stability, calibration and interpretability.

| Parameter | Choice |
|---|---|
| Unit | Lending Club loan, **36-month** term |
| Prediction point | Origination date (`issue_d`) |
| Horizon | **12 months** from origination (one-year PD, as in Basel / CRR) |
| Target | `1`: the loan reached **90+ days past due within its first 12 months** (CRR Art. 178 default definition)<br>`0`: no default indicated within the window by the proxy<br>Missing: the available status or payment inputs leave the outcome unresolved |
| Sample | 36-month loans issued 2010–2017, individual applications, with the full 12 months observed |
| Features | Only information available at origination: application, credit history, loan terms |
| Primary metric | **Gini** on OOT |
| Additional metrics | KS, PSI, calibration (binomial test), Gini drop train → OOT |

### Why a 12-month target
The data was extracted in March 2019. Among 2016 loans 27% are still open, among
2017 loans 58%. A lifetime target ("how did the loan end?") is only known for
closed loans, and dropping open loans would leave mostly early-closed loans in the
later years and bias their default rate. With that target the sample would have to
stop at 2015.

A 12-month target lets the study use mature loans that are still open. The public
snapshot supports a reconstructed label where the status and relevant payment inputs allow it.

| Issue year (36 m) | Loans | Open | Lifetime DR (closed loans) | 12-month DR |
|---|---|---|---|---|
| 2010 | 9,156 | 0% | 10.9% | 3.5% |
| 2011 | 14,101 | 0% | 10.6% | 3.1% |
| 2012 | 43,470 | 0% | 13.6% | 3.7% |
| 2013 | 100,422 | 0% | 12.3% | 2.9% |
| 2014 | 162,570 | 0% | 13.7% | 2.9% |
| 2015 | 283,173 | 0% | 14.9% | 3.6% |
| 2016 | 323,495 | 27% | 20.8% (biased) | 4.4% |
| 2017 | 320,419 | 58% | 23.1% (biased) | 4.1% |

### How the target is reconstructed
The public data has no monthly payment history, only the current status and
cumulative amounts. The default month is reconstructed from the number of
instalments paid:

```
months_paid   = floor((total_rec_prncp + total_rec_int) / installment)
default_month = months_paid + 1 + 3     # first missed instalment + 90 days
target        = 1 if the status is a default status and default_month <= 12
```

Check on matured 2010–2014 loans: the flag agrees with a second estimate
from the last payment date for **96.3%** of defaulted loans. A loan enters the
sample if `issue_d + 12 months + 3 months buffer` is not later than the snapshot
(March 2019). The columns that build the target are listed in `TARGET_ONLY_COLS`
and never become features: `assert_no_leakage` checks this before training.

The current pipeline leaves unknown statuses, invalid payment inputs for default timing, and
`Late (31-120 days)` unresolved. Those rows are counted in the audit and excluded from model splits.
The original experiment tables use the earlier target definition. Run
`python -m scripts.target_sensitivity` after notebook 01 for monthly coverage and a comparison of
three late-status policies. See the [target sensitivity results](reports/validation_report.md#510-unresolved-labels-and-late-status).

### Target limitations
- The target is **reconstructed**, not observed: delinquencies that were later cured
  are invisible, and partial prepayment before default pushes the default month later.
  Both slightly lower the default rate.
- Debt settlements (up to 2.5% of 2016 loans) make the payment schedule irregular;
  Part 2 includes a sensitivity test without them.
- Joint applications (7.5% of 2017 loans) are excluded: their fields only exist from late 2015.

### Success criteria
- OOT Gini of the logistic regression **above the benchmark**: Lending Club's own sub-grade on the same OOT loans (Gini ≈ 0.40); boosting must add enough uplift to justify the loss of interpretability
- Gini drop train → OOT ≤ 5 pp (≤ 10% relative)
- Score PSI train → OOT < 0.1 (stable); 0.1–0.25 acceptable with justification
- WoE signs and monotonicity in the logistic regression agree with business logic

## Data

Source: Kaggle, *Lending Club* dataset (wordsforthewise), file `accepted_2007_to_2018Q4.csv`
(2.26 million loans, 151 columns). Place it in `data/raw/`. Data is never committed to git.

**Important — leakage:** only features known at origination are used
(no `total_pymnt`, `recoveries`, `last_pymnt_d`, `out_prncp`, `last_fico_range_*`, etc.).

### How far the results transfer
Lending Club was a US marketplace (P2P) lender: investors funded the loans, and the data covers only
loans it approved, mostly from 2013–2017, with no recession. A bank scoring its own applicants would
have more: full credit bureau files rather than the fields Lending Club published, its own customer data
(account turnover, salary inflows, product history), and rejected applications. A model built on that
data would likely rank better, and the comparison with the lender's grade would not exist.

US model-risk guidance, the EU AI Act and CRR are used here as a **structure for validation**, not as a
claim of compliance. Moving to an EU bank would also change the inputs and the target: no FICO but local
bureau scores, and the EBA definition of default with materiality thresholds instead of a 90-day proxy
reconstructed from cumulative payments. What transfers is the method: target design, time-based split,
leakage control, out-of-time validation and findings. Coefficients, cut-offs, the PD level and the
benchmark result do not.

## Plan

| # | Stage | Notebook |
|---|------|---------|
| 1 | Loading, target definition, origination-time feature selection, EDA | `01_data_eda.ipynb` |
| 2 | Time-based split (`issue_d`): train / test / OOT | `02_split.ipynb` |
| 3 | Binning, WoE, IV, feature selection, correlations / VIF | `03_features.ipynb` |
| 4 | Models: LogReg (WoE), LightGBM, CatBoost, hyperparameter tuning | `04_modeling.ipynb` |
| 5 | Validation and comparison | `05_validation.ipynb` |
| 6 | PD recalibration | `06_remediation.ipynb` |
| 7 | Business impact | `07_business_impact.ipynb` |
| 8 | Final report | `reports/validation_report.md` |

### Split
- **OOT**: loans issued in 2017 (~296k individual), the latest year with 12 months observed
- **The training window is chosen by experiment**, not fixed in advance. Some bureau
  fields only appear in Q2–Q4 2012 and 14 more in Q1 2016, so a long window gives more
  history and a short one more features. Candidates: H1 2016; 2015 – H1 2016;
  2013 – H1 2016, each with and without the 2016 fields. Windows are compared on a
  separate slice (H2 2016), not on OOT, so that OOT stays an honest test.
- **Result:** the longest window with all fields wins (validation Gini 0.402 against
  0.377–0.399), consistently in every month; Gini grows with window length. Its 42-month
  length is shifted to end in December 2016:

| Sample | Issued | Loans | Default rate |
|---|---|---|---|
| Train | 2013-07 … 2016-12 | 658,463 | 3.70% |
| Test (random 20%) | 2013-07 … 2016-12 | 164,616 | 3.70% |
| OOT | 2017-01 … 2017-12 | 296,484 | 4.04% |
- Loans from 2007–2009 are not used: there are few of them, and they were issued during the crisis

### Feature selection (scorecard)
Optimal binning on train (≥ 5% of loans per bin, monotonic risk trend, missing as its own
bin), then a documented funnel: IV < 0.02 → PSI / risk-order stability → correlation > 0.7 →
VIF > 5. **25 of 78 features** are kept; the decision and reason for every candidate are in
`reports/tables/03_feature_selection.csv`. The 14 bureau fields that only exist from 2016 are
binned on 2016 loans and get a neutral WoE for older loans, so that "missing" does not encode
the issue period.

### Models (test sample, before OOT)
| Model | Gini test |
|---|---|
| Scorecard: logistic regression on WoE, 21 features | 0.356 |
| LightGBM / LightGBM monotone | 0.443 / 0.443 |
| CatBoost / CatBoost monotone | 0.438 / 0.438 |
| Benchmark: Lending Club sub-grade | 0.417 |

Boosting beats the lender's own grade; the scorecard does not, because the grade uses
information that is not in the public data. Monotone constraints cost no accuracy. Every
model still **adds** information to the grade: combined with it, LightGBM lifts Gini from
0.417 to 0.472 and the scorecard to 0.435. The final verdict is given on OOT (2017) in Part 2.

### Part 2: validation on OOT 2017
| Model | Gini OOT | vs benchmark | Observed / predicted PD | Verdict |
|---|---|---|---|---|
| Scorecard | 0.340 | −0.071 | 1.19 | **Not approved** as primary score |
| **LightGBM, partly monotone** | **0.430** | **+0.019** | 1.05 | **Conditional champion**, ranking only |
| CatBoost, partly monotone | 0.426 | +0.015 | 0.99 | Conditional challenger |
| Benchmark: sub-grade | 0.411 | — | — | — |

Ranking holds on new borrowers (Gini drop test → OOT ≤ 1.8 pp, score PSI ≤ 0.03), but PD
is under-predicted (issue-year default rates: 3.6% in 2015, 4.4% in 2016, 4.1% in 2017). This fits
models fitted mostly on lower-risk years. The cause remains unproven, and absolute PD use requires further calibration evidence.
13 findings (2 High, 8 Medium, 3 Low) with evidence and recommendations are in
`reports/tables/05_findings.csv`, together with a monitoring plan in notebook 05.

**Remediation (notebook 06).** Recalibration fitted on the 2016 test cohort only, re-tested on
OOT: scorecard observed / predicted 1.19 → 1.01, LightGBM monotone 1.05 → 1.04 (Gini unchanged).
F2 remediated and held on early 2018. F1 (scorecard below benchmark), F3 and F4 stay open: the
LightGBM level did not hold on 2018 (see below). The recalibration method was picked after seeing OOT.

**What we learned after the OOT verdict.** Nine later checks did not change the verdict but narrowed
it. Seven were pre-registered (2018 confirmation, two ablations of the 2016 fields, 2016-only training,
early repayment, model v2, ZIP3 fairness proxy); money and reason codes were exploratory.
- **The ranking lead is real but thin.** On 2017 LightGBM beats the grade by +0.019 Gini (95% CI +0.011
  to +0.028). On early 2018 (42,162 loans) it scored 0.450 against 0.423, with a lower bound of +0.0008. Model v2 features added at most 0.002.
- **The PD level is not solved.** Boosting's better calibration is a period signal: without the 2016
  fields it falls to the scorecard's 1.19, and one "fields available" flag restores 97%. Recalibration
  did not help it on 2018 (0.94), and training on 2016 loans only lost 0.023 Gini without fixing it.
- **PD covers loans that exit early.** 13.75% of loans are fully repaid within a year. Ranking barely
  changes, but on the other loans observed / predicted is 1.17.
- **Fairness proxy by ZIP3 and census data.** Approval ratios by inferred race and ethnicity are 0.99 or
  above, with no added disparity over the grade, but an area proxy is a weak test. PD understates risk
  more where the minority share is higher: observed / predicted 0.96 to 1.14 across quintiles.
- **Money and reason codes (exploratory).** At 80% approval a 2015 refit earned $224m against $206m
  for the grade before costs, but rates came from the grade and approving everyone earned most ($237m).
  Reason codes are an unreviewed prototype.

Bottom line: use the champion to rank applicants alongside the grade, not as a PD. Details: section 5.8
of the [validation report](reports/validation_report.md) and `docs/`.

### Validation metrics
- **Discrimination:** Gini, KS (train / test / OOT), Gini drop
- **Stability:** PSI of the score and features, Gini by quarter
- **Calibration:** predicted vs observed DR by bucket, binomial test, Hosmer–Lemeshow
- **Interpretability:** coefficients and WoE monotonicity (LogReg), SHAP (boosting)

## Structure

```
data/
  raw/          # source data (not in git)
  interim/      # intermediate (parquet)
  processed/    # final samples
notebooks/      # one notebook per stage
src/            # reusable code: target, split, binning, metrics, scorecard
tests/          # unit tests (pytest)
models/         # saved models
reports/        # report and figures
```

## Environment

```bash
conda env create -f environment.yml
conda activate ml
```

Reproduce the notebooks and their standard checks with `python -m scripts.run_notebooks`.
The command retrains the models and needs the raw CSV from `data/raw/` or a CSV supplied via
`--raw`. Each run gets a new ignored directory under `runs/` with executed notebook copies,
models, figures and tables. The raw CSV is referenced from its original location.

The standalone as-of, paired maturity, target sensitivity, model v2 and reason-code checks
also create new run directories. Their optional `--output` or `--output-dir` flags export
copies to unused paths. Run `python -m scripts.model_v2_experiment` or
`python -m scripts.reason_code_check` after notebooks 02 and 04. Use `--input` and
`--models-dir` to reuse samples and models from a specific notebook run.
Each `manifest.json` records status, commit, dirty working-tree flag, input SHA-256, target
version, parameters and sample sizes. For existing processed Parquet without target metadata,
the input target version is recorded as unknown.
The original champion metrics were produced before LightGBM category fitting was restricted to model-fit rows.
Current LightGBM experiments fit category levels on each fit cohort. Reason-code scoring for a
saved model uses the levels stored in its booster. Published experiment tables retain the historical runs.
Run the pipeline to measure the effect on the reported OOT results.
Run the [2017 deployment-date backtest](reports/validation_report.md#59-deployment-date-backtest) after notebook 02
with `python -m scripts.as_of_backtest`.
It also writes quarterly [calibration metrics](reports/tables/as_of_calibration_2017.csv),
[risk group results](reports/tables/as_of_calibration_buckets_2017.csv), and a
[calibration plot](reports/figures/as_of_calibration_2017.png) for raw PD, intercept shift, and Platt recalibration.

Run the [paired maturity comparison](reports/validation_report.md#511-paired-maturity-comparison)
with `python -m scripts.paired_maturity_backtest` after notebook 02.

Run the [quarterly sub-grade uplift check](reports/validation_report.md#512-incremental-ranking-value-of-lightgbm)
with `python -m scripts.grade_uplift_backtest` after notebook 02.
The run also writes `grade_uplift_approvals_2017.csv` with default rates and paired
95% intervals versus sub-grade at equal approval rates of 50%, 70%, and 90%.
`grade_uplift_cutoff_ties_2017.csv` shows how ties at the approval cutoff affect those rates.
`grade_uplift_fixed_thresholds_2017.csv` shows the approval share and default rate when
each cutoff is fixed before scoring the next cohort.
With the interim snapshot from notebook 01 and the labelled samples from notebook 02,
run `python -m scripts.grade_uplift_backtest --early-2018` to repeat the comparison on
[January–February 2018 loans](reports/validation_report.md#januaryfebruary-2018-follow-up).

The tests also run on GitHub Actions.

## Tests

Unit tests on small synthetic examples (no data download needed) cover the target
reconstruction, metrics (Gini, KS, PSI, IV, calibration tests), leakage control, the
time split, the points scaling and the PD recalibration. `tests/test_scoring.py` also checks the
saved models against notebook 04 when the models and processed data exist locally; elsewhere it is
skipped:

```bash
python -m pytest
```

## License

Code and documentation: [MIT](LICENSE). The Lending Club data is not part of this repository and is
not covered by this license; it is subject to its source's terms.
