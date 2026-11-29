# Patient No-Show Model: Who Should Get a Reminder Call?

**Question:** About 1 in 5 clinic appointments is a no-show. If staff can make reminder calls, which patients should they call to save the most money?

**Answer:** Booking lead time drives no-shows. If the clinic can call everyone booked ahead, a simple rule (skip same-day bookings, call everyone else) nets within 2% of the model. When staff time is limited, the model earns its value: with 100 calls a day, calling the model's highest-risk patients **doubles the net savings** compared with picking booked-ahead patients at random.

*Built by a Certified Pharmacy Technician with 10+ years in oncology, 340B hospital and FQHC pharmacy. Data: public Kaggle dataset (Brazil, 2016); cost figures are stated assumptions.*

## Key findings

| | Logistic regression | Gradient boosting |
|---|---|---|
| Test ROC AUC | 0.726 | **0.733** |
| Test PR AUC (baseline 0.185) | 0.336 | **0.344** |
| Best threshold / net savings (8 test days) | 0.10 / $231,247 | 0.10 / **$232,695** |

1. **Lead time is the story.** Same-day appointments have a 4.6% no-show rate; appointments booked 31–60 days ahead have 34.2%. In the model, shuffling lead time drops ROC AUC by 0.200, about 6x more than the next feature (age).
2. **The SMS paradox.** Patients who got an SMS reminder looked *more* likely to miss (27.6% vs. 16.7%), because SMS only went to appointments booked days ahead. Compared at the same lead time, SMS patients missed **3–8 points less** in every group. Lead time was a confounder.
3. **History matters.** Patients with 2+ earlier no-shows miss 32.1% of the time vs. 19.2% for those with none (counted from earlier appointments only, so there's no leakage).
4. **Dollars, not accuracy, pick the threshold.** Calling every patient at 10%+ predicted risk nets **$232,695** over the 8 test days (23,767 calls reaching 6,204 would-be no-shows), vs. $214,584 for calling everyone. A standard 0.50 cutoff would net only about $21,000.
5. **Simple rule vs. model.** "Call everyone booked ahead" nets $227,339, within 2% of the model, because same-day patients fall below the 6.1% break-even risk.
6. **When staff time is limited, the model wins.** At 100 calls a day, the model's picks are would-be no-shows **46.8%** of the time vs. 26.2% at random, netting **$15,926 vs. $7,878**. At 1,000 calls a day it still nets 1.4x more.
7. **The decision holds up.** Across 9 combinations of call cost ($1.50–$6) and call effect (10–40%), the plan barely changes in 7. In the worst case (10% effect, $6 a call), the rule loses about $19,900 while the model's top 5,553 patients still net $6,294.

![No-show rate by lead time](reports/figures/01_no_show_by_lead_time.png)
![Calibration](reports/figures/02_calibration.png)
![Net savings by threshold](reports/figures/03_net_savings_by_threshold.png)

## Recommendation
Rank tomorrow's appointments by model risk and call from the top down, for as many calls as staff can make. Before scaling up, run a small randomized pilot to measure how many no-shows a call actually prevents, since that assumption drives the dollars most.

## Approach
1. **EDA** (`notebooks/01_eda.ipynb`): data quality, no-show rates by lead time, age, history and weekday, and the SMS confounding check.
2. **Models** (`notebooks/02_models.ipynb`): time split (train April 29 – May 25, 2016; test May 30 – June 8), patient-grouped 5-fold cross-validation (CV ROC AUC 0.723 vs. 0.737), logistic regression baseline vs. gradient boosting, calibration, permutation importance.
3. **Costs** (`notebooks/03_costs.ipynb`): net dollars at every threshold, sensitivity to assumptions, model vs. a simple rule, and limited call capacity.

## Assumptions
| Assumption | Value | Why |
|---|---|---|
| Cost of a missed slot | $196 | Average cost per no-show, VA clinics ([Kheirkhah et al., 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4714455/)) |
| Cost of a reminder call | $3 | About 5 minutes of staff time; tested at $1.50 and $6 |
| No-shows prevented by a call | 25% | Assumption; tested at 10% and 40% |

A call pays for itself when risk × 25% × $196 > $3, i.e. above about 6.1% risk.

## Validation
- 9 unit tests (`pytest -q`), including a check that patient history never includes the appointment being predicted, and a hand-calculated cost example.
- Key EDA numbers and the cost math match an independent Excel calculation.
- Only facts known at booking time are used as features; the test weeks come after the training weeks, and no patient appears in both training and validation folds.

## Limitations
- Data is from Brazil in 2016 and covers six weeks, so patient history is short.
- Probabilities run slightly high at the top because the test weeks had fewer no-shows (18.5%) than the training weeks (21.0%).
- Cost figures are assumptions from a different health system (US VA), not this clinic's numbers.
- The SMS finding is observational, not a randomized test.
- The 25% call effect is assumed; a real rollout should measure it with a randomized pilot.

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```
Download `KaggleV2-May-2016.csv` from [Kaggle](https://www.kaggle.com/datasets/joniarroba/noshowappointments) into `data/`, then run the three notebooks in order (notebook 03 reads the predictions notebook 02 saves).