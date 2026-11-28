# Analysis plan (written before looking at results)

## Business question
A clinic has a limited number of staff hours for reminder phone calls. Which patients should get a call so the clinic loses the fewest appointment slots, after paying for the calls?

## Data
Kaggle "Medical Appointment No Shows" (Brazil, public clinics, April 29 to June 8, 2016): 110,527 appointments, 62,299 patients, 14 columns. Target: `No-show` = "Yes" means the patient missed the appointment.

## Rules I set before modeling
1. **Only facts known at booking time are features.** Lead time, age, conditions, SMS flag, weekday, and the patient's *earlier* appointments. Never the outcome of the appointment being predicted.
2. **Time split.** Train on appointments before May 30, 2016; test on May 30 to June 8. This mimics using the model on next month's schedule.
3. **Patient-grouped cross-validation.** The same patient is never in both training and validation folds.
4. **Baseline first.** Logistic regression is the baseline; gradient boosting must beat it to be worth the complexity.
5. **Pick the threshold by dollars, not accuracy.**

## Cost assumptions (stated, not measured; tested in a sensitivity table)
| Assumption | Value | Source / reasoning |
|---|---|---|
| Cost of a missed slot | $196 | Average cost per no-show, VA clinics, 2008 (Kheirkhah et al., BMC Health Services Research, 2016) |
| Cost of a reminder call | $3 | About 5 minutes of staff time |
| Share of no-shows a call prevents | 25% | Assumption; tested at 10% and 40% |

A call is worth making when: no-show chance × 25% × $196 > $3, i.e. when the chance is above about 6%.

## Metrics
ROC AUC and PR AUC (ranking), Brier score and a calibration chart (are the probabilities honest?), and net dollars saved on the test weeks.