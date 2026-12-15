# Evaluation Metrics: Quick Reference

A reference for the metrics used in this project: what each one means, what it's for, what it shows, and a worked example.

---

## 1. Regression vs classification

| | **Regression** (this project) | **Classification** |
|---|---|---|
| Predicts | A **number** ("142 pickups") | A **category** ("busy" / "not busy") |
| A prediction is | **Close or far** | **Right or wrong** |
| Metrics | MAE, RMSE, WAPE, Bias, Skill (also MAPE, R², MASE) | Accuracy, Precision, Recall, F1 (from TP/FP/FN/TN) |

We predict the **number of pickups**, so we use **regression metrics**. F1 and TP/FP don't apply.

---

## 2. Example data (used in every section below)

5 zone-hours, actual pickups, and two models' predictions:

| Zone-hour | Actual | Model A | Model B |
|---|---|---|---|
| Midtown 8am | 100 | 90 | 95 |
| JFK 8am | 200 | 210 | **150** |
| Upper East Side 8am | 50 | 55 | 50 |
| Bronx zone 8am | 2 | 1 | 2 |
| Quiet zone 8am | 0 | 1 | 0 |
| **Total actual** | **352** | | |

- **Model A:** a little off almost everywhere
- **Model B:** perfect on 3 rows, but **misses JFK by 50**

Errors (error = predicted − actual):

| Zone-hour | A error | \|A error\| | A error² | B error | \|B error\| | B error² |
|---|---|---|---|---|---|---|
| Midtown | −10 | 10 | 100 | −5 | 5 | 25 |
| JFK | +10 | 10 | 100 | −50 | 50 | 2,500 |
| UES | +5 | 5 | 25 | 0 | 0 | 0 |
| Bronx | −1 | 1 | 1 | 0 | 0 | 0 |
| Quiet | +1 | 1 | 1 | 0 | 0 | 0 |
| **Sum** | **+5** | **27** | **227** | **−55** | **55** | **2,525** |

---

## 3. The metrics

### 3.1 MAE: Mean Absolute Error

**Formula**
```
MAE = (sum of |actual − predicted|) / number of rows
```

**Means:** on average, how many trips each prediction is off by.

**Used for:** a simple, concrete number in the same units as the data (trips). Easy for dispatchers to understand.

**Example**
```
Model A: 27 / 5 = 5.4 trips
Model B: 55 / 5 = 11.0 trips
```
Model A is off by about 5 trips per zone-hour on average; Model B by 11.

**Shows:** typical size of a miss.
**Doesn't show:** whether errors are large relative to the zone's demand (a 5-trip miss is small for JFK, big for a quiet zone), or the direction of errors.

**Good value:** lower is better; 0 = perfect.

---

### 3.2 RMSE: Root Mean Squared Error

**Formula**
```
RMSE = √( (sum of (actual − predicted)²) / number of rows )
```

**Means:** like MAE, but errors are **squared** first, so big misses count much more. A miss of 10 counts 100 times as much as a miss of 1, not 10 times.

**Used for:** detecting **large, costly misses** (e.g. holidays, events). In dispatch, one big miss (a long queue at JFK) is worse than many small ones.

**Example**
```
Model A: √(227 / 5)   = √45.4 = 6.7 trips
Model B: √(2,525 / 5) = √505  = 22.5 trips
```

**Shows:** compare RMSE with MAE:
| | MAE | RMSE | Reading |
|---|---|---|---|
| Model A | 5.4 | 6.7 | Close together → errors are **evenly sized** |
| Model B | 11.0 | 22.5 | RMSE ≈ 2× MAE → **a few large misses** (JFK) |

**Doesn't show:** the direction of errors; it isn't a percentage.

**Good value:** lower is better, and ideally not much larger than MAE.

---

### 3.3 WAPE: Weighted Absolute Percentage Error (MAIN METRIC)

**Formula**
```
WAPE = (sum of |actual − predicted|) / (sum of actual)
```

**Means:** **what percentage of total demand the forecast got wrong.**

**Used for:** one overall accuracy score that anyone can understand, comparable across models, months and zone groups.

**Example**
```
Total actual pickups = 100 + 200 + 50 + 2 + 0 = 352

Model A: 27 / 352 = 7.7%
Model B: 55 / 352 = 15.6%
```
Model A missed 7.7% of demand; Model B missed 15.6%. B gets more rows exactly right, but its one miss is in the **busiest** zone.

**Why it's our main metric**
1. **It's a percentage**, so it can be compared across models and periods.
2. **It works with zeros.** It divides by the *total* (never 0), not by each row's actual value.
3. **Busy zones count more**, matching the business: that's where most taxis are needed.

**Shows:** overall share of demand missed.
**Doesn't show:** direction (→ use Bias) or whether misses are spread evenly (→ use RMSE).

**Good value:** lower is better; 0% = perfect. Judge it **relative to the baselines**, not against a fixed number.

---

### 3.4 Bias

**Formula**
```
Bias = (sum of (predicted − actual)) / (sum of actual)
```
Errors keep their sign (+ or −), so over- and under-predictions **cancel out**.

**Means:** whether the model **leans** toward predicting too many or too few trips.

| Bias | Meaning | Real-world effect |
|---|---|---|
| **Positive** | Over-forecast | Too many taxis sent → idle drivers |
| **Negative** | Under-forecast | Too few taxis → passengers wait |
| **≈ 0** | Balanced | No systematic lean |

**Used for:** catching a model that is **consistently** wrong in one direction, which accuracy metrics hide.

**Example**
```
Model A: +5  / 352 = +1.4%   → balanced (small overs and unders cancel)
Model B: −55 / 352 = −15.6%  → consistently under-predicts
```

**Why you need it alongside WAPE:**
| Model | WAPE | Bias | What's happening |
|---|---|---|---|
| X | 20% | 0% | Errors balanced |
| Y | 20% | −18% | Almost always too low → a shortage of taxis every day |

Same WAPE, very different consequences.

**Good value:** close to 0.

---

### 3.5 Skill vs seasonal naive

**Formula**
```
Skill = 1 − (WAPE of model / WAPE of seasonal naive baseline)
```
Seasonal naive = "predict the same as the same hour last week".

**Means:** what share of the simple baseline's error the model removes.

**Used for:** proving the model is **worth building**. If copying last week is almost as good, the model adds little value.

**Example** (assume seasonal naive WAPE = 20%)
```
Model A: 1 − 7.7 / 20  = 0.62 → removes 62% of the baseline's error
Model B: 1 − 15.6 / 20 = 0.22 → removes 22%
```

| Skill | Meaning |
|---|---|
| > 0 | Better than the baseline |
| 0 | No better than copying last week |
| < 0 | **Worse** than copying last week |

**Good value:** higher is better; must be clearly > 0.

---

### 3.6 Summary for the example

| | MAE | RMSE | WAPE | Bias | Skill |
|---|---|---|---|---|---|
| **Model A** | **5.4** | **6.7** | **7.7%** | **+1.4%** | **0.62** |
| Model B | 11.0 | 22.5 | 15.6% | −15.6% | 0.22 |

**Model A wins**, even though Model B gets more rows exactly right. Each metric explains a different part of why.

---

## 4. Metrics we don't use (and why)

### MAPE: Mean Absolute Percentage Error
```
MAPE = average of ( |actual − predicted| / actual )
```
For Model A:
```
Midtown: 10 / 100 = 10%
JFK:     10 / 200 = 5%
UES:      5 / 50  = 10%
Bronx:    1 / 2   = 50%   ← a 1-trip miss looks huge
Quiet:    1 / 0   = ∞     ← division by zero: the metric breaks
```
**Not used because:** it's **undefined when actual = 0** (common in quiet zones at night), and it lets tiny zones dominate (a 1-trip miss in the Bronx looks 10× worse than a 10-trip miss at JFK).

### R² (coefficient of determination)
Share of the variation in the data that the model explains. Common in statistics, but it doesn't say how big errors are in trips or as a share of demand, and it's less useful for comparing forecasts. Optional to mention.

---

## 5. Cheat sheet

| Metric | Question it answers | Good value | Role in this project |
|---|---|---|---|
| **WAPE** | What share of demand did we miss? | Lower | **Main metric**: used to choose the model |
| MAE | How many trips off, on average? | Lower | Supporting: easy to explain |
| RMSE | Are there big misses? | Lower; close to MAE | Supporting: catches holiday/event failures |
| Bias | Do we lean toward too many or too few? | ≈ 0 | Supporting: checks for a systematic shortage or surplus |
| Skill | How much better than the simple rule? | > 0, higher is better | Proves the model is worth it |

**Rules for using them**
1. **Fix the main metric (WAPE) before seeing any results.** Picking whichever metric makes the model look best afterwards is cherry-picking.
2. **Always compare with the baselines.** "WAPE = 15%" means nothing alone; "15% vs 25% for copying last week" means a lot.
3. **Look at several metrics together.** One metric can hide a problem (Model B above).
4. **Break results down by segment** (borough, service_zone, hour, holidays). An overall score can hide a zone group where the model fails.

---

## 6. Classification metrics (for comparison only)

**Example:** 100 zone-hours. Question: "Will this zone-hour be **busy** (> 100 pickups)?" In reality 20 are busy and 80 aren't.

**Confusion matrix**
| | Actually busy | Actually not busy |
|---|---|---|
| **Predicted busy** | TP = 15 (correct alert) | FP = 10 (false alarm → idle taxis) |
| **Predicted not busy** | FN = 5 (missed → passengers wait) | TN = 70 (correctly ignored) |

| Metric | Formula | Example | Question it answers |
|---|---|---|---|
| Accuracy | (TP + TN) / total | (15 + 70) / 100 = **85%** | How often is it right overall? |
| Precision | TP / (TP + FP) | 15 / 25 = **60%** | When it says "busy", how often is it right? |
| Recall | TP / (TP + FN) | 15 / 20 = **75%** | Of the truly busy hours, how many did it catch? |
| F1 | 2 × P × R / (P + R) | 2 × 0.6 × 0.75 / 1.35 = **0.67** | A balance of precision and recall |

**Accuracy trap:** a model that always says "not busy" gets accuracy = 80% but recall = 0% and F1 = 0. It's useless, but looks fine on accuracy alone.

**Link to regression:** bias plays a similar role to comparing false positives with false negatives. It shows **which kind of mistake** the model makes more often (too many taxis vs too few).

---

## 7. Reference
Hyndman, R.J. & Athanasopoulos, G., *Forecasting: Principles and Practice* (3rd ed.), free online at otexts.com/fpp3. See the chapter on evaluating forecast accuracy (MAE, RMSE, percentage errors and why they fail on zeros, scaled errors such as MASE).
