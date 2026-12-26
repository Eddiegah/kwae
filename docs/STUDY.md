# Two questions about a health survey

The table is the CDC's Behavioral Risk Factor Surveillance System: 15 answers per person, and whether a doctor has told
them they have diabetes. All numbers here are from [`study.json`](../benchmarks/results/study.json), made by
`python benchmarks/study.py`.

## 1. What if people skip questions?

Trained on 1,266,154 people of 2017, 2019 and 2021, tested on 418,492 people of 2023. In the test, answers were blanked
at random. Three ways to deal with that:

* **Trained as it is.** The survey has 3.3% missing answers of its own, and the engine learns from them which way to
  send a missing value.
* **Gaps filled in.** Every missing answer becomes the median, in training and in the test. This is common practice.
* **Trained with gaps.** Before training, every person had a random share of their answers blanked, up to 80%.

**The average risk each model predicts.** Of these people, 14.3% really have diabetes.

| Answers skipped | Trained with gaps | Trained as it is | Gaps filled in |
|---:|---:|---:|---:|
| 0% | 14.3% | 14.0% | 14.1% |
| 10% | 14.2% | 14.1% | 13.0% |
| 20% | 14.1% | 14.2% | 11.8% |
| 40% | 14.0% | 13.8% | 9.4% |
| 60% | 13.9% | 12.9% | 7.1% |
| 80% | 13.9% | 11.5% | 5.1% |

**How well each model ranks people** (AUC, higher is better).

| Answers skipped | Trained with gaps | Trained as it is | Gaps filled in |
|---:|---:|---:|---:|
| 0% | 0.8281 | 0.8290 | 0.8284 |
| 10% | 0.8214 | 0.8176 | 0.8172 |
| 20% | 0.8135 | 0.8055 | 0.8047 |
| 40% | 0.7924 | 0.7761 | 0.7736 |
| 60% | 0.7596 | 0.7363 | 0.7328 |
| 80% | 0.7002 | 0.6737 | 0.6692 |

Every number is the mean of three random blankings. They differ by less than 0.006 AUC at 80%, and less below that.

**What this says**

* **Filling gaps makes the model say everyone is healthier than they are.** The typical answer is a healthy one. With
  40% of answers skipped it finds a risk of 9.4% instead of 14.3%.
* **The usual score does not warn you.** Its AUC is nearly that of the model trained as it is.
* **Practising on gaps works.** It keeps the average risk nearly right and ranks better, and costs less than
  0.001 AUC when nothing is skipped.

### When one question is missing for everybody

| Question | Weight in the explanations | AUC lost, trained as it is | AUC lost, trained with gaps |
|---|---:|---:|---:|
| High blood pressure | 0.559 | 0.0094 | 0.0093 |
| Age group | 0.551 | 0.0177 | 0.0164 |
| General health | 0.523 | 0.0191 | 0.0130 |
| BMI | 0.337 | 0.0119 | 0.0114 |
| High cholesterol | 0.304 | 0.0092 | 0.0066 |
| Education | 0.089 | 0.0018 | 0.0012 |
| Sex | 0.078 | 0.0115 | 0.0011 |
| Difficulty walking | 0.075 | 0.0011 | 0.0007 |
| Heavy drinking | 0.073 | 0.0022 | 0.0017 |
| Heart disease | 0.072 | 0.0016 | 0.0012 |
| Physical activity | 0.052 | 0.0008 | 0.0008 |
| Days of poor mental health | 0.032 | 0.0003 | 0.0003 |
| Smoker | 0.032 | 0.0004 | 0.0004 |
| Stroke | 0.027 | 0.0005 | 0.0004 |
| Days of poor physical health | 0.026 | 0.0006 | 0.0001 |

The weight is the average size of the move that question causes, in log-odds, over 20,000 people.

**Look at sex.** It has a small weight, but losing it costs the first model as much as losing BMI. Almost nobody
skips this question (273 of 1.7 million people in all years), so the model had almost nothing to learn from. Trained
with gaps, the loss is ten times smaller. A model can only handle the kind of gaps it has seen.

## 2. What if the model gets old?

One model was trained on 2017 only. In every later year it meets a model trained on that same year. Both are tested on
the same fifth of the people, which neither has seen.

| Year | AUC, model of 2017 | AUC, model of that year | Risk predicted, model of 2017 | Risk predicted, model of that year | Who really has diabetes |
|---:|---:|---:|---:|---:|---:|
| 2017 | 0.8397 | 0.8397 | 13.8% | 13.8% | 13.9% |
| 2019 | 0.8339 | 0.8339 | 13.8% | 14.1% | 14.1% |
| 2021 | 0.8334 | 0.8351 | 13.0% | 13.6% | 13.7% |
| 2023 | 0.8233 | 0.8249 | 13.8% | 14.4% | 14.3% |

**What this says:** the score falls from 0.840 to 0.823 in six years, but a new model falls almost as far. So
most of the fall is not the age of the model: diabetes got harder to predict from these answers. The old model did age a
little. It is up to 0.002 AUC behind, and its average risk is up to 0.7 points too low.

## 3. What an explanation looks like

An invented person, so that nobody's real answers are shown: a woman of 65 to 69 with a BMI of 34, high blood pressure,
high cholesterol and fair general health.

| Answer | Moves the score by |
|---|---:|
| *Average of everybody* | -1.86 |
| General health: fair | +0.63 |
| High blood pressure: yes | +0.53 |
| BMI: 34 | +0.36 |
| High cholesterol: yes | +0.28 |
| Age group: 65 to 69 | +0.28 |
| The other ten answers together | +0.04 |
| **Score** | **0.27**, a probability of 57% |

Scores are log-odds, which is why they can be added up. An explanation says what the *model* used. It does not say what
causes diabetes.

## What these numbers do not say

* Answers were blanked at random. Real people skip questions for a reason, and that reason may say something about them.
* The median is only one way to fill gaps. Better ways exist and were not tried.
* The survey's own weights, which make it stand for the whole country, were not used.
* Nothing here is medical advice or a tool for diagnosis.
