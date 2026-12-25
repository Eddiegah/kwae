# Benchmarks

kwae against XGBoost 3.2.0 and LightGBM 4.7.0, on 25 December 2026. Every single run is in
[`benchmarks/results/race.json`](../benchmarks/results/race.json).

## What came out

* **Accuracy: a tie.** The largest gap is 0.0012 AUC, on covertype, in favour of kwae. On Higgs both others are 0.0003
  ahead. Small gaps like these can be luck: see "One score is not a comparison" in [`DECISIONS.md`](DECISIONS.md).
* **Training against XGBoost:** kwae was faster in every round, by 1.4 to 2.1 times (middle of three rounds).
* **Training against LightGBM:** kwae was faster in every round of seven of the eight races, by 1.1 to 1.4 times.
  **LightGBM won covertype on one thread**, 3.80 s against 4.42 s.
* **Prediction:** about as fast as XGBoost, slower on airlines with one thread (4.5 s against 3.6 s). About three times
  as fast as LightGBM.
* **Memory:** less than XGBoost everywhere. LightGBM needs less than kwae on covertype, and slightly less on airlines
  with 8 threads.

## All results

| Data | Threads | Engine | Training (s) | Fastest to slowest | Prediction (s) | Extra memory (MB) | Score |
|---|---:|---|---:|---:|---:|---:|---:|
| airlines | 8 | kwae | 24.43 | 23.70 to 26.46 | 1.331 | 489 | RMSE 28.7590 |
| airlines | 8 | xgboost | 42.03 | 41.93 to 46.58 | 1.299 | 546 | RMSE 28.7581 |
| airlines | 8 | lightgbm | 29.84 | 28.59 to 30.68 | 4.237 | 479 | RMSE 28.7617 |
| airlines | 1 | kwae | 43.37 | 42.51 to 44.08 | 4.500 | 322 | RMSE 28.7590 |
| airlines | 1 | xgboost | 60.74 | 59.95 to 67.79 | 3.568 | 545 | RMSE 28.7581 |
| airlines | 1 | lightgbm | 52.91 | 47.90 to 63.04 | 15.782 | 478 | RMSE 28.7617 |
| brfss | 8 | kwae | 6.68 | 5.58 to 6.76 | 0.443 | 77 | AUC 0.8290 |
| brfss | 8 | xgboost | 13.87 | 12.34 to 13.88 | 0.676 | 154 | AUC 0.8290 |
| brfss | 8 | lightgbm | 8.72 | 6.94 to 8.96 | 1.185 | 107 | AUC 0.8290 |
| brfss | 1 | kwae | 12.79 | 11.61 to 12.93 | 1.711 | 76 | AUC 0.8290 |
| brfss | 1 | xgboost | 21.57 | 19.93 to 22.43 | 2.175 | 154 | AUC 0.8290 |
| brfss | 1 | lightgbm | 15.52 | 15.33 to 17.62 | 4.604 | 105 | AUC 0.8290 |
| covertype | 8 | kwae | 2.10 | 1.91 to 2.14 | 0.091 | 47 | AUC 0.9162 |
| covertype | 8 | xgboost | 4.49 | 4.35 to 5.30 | 0.091 | 78 | AUC 0.9150 |
| covertype | 8 | lightgbm | 2.29 | 2.20 to 2.78 | 0.285 | 36 | AUC 0.9160 |
| covertype | 1 | kwae | 4.42 | 4.36 to 4.46 | 0.301 | 45 | AUC 0.9162 |
| covertype | 1 | xgboost | 8.59 | 8.46 to 9.04 | 0.232 | 78 | AUC 0.9150 |
| covertype | 1 | lightgbm | 3.80 | 3.54 to 4.14 | 0.895 | 36 | AUC 0.9160 |
| higgs | 8 | kwae | 5.67 | 5.23 to 6.11 | 0.149 | 80 | AUC 0.8120 |
| higgs | 8 | xgboost | 8.89 | 8.28 to 9.51 | 0.143 | 92 | AUC 0.8123 |
| higgs | 8 | lightgbm | 7.84 | 7.48 to 10.37 | 0.452 | 86 | AUC 0.8123 |
| higgs | 1 | kwae | 10.68 | 10.37 to 13.27 | 0.471 | 71 | AUC 0.8120 |
| higgs | 1 | xgboost | 16.16 | 15.92 to 16.59 | 0.377 | 90 | AUC 0.8123 |
| higgs | 1 | lightgbm | 13.19 | 12.87 to 15.97 | 1.659 | 86 | AUC 0.8123 |

Training and prediction are the middle of three rounds. Extra memory is the highest point while training, minus what
was in use just before. Higher AUC is better, lower RMSE is better.

## The tables

| Data | Question | Rows to train on | Rows to test on | Features |
|---|---|---:|---:|---:|
| brfss | Who has diabetes? CDC survey, trained on 2017 to 2021, tested on 2023, 3.3% missing | 1,266,154 | 418,492 | 15 |
| covertype | Is it the most common kind of tree that grows here? | 464,689 | 116,323 | 54 |
| higgs | A Higgs boson or not? | 800,059 | 199,941 | 28 |
| airlines | How many minutes late will a flight leave? | 7,999,801 | 2,000,199 | 9 |

`python benchmarks/datasets.py` downloads the last three from OpenML and checks their fingerprints. Airlines, airports
and other names are given to all engines as plain numbers.

## How it was measured

* 100 trees, depth 6, learning rate 0.1, lambda 1, smallest child weight 1, 255 bins of values.
* The clock runs from a float32 table in memory to a finished model, so it includes sorting values into bins.
* Every run is its own process, after a small warm-up. The engines take turns, and another one begins every round.
* A laptop with an Intel Core i7-8665U (4 cores, 8 threads, 15.8 GB), Windows 11, on mains power.

## What these numbers do not say

* **It was not a quiet machine.** Other programs were open. The slowest round took up to 39% longer than the fastest
  (LightGBM on Higgs). LightGBM on airlines with one thread took 63.0, 52.9 and 47.9 s, so how far kwae is ahead there
  is uncertain. That it is ahead is not: its own slowest round took 44.1 s.
* **LightGBM was not run its own way.** It normally grows the most useful leaf first, which often gives better accuracy
  for the same number of leaves. Here it had to grow the same full trees as the others, so that the same work is timed.
* **One laptop, one kind of processor.** Nothing here says how kwae does on a server with many cores, on a graphics
  card, or with tables that do not fit in memory. The other two can do all of that.
* **Few features.** 9 to 54 of them. Tables with thousands of features were not tried.

## What the race changed

A quick round before the real one showed two weak spots, and both were fixed without changing a tree. On covertype
LightGBM was twice as fast, because it stores flags that exclude each other in one column; kwae now does so too. On
airlines kwae needed the most memory of the three, because sorting kept three copies of every column.
