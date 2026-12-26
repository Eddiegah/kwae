# Report

Edmund Eric Gah, December 2026

## The question

XGBoost and LightGBM win on tables of data, and many people use them without knowing what happens inside. I wanted to
know if I could write the method from the original paper, get the same answers, and come close to their speed. My target
was to be at most twice as slow as XGBoost.

## The method

Gradient boosting starts with one guess for everybody and adds small trees. Every tree looks at how wrong the current
guesses are (the slope g of the loss) and how fast that changes (h), and puts rows that need the same correction
together. For a group with sums G and H, the best correction is -G / (H + lambda), and G² / (H + lambda) says how much
it helps. A tree asks the questions that raise the sum of these scores the most.

To find those questions quickly, every feature is first sorted into at most 255 bins. For each node the engine adds up g
and h per bin, and then only has to try the borders between bins.

## What I built

1. **A readable engine** in Python, which follows the paper equation by equation.
2. **A fast engine** in C++20 with its own threads. It grows exactly the same trees.
3. **Explanations**, which split every prediction fairly between the features.
4. **Tests** with judges that do not share my mistakes: exact fractions, every possible split, the definition of a
   Shapley value, and XGBoost itself.
5. **A race** on four real tables, and **a study** of missing answers in a health survey.

One decision shaped everything: g and h are rounded to whole numbers before they are added. Whole numbers can be added
in any order, by any number of threads, and subtracted without error. So "the fast engine is right" became something a
test can prove with an equals sign.

## The results

* **Accuracy:** a tie with both. The largest gap in four tables is 0.0012 AUC.
* **Training speed:** 1.4 to 2.1 times as fast as XGBoost, and 1.1 to 1.4 times as fast as LightGBM in seven of eight
  races. LightGBM won the eighth. All on one laptop with four cores ([`BENCHMARKS.md`](BENCHMARKS.md)).
* **Missing answers:** filling gaps with the median made the model find a risk of 9.4% where the truth was 14.3%, with
  almost no change in the usual score. Training with blanked answers prevented it ([`STUDY.md`](STUDY.md)).

## What I learned

* **XGBoost is not its paper.** It leaves out a factor 1/2, so its `gamma` means something else. And its older `exact`
  method prunes after growing, while `hist` stops at once. I only saw this because my trees had to be equal to theirs.
* **My first idea of a cause was often wrong.** XGBoost once scored 0.003 higher, and it was luck. My explanations once
  differed from XGBoost's, and my first theory did not explain it. Only an experiment that could have proved me wrong
  settled it: letting both explain the same trees.
* **Losing a race was useful.** LightGBM was twice as fast on one table. Finding out why gave the engine its best
  improvement.
* **Memory is slower than arithmetic.** Most of the speed came from touching memory less, or in a better order, and
  hardly any from doing fewer sums.
* **Tests need testing.** I planted bugs on purpose, and some were missed at first. Each one showed me a test I had not
  thought of.

## Limits

One laptop, one kind of processor, tables with 9 to 54 features. No classes beyond yes and no, no early stopping, no
sampling, no graphics card. The race held LightGBM to the same tree shape as the others, which is not how it is normally
used. The study blanked answers at random, and real people do not skip questions at random.
