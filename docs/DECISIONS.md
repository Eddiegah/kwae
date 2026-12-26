# Decisions

Each one with its reason, and where it differs from the paper or from XGBoost.

**Whole numbers instead of floats in the histograms.** g and h are rounded to whole multiples of a power of two
(about 30 bits) before they are added. Sums of floats depend on the order of adding; these do not. Any number of
threads must then give exactly the same trees, which can be tested.

**A last cut at infinity.** "Is there a value at all?" can be the best question to ask. The first version could only
ask it when an ordinary cut happened to lie in the right place. A test that tries every possible split found this.

**Gain without the factor 1/2.** Equation 7 of the paper has it and XGBoost does not. The setting has XGBoost's name,
so it has XGBoost's meaning: `gamma` here is twice the gamma of the paper.

**gamma stops a split at once.** XGBoost's `hist` method does the same. Its `exact` method grows the whole tree and
prunes it afterwards, so it can keep a weak split that leads to a good one. A test shows this.

**Cuts lie halfway between two values of the training table.** XGBoost's `hist` puts them on the higher value, its
`exact` halfway between the values left in that branch. Training rows go the same way in all three. A new row that
falls inside such a gap may not: in the breast cancer data, one test patient of 143 gets a probability that differs
by 0.49 for this reason, while the two models score almost the same (AUC 0.997 and 0.995).

**Ties go to the first split found.** Rows with the same yes/no target and the same past have the same g and h, so
two different splits can be exactly equally good. Then XGBoost may choose the other one: 1 of 20 models in the tests.

**An exp of our own.** Every library's exp differs in the last digit. This one uses only + - * / and rounding, so that
Python and C++ can agree to the last bit. It is within 2 units in the last place of the true value.

**Only the smaller half of a split is counted.** The histogram of the other half is the parent minus the counted one.
With whole numbers that is exact, so the shortcut cannot change a tree. With floats it leaves rounding errors.

**The bins are stored twice**, row by row for counting and column by column for sending rows left and right. That is
two bytes per value instead of one, and it more than halved the time spent moving rows.

**Bins come from all rows**, not from a sample as in LightGBM or a sketch as in XGBoost. Sorting by digits (radix)
makes that affordable.

**One score is not a comparison.** In the first race, on made-up data, XGBoost scored 0.8363 and this engine 0.8336.
The cause was chance: that table held a product of two features, which a tree can only find by a lucky first cut, so
tiny changes to the bins move the score a lot. Over 24 models each, with slightly different numbers of bins, the
average difference was -0.0003, give or take 0.001. Without the product it was 0.0000.

**Flags that exclude each other share a column** when rows are counted, as in LightGBM, but only if they never overlap,
not even once. Their most common bin is not stored: it is the whole node minus the other bins, which is exact with
whole numbers. On covertype, 44 of 54 features are such flags, and counting became more than five times as fast.

**Explanations are Shapley values, weighted by cover**, as in XGBoost. An unknown feature sends a row both ways, in
proportion to the sum of h on each side. On the same trees the two agree. On each engine's own trees they can differ a
little when values are missing, even for a complete row: an explanation also looks into branches the row never entered,
and there a cut may lie elsewhere in a gap between two values, or a missing value go the other way, without any training
row that could tell which is right.

**A model file holds numbers and no code.** Python's usual way to save an object, pickle, can run code when it is
opened. The file is a NumPy archive with pickle turned off. Because the C++ engine follows links without checking them,
every link is checked when the file is opened. Without one of these checks, a damaged file crashes the program: the test
that plants bugs shows it.
