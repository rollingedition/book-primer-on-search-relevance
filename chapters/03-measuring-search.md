---
chapter_id: measuring-search
---

# Measuring search

By the end of this chapter you can compute the standard ranking metrics from scratch, check them against scikit-learn, choose one before you compare rankers, and tell whether the gap between two rankers on your test queries is established or could be chance.

[Chapter 1](#score-every-test-query) ended on an order, with semantic retrieval as the ranker to beat. On the test queries of [the store](#store-data), searches that no ranker was tuned on, BM25 scores an nDCG@10 of {{out:compare-chapter-one-rankers:bm25 ndcg@10}}, semantic retrieval {{out:compare-chapter-one-rankers:semantic ndcg@10}}, the hybrid {{out:compare-chapter-one-rankers:hybrid ndcg@10}} and the reranked hybrid {{out:compare-chapter-one-rankers:reranked ndcg@10}}. Two questions must be answered before that order can be trusted. Do the metrics measure what matters to a shopper, and are they computed correctly? And are the gaps real, or could chance produce them on {{out:permutation-test-by-hand:test queries}} queries? This chapter answers both, and ends with the book's rule for an established difference and a harness that applies it.

## Count the relevant products in the top k {#count-relevant-in-top-k}

Most ranking metrics start from one question: how many of the results a shopper sees are relevant? **Precision at k**, written precision@k, is the number of relevant results among a search's top k, divided by k. A precision@10 of 0.6 means that six of the top ten results are relevant, whatever their order.

**Recall at k** is the share of all the documents relevant to a query that appear in its first k results, usually averaged over queries. It measures how much was found, while precision at k measures how much of what came back is relevant. Recall at k is written recall@k. Manning and colleagues describe precision as the share of retrieved documents that are relevant and recall as the share of relevant documents that are retrieved, and they note that raising one usually costs the other ([Manning et al., 2008, section 8.3](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-unranked-retrieval-sets-1.html)). Both need a yes-or-no idea of relevant. In this book a product is relevant to a query when its [judgment](#store-data) is exact, grade 2. A product nobody judged for the query counts as not relevant.

[BM25](#rank-with-bm25)'s top 10 for the store's test query `clear shower curtain` mixes clear curtains, curtains that aren't clear, and [shower curtain hooks](#check-against-judgments). How many of those ten are exact, and what is the most any test query could score? The example answers both by hand and checks the count against `lib.metrics`:

[Example: precision-recall-by-hand](../examples/precision-recall-by-hand.py)

`lib.metrics` agrees with the hand count. Of the top 10, {{out:precision-recall-by-hand:exact in the top 10}} are exact, so precision@10 is {{out:precision-recall-by-hand:precision@10 by hand}}. Against the {{out:precision-recall-by-hand:exact products judged}} exact products the judges marked for this query, recall@10 is {{out:precision-recall-by-hand:recall@10 by hand}}. `precision_at_k` and `recall_at_k` give the same two values.

Neither metric has one ceiling for every query. A query with fewer than 10 exact products can't fill its top 10 with them, so precision@10 can't reach 1. {{out:precision-recall-by-hand:queries where precision@10 can't reach 1}} test queries are like that, and the {{out:precision-recall-by-hand:queries with that few}} with only {{out:precision-recall-by-hand:fewest exact products for a query}} exact products can reach a precision@10 of {{out:precision-recall-by-hand:best precision@10 for those queries}} at best.

A query with more than 10 exact products can't reach full recall in 10 results. That holds for {{out:precision-recall-by-hand:queries where recall@10 can't reach 1}} of the test queries. The query with the most, `{{out:precision-recall-by-hand:query with the most exact products}}`, has {{out:precision-recall-by-hand:its exact products}} exact products, so its recall@10 tops out at {{out:precision-recall-by-hand:its best recall@10}}. A mean over the test queries mixes queries that can score 1 with queries that can't.

Recall has a second problem, because its denominator counts only the exact products the judges found. WANDS judged candidates gathered for each query, not the whole catalog ([chapter 1](#store-data)), so some exact products were never judged. Zobel found that judgments gathered this way overestimate recall ([Know where the judgments came from](#pooled-judgments)).

**Working rule:** Use precision@10 when you care how much of the first page is right, and read it next to each query's ceiling. Don't make recall@10 a headline in product search, where a query can have more than a hundred relevant products, as `{{out:precision-recall-by-hand:query with the most exact products}}` has. We recommend recall at a deep cutoff, such as the top 100, for one job only: checking that retrieval passes enough relevant products to a reranker. Even then, read it as an overestimate.

## Score the first relevant result with reciprocal rank {#score-the-first-relevant-result}

Precision counts a whole page, but some shoppers want one product: a replacement part, or a model they already know. For them, what matters is how far down the first good result sits. **Reciprocal rank** (RR) is a score for the results of one query: 1 divided by the position of the first relevant result, or 0 if there is none. It is 1 when the top result is relevant, and 0.5 when the first relevant result comes second.

That scores one query, and a ranker is scored on many. **Mean reciprocal rank** (MRR) is a search quality score: for each query, take 1 divided by the position of the first relevant result, or 0 if there is none, then average over the queries. It suits searches where one good answer is enough. TREC, the Text REtrieval Conference, runs shared evaluations of search systems. MRR was the official measure of its question-answering track at TREC-8, where each question scored the reciprocal of the rank of the first correct answer, or 0 when none of the five answers was correct. The track chose it partly because it stays between 0 and 1 and averages well ([Voorhees, 1999](https://trec.nist.gov/pubs/trec8/papers/qa_report.ps)).

Averaging RR is disputed. Fuhr points out that under RR "the difference between ranks 1 and 2 is the same as that between ranks 2 and ∞", so RR isn't an interval scale, one on which equal steps mean equal differences, and he argues that its mean shouldn't be computed ([Fuhr, 2017, section 2.1](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)). Sakai sees no reason to forbid it ([Sakai, 2020](https://sigir.org/wp-content/uploads/2020/06/p14.pdf)). Moffat argues that such metrics are more meaningful in their current form than in the intervalized versions proposed for them ([Moffat, 2022](https://arxiv.org/abs/2207.03103)). We use MRR with that caveat: it is a coarse summary.

RR depends on where you draw the line for relevant, so score [BM25](#rank-with-bm25)'s ranking for `clear shower curtain` twice: once counting only exact products, once counting partial ones too. Then compute MRR for BM25 and [semantic retrieval](#search-by-meaning) over the test queries:

[Example: reciprocal-rank-by-hand](../examples/reciprocal-rank-by-hand.py)

The grade threshold changes RR for this one query. BM25's first result for `clear shower curtain` is a partial match and its second is exact, so RR is {{out:reciprocal-rank-by-hand:rr, exact counts as relevant}} when only exact products count, and {{out:reciprocal-rank-by-hand:rr, partial or better counts}} when partial ones count too. Whenever you quote RR, say which grades count. The mean over the test queries matches the `rr` column of `lib.metrics.evaluate`: BM25 scores {{out:reciprocal-rank-by-hand:bm25 mrr}} and semantic retrieval {{out:reciprocal-rank-by-hand:semantic mrr}}. That column looks for the first exact product anywhere in the [run](#score-every-test-query), not only in the top 10.

RR has a blind spot. It is 1 for {{out:reciprocal-rank-by-hand:semantic queries with rr of 1}} test queries under semantic retrieval and for {{out:reciprocal-rank-by-hand:bm25 queries with rr of 1}} under BM25, and on those queries it sees nothing below the first result. A ranker that puts one exact product first and nine irrelevant ones after it scores the same as a perfect top 10.

**Working rule:** Report MRR as the headline only when shoppers need one right product, as for a model number or a named product such as `kohler whitehaven farmhouse kitchen sink`. For queries where shoppers browse a page of options, such as `wooden chair outdoor`, use nDCG@10 as the headline and report MRR beside it.

## Build nDCG from discounted gains {#build-ndcg-from-dcg}

Unlike precision and RR, nDCG@10, which [chapter 1](#score-one-ranking) used to score one ranking, reads the grades. **Normalized DCG** (nDCG) is a score from 0 to 1 for how well a search ranking puts the most relevant results first. It adds up the results' relevance, counting lower positions less, and divides by the total for the best possible ranking.

The sum has a name of its own. **Discounted cumulative gain** (DCG) is a score for a search ranking: the sum of its results' gains, numbers for how relevant each one is, with each gain divided by a discount that grows with its position. A result therefore counts for less the lower it sits. In this book, a result's gain is its grade. Dividing a ranking's DCG by the DCG of the ideal ranking gives nDCG. Two of its parts come in several versions that change the number. The first is the ideal ranking. Järvelin and Kekäläinen, who introduced DCG, base it on "the recall base of the search topic rather than on the result of some IR technique" ([Järvelin and Kekäläinen, 2002](https://doi.org/10.1145/582415.582418)). In practice that means the best order of every product judged for the query, not only of the products a ranker returned. The second is the discount: they proposed dividing a document's score by the log of its rank, and versions differ in which log, and from which rank.

The formula in `lib.metrics`, where grade(i) is the grade of the product at position i:

```text
DCG@k  = sum over positions i from 1 to k of  grade(i) / log2(i + 1)
nDCG@k = DCG@k / DCG@k of the ideal ranking
```

This isn't the only version in use. Järvelin and Kekäläinen left the ranks below the log's base undiscounted, so with base 2 the first two positions count in full. Burges et al. used an exponential gain, 2^grade − 1, with a log(1 + rank) discount ([Burges et al., 2005](https://icml.cc/Conferences/2005/proceedings/papers/012_LearningToRank_BurgesEtAl.pdf)). Evaluation tools differ as well: the ir-measures documentation lists different nDCG options for pytrec_eval and for gdeval ([ir-measures](https://ir-measur.es/en/latest/measures.html)). So whenever you quote an nDCG, name the variant.

Write DCG and nDCG from scratch, and check them against `lib.metrics` on chapter 1's BM25, semantic and [hybrid](#fuse-with-rrf) runs. One score among them looks too good to be true:

[Example: ndcg-from-scratch](../examples/ndcg-from-scratch.py)

Across all {{out:ndcg-from-scratch:rankings checked}} rankings, the hand-written version never differs from `lib.metrics` by more than {{out:ndcg-from-scratch:largest difference from lib.metrics}}.

For `luau string lights`, BM25's top 10 holds {{out:ndcg-from-scratch:exact in the top 10}} exact products and scores {{out:ndcg-from-scratch:ndcg@10}}. That's not a mistake. The query has only {{out:ndcg-from-scratch:exact products judged}} exact products judged, so the best possible top 10 holds those and then partial ones, and BM25 found that order. An nDCG@10 of 1 means "as good as the best order of the judged products", not "ten exact products".

**Working rule:** Use the linear-gain, log2(i + 1) form at a cutoff of 10, with the ideal ranking built from every judged product, and state that variant whenever you quote a number. Compare nDCG only between runs scored on the same judgments: new judgments change the ideal ranking, and with it every score.

## Match scikit-learn's `ndcg_score` {#match-scikit-learn-ndcg}

Check a metric against a library that computes it independently. At scikit-learn {{version:scikit-learn}}, `ndcg_score` uses the same variant as `lib.metrics`: the grades are the gains, each is divided by log2(rank + 1), and the normalizing DCG is that of the same grades sorted into the best order, cut at `k` ([scikit-learn source](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.10.0/sklearn/metrics/_ranking.py)). Its documentation cites Järvelin and Kekäläinen, though the code implements the later rank + 1 form ([scikit-learn documentation](https://scikit-learn.org/1.10/modules/generated/sklearn.metrics.ndcg_score.html)). Three details make a naive call disagree with your own:

- It scores only the products you pass, so it builds the ideal ranking from those alone.
- By default it averages the gains of products whose scores tie (scikit-learn documentation). That equals the average over every order of the tied products ([McSherry and Najork, 2008](https://www.microsoft.com/en-us/research/?p=144984)).
- It takes one row per query, every row the same length, and returns the mean over the rows (scikit-learn source).

The naive call comes first: `ndcg_score` gets the grades of BM25's top 10 for `clear shower curtain`, with scores that put them in BM25's order. Then build each query's row the way `lib.metrics` sees the query, and compare all three runs:

[Example: ndcg-matches-scikit-learn](../examples/ndcg-matches-scikit-learn.py)

Passed only the top 10, `ndcg_score` returns {{out:ndcg-matches-scikit-learn:ndcg@10, only the top 10 passed}}, against {{out:ndcg-matches-scikit-learn:ndcg@10 from lib.metrics}} from `lib.metrics`, because it divides by the best order of those ten products alone, so it can't see the exact products BM25 missed. `lib.metrics` divides by the best order of all [{{out:judge-first-results:products judged for this query}} products judged](#check-against-judgments) for the query. The example's `sklearn_ndcg` fixes that with a recipe. Each row holds every judged product, plus any retrieved product nobody judged, with grade 0. The recipe scores retrieved products by their rank, and gives every other product one score below all of them. With that recipe the two agree on all {{out:ndcg-matches-scikit-learn:rankings compared}} rankings (largest difference {{out:ndcg-matches-scikit-learn:largest difference}}). Call `ndcg_score` once per query and average the results yourself, because each query's row has a different length.

The recipe has one limit, and short runs show it. `ndcg_score` treats the products a run didn't retrieve as tied for the empty places inside the top k, and credits those places with their average gain. `lib.metrics` gives an empty place nothing, because the shopper sees nothing there. Cut BM25's ranking to 5 products and the two disagree: {{out:ndcg-matches-scikit-learn:5-product ranking, lib.metrics}} from `lib.metrics` against {{out:ndcg-matches-scikit-learn:5-product ranking, scikit-learn}} from `ndcg_score`. Short runs do happen: `LexicalSearch` returns only products with a score above 0.

**Working rule:** Report your own nDCG, and use `ndcg_score` as an independent check, with every judged product in each query's row and scores taken from ranks. Before you compare the two, check that every run holds at least k products. If you pass a ranker's raw scores instead, break ties in a fixed order first, such as by `product_id`, or the two will disagree wherever scores tie.

## Choose a metric before you compare {#choose-a-ranking-metric}

Every metric is a model of a shopper. Precision@10 assumes the shopper looks at the whole first page and counts the good products on it. RR assumes the shopper stops at the first good product. nDCG@10 assumes attention fades down the page and that an exact product is worth more than a partial one: with the book's grades, twice as much. Exponential gains, 2^grade − 1 as in [Burges et al. (2005)](https://icml.cc/Conferences/2005/proceedings/papers/012_LearningToRank_BurgesEtAl.pdf), turn the grades into gains of 0, 1 and 3, so an exact product is worth three partial ones. As a rule of thumb, these models agree when two rankers are far apart. When the rankers are close, the metric can pick the winner, which is why you choose it before you look at results. Fuhr asks for hypotheses stated in advance, in the form "We want to compare methods A and B using metric X" ([Fuhr, 2017, section 2.6](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)).

Take semantic retrieval, the ranker to beat, and the hybrid, which [chapter 1](#fuse-with-rrf) couldn't separate from it. Choosing a metric is part of tuning the evaluation, so make the choice on the {{out:metric-choice-on-train:train queries}} train queries and keep the test queries for reporting. Score both rankers four ways:

[Example: metric-choice-on-train](../examples/metric-choice-on-train.py)

The four metrics don't agree on a winner. Semantic retrieval leads on {{out:metric-choice-on-train:metrics won by semantic}} of them and the hybrid on {{out:metric-choice-on-train:metrics won by hybrid}}, and no gap between the two is larger than {{out:metric-choice-on-train:largest gap}}. When two rankers are this close, the metric decides which way the gap falls. nDCG@10, the headline [chapter 1](#score-one-ranking) chose, favours `{{out:metric-choice-on-train:higher ndcg@10}}`. These are train queries, so none of this says which ranker is better.

So the choice should follow the shopper, not the result. The store shows a page of products and its judgments are graded, so nDCG@10 with linear gains stays the headline, as [chapter 1](#score-one-ranking) chose, with precision@10 and MRR beside it.

**Working rule:** Choose one headline metric, its gains and its cutoff before you compare rankers, and write them down. We recommend nDCG@10 with linear gains when judgments are graded and shoppers browse a page. Switch to exponential gains when an exact match is worth far more than a near one, as for a spare part that must fit, and to MRR when most queries have one right answer. Report the other metrics beside the headline, and never change the headline after you've seen which ranker it favours.

## Read per-query differences, not only the mean {#read-per-query-differences}

A mean of the headline metric over queries is a summary for the store, but a shopper sees one query's results. The TREC Robust track was built on that point. Its organizers found that tuning for the average can improve queries that already do well, sometimes at the expense of the poor performers ([Voorhees, 2004](https://trec.nist.gov/pubs/trec13/papers/ROBUST.OVERVIEW.pdf)). So before you trust a change in the mean, look at each query. **Per-query differences** compare two search systems one query at a time: for each query, the new system's score minus the old one's. They show which queries got better and which got worse, which a comparison of the two averages hides. Here the systems are two rankers, and the differences are also the evidence that the [significance tests](#permutation-test-on-queries) use.

On average, the store's hybrid run from [chapter 1](#fuse-with-rrf) scores well above BM25. Compare the two query by query on nDCG@10:

[Example: per-query-hybrid-versus-bm25](../examples/per-query-hybrid-versus-bm25.py)

The mean gain is {{out:per-query-hybrid-versus-bm25:mean difference}}, but the median is {{out:per-query-hybrid-versus-bm25:median difference}}. The hybrid wins on more queries than it loses, {{out:per-query-hybrid-versus-bm25:hybrid better}} to {{out:per-query-hybrid-versus-bm25:bm25 better}}, and ties on {{out:per-query-hybrid-versus-bm25:tied}}.

One query does much of the work. `{{out:per-query-hybrid-versus-bm25:largest gain}}` gains {{out:per-query-hybrid-versus-bm25:its gain}}, a share of {{out:per-query-hybrid-versus-bm25:share of the mean gain from this query}} of the total gain, and BM25's [judged@10](#score-every-test-query) on it is {{out:per-query-hybrid-versus-bm25:its bm25 judged@10}}. For this query BM25's top 10 is mostly light bulbs nobody judged, and [chapter 1](#score-every-test-query) argues that their grade of 0 is fair, so the gain holds. For another query, the unjudged products a ranker drops might be good ones. The hybrid's three largest losses are the queries where a shopper would see search get worse, so read those first.

Report the difference as an absolute number. The relative gain of the means is {{out:per-query-hybrid-versus-bm25:relative gain of the means}}, but the mean of the per-query relative gains is {{out:per-query-hybrid-versus-bm25:mean of per-query relative gains}}, because a mean of per-query ratios gives most weight to the queries where BM25 scores low.

`{{out:per-query-hybrid-versus-bm25:largest gain}}`, where BM25 scores {{out:per-query-hybrid-versus-bm25:its bm25 ndcg@10}}, contributes a relative gain of {{out:per-query-hybrid-versus-bm25:its relative gain}} on its own. Without that one query, the mean of relative gains falls to {{out:per-query-hybrid-versus-bm25:mean of per-query relative gains without it}}. Fuhr shows that the relative change in a mean says nothing reliable about the change per query, and that "for arithmetic mean, only absolute improvements are meaningful" ([Fuhr, 2017, section 2.4](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)).

**Working rule:** For every comparison, print the mean and median difference, the counts of wins, losses and ties, and the queries with the largest losses, then read those queries. Check judged@10 on the queries that move most before you credit the ranker. Report absolute differences of means, not percentages.

## Test a gap with a permutation test {#permutation-test-on-queries}

A gap between two means on a few dozen queries can come from chance alone: another sample of queries would give a different gap. Shallow metrics make this worse: Buckley and Voorhees found that with a measure such as precision at 10, researchers need many more than 50 queries to tell systems apart reliably ([Buckley and Voorhees, 2000](https://nist.gov/publications/evaluating-evaluation-measure-stability)). A **significance test** is a calculation of how surprising an observed difference would be if there were no real difference, an assumption called the null hypothesis. A highly surprising result, with a small p-value, is taken as evidence of a real difference.

The **null hypothesis** is a statistical test's starting assumption, usually that there is no real effect or difference, such as between two versions of a page. The test measures how surprising the data would be if that were true. Here it's the assumption that the two rankers are equally good.

The test's answer is a p-value. A **p-value** is the probability, if there were no real difference and the test's assumptions held, of measuring a difference at least as large as the one seen. A small one means that chance alone would rarely produce such a result. By convention, a p-value below 0.05 counts as evidence of a real difference, and [the book's rule](#when-a-difference-is-established) tightens that when a chapter makes several comparisons.

A **paired test** is a significance test on two systems measured on the same items. It works on the difference for each item, so items that are hard for both cancel out and smaller real differences can be detected. Every test in this book is paired: the systems are two rankers, the items are the queries both are scored on, and each test works on the [per-query differences](#read-per-query-differences).

A **permutation test** is a significance test that shuffles which group each result belongs to, many times, and recomputes the difference each time. The p-value is the share of shuffles whose difference is at least as large as the one observed. In a paired test, the shuffle swaps the two rankers' scores on a query, which flips the sign of that query's difference. If the two rankers were interchangeable, each query's difference would be as likely to have the opposite sign. So flip each sign at random, recompute the mean, repeat thousands of times, and count how often the flipped mean lands at least as far from 0 as the real one. For n queries there are 2^n sign patterns, {{out:permutation-test-by-hand:sign patterns for the test queries}} for the test queries, so the test samples 9,999 of them, and its p-value is an estimate.

The hybrid trails semantic retrieval on the test queries, and [chapter 1](#fuse-with-rrf) left open whether that gap is real. Against semantic retrieval, the hybrid's wins, losses and ties over the test queries are {{out:compare-chapter-one-rankers:hybrid minus semantic wins, losses, ties}}. Will the test find the hybrid's deficit larger than chance? Settle on an answer, then run it.

[Example: permutation-test-by-hand](../examples/permutation-test-by-hand.py)

The hybrid's deficit against semantic retrieval is {{out:permutation-test-by-hand:difference at the 0.05 level}} at the 0.05 level. The observed mean difference is {{out:permutation-test-by-hand:observed mean difference}}, and 95% of the flipped means are smaller than {{out:permutation-test-by-hand:95% of flipped means are smaller than}} in size. The p-value, the share of flipped means at least as large as the observed one, is {{out:permutation-test-by-hand:p-value by hand}}.

{{fig:permutation-null}} draws the 9,999 flipped means, the observed mean solid and its mirror dashed. The p-value, {{out:figure-permutation-null:p-value by hand}}, is the share outside the two lines.

![Most sign flips land closer to zero than the observed mean does.](../examples/figures/permutation-null.svg "Mean hybrid minus semantic difference after 9,999 random sign flips")

[Example: figure-permutation-null](../examples/figure-permutation-null.py)

SciPy's `permutation_test`, run with `permutation_type="samples"`, the setting its documentation gives for paired tests, returns {{out:permutation-test-by-hand:p-value from scipy}} ([SciPy documentation](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.stats.permutation_test.html)). The two estimates differ a little because each draws its own random sign patterns. A real deficit would need the mean to outweigh the spread, and a few queries swinging the other way would close the gap.

SciPy's resampling functions take their random generator through `rng`, which replaces the `random_state` argument. At {{version:scipy}} both work, but the documentation says that "only the rng keyword should be used in new code", because calls that use `random_state` will emit warnings after a transition period (SciPy documentation). Every example in this book passes `rng` with a fixed seed.

**Working rule:** Test every gap you intend to act on with a paired permutation test on the per-query differences. The book decides on this test, as [its rule](#when-a-difference-is-established) sets out. Read a p-value above the threshold as "no evidence of a difference", never as "no difference": with this few queries, a test can miss a real gap, and McKechnie et al. argue for measuring such misses alongside false positives ([McKechnie et al., 2025](https://arxiv.org/abs/2507.07924)). Never explain a gap the test can't tell from chance.

## Get the p-value from a paired t-test {#paired-t-test-on-queries}

The paired t-test answers the same question with a formula instead of resampling. It divides the mean of the [per-query differences](#read-per-query-differences) by its standard error. A **standard error** is the standard deviation of an estimate across repeated samples: how far one estimate typically lands from the average of them all. For a mean of independent values, it's the standard deviation of the values divided by the square root of their number. Here the values are the per-query differences, and the standard error estimates how far their mean would move from one sample of queries to another.

If the rankers are equally good and the differences are roughly normal, the ratio, t, follows a t distribution. The **t distribution** is a bell-shaped probability curve with heavier tails than the normal. It is used to assess an average whose spread is estimated from a small sample, and gets closer to the normal as the sample grows. Its degrees of freedom set its shape, and here they are one fewer than the number of queries. The p-value is the probability of a t at least that far from 0 in either direction ([Sakai, 2014, section 3.1.1](https://sigir.org/files/forum/2014J/2014J_sigirforum_Article_TetsuyaSakai.pdf)):

```text
t = mean(d) / (sd(d) / sqrt(n))      d: the per-query differences, n: the number of queries
```

Per-query nDCG differences are bounded between −1 and 1 and have outliers, such as the [gain on `outdoor light fixtures`](#read-per-query-differences), so they aren't normal. In practice the t-test holds up. On TREC runs scored with mean average precision (MAP, another ranking metric) on 50 topics, Smucker et al. found little practical difference between the randomization, bootstrap and t tests, where the randomization test is the [permutation test](#permutation-test-on-queries) ([Smucker et al., 2007](https://ciir-publications.cs.umass.edu/getpdf.php?id=744)). In a simulation built from TREC data, with sets of 25, 50 and 100 topics, Urbano et al. found that "both the t-test and the permutation test behave almost identically" ([Urbano et al., 2019](https://arxiv.org/abs/1905.11096)). Both studies advise against the Wilcoxon signed-rank and sign tests for this job. SciPy's `wilcoxon` also drops every query whose difference is exactly 0 by default, with `zero_method='wilcox'` ([SciPy documentation](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.stats.wilcoxon.html)), and many queries tie when two runs differ a little.

Do the formula and the resampling agree on chapter 1's gaps? Take two of them, [semantic retrieval against BM25](#search-by-meaning) and [the hybrid against semantic retrieval](#fuse-with-rrf). The formula's t, worked out by hand, should match SciPy's `ttest_rel`:

[Example: paired-t-test-by-hand](../examples/paired-t-test-by-hand.py)

For semantic retrieval against BM25, the mean difference of {{out:paired-t-test-by-hand:semantic minus bm25}} gives t = {{out:paired-t-test-by-hand:semantic minus bm25 t by hand}} and a p-value of {{out:paired-t-test-by-hand:semantic minus bm25 p by hand}}, the same as `ttest_rel` gives. That is a gap chance would rarely produce.

For the hybrid against semantic retrieval, t = {{out:paired-t-test-by-hand:hybrid minus semantic t by hand}} and the p-value is {{out:paired-t-test-by-hand:hybrid minus semantic p by hand}}. That is close to the permutation test's {{out:permutation-test-by-hand:p-value from scipy}} for the [same gap](#permutation-test-on-queries).

**Working rule:** Report the paired t-test, `scipy.stats.ttest_rel`, beside the permutation test, as a check that needs no resampling. When the two fall on different sides of the threshold, say so, and let the permutation test decide. Don't use the Wilcoxon or sign test to compare mean scores.

## Report how big the gap is {#report-the-size-of-a-gap}

A p-value says how surprising a gap is, not how big it is. On a large sample, nearly any modification produces a significant but tiny difference ([Fuhr, 2017, section 2.8](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)). Sakai recommends reporting an effect size and a confidence interval with every p-value ([Sakai, 2014](https://sigir.org/files/forum/2014J/2014J_sigirforum_Article_TetsuyaSakai.pdf)). A **confidence interval** is a range of plausible values for a quantity estimated from a sample, such as an average. A 95% interval comes from a method whose ranges are meant to contain the true value in 95% of repeated samples. For a comparison of rankers, the quantity is the true mean difference: the mean over all queries like these, scored with these judgments, not over the store's search traffic.

The **bootstrap** is a way to measure the uncertainty of an estimate: draw many samples of the same size from the data, with replacement, and recompute the estimate each time. The spread of the results gives a confidence interval. Here the data are the queries. Draw as many as you have, so that some appear twice and others not at all, compute the mean difference, and repeat thousands of times.

An **effect size** is a number for how large a difference is, not for how strong the evidence of it is. One kind, for two systems scored on the same items, is the mean difference divided by the standard deviation of the differences. This book reports that kind ([Sakai, 2014, section 3.1.2](https://sigir.org/files/forum/2014J/2014J_sigirforum_Article_TetsuyaSakai.pdf)): how large the gap is next to how much it varies from query to query. It isn't Cohen's d, the effect size for unpaired samples, and Sakai warns against comparing the two directly.

The bootstrap leaves thousands of resampled means, and there is more than one way to read an interval off them. The **percentile interval**, or percentile bootstrap, is a confidence interval found by resampling: draw many samples from the data with replacement, compute the statistic on each, and take the middle 95% of the results, or another share for another confidence level. Can a hand-built percentile interval match SciPy's `bootstrap` with `method="percentile"`? Build one by hand for semantic retrieval against BM25 and for the hybrid against semantic retrieval, check each against SciPy, then run SciPy's default method:

[Example: bootstrap-interval-by-hand](../examples/bootstrap-interval-by-hand.py)

SciPy's percentile interval matches the one built by hand: {{out:bootstrap-interval-by-hand:semantic minus bm25 percentile interval from scipy}} and {{out:bootstrap-interval-by-hand:hybrid minus semantic percentile interval from scipy}}. Its default method, BCa (bias-corrected and accelerated), reads different percentiles off the same resampled means. It shifts them by how far the resampled means sit off-centre from the observed mean, and stretches them by the skew it estimates by leaving out one query at a time ([SciPy source](https://github.com/scipy/scipy/blob/v1.18.1/scipy/stats/_resampling.py)). The book's [harness](#compare-runs-in-a-harness) reports BCa, designed for skewed resampled means like these.

For semantic retrieval against BM25, BCa runs from {{out:bootstrap-interval-by-hand:semantic minus bm25 bca low}} to {{out:bootstrap-interval-by-hand:semantic minus bm25 bca high}}, so it {{out:bootstrap-interval-by-hand:semantic minus bm25 bca interval and 0}}, and the effect size is {{out:bootstrap-interval-by-hand:semantic minus bm25 effect size}}.

For the hybrid against semantic retrieval, the interval runs from {{out:bootstrap-interval-by-hand:hybrid minus semantic bca low}} to {{out:bootstrap-interval-by-hand:hybrid minus semantic bca high}}. It {{out:bootstrap-interval-by-hand:hybrid minus semantic bca interval and 0}}, and the effect size is {{out:bootstrap-interval-by-hand:hybrid minus semantic effect size}}. That interval allows anything from a loss of a few hundredths to a gain of at most {{out:bootstrap-interval-by-hand:hybrid minus semantic bca high}}: no gain worth having.

A bootstrap interval only approximates its level, and on a few dozen queries it falls short. To check, treat the hybrid's {{out:permutation-test-by-hand:test queries}} per-query differences against semantic retrieval as if they were every query there is, so the true gap is known. Then draw {{out:interval-coverage-check:trials}} new sets of the same size from them, build an interval on each, and count how often it covers the true gap:

[Example: interval-coverage-check](../examples/interval-coverage-check.py)

At a nominal 95%, BCa covers the true gap {{out:interval-coverage-check:bca coverage at 0.95}} of the time and the t-test's interval {{out:interval-coverage-check:t coverage at 0.95}}. At {{out:compare-chapter-one-rankers:interval level}}, the level [the harness](#compare-runs-in-a-harness) uses for its planned comparisons, BCa covers {{out:interval-coverage-check:bca coverage at 0.9833}} and the t interval {{out:interval-coverage-check:t coverage at 0.9833}}.

Each figure is uncertain by about {{out:interval-coverage-check:standard error of a coverage near 0.95}} either way. BCa falls short of its level at both, and the t interval comes closer to its own. So a bootstrap interval that barely excludes 0 deserves care. In a simulation, a test built on the same resampling, the bootstrap-shift test, "shows a systematic bias towards small p-values" ([Urbano et al., 2019](https://arxiv.org/abs/1905.11096)).

Whether a gap matters is a judgment no test makes for you. For precision@10, Fuhr notes that "a difference of 0.02 translates into one more relevant document per five queries" ([Fuhr, 2017, section 2.8](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)). For nDCG@10, decide before you test what gap would justify the cost of a change.

**Working rule:** Give every comparison as its mean difference, with its bootstrap interval, its effect size and its p-value. If the interval includes 0, the comparison shows no improvement. If it excludes 0 but lies below the smallest gap worth the change's cost, the difference may be real and still not worth shipping. Use the interval to describe a gap's size, not to decide whether it exists.

## Decide in advance what counts as established {#when-a-difference-is-established}

Every test at 0.05 carries a 5% chance of a false positive when the gap is noise, and a chapter that runs several tests runs that risk several times. Comparing every pair of 10 systems this way gives a probability of about 0.90 of at least one false "significant" result, if every gap is noise and the tests are independent ([Sakai, 2014, section 3](https://sigir.org/files/forum/2014J/2014J_sigirforum_Article_TetsuyaSakai.pdf)). The **Bonferroni correction** is an adjustment for running several significance tests at once: divide the significance threshold by the number of tests, or multiply each p-value by it. It keeps the chance of any false positive across all the tests within the chosen level. So when you test m hypotheses at 0.05, test each at 0.05 divided by m ([Fuhr, 2017, section 2.7](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)). The fix is simple and conservative, and it holds whether or not the tests are independent. It only works if the m comparisons are fixed before you see the results. Fuhr names the usual way to break that: an author first finds which competing method performs best on the data, then compares his own approach only with that one ([Fuhr, 2017, section 2.6](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)).

So the book uses one rule, in every chapter:

1. **List the planned comparisons on the test queries** before reporting any of them.
2. **A difference is established** when its paired [permutation test](#permutation-test-on-queries) gives a p-value below the chapter's Bonferroni threshold: 0.05 divided by the number of planned comparisons.
3. **Report the paired t-test and a bootstrap interval beside it**, the interval at the matching level, 1 minus the threshold. When either disagrees with the permutation test, say so.
4. **A comparison chosen after looking at test results is exploratory.** Label it so, and never call it established.
5. **Comparisons on train queries are for tuning,** not evidence.

We let the permutation test decide because it assumes nothing about the shape of the differences, only that under the null hypothesis each query's sign is a coin flip. Urbano et al. found that the two behave almost identically ([Urbano et al., 2019](https://arxiv.org/abs/1905.11096)), which makes the t-test a good check. Bootstrap intervals on a few dozen queries cover less often than their level ([coverage check](#report-the-size-of-a-gap)), which is why an interval describes a gap but doesn't decide it.

Chapter 1 builds the store's pipeline one stage at a time, and that order alone fixes its planned comparisons: each stage against the one before it. That gives semantic retrieval against BM25, the hybrid against semantic retrieval, and the reranked hybrid against the hybrid, {{out:compare-chapter-one-rankers:planned comparisons}} in all. The threshold is {{out:compare-chapter-one-rankers:p-value threshold}}, and the intervals use a level of {{out:compare-chapter-one-rankers:interval level}}. Comparing the reranked hybrid with semantic retrieval is exploratory, because semantic retrieval became the ranker to beat by scoring highest on these same test queries.

**Working rule:** Write the list of planned comparisons before you score anything on the test queries, and keep it short, since each one raises the bar for the others. When you need to compare many rankers at once, Bonferroni gets strict. Sakai recommends an analysis of variance, which tests whether any of the rankers differ at all, followed by the randomised Tukey HSD test, which compares every pair while holding the chance of any false positive at the level (Sakai, 2014).

## Compare runs in an evaluation harness {#compare-runs-in-a-harness}

The book applies [that rule](#when-a-difference-is-established) in an evaluation harness. An **evaluation harness** is the code that runs each version of a system on the same test items and scores it with the same metrics. Because everything else is held fixed, a change in score comes from the change in the system. Here the versions are rankers, and the queries, judgments, metrics and tests stay the same, so two runs differ only in their rankings. `lib.metrics.evaluate` returns one row per query, which is the shape the paired tests need. `compare` in `lib.significance`, a short module that collects this chapter's code, runs the tests on one metric's column from two runs. It returns the mean difference, the bootstrap interval, the permutation and t-test p-values, the effect size, and the wins, losses and ties. Its `verdict` function applies [the book's rule](#when-a-difference-is-established) to a result. Keep the per-query frames, and average only at the end.

So run chapter 1's four rankers through it, then make the {{out:compare-chapter-one-rankers:planned comparisons}} planned comparisons and the exploratory one:

[Example: compare-chapter-one-rankers](../examples/compare-chapter-one-rankers.py)

Unjudged products weigh most on BM25, whose [judged@10](#score-every-test-query) is {{out:compare-chapter-one-rankers:bm25 judged@10}} against {{out:compare-chapter-one-rankers:semantic judged@10}} for semantic retrieval, {{out:compare-chapter-one-rankers:hybrid judged@10}} for the hybrid and {{out:compare-chapter-one-rankers:reranked judged@10}} for the reranked hybrid.

With {{out:compare-chapter-one-rankers:planned comparisons}} tests at 0.05 each, the chance of at least one false positive would be {{out:compare-chapter-one-rankers:chance of a false positive, all gaps noise, tests independent}} if every gap were noise and the tests were independent. The [Bonferroni correction](#when-a-difference-is-established) caps it at 0.05 either way. On nDCG@10 over the test queries, with intervals at the {{out:compare-chapter-one-rankers:interval level}} level:

| Measure | Semantic minus BM25 | Hybrid minus semantic | Reranked minus hybrid | Reranked minus semantic |
| --- | --- | --- | --- | --- |
| Kind | {{out:compare-chapter-one-rankers:semantic minus bm25 kind}} | {{out:compare-chapter-one-rankers:hybrid minus semantic kind}} | {{out:compare-chapter-one-rankers:reranked minus hybrid kind}} | {{out:compare-chapter-one-rankers:reranked minus semantic kind}} |
| Mean difference | {{out:compare-chapter-one-rankers:semantic minus bm25}} | {{out:compare-chapter-one-rankers:hybrid minus semantic}} | {{out:compare-chapter-one-rankers:reranked minus hybrid}} | {{out:compare-chapter-one-rankers:reranked minus semantic}} |
| Interval | {{out:compare-chapter-one-rankers:semantic minus bm25 interval}} | {{out:compare-chapter-one-rankers:hybrid minus semantic interval}} | {{out:compare-chapter-one-rankers:reranked minus hybrid interval}} | {{out:compare-chapter-one-rankers:reranked minus semantic interval}} |
| Permutation p | {{out:compare-chapter-one-rankers:semantic minus bm25 permutation p}} | {{out:compare-chapter-one-rankers:hybrid minus semantic permutation p}} | {{out:compare-chapter-one-rankers:reranked minus hybrid permutation p}} | {{out:compare-chapter-one-rankers:reranked minus semantic permutation p}} |
| t-test p | {{out:compare-chapter-one-rankers:semantic minus bm25 t-test p}} | {{out:compare-chapter-one-rankers:hybrid minus semantic t-test p}} | {{out:compare-chapter-one-rankers:reranked minus hybrid t-test p}} | {{out:compare-chapter-one-rankers:reranked minus semantic t-test p}} |
| Effect size | {{out:compare-chapter-one-rankers:semantic minus bm25 effect size}} | {{out:compare-chapter-one-rankers:hybrid minus semantic effect size}} | {{out:compare-chapter-one-rankers:reranked minus hybrid effect size}} | {{out:compare-chapter-one-rankers:reranked minus semantic effect size}} |
| Wins / losses / ties | {{out:compare-chapter-one-rankers:semantic minus bm25 wins, losses, ties}} | {{out:compare-chapter-one-rankers:hybrid minus semantic wins, losses, ties}} | {{out:compare-chapter-one-rankers:reranked minus hybrid wins, losses, ties}} | {{out:compare-chapter-one-rankers:reranked minus semantic wins, losses, ties}} |
| Established | {{out:compare-chapter-one-rankers:semantic minus bm25 established}} | {{out:compare-chapter-one-rankers:hybrid minus semantic established}} | {{out:compare-chapter-one-rankers:reranked minus hybrid established}} | {{out:compare-chapter-one-rankers:reranked minus semantic established}} |

Of the {{out:compare-chapter-one-rankers:planned comparisons}} planned comparisons, {{out:compare-chapter-one-rankers:planned comparisons established}} is established: semantic retrieval's lead over BM25, with a permutation p-value of {{out:compare-chapter-one-rankers:semantic minus bm25 permutation p}}. The hybrid's deficit against semantic retrieval and the reranker's against the hybrid are not established: on these queries neither change shows an improvement, and neither is shown to be worse. The harness checks the t-test and the interval against the permutation test: {{out:compare-chapter-one-rankers:planned comparisons with a disagreement}} planned comparisons have a disagreement.

The exploratory comparison is where the checks start to disagree. Its permutation p-value is {{out:compare-chapter-one-rankers:reranked minus semantic permutation p}}, to set against 0.05 without a correction and {{out:compare-chapter-one-rankers:p-value threshold}} with one, and its interval runs from {{out:compare-chapter-one-rankers:reranked minus semantic interval}}.

The t-test sides with the permutation test, but the interval, which excludes 0, does not. Asked whether each check agrees with the permutation test, the harness answers {{out:compare-chapter-one-rankers:reranked minus semantic t-test agrees}} for the t-test and {{out:compare-chapter-one-rankers:reranked minus semantic interval agrees}} for the interval: an interval that excludes 0 beside a p-value above the threshold is the kind of disagreement the [coverage check](#report-the-size-of-a-gap) warns about. Whatever its numbers, this comparison can't be established, because it was chosen after seeing the test means. At most it raises a question for new queries: does this reranker trail semantic retrieval?

Chapter 1's decision stands, by a rule that doesn't depend on which ranker scored highest: the ranker to beat is the simplest pipeline that no planned comparison has shown to be beaten. Semantic retrieval beat BM25, and neither later stage beat the stage before it.

**Working rule:** For every change, report the mean nDCG@10 and judged@10 of each run, then a table like this one, with a column for each comparison and the exploratory ones labelled. A change ships only when it is established against the ranker to beat.

## What goes wrong in production {#measuring-search-in-production}

**One sample of queries can mislead.** Results on test queries depend on which queries landed there. Fuhr argues that the simple holdout method is unreliable, because its results may depend heavily on the split, and he asks for cross-validation instead ([Fuhr, 2017, section 2.5](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)). Sakai agrees that "different training/validation/test splits may yield different results" ([Sakai, 2020](https://sigir.org/wp-content/uploads/2020/06/p14.pdf)). The book keeps one fixed split so that every chapter reports on the same test queries. To see how far a gap can move, run the exploratory comparison from [the harness](#compare-runs-in-a-harness) on the train queries as well. Treat that as an illustration, not evidence, since train queries are for tuning, as [the rule](#when-a-difference-is-established) sets out:

[Example: split-changes-the-verdict](../examples/split-changes-the-verdict.py)

The higher-scoring run is `{{out:split-changes-the-verdict:test higher-scoring run}}` on the test queries and `{{out:split-changes-the-verdict:train higher-scoring run}}` on the train queries, so which run scores higher flips with the split.

On the {{out:split-changes-the-verdict:test queries}} test queries the reranked hybrid minus semantic retrieval is {{out:split-changes-the-verdict:test reranked minus semantic}} (permutation p = {{out:split-changes-the-verdict:test permutation p}}). On the {{out:split-changes-the-verdict:train queries}} train queries it is {{out:split-changes-the-verdict:train reranked minus semantic}}. A p-value this close to 0.05 on one sample is a weak thing to build on. [Chapter 11](#keep-test-queries-held-out) covers keeping test queries out of every choice.

**Reusing the test queries is testing many hypotheses.** Every change you test on the same queries adds a comparison, even across months. Fuhr notes that "collection reuse is also a case of multiple hypothesis testing" ([Fuhr, 2017, section 2.7](https://sigir.org/wp-content/uploads/2018/01/p032.pdf)). Keep a log of the comparisons run on your test queries, and count them when you set the threshold.

**Tied scores make runs non-repeatable.** Two products with the same score can come back in either order, and multi-threaded indexing can make the order non-deterministic when scores tie ([Lin and Yang, 2019](https://arxiv.org/abs/1807.05798)). Even a repeatable order can be arbitrary: a tie falls to whatever order a library's top-k selection, or the input to a stable sort, happens to leave. So the book's modules break ties by `product_id`. `LexicalSearch` and `lib.fusion` sort equal scores by it, and `SemanticSearch` sorts stably over vectors stored in `product_id` order. With every version pinned, `re-check examples` reruns each example against its recorded output, so a change in any of these orders would show. In your own system, break ties in a fixed order that carries no information, such as by `product_id`, before you score.

**Unjudged products lower a ranker's score.** A ranker that surfaces products nobody judged loses nDCG for them, even when they're good. Check [judged@10](#score-every-test-query) before you test, and have new products judged when it falls.

**Working rule:** Log every comparison you run on the test queries, treat a borderline or exploratory result as a question for new queries, break score ties in a fixed order, and report judged@10 next to every nDCG@10.

## Decisions this chapter made {#measuring-search-decisions}

Each choice below is the book's default from here on. A later chapter changes one only with a reason it states.

- **Headline metric: nDCG@10 with linear gains** (the grades 2, 1 and 0), a log2(i + 1) discount, and an ideal ranking from every judged product. Report precision@10 and MRR beside it. Relevant means exact.
- **Our own metrics are the reference.** The book reports `lib.metrics`, and checks it with scikit-learn's `ndcg_score`, with every judged product in each row.
- **Every comparison shows per-query differences:** mean and median, wins, losses and ties, the largest losses, and judged@10 on the queries that move most.
- **The rule for an established difference:** list the planned comparisons on the test queries first. A difference is established when its permutation test, with 9,999 random sign flips, gives a p-value below 0.05 divided by the number of planned comparisons. Report the paired t-test and a BCa bootstrap interval at the matching level beside it, and say when they disagree. Label comparisons chosen after seeing test results as exploratory, and never call them established. Use train queries for tuning only.
- **Report a gap that isn't established as "no improvement shown",** never as a loss, and never explain it.
- **All resampling uses `rng` with a fixed seed,** through `lib.significance`.
- **What the planned comparisons taught:** of chapter 1's, semantic retrieval's lead over BM25 is established and the other two are not, so semantic retrieval stays the ranker to beat. Every later change is tested in the harness against the ranker it changes, and adopted only if it beats the ranker to beat.
