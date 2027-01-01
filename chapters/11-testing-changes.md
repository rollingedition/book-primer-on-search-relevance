---
chapter_id: testing-changes
---

# Testing changes

By the end of this chapter you can decide whether a change to search should ship: diff two rankers' results query by query, keep your test queries from flattering a change, size an A/B test, and compare two rankers by interleaving their results.

The store this book follows, an online retailer of furniture and home goods ([chapter 1](#store-data)), still runs [BM25](#rank-with-bm25) in its search box as its baseline. The offline work of the earlier chapters gave [semantic retrieval](#search-by-meaning) an established lead over BM25 ([chapter 3](#compare-runs-in-a-harness)). Switching is a change, and so is every tweak that follows: a cheaper embedding, a blend weight, a reranker. Each change raises the same four questions. Did the average go up, by more than noise? Which queries got worse? Can the judgments score the new results at all? Will shoppers behave the way the judgments predict? This chapter answers them in that order. The store's {{out:load-the-store:test queries}} test queries become its regression set, the fixed queries every change is tested on, and every choice is made on its {{out:load-the-store:train queries}} train queries. The store has no click logs, so the online sections simulate shoppers, with each simulation's assumptions stated beside it.

The chapter plans one comparison on the test queries: semantic retrieval against BM25. Following [chapter 3](#compare-runs-in-a-harness), one planned comparison keeps the book's whole 0.05, so a difference is established below {{out:diff-semantic-against-bm25:threshold}} here. Every other score on the test queries in this chapter is exploratory.

## Diff two runs query by query {#diff-runs-per-query}

The first two questions, whether the average went up and which queries got worse, are answered on a regression set. A **regression set** is a fixed set of test cases that every change to a system is run on before it ships, to catch anything that got worse. For a search system, the cases are queries whose results have been judged for relevance.

Two rankers meet there. A **baseline** is a simple method, or the system already in use, scored on the same data with the same measure as anything new. The comparison shows whether the new one is worth its cost. Here the baseline is the ranker the store runs today.

A **candidate ranker** is a new or changed ranking system being tested against the one now in use. It takes over only if it passes the test. Each ranker produces a [run](#score-every-test-query), its rankings for every query in the set. Comparing the runs' means isn't enough, because a change can raise the average and still make some queries worse. TREC, the Text REtrieval Conference's shared evaluations of search systems, built a task around that risk in its 2013 Web track, scoring each system's wins and losses per query against a baseline ([Collins-Thompson et al., 2014](https://trec.nist.gov/pubs/trec22/papers/WEB.OVERVIEW.pdf)). So diff the two runs: one row per query, with the baseline's score, the candidate's score and the change. Then count the wins, losses and ties, and read the losses.

The baseline is BM25 and the candidate is semantic retrieval, both scored with [nDCG@10](#score-one-ranking) on the test queries. The example builds the diff with pandas, and its tests come from `lib.significance`, which [chapter 3](#compare-runs-in-a-harness) builds by hand. Those tests are a [permutation test](#permutation-test-on-queries) and a [paired t-test](#paired-t-test-on-queries). A [bootstrap interval](#report-the-size-of-a-gap) sits beside them, at the confidence level that matches the threshold. The bootstrap and the permutation test resample at random, so `lib.significance` seeds SciPy with `rng` ([chapter 3](#permutation-test-on-queries)).

[Example: diff-semantic-against-bm25](../examples/diff-semantic-against-bm25.py)

Semantic retrieval raises the mean nDCG@10 from {{out:diff-semantic-against-bm25:bm25 ndcg@10}} to {{out:diff-semantic-against-bm25:semantic ndcg@10}}, a change of {{out:diff-semantic-against-bm25:mean change}}. Against the threshold of {{out:diff-semantic-against-bm25:threshold}}, the permutation test gives {{out:diff-semantic-against-bm25:permutation test p}}. Is the change established? {{out:diff-semantic-against-bm25:established}}. Beside it, the paired t-test gives {{out:diff-semantic-against-bm25:paired t-test p}}, and the 95% interval runs from {{out:diff-semantic-against-bm25:95% interval}}.

The losses are where you learn something. Semantic retrieval wins on {{out:diff-semantic-against-bm25:wins}} queries, loses on {{out:diff-semantic-against-bm25:losses}} and ties on {{out:diff-semantic-against-bm25:ties}}, and its largest loss is {{out:diff-semantic-against-bm25:largest loss}}. Two of the losses give a size in inches, `48 inch kitchen hood` and `48" sliding single track , barn door for laundry`: two queries, not a pattern. [Chapter 6](#embeddings-match-digits) tests the pattern on every query with a digit.

**Working rule:** Keep a regression set of judged queries that nothing is ever tuned on, and run every candidate against the baseline on it. List your planned comparisons first, and report each with its permutation p-value, its t-test and its interval. Count wins, losses and ties, and read every loss before you ship. When the losses seem to share a pattern, check it on train queries before you act on it, then fix that kind of query or send it to the baseline.

## Weigh losses more than wins with URisk {#weigh-losses-with-urisk}

[The per-query diff](#diff-runs-per-query) counts the losses, but the mean change still treats a query that got worse by 0.1 and one that got better by 0.1 as cancelling out. A store may not see it that way: a shopper who found a product yesterday and can't find it today has met a regression, and a slightly better ranking elsewhere doesn't repay them. Risk-sensitive evaluation is a way to compare a new search system with the current one, counting a query made worse more heavily than a query made better. It favours changes that improve results without badly hurting any query.

URisk is a score that compares a new search system with a baseline: the average of the per-query differences, after every drop is multiplied by a penalty. A system that hurts some queries badly can score low even when its plain average has gone up. URisk was the risk-sensitive measure of the [TREC 2013 Web track](https://trec.nist.gov/pubs/trec22/papers/WEB.OVERVIEW.pdf). For each query q, let Δ(q) be the candidate's score minus the baseline's. Add up the gains on the queries that improved, subtract the losses on the queries that got worse, counted α + 1 times, and divide by the number of queries N:

```text
URisk = (1 / N) × [ sum of Δ(q) over improved queries  −  (α + 1) × sum of |Δ(q)| over hurt queries ]
```

The track describes this as "weighting losses α + 1 times as heavily as successes", and α = 0 gives the plain average change (Collins-Thompson et al., section 4.3). The track's overview prints the loss term with Δ(q) itself, which is negative on a hurt query. We use its size, |Δ(q)|, the only reading under which α = 0 gives the average, as the overview says. α is a choice, not a fact. We use α = 1, so each loss counts double.

Compare two candidates against BM25. The first is full semantic retrieval, with all 768 numbers of each [embedding](#search-by-meaning) from `Snowflake/snowflake-arctic-embed-m-v1.5`. The second keeps only the first 128 numbers, a sixth of the memory. That is below the 256 dimensions the model's card documents, and [chapter 6](#truncate-dimensions-test-loss) rejected 128 on the train queries. We use it because on the test queries it trades gains on some queries for losses on others, which is what URisk is for. Chosen for how it behaves on test, it is exploratory, not a planned comparison. URisk takes a few lines; run it on both candidates:

[Example: urisk-of-two-candidates](../examples/urisk-of-two-candidates.py)

Full semantic retrieval's mean change is {{out:urisk-of-two-candidates:semantic mean change}}, and its URisk is {{out:urisk-of-two-candidates:semantic urisk with alpha 1}}. Its {{out:urisk-of-two-candidates:semantic losses}} losses are small, the largest {{out:urisk-of-two-candidates:semantic largest loss}}, so doubling them costs little.

The cheaper ranker's mean change is {{out:urisk-of-two-candidates:semantic 128 mean change}}, but with losses counted double its URisk is {{out:urisk-of-two-candidates:semantic 128 urisk with alpha 1}}. It wins {{out:urisk-of-two-candidates:semantic 128 wins}} queries and loses {{out:urisk-of-two-candidates:semantic 128 losses}}, and its largest loss is {{out:urisk-of-two-candidates:semantic 128 largest loss}}. Its mean hides that trade: better results on some queries, paid for with worse results on others.

Its permutation test gives {{out:urisk-of-two-candidates:semantic 128 permutation test p}}, the paired t-test {{out:urisk-of-two-candidates:semantic 128 paired t-test p}}, and the 95% interval runs from {{out:urisk-of-two-candidates:semantic 128 interval}}.

Some of its losses may be products nobody judged, since its [judged@10](#score-every-test-query) is {{out:urisk-of-two-candidates:semantic 128 judged@10}}, against {{out:urisk-of-two-candidates:bm25 judged@10}} for BM25 and {{out:urisk-of-two-candidates:semantic judged@10}} for full semantic retrieval. [The next section](#judge-new-results) checks.

URisk describes risk without testing it. Dinçer et al. define a related measure, TRisk, that "is a linear transformation of the t statistic", so it can be tested like the [paired t-test](#paired-t-test-on-queries) ([Dinçer et al., 2014](https://eprints.gla.ac.uk/95215)).

**Working rule:** Report URisk with α = 1 next to the mean change for every candidate. Don't ship a candidate whose URisk is negative, whatever its mean, and read its losses to find out why. Raise α when failures are expensive, and report URisk separately on the store's most frequent queries. Use α = 0 only when a loss on one query is no worse than a gain on another.

## Judge the products a new ranker surfaces {#judge-new-results}

A new ranker's losses, such as the cheaper ranker's in [the URisk example](#weigh-losses-with-urisk), may come from gaps in the judgments, covering only the products that earlier systems found. WANDS, the source of the store's judgments, judged only what earlier systems found ([chapter 2](#pooled-judgments)). A ranker that differs from them surfaces products nobody judged, and the metrics give each one [grade](#store-data) 0, so its score may be too low, or exactly right. You can't tell which until someone judges them. The WANDS authors warn that gaps like these weaken an evaluation "incompleteness in Product Search dataset does negatively impact the discriminative power of the evaluation" ([Chen et al., 2022](https://easychair.org/publications/preprint/wm4R)).

[Chapter 2](#unjudged-results) counts unjudged products with judged@10. For testing a change, one more step helps. A sensitivity check is a repeat of an analysis under different assumptions, to see whether the conclusion changes. If the result holds in every case tried, it can be trusted more; if it flips, it rests on the assumption.

Here the check rescores both runs under two scenarios, one favouring each side. In one, every unjudged product in the baseline's top 10s is exact; in the other, every unjudged product in the candidate's. Both runs are scored with the same judgments in each scenario, because nDCG's ideal ranking is built from every judgment for the query: a product judged exact raises the ideal, and so lowers the score of every run that doesn't show it. The scenarios aren't bounds, since the true judgments could mix the two. If the leader changes between them, the judgments can't decide yet.

The cheaper semantic retrieval from [the URisk example](#weigh-losses-with-urisk), which keeps 128 of each embedding's 768 numbers, lost {{out:urisk-of-two-candidates:semantic 128 losses}} of the store's test queries against BM25. Before you read anything into those losses, run the check:

[Example: unjudged-score-range](../examples/unjudged-score-range.py)

Does the leader change? {{out:unjudged-score-range:leader changes, semantic 128 against bm25}}. So the judgments can't settle the comparison yet. As judged, the cheaper ranker leads, {{out:unjudged-score-range:as judged, semantic 128}} to {{out:unjudged-score-range:as judged, bm25}}.

If BM25's unjudged products were exact, BM25 would lead, {{out:unjudged-score-range:bm25's unjudged exact, bm25}} to {{out:unjudged-score-range:bm25's unjudged exact, semantic 128}}. If the cheaper ranker's were, it would lead, {{out:unjudged-score-range:semantic 128's unjudged exact, semantic 128}} to {{out:unjudged-score-range:semantic 128's unjudged exact, bm25}}.

BM25's top 10s hold {{out:unjudged-score-range:unjudged pairs in the top 10, bm25}} unjudged pairs, and the cheaper ranker's hold {{out:unjudged-score-range:unjudged pairs in the top 10, semantic 128}}. The comparison waits on {{out:unjudged-score-range:pairs to judge, semantic 128 against bm25}} judgments, a small bill next to the cost of shipping the wrong ranker.

Don't guess what the judges will say. On an old TREC collection, Voorhees et al. judged new pools of documents from neural and BM25 runs, and found that the great majority of the new documents were not relevant ([Voorhees et al., 2022](https://arxiv.org/abs/2201.11086)). But that collection was pooled deeply from many systems, and WANDS was built differently. Human judgments are the reference. Judgments from a large language model (LLM) are cheaper. [Chapter 4](#fill-unjudged-with-llm-grades) fills the store's unjudged pairs with them as a diagnostic, and has people judge the pairs whenever the filled grades change a verdict or the order of two rankers. Thomas et al. raise a risk that matters when you test changes: labels made by an LLM may favour rankers that use an LLM themselves ([Thomas et al., 2024](https://arxiv.org/abs/2309.10621)).

**Working rule:** For every candidate, compute judged@10 for both runs and rescore them under the two scenarios. When the leader changes, judge the unjudged pairs before you compare, and add the new judgments to the regression set for good, so that it covers every ranker you have tested. When the leader holds in both scenarios, the unjudged products are unlikely to reverse the comparison.

## Keep the test queries out of every choice {#keep-test-queries-held-out}

The test queries in [the regression set](#diff-runs-per-query) are held out, and held-out queries give an honest score only if nothing was chosen by looking at them. Training on test queries is the obvious mistake. Choosing on them is the subtle one: try several settings, keep the one that scores best on them, and report that score. The winner is partly the best setting and partly the luckiest on those particular queries, so its score is too high. Dwork et al. state the risk: "Reusing a holdout set adaptively multiple times can easily lead to overfitting to the holdout set itself" ([Dwork et al., 2015](https://arxiv.org/abs/1506.02629)). The damage can be smaller than feared. When ImageNet's test set was rebuilt, classifiers lost accuracy, but Recht et al.'s results suggest that adaptivity doesn't cause the drops: the new images were harder ([Recht et al., 2019](https://arxiv.org/abs/1902.10811)). In our judgement, a set of {{out:load-the-store:test queries}} queries leaves little room, and every look counts.

The change is a blend of BM25 and semantic retrieval with one weight, the share given to semantic retrieval. [Chapter 7](#tune-blend-on-train) calls it α, a different α from URisk's, and tunes it on the train queries with weighted reciprocal rank fusion, over 0, 0.1, … 1. Choose the semantic weight both ways, the right way on train queries and the wrong way on test queries, and report each choice on the test queries. These test scores show the bias; they are exploratory, not a planned comparison. Then measure how much choosing on the reported queries inflates their score, without touching the test queries again: split the train queries at random, 1,000 times, into 30 to choose on and 20 to report on, and compare the 20 reported queries' score when the weight is chosen on the 30 with their score when it is chosen on the 20 themselves.

[Example: tuning-on-test-inflates](../examples/tuning-on-test-inflates.py)

Choosing the weight on the test queries flatters the blend. Chosen there, the semantic weight is {{out:tuning-on-test-inflates:semantic weight chosen on test}}, and the blend scores {{out:tuning-on-test-inflates:test ndcg@10, weight chosen on test}}.

Chosen on train, it is {{out:tuning-on-test-inflates:semantic weight chosen on train}}, and the blend scores {{out:tuning-on-test-inflates:test ndcg@10, weight chosen on train}} on the test queries, against {{out:tuning-on-test-inflates:semantic alone, test ndcg@10}} for semantic retrieval alone. Only that train-chosen score fairly estimates how the blend does on queries it wasn't chosen on. [Chapter 7](#report-blends-on-test) tests the train-chosen blend against semantic retrieval and finds no improvement.

The random splits put a number on the bias. On report sets of 20 queries, choosing on the queries you report adds {{out:tuning-on-test-inflates:average inflation, 20 reported queries}} to nDCG@10 on average, with {{out:tuning-on-test-inflates:settings tried}} settings to choose from. That gain appears in the report and nowhere else. Each extra setting you try is another chance for a lucky winner.

**Working rule:** Choose every setting on train queries, including which candidate to take forward. Look at the test queries once per decision, and log each look: what you compared and what you chose. When a test set has guided many decisions, move it to the train side and judge a fresh set of test queries.

## Run an A/B test {#run-an-ab-test}

Offline tests measure rankings against judgments, but the store earns from shoppers. An **A/B test**, or controlled experiment, compares two versions of something, such as a web page, by giving each to a random share of the users and measuring the same thing for both. Because the shares are random, a difference larger than chance would explain can be put down to the change. What to measure, the metric, is chosen before the test starts ([Kohavi et al., 2009](https://exp-platform.com/Documents/controlledExperimentDMKD.pdf)).

The **control** is the group in an experiment that keeps the current version, while the treatment group gets the change. Comparing the two gives an estimate of what the change did. For the store's switch, the control would keep BM25 and the treatment would get semantic retrieval. Experimentation and A/B Testing gives the full method, in [Tell a difference from noise](https://rollingedition.com/experimentation-and-ab-testing/s/tell-a-difference-from-noise) and [Assign users and check the split](https://rollingedition.com/experimentation-and-ab-testing/s/assign-users-and-check-the-split).

Three checks make the result trustworthy. First, test the setup itself. An **A/A test** is an experiment in which both groups get the same version, so any difference it finds comes from chance or from a fault in the setup. Repeated, it shows how often the setup reports a winner when there is none. It should reject the null hypothesis about 5% of the time at a 95% confidence level (Kohavi et al., 2009). Far more than 5% points to a broken setup.

Second, read the result once, at the size you planned. **Peeking** is checking an experiment's results while it is still running and stopping as soon as they look significant, with a test planned for a single look. Each extra look is another chance to be fooled by noise, so false positives become more common. Peeking inflates their rate, the type-I error rate, considerably ([Kohavi et al., 2022](https://exp-platform.com/abtestingintuitionbusters/)).

Third, check that the groups came out the size you planned. A **sample ratio mismatch** (SRM) is when an experiment's group sizes differ from the planned split by more than chance explains, such as 52/48 instead of 50/50 over many users. It signals a fault, so the results shouldn't be trusted until the cause is known. Users may have gone missing from one group or been added to it unevenly, and "Ignoring the SRM without knowing the root cause may result in a bad product modification appearing to be good" ([Fabijan et al., 2019](https://www.microsoft.com/en-us/research/?p=651990)).

Once the checks pass, read the result. The **treatment**, in an experiment, is the change being tested, such as a new ranking or price, and also the group that gets it. Its results are compared with those of the control, the group that keeps the current version. For a conversion metric, the share of shoppers who buy, that means comparing two proportions. With rates p_A for the control and p_B for the treatment, over n shoppers in each group, and p̄ their average:

```text
z = (p_B − p_A) / sqrt( p̄ × (1 − p̄) × 2 / n ),   p-value = 2 × P(Z > |z|)
```

Simulate {{out:aa-tests-with-peeking:simulated A/A tests}} A/A tests under stated assumptions, to see what peeking does: 2,000 shoppers a day in each group, 5% buying, each test planned for 14 days. Read each one at its planned end, and also every day, stopping at the first p-value below 0.05. Then check one split for a mismatch.

[Example: aa-tests-with-peeking](../examples/aa-tests-with-peeking.py)

Checking every day makes far more A/A tests look significant. Read at the planned end, the share that come out significant is {{out:aa-tests-with-peeking:significant at the planned end}}, close to the 0.05 the threshold promises. Checked daily, the share that look significant on some day rises to {{out:aa-tests-with-peeking:significant on some day, checked daily}}, though neither group's search changed. For a split planned 50/50 that comes out 28,000 to 27,100, a binomial test of 27,100 out of 55,100 shoppers against one half gives a p-value {{out:aa-tests-with-peeking:sample ratio mismatch p}}: chance almost never produces a gap that size.

![Checked every day, the share of A/A tests declared significant on some day climbs well past the planned 0.05.](../examples/figures/peeking-false-positives.svg "The share of simulated A/A tests declared significant on some day so far, by day, against the planned 0.05")

[Example: figure-peeking-false-positives](../examples/figure-peeking-false-positives.py)

{{fig:peeking-false-positives}} draws that share day by day. The solid line never falls, since a test once declared stays declared, and it ends at {{out:figure-peeking-false-positives:significant on some day, checked daily}} at the planned end, against the dashed 0.05.

A p-value is often misread: 0.05 doesn't mean a 5% chance that the result is a false positive; Kohavi et al. (2022) call that "a very common misunderstanding". It is the chance of data at least this extreme if the change did nothing.

**Working rule:** Before the test, choose the primary metric and the guardrails that must not get worse, and size the test ([with power](#size-tests-with-power)). Run an A/A test on the same setup first. Check the sample ratio before you read any result, and read the result once, at the planned size. If you must watch a test as it runs, use a sequential method built for continuous monitoring, such as always-valid p-values ([Johari et al., 2015](https://arxiv.org/abs/1512.04922)).

## Size the test with power {#size-tests-with-power}

Reading [an A/B test](#run-an-ab-test) once, at its planned size, means planning that size first, from the test's power. **Power**, in statistics, is the chance that a test detects a real effect of a given size. It grows with the number of independent observations, and a test with low power will often miss an effect that is there. When such a test does come out significant, it tends to exaggerate: "a statistically significant finding with low power is likely to highly exaggerate the size of the effect" ([Kohavi et al., 2022](https://exp-platform.com/abtestingintuitionbusters/)). So decide the size before the test starts, from two numbers: how much the metric varies between users, and the smallest change worth detecting. More variance needs more users. A smaller change needs many more, because the change enters squared. Experimentation and A/B Testing works through sizing in full in [Size a test before it starts](https://rollingedition.com/experimentation-and-ab-testing/s/size-a-test-before-it-starts).

For two groups, 95% confidence and 80% power, Kohavi et al. give a rule of thumb, with σ² the metric's variance and Δ the change to detect ([Kohavi et al., 2009](https://exp-platform.com/Documents/controlledExperimentDMKD.pdf)):

```text
users per group ≈ 16 × σ² / Δ²
```

The 16 comes from the normal distribution: 2 × (z for 97.5% + z for 80%)², about 2 × (1.96 + 0.84)². For 90% power, they replace 16 with 21. SciPy computes the coefficient, and the code checks the rule against their two worked examples: revenue per user with a mean of $3.75 and a standard deviation of $30, and a conversion rate of 5%, each with a 5% relative change to detect. The store's data, from WANDS, has no sales figures, so the code assumes the store converts at 5% too.

[Example: sample-size-from-power](../examples/sample-size-from-power.py)

Halve the change and you need four times the users: at the store's assumed 5% conversion, a 2% change takes {{out:sample-size-from-power:users per group for a 2% change}} users per group and a 1% change takes {{out:sample-size-from-power:users per group for a 1% change}}.

The coefficient is {{out:sample-size-from-power:coefficient for two groups}}, and the revenue and conversion examples need {{out:sample-size-from-power:users per group, revenue}} and {{out:sample-size-from-power:users per group, conversion}} users per group, matching the paper's figures of over 409,000 and under 122,000.

The same arithmetic says what the [regression set](#diff-runs-per-query) can detect. Both rankers score the same queries, so the test works on one sample of per-query differences instead of two groups, and the coefficient halves, to {{out:queries-needed-for-power:coefficient for paired queries}}. Take σ as the spread of those differences between two close rankers: semantic retrieval and the [hybrid run](#fuse-with-rrf) that fuses it with BM25.

[Example: queries-needed-for-power](../examples/queries-needed-for-power.py)

The per-query changes have a spread of {{out:queries-needed-for-power:spread of per-query changes}}, so with {{out:load-the-store:test queries}} test queries the regression set detects a change of {{out:queries-needed-for-power:smallest change 30 queries detect}} in nDCG@10 with 80% power. A change of 0.01 would need {{out:queries-needed-for-power:queries needed for a change of 0.01}} queries.

![Power rises with the change and with the queries: the larger query set reaches 0.8 power at a far smaller change than the test queries do.](../examples/figures/power-curve.svg "Power by the normal-approximation formula against the change in nDCG@10, for the test queries and for the larger query set, with the planned 0.8 dashed")

[Example: figure-power-curve](../examples/figure-power-curve.py)

{{fig:power-curve}} draws power against the change for the test queries in the accent, and, marked with squares, for the {{out:figure-power-curve:queries needed for a change of 0.01}} queries a change of 0.01 needs. The dashed line marks 0.8: by the formula, the test queries' line reaches it at {{out:figure-power-curve:smallest change 30 queries detect}}, and the larger set's line reaches it at {{out:figure-power-curve:smallest change for the larger query set}}, the change it was sized for. The t-test itself falls a little short, as the next simulation shows.

`scipy.stats.power` checks the arithmetic by simulation, drawing normally distributed differences: at that change, the paired t-test has a simulated power of {{out:queries-needed-for-power:simulated power at that change}}. Is that below the planned 0.8? {{out:queries-needed-for-power:simulated power below the planned 0.8}}, because the formula uses the normal distribution where the t-test, on the test queries, uses the wider t-distribution. The real differences aren't normal, so the simulation checks the formula, not the data. When you add queries, add many and judge each shallowly: Webber et al. found that, for the same judging effort, many queries judged shallowly give more statistical power than a few judged deeply ([Webber et al., 2008](https://people.eng.unimelb.edu.au/ammoffat/abstracts/wmz08cikm.html)).

**Working rule:** Size every A/B test before it starts. If it needs more users than the store sees in a few weeks, test a bigger change, use a metric that varies less, or adjust the metric with each user's data from before the test. On Bing's experiments, Deng et al. report that this "can reduce variance by about 50%" ([Deng et al., 2013](https://exp-platform.com/cuped/)); how much it saves depends on how well a user's past behaviour predicts the metric. Offline, compute the smallest change your regression set can detect, and add queries when your changes are smaller. Fix the number in advance: adding queries until a power estimate says you have enough biases you toward finding significance (Webber et al.).

## Interleave two rankings with team draft {#team-draft-interleaving}

An [A/B test](#run-an-ab-test) shows each group a different ranking, so differences between shoppers add noise. **Interleaving** is a way to compare two search rankings with real users: each person sees one list that mixes results from both, and the ranking whose results get more clicks wins. It usually needs far less traffic than an A/B test. [Chapelle et al. (2012)](https://www.cs.cornell.edu/people/tj/publications/chapelle_etal_12a.pdf) measured how much less at three search engines. Each search is one such contest, and the wins are counted over many. Joachims designed it so that "the combined ranking gives (almost) equal presentation bias to both search engines" ([Joachims, 2003](https://cs.cornell.edu/~tj/publications/joachims_02b.pdf)): neither ranker's products sit systematically higher. Interleaving answers a narrower question than an A/B test: which of two rankings users prefer, not an absolute number for either ([Hofmann et al., 2016](https://www.microsoft.com/en-us/research/publication/online-evaluation-information-retrieval/)).

**Team draft** is a way to interleave two search rankings, showing users one list mixed from both to see whose results they click more. The rankings take turns adding their best result not yet in the list, like captains picking teams, and each click counts for the ranking that added the result. In the original ([Radlinski et al., 2008](https://cs.cornell.edu/~tj/publications/radlinski_etal_08b.pdf), Algorithm 2), each ranker is a team. The team with fewer picks goes next, and a coin flip decides when both have the same number. Radlinski et al. show that under team draft, "a randomly clicking user will always produce equally many preferences for A as for B in expectation", which an earlier method didn't guarantee.

Interleave the store's semantic retrieval and BM25 for the test query `clear shower curtain`. Team draft fits in a few lines, with a seeded generator for its coin flips, and the code checks that `lib.experiments` returns the same list:

[Example: team-draft-one-query](../examples/team-draft-one-query.py)

Team draft always gives each ranker 5 places of a ten-place list; the coin flips decide which places. A product both rankers place high appears once, credited to whichever team took it first, so neither ranker gets credit twice for the same product. For this query, one of the shower curtain hooks that BM25 ranks ([chapter 1](#rank-with-bm25)) enters, at the bottom, as BM25's last pick. A shopper's clicks on semantic retrieval's picks count for semantic retrieval, clicks on BM25's picks count for BM25, and the team with more clicks wins the search.

**Working rule:** Use team-draft interleaving to compare two rankers online when you need to know which one users prefer, with fewer searches than an A/B test. Use an A/B test instead when you need an absolute number, such as revenue, or when the change isn't in the ranking. By our reasoning, an interleaved list can't show the effect of latency, page layout or a different number of results.

## Rehearse interleaving with simulated shoppers {#simulate-interleaving-with-clicks}

WANDS, the source of the store's data, has no clicks, so the store can't run [team-draft interleaving](#team-draft-interleaving) on real shoppers, but it can rehearse with simulated ones. A **click model** is a statistical model of how people scan and click a list of search results: it gives the probability of a click on each one, from such things as its position and its relevance. It's used to estimate relevance from clicks, to simulate users and to build search metrics. Chuklin et al. describe both uses ([Chuklin et al., 2015](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/chuklin-introduction-2015.pdf)).

The **cascade model** says users read from the top and "leave as soon as they see a worthwhile document" ([Craswell et al., 2008](https://www.microsoft.com/en-us/research/?p=156688); see [chapter 2](#clicks-are-not-judgments)). The standard simulation follows it: draw a query uniformly at random, walk down its list, click each product with a probability that depends on its grade, and after a click, leave with another probability that depends on the grade ([Oosterhuis and de Rijke, 2018](https://arxiv.org/abs/1809.08415)). Research on interleaving tests its methods this way, with clicks simulated from labelled data ([Hofmann et al., 2011](https://dare.uva.nl/id/628c8aaf-9dec-4c98-a3d8-b6bbf3962581)).

The probabilities are assumptions. Oosterhuis and de Rijke's Table 2 gives a "navigational" user for five grades, one looking for a single highly relevant result, which we call the navigational shopper. We map irrelevant, partial and exact to that user's lowest, middle and highest grades, count unjudged products as irrelevant, as the metrics do, and draw every query equally often. The values live in one place, `lib.experiments`:

| Grade | Click | Stop after click |
| --- | --- | --- |
| Exact | {{out:simulated-interleaving-verdict:exact click probability}} | {{out:simulated-interleaving-verdict:exact stop probability}} |
| Partial | {{out:simulated-interleaving-verdict:partial click probability}} | {{out:simulated-interleaving-verdict:partial stop probability}} |
| Irrelevant | {{out:simulated-interleaving-verdict:irrelevant click probability}} | {{out:simulated-interleaving-verdict:irrelevant stop probability}} |

Send one such shopper down the team-draft list for `clear shower curtain`, by hand:

[Example: one-simulated-shopper](../examples/one-simulated-shopper.py)

The shopper's clicks count {{out:one-simulated-shopper:clicks for semantic}} for semantic retrieval and {{out:one-simulated-shopper:clicks for bm25}} for BM25, so the verdict for this search is {{out:one-simulated-shopper:this search goes to}}. Simulate 10,000 interleaved searches, with a fixed seed, for two pairs: semantic retrieval against BM25, and the [hybrid run](#fuse-with-rrf) against semantic retrieval. A sign test asks whether wins outnumber losses by more than chance; [Radlinski et al.](https://cs.cornell.edu/~tj/publications/radlinski_etal_08b.pdf) use "a binomial sign test", leaving ties out. Read the verdict at 100, 1,000 and 10,000 searches:

[Example: simulated-interleaving-verdict](../examples/simulated-interleaving-verdict.py)

Small samples swing. For semantic retrieval against BM25, a large gap offline, the verdict reads {{out:simulated-interleaving-verdict:semantic against bm25, 100 searches}} at 100 searches and {{out:simulated-interleaving-verdict:semantic against bm25, 1,000 searches}} at 1,000. For the hybrid against semantic retrieval, it reads {{out:simulated-interleaving-verdict:hybrid against semantic, 100 searches}} at 100 searches and {{out:simulated-interleaving-verdict:hybrid against semantic, 1,000 searches}} at 1,000, which is why you fix the number of searches before the test starts.

At 10,000 searches the hybrid's verdict reads {{out:simulated-interleaving-verdict:hybrid against semantic, 10,000 searches}}. That doesn't overturn [chapter 3](#compare-runs-in-a-harness)'s finding of no established difference: with ever more simulated clicks on the same {{out:load-the-store:test queries}} queries, the sign test measures only click noise, so any fixed gap becomes significant.

The hybrid's verdict at 100 searches also rests on a detail that carries no information. The hybrid fuses BM25, and `lib.lexical` orders equal BM25 scores by `product_id`. Order them the other way, an equally arbitrary rule, and the same seed reads {{out:simulated-interleaving-verdict:hybrid with bm25 ties reversed against semantic, 100 searches}} at 100 searches. Does the verdict at 0.05 change? {{out:simulated-interleaving-verdict:hybrid against semantic, verdict at 100 searches changes with bm25 ties reversed}}. Reversing BM25's ties changes some of the hybrid's lists, so the simulated shoppers see other products, and every random draw after the first changed list can shift. A verdict that a tie rule can flip is luck, not a finding about the rankers.

Three limits keep this a rehearsal. The clicks come from the same grades nDCG@10 uses, so interleaving tends to agree with nDCG@10; it adds no evidence about the rankers. Every search comes from the same {{out:load-the-store:test queries}} queries, so the sign test speaks for these queries only. And real shoppers aren't this model. Deffayet et al. studied what happens when the ranker that produced a click log changes, and found that click models are sensitive to that change ([Deffayet et al., 2023](https://dare.uva.nl/id/4f8740ca-2677-4a9a-bb04-9475ceafb007)). On real traffic at three search engines, interleaving agreed with expert judgments whenever both were significant, and needed "approximately 1–2 orders of magnitude less data than absolute metrics" ([Chapelle et al., 2012](https://www.cs.cornell.edu/people/tj/publications/chapelle_etal_12a.pdf)). By our reasoning, the simulation can't show that advantage, because its shoppers all behave alike.

**Working rule:** Rehearse an interleaving test in simulation to check your code and your sign test. Treat any count of searches it suggests as only as good as the assumed shopper, and rerun a simulated verdict with ties broken the other way before you read anything into it. Never report a simulated verdict as evidence about a ranker. On real traffic, fix the number of searches in advance and decide with a sign test.

## Find the cause when offline and online disagree {#offline-online-disagree}

[Simulated shoppers](#simulate-interleaving-with-clicks) click by the same grades nDCG@10 uses, so they tend to agree with it; real shoppers need not. Offline metrics sometimes predict online results well. In one e-commerce study of 36 offline metrics, the best one agreed with online results on which of two ranking models was better, under a business metric, up to 97% of the time ([Wang et al., 2023](https://www.amazon.science/publications/how-well-do-offline-metrics-predict-online-performance-of-product-ranking-models)). Another e-commerce team found that offline ranking metrics "can show significant inconsistency with online performance, and can even be misleading" ([Huzhang et al., 2020](https://arxiv.org/abs/2003.11941)). Both are industry studies on their own traffic, which nobody outside can reproduce. When two systems perform about equally, different metrics often disagree with one another ([Hofmann et al., 2016](https://www.microsoft.com/en-us/research/publication/online-evaluation-information-retrieval/)).

Disagreements have causes you can check. The judgments may miss products the online winner shows, which [the sensitivity check](#judge-new-results) looks for. The change may act outside the ranking, on speed or layout. Or the online metric may measure something other than success. On an academic search engine, [Radlinski et al. (2008)](https://cs.cornell.edu/~tj/publications/radlinski_etal_08b.pdf) found that clicks per query, like seven other absolute usage metrics, didn't reliably reflect retrieval quality at the sample sizes they studied.

The store can simulate an A/B test with the navigational shopper from [the interleaving rehearsal](#simulate-interleaving-with-clicks): 5,000 searches on BM25 as the control and 5,000 on semantic retrieval as the treatment, all on test queries. Measure clicks per search, and the share of searches with a click on an exact product. Then repeat with Table 2's "perfect" user, the perfect shopper, mapped the same way, who reads all ten results, clicks every exact product and never leaves early. Which ranker do you expect to win more clicks per search, and would every shopper agree?

[Example: clicks-per-search-misleads](../examples/clicks-per-search-misleads.py)

Does clicks per search reverse between shoppers? {{out:clicks-per-search-misleads:clicks per search reverses between shoppers}}. Its sign depends on how shoppers behave, so on its own it can't measure success. The navigational shopper gets {{out:clicks-per-search-misleads:navigational shopper, bm25 clicks per search}} clicks per search on BM25 and {{out:clicks-per-search-misleads:navigational shopper, semantic clicks per search}} on semantic retrieval, with a p-value of {{out:clicks-per-search-misleads:navigational shopper, clicks per search p}}, while the perfect shopper gets {{out:clicks-per-search-misleads:perfect shopper, semantic clicks per search}} on semantic retrieval against BM25's {{out:clicks-per-search-misleads:perfect shopper, bm25 clicks per search}}. A shopper who finds an exact product near the top clicks it and usually leaves, while one shown partial products clicks several, still looking.

Does the share of searches with an exact click reverse between shoppers? {{out:clicks-per-search-misleads:share of searches with an exact click reverses between shoppers}}. It favours semantic retrieval for the navigational shopper, {{out:clicks-per-search-misleads:navigational shopper, semantic share of searches with an exact click}} against {{out:clicks-per-search-misleads:navigational shopper, bm25 share of searches with an exact click}}, and for the perfect shopper it shows no clear difference, with a p-value of {{out:clicks-per-search-misleads:perfect shopper, share of searches with an exact click p}}, because that shopper clicks an exact product in {{out:clicks-per-search-misleads:perfect shopper, bm25 share of searches with an exact click}} of BM25's searches and {{out:clicks-per-search-misleads:perfect shopper, semantic share of searches with an exact click}} of semantic retrieval's, whenever the top 10 holds one.

One answer for every shopper would make clicks a measure of quality. They measure behaviour, and behaviour varies.

**Working rule:** When offline and online results disagree, find the cause before you trust either. Check that the online metric measures success, such as a purchase, and not activity. Check judged@10 on the online winner's results, and judge what is missing. Then decide on the online result of the metric you chose in advance, and add queries or judgments to the regression set so that it predicts better next time.

## Decide whether to ship {#decide-whether-to-ship}

A decision to ship combines the offline and online checks. Write the checklist down before you see any result, so that no single number can talk you into a change. We recommend these items, each with the section that shows it:

1. **An established offline gain on the regression set,** by the planned-comparison rule, with its t-test and interval ([per-query diff](#diff-runs-per-query)), against the strongest system you have. Armstrong et al. found that over a decade of published gains on TREC collections, "Baselines are generally weak, often being below the median original TREC system" ([Armstrong et al., 2009](https://people.eng.unimelb.edu.au/ammoffat/abstracts/amwz09cikm.html)).
2. **Losses read,** and URisk with α = 1 not negative ([URisk](#weigh-losses-with-urisk)).
3. **Judgments that cover both runs:** a leader that holds when either run's unjudged products count as exact, or new judgments where it doesn't ([unjudged products](#judge-new-results)).
4. **Human grades for the headline scores** of LLM-based rankers ([chapter 4](#llm-graded-verdicts)).
5. **Latency and cost within budget** ([chapter 9](#rerank-depth-from-budget)).
6. **Every setting chosen on train queries,** with each look at the test queries logged ([held-out queries](#keep-test-queries-held-out)).
7. **An online plan written in advance:** the primary metric and guardrails, the size from a [power calculation](#size-tests-with-power), an A/A test, a sample ratio check and no peeking ([A/B test](#run-an-ab-test)). Interleaving can screen candidates first ([team draft](#team-draft-interleaving)).

Take the first three items for the store's switch to semantic retrieval. Item 1 asks for an established gain, and the permutation test answers {{out:diff-semantic-against-bm25:established}}, with a mean change of {{out:diff-semantic-against-bm25:mean change}} and a 95% interval of {{out:diff-semantic-against-bm25:95% interval}}. Item 2, URisk with α = 1, is {{out:urisk-of-two-candidates:semantic urisk with alpha 1}}.

Item 3, judgments that cover both runs: if BM25's unjudged products were all exact, BM25 would score {{out:unjudged-score-range:bm25's unjudged exact, bm25}} and semantic retrieval {{out:unjudged-score-range:bm25's unjudged exact, semantic}}. Does the leader change? {{out:unjudged-score-range:leader changes, semantic against bm25}}. The online items wait for traffic.

**Working rule:** Ship when every offline item passes and the online test, sized in advance, shows a significant gain on the primary metric with no guardrail worse. When an offline item fails, fix it before going online, because online tests spend shoppers' time. When the online test is inconclusive at its planned size, keep the baseline.

## What goes wrong in production {#testing-changes-in-production}

A store tests change after change on live traffic, with real shoppers in place of simulated ones and the same regression set at every step.

**The dashboard invites peeking.** An experiment platform shows results every day, and a team that stops the first time a result looks significant gets far more than 5% false positives, as the [A/A simulation](#run-an-ab-test) shows. Fix the size in advance, or use a sequential method.

**The groups don't match the plan.** [Fabijan et al.](https://www.microsoft.com/en-us/research/?p=651990) collected the causes of sample ratio mismatches from several companies into a taxonomy. Check the split before you read any result, and don't trust the result until you know why the split is off.

**The regression set wears out.** Every decision made by looking at the test queries spends some of their independence ([Dwork et al., 2015](https://arxiv.org/abs/1506.02629)). Log each look, and refresh the test set with new queries and judgments when the log grows long.

**An LLM judge becomes the gate.** LLM judgments are cheap enough to score every candidate. Otero et al. found that significance tests on LLM judgments showed "an exceedingly high rate of false positives regarding statistical differences" ([Otero et al., 2025](https://arxiv.org/abs/2411.13212)). Before you ship on an LLM-judged gain, confirm it on human judgments ([chapter 4](#llm-graded-verdicts)).

**Ties move results.** Products with equal scores come back in whatever order a library's selection leaves them ([chapter 3](#measuring-search-in-production)), so a change that touches no score can still move a result. Do reversed BM25 ties change the store's [100-search interleaving verdict](#simulate-interleaving-with-clicks)? {{out:simulated-interleaving-verdict:hybrid against semantic, verdict at 100 searches changes with bm25 ties reversed}}. Break ties by an ID in every ranker, and rerun a result near its threshold with ties reversed before you act on it.

**Interleaving can't see the whole page.** We think a ranker that is slower, or that changes how many results appear, can win an interleaved test and still lose shoppers. Run an A/B test for changes like these.

**Working rule:** Automate the A/A test, the sample ratio check and the fixed test size in the experiment platform, keep a log of every look at the test queries, break ties by an ID, and confirm LLM-judged gains on human judgments.

## Decisions this chapter made {#testing-changes-decisions}

The reason for each default is in the section it links to.

- **The regression set is the {{out:load-the-store:test queries}} test queries with their judgments,** and every choice uses the {{out:load-the-store:train queries}} train queries ([held-out queries](#keep-test-queries-held-out)).
- **One planned comparison on the test queries,** semantic retrieval against BM25, established only by a permutation p-value below {{out:diff-semantic-against-bm25:threshold}}, with the t-test and a 95% interval beside it ([per-query diff](#diff-runs-per-query)). The 128-dimension ranker is exploratory, chosen for how it behaves on test ([URisk](#weigh-losses-with-urisk)).
- **Every candidate gets a per-query diff,** and its losses are read by hand.
- **URisk uses α = 1,** so each loss counts double. It is a judgement about how much a regression costs, and a store with expensive failures should raise it ([URisk](#weigh-losses-with-urisk)).
- **When the leader changes between the two unjudged scenarios, judge before you compare,** and keep the new judgments in the regression set ([unjudged products](#judge-new-results)).
- **Test queries are looked at once per decision,** and each look is logged ([held-out queries](#keep-test-queries-held-out)).
- **A/B tests are sized with 16σ²/Δ² before they start,** read once at that size, and preceded by an A/A test and a sample ratio check ([power](#size-tests-with-power)).
- **Interleaving uses team draft and a sign test** ([team draft](#team-draft-interleaving)).
- **Simulated shoppers follow a navigational cascade model mapped onto three grades,** with uniform query frequency, probabilities stated as assumptions in `lib.experiments` and a fixed seed for every simulation. Their verdicts rehearse a method and never count as evidence ([rehearsal](#simulate-interleaving-with-clicks)).
- **Clicks per search is not a success metric on its own.** Use a measure of success, such as a purchase ([offline and online](#offline-online-disagree)).
- **What the chapter showed:** Decide what would change your mind before you look, then look once.
