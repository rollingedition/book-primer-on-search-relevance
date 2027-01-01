---
chapter_id: hybrid-retrieval
---

# Hybrid retrieval

By the end of this chapter you can combine a lexical and a semantic ranking into one, either by adding normalized scores or by reciprocal rank fusion, tune how much each ranking counts on train queries, and decide with a paired test on test queries whether the combination beats the better of its two inputs.

[The store](#store-data) searches its furniture and home-goods catalog with two retrievers, and [chapter 1](#fuse-with-rrf) fused them into one ranking. That fusion didn't beat semantic retrieval alone: on the test queries it scored {{out:tuned-blends-on-test:unweighted rrf ndcg@10}} [nDCG@10](#score-one-ranking) against {{out:tuned-blends-on-test:semantic ndcg@10}} for semantic retrieval, a gap that [chapter 3's tests](#compare-runs-in-a-harness) don't establish either way. So the store needs to know whether a better mix can beat semantic retrieval, its best ranker so far and so the one to beat.

So this chapter first asks whether [BM25](#rank-with-bm25), the book's unstemmed baseline at bm25s's defaults, and [semantic retrieval](#search-by-meaning), embedded by the open model `Snowflake/snowflake-arctic-embed-m-v1.5`, fail on different queries. A blend can only help where they do, so the chapter then tunes two ways to blend them.

Industry search systems commonly pair the two. One semantic product-search model was built "to complement a lexical search engine in ad hoc product retrieval" ([Nigam et al., 2019](https://arxiv.org/abs/1907.00937)), and a social network's search engine uses embedding retrieval and keyword matching together to score documents ([Huang et al., 2020](https://arxiv.org/abs/2006.11632)).

The store has {{out:bm25-semantic-wins-by-query:train queries}} train queries for tuning and {{out:tuned-blends-on-test:test queries}} test queries for reporting. This chapter finds the queries each retriever wins and checks each alone. It then builds two blends. In this book, a **blend** is a way to merge two rankings for a query, one from keyword search and one from search by meaning, by adding up their scores or their ranks, with a weight that sets how much each counts. The chapter tunes that weight. Every analysis and every tuning step runs on the train queries. The chapter plans two comparisons on the test queries, made once, at the end: each tuned blend, the [weighted sum](#normalize-scores-before-adding) and [weighted reciprocal rank fusion](#tune-blend-on-train), against semantic retrieval.

## Find the queries each retriever wins {#queries-each-retriever-wins}

**Fusion** is combining the ranked results of several searches, such as keyword search and vector search, into one list. An item ranked well by more than one search rises, so the merged list can be better than any single search's.

**Hybrid retrieval** is search that combines keyword matching with matching by meaning, usually by running both for a query and merging their rankings into one. It can find documents that either one alone would miss. Fusing a lexical and a semantic retriever, as the store does, can only help if the two fail on different queries: if both put poor products first for a query, no mix of their rankings fixes it. Published studies find that they do. Embeddings miss rare entities and selective keywords that BM25 matches ([chapter 6](#codes-carry-no-weight)), and on a dataset built to test the limits of one embedding per text, BM25 finds what embeddings miss but loses most of its score when words are replaced with synonyms ([chapter 1](#search-by-meaning)). So the first check is per query, not on average.

Score both of the store's retrievers by [nDCG@10](#score-one-ranking) on every [train query](#store-data), keeping each one's top 100.

[Example: bm25-semantic-wins-by-query](../examples/bm25-semantic-wins-by-query.py)

Neither retriever wins every query. Semantic retrieval averages {{out:bm25-semantic-wins-by-query:semantic ndcg@10}} nDCG@10 against BM25's {{out:bm25-semantic-wins-by-query:bm25 ndcg@10}}, but BM25 still wins {{out:bm25-semantic-wins-by-query:bm25 better}} train queries to semantic retrieval's {{out:bm25-semantic-wins-by-query:semantic better}}, and {{out:bm25-semantic-wins-by-query:tied}} tie.

If you could choose the better of the two for each query, the mean would be {{out:bm25-semantic-wins-by-query:better of the two, chosen per query}}. That isn't a ceiling for fusion, which mixes the lists rather than choosing one, but it shows what the differences could be worth.

Next, see whether the two lists hold different products, and what share of each query's **exact** products (those the judges graded as fully matching) each list finds:

[Example: overlap-and-union-recall](../examples/overlap-and-union-recall.py)

The two top 10s share {{out:overlap-and-union-recall:products in both top 10s, mean}} products on average, so most of each is missing from the other. Fusion can't rank a product neither list holds, so each list's depth caps what fusion can reach. The union beats either list at both depths:

| Share of exact products retrieved | Top 20 | Top 100 |
| --- | --- | --- |
| BM25 | {{out:overlap-and-union-recall:bm25 top 20, share of exact products retrieved}} | {{out:overlap-and-union-recall:bm25 top 100, share of exact products retrieved}} |
| Semantic retrieval | {{out:overlap-and-union-recall:semantic top 20, share of exact products retrieved}} | {{out:overlap-and-union-recall:semantic top 100, share of exact products retrieved}} |
| Union of both | {{out:overlap-and-union-recall:union top 20, share of exact products retrieved}} | {{out:overlap-and-union-recall:union top 100, share of exact products retrieved}} |

Two train queries show the kinds of failure:

[Example: two-queries-two-winners](../examples/two-queries-two-winners.py)

For `butcher block island`, BM25's top 10 holds {{out:two-queries-two-winners:exact in bm25 top 10 for butcher block island}} exact products to semantic retrieval's {{out:two-queries-two-winners:exact in semantic top 10 for butcher block island}}. BM25 rewards products whose text contains all three words: kitchen islands with butcher-block tops. Semantic retrieval ranks prep tables and carts with butcher-block tops near the top too, and the judges graded those partial: the right material, but not the island the query asks for.

For `7qt slow cooker` it's the other way round: BM25's top 10 holds {{out:two-queries-two-winners:exact in bm25 top 10 for 7qt slow cooker}} exact and semantic retrieval's {{out:two-queries-two-winners:exact in semantic top 10 for 7qt slow cooker}}. The catalog has {{out:two-queries-two-winners:products containing 7qt}} products whose text contains `7qt` and {{out:two-queries-two-winners:products containing 7 qt}} that contain `7 qt`, so BM25 matches only `slow cooker` and ranks cookers of every size, while semantic retrieval puts 7-quart cookers first.

Those are single queries: they show a kind of failure, not its frequency. [The per-query count](#bm25-semantic-wins-by-query) lists the {{out:bm25-semantic-wins-by-query:queries where bm25 leads by 0.1 or more}} train queries where BM25 leads by 0.1 nDCG@10 or more. Most name a specific kind of product in two or more words that all have to match, and one, `malachi sled`, names a product line.

[Chapter 1](#search-by-meaning) found BM25 ahead on {{out:compare-lexical-semantic:of those, bm25 better}} of the {{out:compare-lexical-semantic:test queries with a size in inches}} test queries that give a size in inches, yet of the {{out:bm25-semantic-wins-by-query:queries with a digit}} train queries that contain a digit, BM25 wins {{out:bm25-semantic-wins-by-query:queries with a digit, bm25 better}}.

**Working rule:** Before you fuse, count per query where each retriever wins on your train queries, and check how many relevant products the union of their lists holds that the better one misses. Consider fusing when each wins a real share of queries and the union holds more relevant products than either list. That is necessary, not sufficient: next, [check each retriever alone](#check-each-retriever-before-fusing), and [test the tuned blend on held-out queries](#report-blends-on-test) before you adopt it.

## Check each retriever before you fuse {#check-each-retriever-before-fusing}

Knowing [where each retriever wins](#queries-each-retriever-wins) isn't enough: fusion gives each input a say in the final ranking, a weak input included. A study of hybrid search over 11 datasets found a “weakest link” effect: one weak retriever can substantially drag down the fused result's accuracy, so each should be checked before fusion ([Wang et al., PVLDB 2026](https://arxiv.org/abs/2508.01405)). So compare the retrievers' mean nDCG@10, with [judged@10](#unjudged-results) beside it. Then compare them query by query with a [**paired test**](#permutation-test-on-queries): how likely is a mean difference this large if the two were equally good? The book's test is the [permutation test](#permutation-test-on-queries), with the [paired t-test](#paired-t-test-on-queries) beside it.

Fuse BM25 and semantic retrieval as [chapter 1](#fuse-with-rrf) did, with reciprocal rank fusion (RRF): each product scores 1 / (60 + its rank) in each ranking, summed over the two, so each ranking gets an equal vote. Then split the train queries by winner and compare fusion with semantic retrieval alone:

[Example: fusion-gain-by-winning-retriever](../examples/fusion-gain-by-winning-retriever.py)

BM25's judged@10 is {{out:fusion-gain-by-winning-retriever:bm25 judged@10}} against {{out:fusion-gain-by-winning-retriever:semantic judged@10}} for semantic retrieval, so BM25's top 10s hold a few more products nobody judged, and [chapter 2](#unjudged-results) shows how those can lower a score. Semantic retrieval leads by {{out:fusion-gain-by-winning-retriever:semantic minus bm25, mean ndcg@10}} nDCG@10, with a permutation p-value of {{out:fusion-gain-by-winning-retriever:semantic minus bm25, permutation p}} and a t-test p-value of {{out:fusion-gain-by-winning-retriever:semantic minus bm25, t-test p}}. On the test queries, [chapter 3](#compare-runs-in-a-harness) establishes the same lead. So the store has a strong retriever and a weaker one.

Split by winner, fusion helps on average where BM25 wins and hurts where semantic retrieval wins:

| Queries where | Queries | Fusion better than semantic | Fusion worse than semantic | Mean change in nDCG@10 |
| --- | --- | --- | --- | --- |
| BM25 wins | {{out:fusion-gain-by-winning-retriever:bm25 wins, queries}} | {{out:fusion-gain-by-winning-retriever:bm25 wins, fusion better than semantic}} | {{out:fusion-gain-by-winning-retriever:bm25 wins, fusion worse than semantic}} | {{out:fusion-gain-by-winning-retriever:bm25 wins, mean change in ndcg@10}} |
| Semantic retrieval wins | {{out:fusion-gain-by-winning-retriever:semantic wins, queries}} | {{out:fusion-gain-by-winning-retriever:semantic wins, fusion better than semantic}} | {{out:fusion-gain-by-winning-retriever:semantic wins, fusion worse than semantic}} | {{out:fusion-gain-by-winning-retriever:semantic wins, mean change in ndcg@10}} |

Grouping queries by the winner builds this pattern in, since almost any mix helps where BM25 wins and hurts where it loses. What matters is the net change over all the train queries. Fusion differs from semantic retrieval by {{out:fusion-gain-by-winning-retriever:hybrid minus semantic, mean ndcg@10}} nDCG@10 on average, with a permutation p-value of {{out:fusion-gain-by-winning-retriever:hybrid minus semantic, permutation p}}. On these queries, equal votes gain nothing measurable.

The split uses the judgments to decide which retriever wins, so it diagnoses the pattern and can't pick a retriever for a live query, which has no judgments.

**Working rule:** Check each retriever alone on train queries, with judged@10 and a paired test, before you fuse. When one is weaker and wins fewer queries, don't give it an equal vote: weight it and [tune the weight](#tune-blend-on-train), or leave it out. Equal votes suit two retrievers of about the same quality.

## Normalize scores before you add them {#normalize-scores-before-adding}

The most direct way to give the weaker retriever, BM25 in the store, [a smaller say](#check-each-retriever-before-fusing) is to add the two retrievers' scores with a weight: α times the semantic score plus (1 − α) times the BM25 score. That is a convex combination of the two. A **convex combination** is a weighted sum whose weights are zero or more and add up to 1, such as 0.75 times one score plus 0.25 times another. The result always lies between the smallest and the largest of the values it combines. This chapter calls the store's version the weighted sum.

The sum only works if the scores are on comparable scales, and here they aren't: a [BM25](#rank-with-bm25) score has no fixed range and grows with the number and rarity of the query's words, while semantic retrieval's score, a cosine similarity, lies between −1 and 1. **Score normalization**, in search, is rescaling the scores that different search methods give, so that they share a common scale, such as 0 to 1, before they're combined. Without it, a method whose scores spread widely can outweigh the rest in the combined ranking. Here each retriever's scores are rescaled for each query, then added.

Per-query min-max scaling is a way to put search scores on a common scale: for each query, the lowest score among the results becomes 0, the highest becomes 1, and the rest fall between. It lets scores from different search methods be added. A study of fusion functions calls it "the de facto method in the literature" ([Bruch et al., 2023](https://arxiv.org/abs/2210.11934)). In the store's blend:

```text
min-max(s) = (s − lowest score among the query's candidates) / (highest − lowest)
blend      = α · min-max(similarity) + (1 − α) · min-max(BM25)
```

The same study tests two alternatives. The first moves the scale's zero. **Theoretical min-max** is a way to put scores from different search methods on one 0-to-1 scale before combining them. The highest score seen becomes 1, but 0 stands for the lowest score the method can give, not the lowest one seen, so scores that lie close together aren't stretched apart. The lowest score BM25 can give is 0, and the lowest cosine is −1.

The second measures each score against the query's other scores. A **z-score** says how many standard deviations a value lies above or below its group's mean: subtract the mean, then divide by the standard deviation. It puts values from different scales, such as two search systems' scores, on a common one. The examples' shared module `lib/blend.py` writes all three in a few lines each.

A sum needs both scores for every product it ranks, so settle first which products those are. A **candidate set** is the short list of documents that fast first-stage retrieval picks for a query, often by merging several methods' top results. Only these go on to the final ranking, so a document missed here can't be recovered. Here it is the union of BM25's top 100 and semantic retrieval's top 100, and `lib.blend.candidates` looks up both scores for every product in it: the BM25 score, 0 when the product shares no word with the query, and the cosine similarity.

Start with the store's raw scores, added with α = 0.5 on the train queries, then do the same after min-max scaling, written out in the example and checked against `lib.blend.weighted_sum`:

[Example: raw-scores-versus-min-max](../examples/raw-scores-versus-min-max.py)

For `laundry basket with wheels`, the {{out:raw-scores-versus-min-max:candidates for laundry basket with wheels}} candidates have BM25 scores from {{out:raw-scores-versus-min-max:bm25 range}} and similarities from {{out:raw-scores-versus-min-max:similarity range}}. BM25's spread is many times larger, so it decides the order of the raw sum. Over the train queries, the raw sum's top 10 shares {{out:raw-scores-versus-min-max:raw sum, products shared with the bm25 top 10}} products with BM25's top 10 on average and {{out:raw-scores-versus-min-max:raw sum, products shared with the semantic top 10}} with semantic retrieval's.

The weight says "half each", but the ranking is mostly BM25's: the raw sum's nDCG@10 of {{out:raw-scores-versus-min-max:raw sum ndcg@10}} is close to [BM25's {{out:bm25-semantic-wins-by-query:bm25 ndcg@10}}](#queries-each-retriever-wins).

![Raw, BM25's scores are all larger than the similarities and spread far wider; after min-max scaling, both run from 0 to 1.](../examples/figures/score-scales.svg "Each retriever's scores for the candidates of laundry basket with wheels, raw and after min-max scaling")

[Example: figure-score-scales](../examples/figure-score-scales.py)

{{fig:score-scales}} draws the candidates for `laundry basket with wheels` raw, then scaled. Raw, every BM25 score exceeds every similarity; scaled, BM25 spans {{out:figure-score-scales:after min-max, bm25 range}} and similarity {{out:figure-score-scales:after min-max, similarity range}}.

After min-max scaling, both retrievers have a say. The scaled sum's top 10 shares {{out:raw-scores-versus-min-max:min-max sum, products shared with the bm25 top 10}} products with BM25's and {{out:raw-scores-versus-min-max:min-max sum, products shared with the semantic top 10}} with semantic retrieval's, and its nDCG@10 rises to {{out:raw-scores-versus-min-max:min-max sum ndcg@10}}. The permutation p-value for that difference from the raw sum is {{out:raw-scores-versus-min-max:min-max minus raw, permutation p}}. The by-hand version ranks {{out:raw-scores-versus-min-max:train queries ranked as lib.blend.weighted_sum ranks them}} train queries exactly as `lib.blend.weighted_sum` does.

Raw scores can work with a tuned weight. The authors of DPR, an embedding-based retriever, ranked candidates by BM25 plus 1.1 times DPR's similarity, with the 1.1 chosen on a development set ([Karpukhin et al., 2020](https://arxiv.org/abs/2004.04906)). Normalization gives α one meaning for every query; without it, BM25's share of the say changes with its range from query to query. Min-max isn't an absolute scale, though: it is relative to the query's candidates, so the best candidate always gets 1, however poor it is.

**Working rule:** Never add raw BM25 and cosine scores with a guessed weight. We recommend per-query min-max as the default, because it needs no knowledge of either scoring function. Use theoretical min-max when you know each score's lowest possible value and want a floor that doesn't move with the candidates. In either case, tune α on train queries.

## Test reciprocal rank fusion's settings on train queries {#rrf-settings-on-train}

Ranks, unlike [scores](#normalize-scores-before-adding), share one scale, so fusing by rank needs no normalization. **Reciprocal rank fusion** (RRF) is a way to merge several rankings into one using positions alone. Each item scores the sum, over the rankings that contain it, of 1 / (k + its rank), where k is a constant, often 60. The method comes from [Cormack et al. (2009)](http://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf), and [chapter 1](#fuse-with-rrf) writes out its formula. The price is information: "because RRF is a function of ranks, it disregards the distribution of scores and, as such, discards useful information" ([Bruch et al., 2023](https://arxiv.org/abs/2210.11934)). A product a hair behind the leader and one far behind it get scores set by their ranks alone.

The constant k sets how much the top ranks dominate. Chapter 1 took k = 60 from RRF's authors, who found in a pilot study that 60 came close to the best value and that the exact choice mattered little. Their pilots fused 30 configurations of Wumpus Search, one search engine, on collections from TREC, a series of shared retrieval evaluations (Cormack et al., 2009). Bruch et al. fused one lexical and one semantic retriever, gave each its own constant, η, and found the results sensitive to the balance between the constants, which acts as a weight: "where the semantic model already performs strongly, for example, discounting the lexical system by increasing η_Lex leads to better performance". One k shared by both rankings, as in the store, sets no balance between them.

The depth of each list matters too. A product in one retriever's top 20 but not in the other's earns nothing from the second ranking, though it has a low rank there. As Bruch et al. put it, "ranks cannot be computed exactly unless the entire collection D is ranked by retrieval system o for every query." On the store's train queries, the union of two top-20 lists holds far fewer exact products than the union of two top-100 lists, as [the shares of exact products in each list](#queries-each-retriever-wins) show.

Try six values of k on the train queries, fusing lists 100 deep. One check is planned before running: does the best k beat the default, k = 60?

[Example: rrf-k-on-train](../examples/rrf-k-on-train.py)

At k = 1, rank 1 earns {{out:rrf-k-on-train:rank 1 over rank 10 at k=1}} times what rank 10 earns. At k = 60, it earns {{out:rrf-k-on-train:rank 1 over rank 10 at k=60}} times as much, so a product near the top of both lists beats one at the top of only one. From k = 1 to k = 300, the six settings score {{out:rrf-k-on-train:k=1 ndcg@10}}, {{out:rrf-k-on-train:k=10 ndcg@10}}, {{out:rrf-k-on-train:k=30 ndcg@10}}, {{out:rrf-k-on-train:k=60 ndcg@10}}, {{out:rrf-k-on-train:k=100 ndcg@10}} and {{out:rrf-k-on-train:k=300 ndcg@10}}.

The best setting on train, k = {{out:rrf-k-on-train:best k on train}}, leads k = 60 by {{out:rrf-k-on-train:best k minus k=60}}, with a permutation p-value of {{out:rrf-k-on-train:best k minus k=60, permutation p}} and a t-test p-value of {{out:rrf-k-on-train:best k minus k=60, t-test p}}. The book takes its verdict from the permutation test, which can't tell that gain from chance at 0.05. The gain's 95% bootstrap interval, {{out:rrf-k-on-train:best k minus k=60, 95% interval}}, excludes 0, so the interval disagrees with both tests.

The two settings' rankings differ on only a handful of queries (wins, losses and ties: {{out:rrf-k-on-train:best k minus k=60, wins, losses, ties}}). Which k is best is fragile too: [with BM25's tied products listed the other way](#tuned-weight-stability), k = {{out:tuning-with-ties-reversed:best rrf k, ties reversed}} wins instead. This fits Cormack et al.'s finding that the choice of k matters little.

**Working rule:** Keep k = 60 as the default, and fuse lists at least 100 deep, because a deeper list can only add candidates. Move off k = 60 only when the best k on train beats it by a margin the permutation test can tell from chance, with p below 0.05. When one retriever is [the stronger one](#check-each-retriever-before-fusing), as in the store, k isn't the setting to change: RRF's equal vote is. Give the rankings weights and [tune them](#tune-blend-on-train).

## Tune the blend's weight on train queries {#tune-blend-on-train}

The chapter's two [blends](#hybrid-retrieval) each take one weight, α, the share given to semantic retrieval. In the [weighted sum](#normalize-scores-before-adding), α multiplies the normalized similarity and 1 − α the normalized BM25 score.

The other blend weighs ranks instead of scores. **Weighted RRF** (reciprocal rank fusion) is a way to merge rankings that multiplies each ranking's contribution, 1 / (k + rank) with k a constant, by a weight before adding them up. It lets one retriever, such as semantic search, count more than another. In the store's blend, a product scores (1 − α) / (k + its BM25 rank) plus α / (k + its semantic rank).

For both blends, α = 0 is BM25 alone and α = 1 is semantic retrieval alone. For RRF, α = 0.5 is [chapter 1's unweighted fusion](#fuse-with-rrf) with every score halved. Here is the arithmetic for one train query's top product, with an illustrative α = 0.75:

[Example: weighted-rrf-one-product](../examples/weighted-rrf-one-product.py)

For `laundry basket with wheels`, the top product, {{out:weighted-rrf-one-product:first product}}, sits at rank {{out:weighted-rrf-one-product:its bm25 rank}} in BM25's ranking and rank {{out:weighted-rrf-one-product:its semantic rank}} in semantic retrieval's, so it scores 0.25 / (60 + {{out:weighted-rrf-one-product:its bm25 rank}}) + 0.75 / (60 + {{out:weighted-rrf-one-product:its semantic rank}}) = {{out:weighted-rrf-one-product:its weighted rrf score}}.

The example scores every candidate this way; its ranking matches `lib.blend.weighted_rrf` in {{out:weighted-rrf-one-product:places that match lib.blend.weighted_rrf}} places.

Tuning tries a grid of α values on train queries and keeps the one with the best mean nDCG@10. Bruch et al. (2023) report three findings about tuning a [convex combination](#normalize-scores-before-adding), CC: that a tuned CC does about as well whichever score normalization it uses, that it beats RRF both in-domain and out-of-domain, and that it is sample efficient. Sample efficient meant that α converged "with less than 5% of the training data", a fraction of training sets much larger than the store's.

Tune α over 0, 0.1, … 1 for the weighted sum under each of [the three normalizations](#normalize-scores-before-adding), and for weighted RRF with k = 60. Then, as tuning checks, test each normalization against min-max, and test the two blends bound for the test queries against semantic retrieval:

[Example: tune-blend-weights-on-train](../examples/tune-blend-weights-on-train.py)

![The min-max blend rises from BM25 alone to a peak above semantic retrieval alone, the dashed line, then stays a little above that line until α = 1, where they meet.](../examples/figures/blend-weight-curve.svg "Mean nDCG@10 on the train queries for each weight alpha, with semantic retrieval alone")

[Example: figure-blend-weight-curve](../examples/figure-blend-weight-curve.py)

{{fig:blend-weight-curve}} draws the blend, with semantic retrieval alone dashed. It rises from BM25 alone, {{out:figure-blend-weight-curve:alpha 0.0 ndcg@10}}, to its peak at α = {{out:figure-blend-weight-curve:best alpha}}, stays above semantic alone from α = {{out:figure-blend-weight-curve:first alpha above semantic alone}} to {{out:figure-blend-weight-curve:last alpha above semantic alone}}, and meets it at α = 1.

Semantic retrieval alone scores {{out:tune-blend-weights-on-train:semantic alone ndcg@10}} on the same queries. Each setting's best α and score:

| Setting | Best α | Mean nDCG@10 | Permutation p against tuned min-max |
| --- | --- | --- | --- |
| Weighted sum, min-max | {{out:tune-blend-weights-on-train:min-max best alpha}} | {{out:tune-blend-weights-on-train:min-max best ndcg@10}} | — |
| Weighted sum, theoretical min-max | {{out:tune-blend-weights-on-train:theoretical min-max best alpha}} | {{out:tune-blend-weights-on-train:theoretical min-max best ndcg@10}} | {{out:tune-blend-weights-on-train:theoretical min-max against min-max, permutation p}} |
| Weighted sum, z-score | {{out:tune-blend-weights-on-train:z-score best alpha}} | {{out:tune-blend-weights-on-train:z-score best ndcg@10}} | {{out:tune-blend-weights-on-train:z-score against min-max, permutation p}} |
| Weighted RRF, k = 60 | {{out:tune-blend-weights-on-train:weighted rrf best alpha}} | {{out:tune-blend-weights-on-train:weighted rrf best ndcg@10}} | {{out:tune-blend-weights-on-train:weighted rrf against min-max, permutation p}} |

At 0.05, the test on train queries can't tell either alternative normalization from min-max, which fits Bruch et al.'s finding that the normalization hardly matters. It can't tell weighted RRF from tuned min-max either. Bruch et al.'s second finding, that the weighted sum beats RRF, doesn't show here, and these queries can't settle it.

Every tuned blend scores at least as well as semantic retrieval on the train queries, since α = 1 is in the grid. Yet even on the queries that chose them, the permutation test can't tell either blend's gain from chance at 0.05. The weighted sum gains {{out:tune-blend-weights-on-train:min-max gain over semantic}}, with a permutation p-value of {{out:tune-blend-weights-on-train:min-max gain over semantic, permutation p}}, and weighted RRF gains {{out:tune-blend-weights-on-train:weighted rrf gain over semantic}}, with {{out:tune-blend-weights-on-train:weighted rrf gain over semantic, permutation p}}. Each gain is also the best of {{out:tune-blend-weights-on-train:alphas tried}} tries on the same queries, which flatters it further.

**Working rule:** Tune one weight on train queries over a coarse grid, and keep the normalization at min-max unless another one beats it by a margin the test on train queries can tell from chance, with p below 0.05. Treat the train gain over the best single retriever as optimistic, and expect it to shrink on test queries, a rule of thumb for any setting picked as the best of several. Before you trust the setting, [check that it's stable](#tuned-weight-stability), then [report it on test queries](#report-blends-on-test).

## Check that the tuned weight is stable {#tuned-weight-stability}

The [tuned weights](#tune-blend-on-train) come from a few dozen queries, so they may depend on which queries you had. The [**bootstrap**](#report-the-size-of-a-gap) shows how much: resample the train queries, tune α on each sample, and repeat many times. If the chosen α jumps around, the tuned value reflects the sample more than the store. [Chapter 3](#report-the-size-of-a-gap) uses the same resampling to put intervals around scores.

Resample the train queries {{out:blend-weight-bootstrap:resamples}} times with a fixed seed, and count how often each α wins for both tuned blends, the weighted sum of min-max scores and weighted RRF, on the same resamples:

[Example: blend-weight-bootstrap](../examples/blend-weight-bootstrap.py)

The weighted sum's weight holds. On all the train queries its α is {{out:blend-weight-bootstrap:weighted sum alpha tuned on all train queries}}, and α = 0.7 wins {{out:blend-weight-bootstrap:weighted sum resamples choosing alpha 0.7}} resamples, more than any other choice. α = 0.6 wins {{out:blend-weight-bootstrap:weighted sum resamples choosing alpha 0.6}} resamples, and semantic retrieval alone, α = 1, wins {{out:blend-weight-bootstrap:weighted sum resamples choosing alpha 1.0}}.

Weighted RRF, tuned at α = {{out:blend-weight-bootstrap:weighted rrf alpha tuned on all train queries}}, is less settled: its weight moves between 0.6 and 0.8, with α = 0.6 winning {{out:blend-weight-bootstrap:weighted rrf resamples choosing alpha 0.6}} resamples, α = 0.8 winning {{out:blend-weight-bootstrap:weighted rrf resamples choosing alpha 0.8}} and α = 0.7 winning {{out:blend-weight-bootstrap:weighted rrf resamples choosing alpha 0.7}}.

Both weights stay on the side of the grid that favours semantic retrieval, apart from equal weight, α = 0.5, which wins {{out:blend-weight-bootstrap:weighted sum resamples choosing alpha 0.5}} resamples for the weighted sum and {{out:blend-weight-bootstrap:weighted rrf resamples choosing alpha 0.5}} for weighted RRF.

Resampling isn't the only check. Products with equal BM25 scores need some order, and `lib.lexical` lists them by `product_id`, an order that carries no information. Descending `product_id` carries none either. The weighted sum gives tied products the same BM25 term, so their order hardly matters to it, but RRF gives them consecutive ranks, and so different scores. List BM25's ties by descending `product_id`, and tune the [best RRF k](#rrf-settings-on-train) and both weights again on the train queries:

[Example: tuning-with-ties-reversed](../examples/tuning-with-ties-reversed.py)

Reversing the ties changes RRF's settings but not the weighted sum's:

| Setting | Ties by product_id | Ties reversed |
| --- | --- | --- |
| Best RRF k | {{out:tuning-with-ties-reversed:best rrf k, ties by product_id}} | {{out:tuning-with-ties-reversed:best rrf k, ties reversed}} |
| Weighted RRF α | {{out:tuning-with-ties-reversed:weighted rrf alpha, ties by product_id}} | {{out:tuning-with-ties-reversed:weighted rrf alpha, ties reversed}} |
| Weighted sum α | {{out:tuning-with-ties-reversed:weighted sum alpha, ties by product_id}} | {{out:tuning-with-ties-reversed:weighted sum alpha, ties reversed}} |

When an order that carries no information changes a setting, the train queries can't tell the settings apart, so RRF's k and weight are fragile and the weighted sum's weight isn't. The store has no more train queries to settle weighted RRF's weight, and its test comparison was planned with the weight tuned with ties by `product_id`, so α = {{out:tuning-with-ties-reversed:weighted rrf alpha, ties by product_id}} goes to test.

Stability means the train queries agree on a weight, not that it improves search on other queries: the resamples reuse the same queries, so they share what those have in common.

**Working rule:** Bootstrap the train queries and tune on each sample, then tune once more with ties listed in another order that carries no information. If the chosen weight scatters across the grid, use a coarser grid or more train queries, or prefer the simpler setting. If the tie order alone moves it, say so wherever you report it. If it holds steady under both checks, take it to the test queries.

## Report the tuned blends on test queries {#report-blends-on-test}

Only held-out queries show whether a tuned setting helps beyond the queries that chose it. Run each tuned blend once on the test queries, and compare it query by query with semantic retrieval, the best single retriever, using the [chapter 3](#compare-runs-in-a-harness) harness. The chapter fixed these two comparisons before looking. Following [chapter 3](#compare-runs-in-a-harness), the Bonferroni correction sets the bar at a permutation p-value below {{out:tuned-blends-on-test:p-value threshold for each comparison}}, which is 0.05 divided by the two planned comparisons. The t-test and a bootstrap interval at the matching confidence level, {{out:tuned-blends-on-test:confidence level of each interval}}, stand beside it.

On the store's train queries, the [tuned blends](#tune-blend-on-train) gained {{out:tune-blend-weights-on-train:min-max gain over semantic}} and {{out:tune-blend-weights-on-train:weighted rrf gain over semantic}} over semantic retrieval, neither of them a gain the permutation test could tell from chance. Predict first: on the test queries, will the weighted sum at α = {{out:tuned-blends-on-test:weighted sum alpha chosen on train}} and weighted RRF at α = {{out:tuned-blends-on-test:weighted rrf alpha chosen on train}} score above semantic retrieval, level with it, or below it?

[Example: tuned-blends-on-test](../examples/tuned-blends-on-test.py)

Neither blend beats semantic retrieval. Semantic retrieval scores {{out:tuned-blends-on-test:semantic ndcg@10}}, the weighted sum of min-max scores {{out:tuned-blends-on-test:weighted sum ndcg@10}}, and weighted RRF {{out:tuned-blends-on-test:weighted rrf ndcg@10}}.

The [runs](#score-every-test-query)' judged@10 values lie between {{out:tuned-blends-on-test:lowest judged@10}} and {{out:tuned-blends-on-test:highest judged@10}}, so missing judgments weigh about equally on all three.

Neither difference is established: each permutation p-value stays at or above {{out:tuned-blends-on-test:p-value threshold for each comparison}}, the corrected threshold. The weighted sum differs from semantic retrieval by {{out:tuned-blends-on-test:weighted sum minus semantic}}, with a permutation p-value of {{out:tuned-blends-on-test:weighted sum permutation p}}, a t-test p-value of {{out:tuned-blends-on-test:weighted sum t-test p}} and an interval from {{out:tuned-blends-on-test:weighted sum interval}}. Weighted RRF differs by {{out:tuned-blends-on-test:weighted rrf minus semantic}}, with p-values of {{out:tuned-blends-on-test:weighted rrf permutation p}} and {{out:tuned-blends-on-test:weighted rrf t-test p}} and an interval from {{out:tuned-blends-on-test:weighted rrf interval}}. Both intervals contain 0, and the tests agree with them, so the finding is "no improvement", not "worse". For weighted RRF, it is the finding for α = {{out:tuned-blends-on-test:weighted rrf alpha chosen on train}}, a weight that [the order of BM25's ties can move](#tuned-weight-stability).

Calling it "above" would have trusted a train gain that the permutation test couldn't tell from chance even on the queries that chose it, and that was the best of several tries.

**Working rule:** Adopt a blend only when it beats the best single retriever on held-out queries, with a permutation p-value below a threshold corrected for the number of planned comparisons. When it doesn't, keep the simpler system. That leaves semantic retrieval alone as the store's ranker to beat. Keep the tuned weights and the code, and test the blends again when a retriever or the catalog changes.

## Learn sparse term weights with SPLADE {#learned-sparse-splade}

Instead of fusing two retrievers, you can change one so that it misses less. BM25 only matches words that appear in a product's text. **Learned sparse retrieval** is a search method that keeps the [inverted index](#build-an-inverted-index) of keyword search, but has a neural model choose each document's terms and their weights. It can add related words that the document never uses.

SPLADE is a learned sparse retrieval model that turns a text into a weight for each entry in a vocabulary, nearly all of them zero. An ordinary keyword index can search the result, which still matches different wordings because related words get weight too. It comes from [Formal et al. (2021)](https://arxiv.org/abs/2107.05720). A language model of the BERT family, a transformer that reads text as subword tokens, reads the product's text and, at each token i, gives every term j in its vocabulary a raw score w_ij. ReLU sets the negative scores to 0, and the original paper sums a logarithm of what's left over the text's tokens:

```text
weight of term j = sum over the text's tokens i of  log(1 + ReLU(w_ij))
```

The logarithm is a saturation, like BM25's: in the authors' words, it "prevents some terms to dominate and naturally ensures sparsity in representations". SPLADE v2 replaced the sum with the maximum over the tokens, and the authors made max pooling their default ([Formal et al., 2021, SPLADE v2](https://arxiv.org/abs/2109.10086)). A SPLADE vector has one dimension per vocabulary entry, 30,522 for a BERT vocabulary, and typically more than 99% of them are zero ([Sentence Transformers](https://sbert.net/docs/sparse_encoder/usage/usage.html)).

The nonzero terms include some that the product's text never uses. **Expansion terms**, in learned sparse retrieval, are words that a model such as SPLADE gives weight to in a text although the text doesn't contain them. They let a document match a query that uses different words for the same thing.

Expansion terms target one of BM25's failures in the store. Count, on the train queries, how many [exact](#queries-each-retriever-wins) products lack at least one of the query's words, as BM25's tokenizer sees them:

[Example: exact-products-missing-query-words](../examples/exact-products-missing-query-words.py)

Of {{out:exact-products-missing-query-words:exact train pairs}} exact (query, product) pairs, {{out:exact-products-missing-query-words:exact pairs missing a query word}} miss at least one query word, a share of {{out:exact-products-missing-query-words:share missing a query word}}. The words missed most often, with their counts, are {{out:exact-products-missing-query-words:most often missing}}. Some are typos, which [chapter 8's corrector](#correct-spelling-from-catalog) targets, and plural forms, which [chapter 5 stems](#stem-word-forms); others are descriptive words the product text leaves out, or different words for one thing.

For `midcentury tv unit`, the exact products use other words. Of the {{out:exact-products-missing-query-words:exact products for midcentury tv unit}} exact products, {{out:exact-products-missing-query-words:exact products containing midcentury}} contain `midcentury` and {{out:exact-products-missing-query-words:exact products containing unit}} contain `unit`. Their text says `mid-century` instead in {{out:exact-products-missing-query-words:exact products whose text says mid-century}} and `stand` in {{out:exact-products-missing-query-words:exact products containing stand}}.

Expansion terms are aimed at gaps like these, though whether a model learns that a TV stand is a TV unit is something you'd measure.

The SPLADE authors' own technical report gives SPLADE-v3 an MRR@10 above 0.40 on the MS MARCO development set, a passage-ranking benchmark where [MRR@10](#score-the-first-relevant-result) measures how high the first relevant passage lands, and describes it as "comparing well to cross-encoder re-rankers" ([Lassance et al., 2024](https://arxiv.org/abs/2403.06789)). The book doesn't run SPLADE. The reference checkpoints, [`naver/splade-cocondenser-ensembledistil`](https://huggingface.co/naver/splade-cocondenser-ensembledistil) and [`naver/splade-v3`](https://huggingface.co/naver/splade-v3), are licensed CC-BY-NC-SA-4.0, which rules out commercial use. An Apache-2.0 model, [`opensearch-neural-sparse-encoding-doc-v3-distill`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill), runs its neural model on products only, and encodes queries with a tokenizer and a table of weights.

**Working rule:** Consider learned sparse retrieval when BM25's misses are mostly vocabulary misses and you want to keep an inverted index. Check the model's licence first, and measure it like any retriever: alone, per query, on train queries, then on test.

## Match token by token with ColBERT {#late-interaction-colbert}

Where [SPLADE](#learned-sparse-splade) changes lexical retrieval, late interaction changes semantic retrieval. The store's semantic retrieval is **single-vector**: one embedding per product and one per query, compared once. **Late interaction** is a retrieval method that stores one vector per token of a document, instead of one for the whole document, and compares them with the query's token vectors at search time. It keeps more detail but needs a larger index. It is also called **multi-vector** retrieval.

ColBERT is the retrieval model that introduced late interaction. It encodes the query and the document separately, one vector for every token, and scores the pair by matching each query token with its closest document token. Its authors call that score MaxSim ([Khattab and Zaharia, 2020](https://arxiv.org/abs/2004.12832)). MaxSim is the score used in late-interaction search, where queries and documents keep one vector per token. For each query vector it takes the highest similarity to any document vector, then adds up those maxima. For a query and a product:

```text
score(query, product) = sum over query tokens q of  max over product tokens d of  cosine(q, d)
```

Because products are encoded without the query, their token vectors are computed ahead of time, which a [cross-encoder](#rerank-with-cross-encoder) can't do: it reads both texts as one input. The ColBERT paper reports effectiveness "competitive with existing BERT-based models" that read the query and passage together, at speeds "two orders-of-magnitude faster". The price is that larger index. ColBERTv2 compresses the vectors, reducing the space late interaction models need by 6 to 10 times ([Santhanam et al., 2022](https://arxiv.org/abs/2112.01488)).

Return to `midcentury tv unit`, whose exact products [say `stand`, never `unit`](#learned-sparse-splade). A single vector folds the whole query into one direction and the whole product text into another. With late interaction, the query's `unit` is compared with each product token, `stand` among them, and its best match counts on its own. Token-level matching helps on some hard cases. On NevIR, a negation benchmark where random choice scores 25%, ColBERTv1 scored 19.7% and ColBERTv2 13.0%, above every single-vector model tested (12% or less), though still below chance ([Weller et al., 2024](https://arxiv.org/abs/2305.07614)). In BEIR, a benchmark that tests models zero-shot, on datasets they weren't trained for, rerankers and late-interaction models "on average achieve the best zero-shot performances", at a high computational cost ([Thakur et al., 2021](https://arxiv.org/abs/2104.08663)). Open tooling exists, such as the PyLate library and the Apache-2.0 model [`lightonai/GTE-ModernColBERT-v1`](https://huggingface.co/lightonai/GTE-ModernColBERT-v1) ([Chaffin and Sourty, 2025](https://arxiv.org/abs/2508.03555)). The book doesn't run ColBERT either.

**Working rule:** Consider late interaction when single-vector retrieval misses details that hang on one word, and you can afford a vector per token. For a catalog the size of the store's, we recommend testing a reranker on a shortlist first ([chapter 9](#rerank-semantic-with-cross-encoder)): it reads the same details at query time and needs no new index, though none of chapter 9's rerankers shows an established gain over the store's semantic retrieval.

## Decide when hybrid retrieval pays {#when-hybrid-helps}

Whether fusion helps depends on the retrievers you fuse, and published studies point both ways. Lexical and dense retrieval (dense meaning embedding-based) can complement each other even when the dense model is weaker: out of domain, a zero-shot hybrid gained 20.4% in relative terms over the deep retrieval model, on average across three datasets ([T. Chen et al., 2022](https://arxiv.org/abs/2201.10582)). The lexical baseline matters. The authors of DPR, a dense retriever, found little gain from a hybrid, and a replication with a stronger BM25 found "statistically significant gains" ([Ma et al., 2021](https://arxiv.org/abs/2104.05740)). The strength of the semantic retriever matters too. On BRIGHT, a benchmark of reasoning-heavy queries, fusing BM25 by a weighted sum of min-max scores at α = 0.5 added 3.5 to 4.9 points of nDCG@10 to mid-tier dense retrievers and cost the two strongest 2.0 to 2.9. The authors warn that fusion can hurt retrievers that are already strong, because "the fused list promotes lexically similar but semantically irrelevant documents" ([Abdallah et al., 2026](https://arxiv.org/abs/2604.03676)).

Production reports usually compare a hybrid with lexical search alone. A retailer's preprint reports that hybrid lexical and vector search beat lexical search alone in an online A/B test, raising click-through by 0.97% and conversion by 0.98% ([Sonagara et al., 2026](https://arxiv.org/abs/2609.31498)). That is evidence for adding semantic retrieval to a lexical system, not for adding lexical retrieval to a strong semantic one, which is the store's question.

The store sits in the strong-retriever case: on the test queries, [chapter 3](#compare-runs-in-a-harness) establishes semantic retrieval's lead over BM25, and [neither tuned blend beats it](#report-blends-on-test). The store's BM25 is the book's unstemmed baseline. [Chapter 5](#stem-word-forms) builds a stronger one, and Ma et al.'s replication is a reason to test the blends again with it.

Fusing scores isn't the only kind of hybrid. A search engine can also use lexical matches as a filter on semantic retrieval: one engine adds an embedding operator to its query language, so that "hybrid retrieval expressions, with arbitrary combinations of embeddings and terms" run as one query (Huang et al., 2020). A filter for the store could require a size such as `48` to match exactly, then rank the matches by embedding. That is a hypothesis to test, not a result, and a naive filter fails on `7qt slow cooker`, whose spelling [no product uses](#queries-each-retriever-wins). Deciding when a query carries such a constraint is query understanding ([chapter 8](#classify-queries-from-products)), and chapter 8 [tries such a filter](#standalone-follow-ups) on a shopper's follow-up messages that name a color, shape, size or finish. Choosing a weight per query is query understanding too, and this book doesn't build it. Picking the better ranking for each train query would score {{out:bm25-semantic-wins-by-query:better of the two, chosen per query}}, and a per-query weight, which mixes the lists, isn't bound by that figure. One per-query method asks an LLM, a large language model, to judge each retriever's top result and sets α from that ([Hsu and Tzeng, 2025](https://arxiv.org/abs/2503.23013)). The BRIGHT study found a score-based variant of it unstable (Abdallah et al., 2026).

**Working rule:** We recommend trying a hybrid when your two retrievers are close in quality, when your embedding model works outside the domain it was trained for, or when many queries depend on exact terms your embeddings miss. Start with weighted RRF: it needs ranks only, and on the store's train queries the permutation test couldn't tell it from the weighted sum. Move to a weighted sum of normalized scores when both engines give you scores for every candidate: two studies found it ahead of RRF on their data (Bruch et al., 2023; Abdallah et al., 2026), and on the store's train queries its weight was [the more stable](#tuned-weight-stability). When one retriever is established as the stronger on held-out queries and no tuned blend beats it there, use it alone, keep the other as a baseline, and test a lexical filter for exact constraints. That is the store's case.

## What goes wrong in production {#hybrid-retrieval-in-production}

**Two retrievers cost two of everything.** The examples score a sample of the catalog offline, but a live hybrid search keeps two indexes current and runs two searches per query. They can run in parallel, but the slower one sets the response time, and a failure in either degrades the result. Count that cost against the gain you measured.

**Short lists drop candidates.** Fusion can't rank a product neither retriever returned. On the store's train queries, the union of two top-100 lists holds {{out:overlap-and-union-recall:union top 100, share of exact products retrieved}} of each query's exact products, and the union of two top-20 lists {{out:overlap-and-union-recall:union top 20, share of exact products retrieved}}. A depth limit in one engine's configuration can cut candidates without anyone noticing.

**Missing scores need a rule.** When each retriever returns only its top k, a product missing from one list has no score from that retriever. The DPR replication assigns it "the minimum dense retrieval score among the retrieved documents", and the reverse for BM25 ([Ma et al., 2021](https://arxiv.org/abs/2104.05740)). Bruch et al. compute the missing score exactly instead, as `lib.blend.candidates` does, which a production engine may not let you do ([Bruch et al., 2023](https://arxiv.org/abs/2210.11934)).

**Min-max is relative.** The best candidate for a query always gets 1, even when every candidate is poor. A query that shares no word with any product in the catalog gives every candidate a BM25 score of 0. Plain min-max then divides by zero, and `lib.blend` returns zeros, so the blend silently becomes semantic retrieval alone. No store query does this; a live search box will.

**A fused score isn't a confidence.** Retrieval scores are poorly calibrated: "Confidence calibration is consistently weak across model families" ([Abdallah et al., 2026](https://arxiv.org/abs/2604.03676)). Don't set a threshold on a fused score to decide that a query has no good results.

**A tuned weight belongs to one pair of retrievers.** The store's α fits these BM25 settings, this embedding model and this catalog. Change any of them, and re-tune on train queries before you trust the old weight. A tuned RRF "generalizes poorly to out-of-domain datasets" ([Bruch et al., 2023](https://arxiv.org/abs/2210.11934)).

**Working rule:** Log both retrievers' ranks next to the fused result, check the list depth in every engine's configuration, and re-tune α whenever a retriever changes.

## Decisions this chapter made {#hybrid-retrieval-decisions}

A later change has to beat each of these for a reason.

- **Tune on train, report on test.** Every analysis and every tuned setting uses the {{out:bm25-semantic-wins-by-query:train queries}} train queries. The chapter reads the test queries once, to report.
- **Two planned comparisons,** each tuned blend against semantic retrieval, decided by the permutation test at 0.05 divided by 2, with the t-test and a bootstrap interval beside it.
- **Check each retriever before fusing,** with judged@10 and a paired test, and count per query where each one wins.
- **Candidates: the union of both retrievers' top 100,** with both scores looked up for every candidate, so no product's score is missing.
- **Normalization: per-query min-max.** The permutation test on train can't tell the other two normalizations from it at 0.05, and min-max needs no knowledge of either scoring function.
- **RRF: k = 60, with lists 100 deep.** The best k on train gains nothing over 60 that the permutation test can tell from chance at 0.05, and it changes with the order of BM25's ties. A deeper list can only add candidates.
- **One weight, α, tuned over 0 to 1 in steps of 0.1** for both blends, chosen by mean nDCG@10 on train, then bootstrapped and tuned again with BM25's ties reversed. The weighted sum's α holds under both checks; weighted RRF's doesn't.
- **SPLADE and ColBERT are described, not recorded,** because neither is needed to answer the store's question.
- **Adopt a blend only if it beats the best single retriever on test.** Neither tuned blend does, so the store's ranker to beat stays semantic retrieval alone, with BM25, unstemmed, kept as the baseline.
- **What the chapter showed:** a blend can help only where its retrievers fail on different queries, and a weight that wins on train has to hold on test; at the store, neither tuned blend beat semantic retrieval.
