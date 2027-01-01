---
chapter_id: ranking
---

# Ranking

By the end of this chapter you can describe each product that retrieval returns with features, train a learning-to-rank model with LightGBM on your own judgments, rerank the top of the list with a cross-encoder or an LLM, measure an LLM reranker's positional bias, set the rerank depth by counting its costs, and distil a slow reranker into a fast one. You can also decide, with a planned comparison on the test queries, whether any of them beats your retrieval.

[Semantic retrieval](#search-by-meaning) alone is still the ranker to beat at [the store](#store-data), where every search is ordered by one embedding score and nothing else. It ranks products by embeddings from `Snowflake/snowflake-arctic-embed-m-v1.5`, and scores {{out:cross-encoder-on-semantic:semantic, test ndcg@10}} [nDCG@10](#score-one-ranking) on the {{out:listwise-position-bias:test queries}} [test queries](#store-data). No change in chapters 5 to 8 has beaten it by an established margin. This chapter asks whether a second stage can: a model trained on the store's own judgments, a reranker that reads the query and the product together, or an LLM. [Chapter 1's cross-encoder](#rerank-with-cross-encoder) reranked the hybrid run, not semantic retrieval, and never saw the store's judgments.

So this chapter tries all three on semantic retrieval's top results, each scored against the store's judgments. [**Reranking**](#rerank-with-cross-encoder) reorders the top of retrieval's list with a slower model. The store's rerankers are **recorded**: each ran once and saved its outputs, which the examples read.

The store's LLM is the open model `{{out:llm-pointwise-rerank:llm}}`, licensed {{out:llm-pointwise-rerank:licence in the manifest}}. It ran locally with chapter 4's settings, which make it take its likeliest next word every time, plus thinking off, so it answers without writing out reasoning, and a JSON schema, a machine-readable description of the answer's shape. `recordings/llm_rerank.py` reranked semantic retrieval's top 20 for the test queries only, so nothing about the LLM rerankers can be tuned. Every score uses the human judgments, because in one study LLM judges ranked LLM rerankers too high ([What goes wrong in production](#ranking-in-production)). These results describe one model and two prompts, so treat them as the store's, not as a verdict on LLM rerankers.

The chapter fixed its {{out:lambdamart-on-test:planned test comparisons}} planned comparisons on the test queries before it read any test result. Each sets one method against semantic retrieval's run on nDCG@10:

1. [LambdaMART](#lambdamart-on-test-queries), a learned ranker trained on the train queries' judgments, ordering each query's candidate products
2. the [cross-encoder](#rerank-semantic-with-cross-encoder) reranking semantic retrieval's top 20
3. the LLM scoring each of the top 20 [on its own](#llm-pointwise-reranking)
4. the LLM ordering the top 20 [in one prompt](#llm-listwise-reranking)
5. a small [distilled ranker](#distill-the-cross-encoder) trained on the cross-encoder's scores

The bar is [the book's rule](#when-a-difference-is-established): {{out:lambdamart-on-test:planned test comparisons}} planned comparisons split its 0.05, so each needs a paired [permutation test](#permutation-test-on-queries) p-value below {{out:lambdamart-on-test:p-value threshold}}. The [paired t-test](#paired-t-test-on-queries) and a 99% [bootstrap interval](#report-the-size-of-a-gap) stand beside it.

## Describe each candidate with features {#ranking-features}

The first of the chapter's [planned comparisons](#ranking) is a learned ranker, which doesn't read text. It works from features. A **feature** is an input value a model reads to make a prediction, such as a customer's age, the hour of the day or a product's price. In a table, each feature is usually one column. A learned ranker scores each pair of a query and a product from its features, and learns from judgments how to weigh them.

A ranker's features come in two kinds. A **query-dependent feature**, in a model that ranks search results, is an input computed from the query and a document together, such as how well their words match. A BM25 score is one. A **query-independent feature** is a ranking signal that depends only on the document, not on what was searched for, such as its popularity, age or rating. It can be computed before any query arrives. The number of shoppers who rated a product is one. Feature sets for web search mix both: LETOR 4.0, a benchmark for [learning to rank](#learn-from-pairs), has 46 features, among them "BM25 of title", "PageRank" and "Number of slash in URL" ([Qin and Liu, 2013](https://arxiv.org/abs/1306.2597)).

In a search system, a **candidate** is an item that a fast first stage has retrieved and passed on to be ranked. A slower ranker, usually more accurate, scores only the candidates, not the whole collection. That is why its features can be expensive. The candidates for each of the store's queries are the products the cross-encoder's recording scored: the union of BM25's top 100 and [semantic retrieval](#search-by-meaning)'s top 100. `lib.ranking.feature_table` gives each candidate {{out:ranking-features-by-grade:features}} features:

- `bm25`: the [BM25](#rank-with-bm25) score from `lib.lexical`, the book's unstemmed baseline, and 0 for a product that shares no term with the query
- `similarity`: the cosine similarity of the query's and the product's embeddings
- `cross_encoder`: the recorded cross-encoder score
- `name_match` and `attribute_match`: the share of the query's terms, [tokenized as chapter 5 does](#split-text-into-terms), found in the product's name and in its [attributes](#index-attributes-as-a-field)
- `rating_count`, `average_rating` and `review_count`, which the store's data gives each product

{{out:ranking-features-by-grade:products with no rating}} of the catalog's products have no rating, and their three rating features stay missing. The table also holds each candidate's human grade, or a gap when nobody judged it. Build the table for the [train queries](#store-data), look at one query, then compare each feature across the grades:

[Example: ranking-features-by-grade](../examples/ranking-features-by-grade.py)

The train queries have {{out:ranking-features-by-grade:train candidates}} candidates, a median of {{out:ranking-features-by-grade:train candidates per query, median}} per query, and nobody judged a share of {{out:ranking-features-by-grade:share of train candidates nobody judged}} of them.

`laundry basket with wheels` has {{out:ranking-features-by-grade:candidates for laundry basket with wheels}} candidates. The top six by cross-encoder score include {{out:ranking-features-by-grade:top 6 by cross-encoder, exact}} [exact](#store-data) products. Their `attribute_match` is 0, because attributes hold colours, materials and sizes, not words such as `wheels`.

Across the train candidates, the mean cross-encoder score falls from {{out:ranking-features-by-grade:mean cross_encoder, exact}} for exact products to {{out:ranking-features-by-grade:mean cross_encoder, partial}} for partial and {{out:ranking-features-by-grade:mean cross_encoder, irrelevant}} for irrelevant ones, and `bm25`, `similarity` and `name_match` fall the same way. `average_rating` and `attribute_match` barely move.

The means of `rating_count` fall with the grade, but the medians don't: a few heavily rated products set the means.

| Grade | Mean rating count | Median rating count |
| --- | --- | --- |
| exact | {{out:ranking-features-by-grade:rating_count, exact, mean}} | {{out:ranking-features-by-grade:rating_count, exact, median}} |
| partial | {{out:ranking-features-by-grade:rating_count, partial, mean}} | {{out:ranking-features-by-grade:rating_count, partial, median}} |
| irrelevant | {{out:ranking-features-by-grade:rating_count, irrelevant, mean}} | {{out:ranking-features-by-grade:rating_count, irrelevant, median}} |

Unjudged candidates average a cross-encoder score of {{out:ranking-features-by-grade:mean cross_encoder, unjudged}}, and on {{out:ranking-features-by-grade:relevance features where unjudged sits nearer irrelevant than partial}} features that fall with the grade, their mean sits nearer the irrelevant products' than the partial ones'. That matters for what an unjudged candidate should teach a model.

**Working rule:** Start with the features you already compute: each retriever's score, a reranker's score if you have one, matches on fields such as the name, and popularity signals. Compare each feature by grade on train queries before you train, with means for scores and medians for skewed counts. A feature that doesn't move with the grade has little to teach the model. Compute features with the same code when you train and when you serve.

## Learn a ranking from pairs of products {#learn-from-pairs}

**Learning to rank** is training a model to order search results, using queries whose results' relevance is known, from people's judgments or from clicks. The model learns to combine signals about a result, such as how well its text matches the query and how popular it is. Here the results are each query's candidates, and the signals are their [features](#ranking-features). The field's methods fall into three families, pointwise, pairwise and listwise ([Liu, 2009](https://doi.org/10.1561/1500000016)).

A **pointwise model** is a ranking model that predicts how relevant each result is on its own, as a number or a class, and then sorts by the prediction. Pairwise and listwise models learn from results compared with each other. With the store's judgments, a pointwise model would predict each product's grade, as a regression or a classification.

A **pairwise model** is a ranking model trained on pairs: given two results for the same query, it learns which should rank higher. It needs only relative judgments, not a relevance score for each result. The store's grades supply the pairs, since an exact product should rank above a partial one.

A **listwise** model is a ranking model trained on whole lists: it learns from how good the full ranking of a query's results is, instead of from one result or one pair of results at a time. Its loss is computed on that whole ranking. Liu's 2009 comparison on the LETOR benchmark favoured the listwise approach, though tentatively. The obstacle for all three is the metric: nDCG changes only when two products swap places, so ranking metrics "are everywhere either discontinuous or flat, so gradient descent appears to be problematic" ([Burges, 2010](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)).

RankNet, a pairwise method, works around it with a smooth loss on pairs. For two products where i should rank above j, its gradient is large when the model scores them the wrong way round or nearly level, and small when it already has them well apart. LambdaRank keeps that gradient and multiplies it by how much nDCG would change if the two products swapped places (Burges, 2010, section 4.1). Burges writes the gradient with a minus sign, as the slope of a cost; here a positive λ pushes i up:

```text
λ_ij    = σ / (1 + exp(σ · (s_i − s_j))) · |ΔnDCG_ij|      s: the model's scores, σ = 1
ΔnDCG_ij = (g_i − g_j) · (1 / log2(1 + r_i) − 1 / log2(1 + r_j)) / ideal DCG      g: grades, r: positions
```

A product's total is its λ summed over the pairs where it should rank higher, minus those where it should rank lower. Burges (2010) also reads the λ's as forces, pushing products up and down the list.

**LambdaMART** is a method for training a model to rank search results. It builds decision trees one after another, each correcting the last, and gives a pair of results more weight the more the ranking measure would change if they swapped places. In Burges's terms, "LambdaMART is the boosted tree version of LambdaRank, which is based on RankNet".

**Gradient-boosted trees** are a model made of many small decision trees, added one at a time, each trained to reduce the error that the trees before it leave. The model's prediction is the sum of what its trees give. Each new tree is fitted to the gradients of the loss at the scores the trees before it give, and LambdaMART uses LambdaRank's λ as those gradients. An ensemble of LambdaMART rankers won Track 1 of the Learning to Rank Challenge that Yahoo ran in 2010 (Burges, 2010).

One train query, `outdoor waterproof chest`, shows the arithmetic. Let semantic similarity be the model's scores so far, compute every pair's λ in its top 10 by hand, check each |ΔnDCG| by swapping the pair and recomputing nDCG with `lib.metrics`, and add up the forces:

[Example: lambdas-for-one-query](../examples/lambdas-for-one-query.py)

The formula's |ΔnDCG| matches the change from swapping the pair for {{out:lambdas-for-one-query:pairs where delta ndcg by formula matches swapping the pair}} of the {{out:lambdas-for-one-query:pairs with different grades}} pairs in the top 10 with different grades. The top 10's grades, from the top, are {{out:lambdas-for-one-query:grades from the top}}; an unjudged product counts as 0, as it does in the metric.

The strongest push up goes to position {{out:lambdas-for-one-query:strongest push up, position}}, an exact product, with {{out:lambdas-for-one-query:force at position 2}}; the strongest push down goes to position {{out:lambdas-for-one-query:strongest push down, position}}, an irrelevant product, with {{out:lambdas-for-one-query:force at position 10}}. The partial product at position 1 gets a net push of {{out:lambdas-for-one-query:force at position 1}}: the irrelevant products below push it up, and the exact ones push it down.

RankNet's factor in λ stays between {{out:lambdas-for-one-query:ranknet's pull, lowest}} and {{out:lambdas-for-one-query:ranknet's pull, highest}}, because the similarities lie close together, so |ΔnDCG| decides almost everything.

That example simplifies. It takes the ideal DCG from every judged product, as `lib.metrics` does, and looks at ten products. LightGBM takes the ideal from the query's training rows, and at {{version:lightgbm}} two defaults change the λ. `lambdarank_truncation_level` is 30, which limits training to the top 30 results: only pairs with a product in the current top 30 get a λ. `lambdarank_norm` is true, which normalizes the lambdas across queries; set it to false to get the original lambdarank algorithm ([Parameters](https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html)). Normalizing, as LightGBM's source does it, divides each pair's |ΔnDCG| by the gap between its scores plus 0.01, then rescales each query's λ ([`rank_objective.hpp`](https://github.com/lightgbm-org/LightGBM/blob/v4.7.0/src/objective/rank_objective.hpp)). To check the formula against the library, write it as a custom LightGBM objective, grow five small trees on this query's candidates, and grow them again with LightGBM's lambdarank, with and without those defaults:

[Example: lambdas-match-lightgbm](../examples/lambdas-match-lightgbm.py)

Over the query's {{out:lambdas-match-lightgbm:candidates}} candidates, LightGBM without normalization or truncation scores every product within {{out:lambdas-match-lightgbm:lightgbm, no normalization or truncation, largest difference from the lambdas by hand after 5 trees}} of the custom objective's scores. The gap is rounding, since LightGBM reads its sigmoid from a precomputed table (`rank_objective.hpp`). At its defaults, scores differ by up to {{out:lambdas-match-lightgbm:lightgbm at its defaults, largest difference from the lambdas by hand after 5 trees}}.

**Working rule:** Train rankers with a gradient that weighs each pair by the metric you report, as LambdaMART does, rather than regressing on grades. Know which defaults of your library change that gradient, and check on train queries that it beats a pointwise model on your data, because the families' order in a benchmark doesn't transfer by itself.

## Train LambdaMART with LightGBM {#train-lambdamart}

LightGBM trains [LambdaMART](#learn-from-pairs) with `LGBMRanker` and `objective="lambdarank"`. Four settings need care, and each is documented for {{version:lightgbm}}:

- **Rows are grouped by query.** "data should be ordered by the query", and `group` holds the number of rows of each query in that order, not query IDs, so its sizes sum to the number of rows (`sum(group) = n_samples`; [Parameters](https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html); [`LGBMRanker`](https://lightgbm.readthedocs.io/en/v4.7.0/pythonapi/lightgbm.LGBMRanker.html)).
- **Gains are exponential by default.** `label_gain` defaults to `0,1,3,7,15,31,63,...`, so "the gain of label `2` is `3`", and every label must be smaller than the number of gains (Parameters). That is Burges's DCG, with gain 2^grade − 1. The book's nDCG uses [linear gains](#gains-are-a-choice), so set `label_gain=[0, 1, 2]`.
- **nDCG is evaluated at positions 1 to 5 by default.** Set `eval_at=[10]` to stop on nDCG@10, and report the final score with `lib.metrics` anyway.
- **Validation data goes in `eval_X` and `eval_y`.** In {{version:lightgbm}}, `eval_set` is "Deprecated since version 4.7.0", and `eval_X` and `eval_y` replace it (`LGBMRanker`; [release notes](https://github.com/lightgbm-org/LightGBM/releases/tag/v4.7.0)). The examples pass `eval_X`, `eval_y` and `eval_group`.

**Early stopping** is a way to limit overfitting in a model trained in rounds: after each round, score it on data kept out of training, stop once the score no longer improves, and keep the model from the best round. Here each round adds a tree, the data kept out is a few train queries, and training stops once 30 more trees bring no gain.

So that training repeats exactly, the examples use one thread, a fixed seed and `deterministic=True`, which "should ensure the stable results when using the same data" (Parameters), with `force_row_wise=True`, which the same entry recommends, to avoid potential instability from numerical issues. `lib.ranking` holds these settings, and its `fit` applies the grouping and early stopping.

Row order matters too. Before the first tree every score is 0, so LightGBM takes the rows' order as the starting ranking for the first λ, and equal scores need a tie-break. The cross-encoder's recording lists each query's [candidates](#ranking-features) best first, which would hand the model the cross-encoder's ranking before it learned anything. So `feature_table` sorts candidates by `product_id`, and `lib.ranking.ranked` breaks ties by `product_id`.

Choose the tree size by cross-validation on the train queries. **Cross-validation** is a way to estimate how well a model will do on new data. It splits the data into parts, trains on all but one, scores the part left out, repeats for each part and averages the scores. Here the parts are five folds of queries, and early stopping needs one of them for itself. So rank each fold with a model fitted on three others and stopped early on the fifth, which scores every query once. Try eight settings, from 3 to 31 leaves at two learning rates, counting unjudged candidates as grade 0 as the metric does:

[Example: lambdamart-tree-size-on-train](../examples/lambdamart-tree-size-on-train.py)

Of {{out:lambdamart-tree-size-on-train:settings tried}} settings, the best is {{out:lambdamart-tree-size-on-train:best setting}}, at {{out:lambdamart-tree-size-on-train:3 leaves, learning rate 0.1, cross-validated ndcg@10}}; LightGBM's default of 31 leaves at 0.1 (`LGBMRanker`) scores {{out:lambdamart-tree-size-on-train:31 leaves, learning rate 0.1, cross-validated ndcg@10}}. The best of all the settings flatters itself, so expect less on held-out queries.

One choice depends on the store's judgments. Nobody judged a share of {{out:ranking-features-by-grade:share of train candidates nobody judged}} of the train candidates. A model can count them as grade 0, or learn from judged candidates only; [unjudged isn't irrelevant](#unjudged-results), but the model will rank them at query time either way. Compare both by cross-validation at the chosen tree size, with a pointwise regression on the grades beside them:

[Example: lambdamart-choices-on-train](../examples/lambdamart-choices-on-train.py)

Counting unjudged candidates as 0 scores higher than leaving them out, {{out:lambdamart-choices-on-train:lambdarank, unjudged as 0, cross-validated ndcg@10}} against {{out:lambdamart-choices-on-train:lambdarank, unjudged left out, cross-validated ndcg@10}}, a difference of {{out:lambdamart-choices-on-train:lambdarank, unjudged left out, minus the first}} with a permutation p-value of {{out:lambdamart-choices-on-train:lambdarank, unjudged left out, minus the first, permutation p}}. A model that never sees an unjudged candidate in training still has to rank them, and [the features](#ranking-features) say they look like irrelevant products.

Pointwise regression scores {{out:lambdamart-choices-on-train:pointwise regression, unjudged as 0, cross-validated ndcg@10}}, a difference of {{out:lambdamart-choices-on-train:pointwise regression, unjudged as 0, minus the first}} (p = {{out:lambdamart-choices-on-train:pointwise regression, unjudged as 0, minus the first, permutation p}}), so on the store's train queries a [tuning check against a pointwise model](#learn-from-pairs) favours LambdaMART.

Against semantic retrieval's {{out:lambdamart-choices-on-train:semantic, train ndcg@10}}, the chosen setup differs by {{out:lambdamart-choices-on-train:first setup minus semantic}}, with a permutation p-value of {{out:lambdamart-choices-on-train:first setup minus semantic, permutation p}}: even on the queries that chose it, it shows no gain the train queries can tell from chance.

**Working rule:** Sort rows by query and pass `group`, set `label_gain` to the gains your metric uses, stop early on held-out train queries through `eval_X` and `eval_y`, and fix the seed and thread count. Order each query's candidates by product ID, as chapter 3 advises, and break score ties the same way. Count unjudged candidates as grade 0 unless cross-validation on train queries says otherwise. With few judged queries, try small trees.

## Report LambdaMART on the test queries {#lambdamart-on-test-queries}

A model tuned on train queries is reported once on the test queries, by a comparison planned before looking. **Feature importance** is a score for how much a model relied on each input column. In tree models, gain importance adds up how much each split on the column improved the fit. It describes the model, not cause and effect. LightGBM's `"gain"` importance is the "total gains of splits which use the feature" ([`Booster`](https://lightgbm.readthedocs.io/en/v4.7.0/pythonapi/lightgbm.Booster.html)), so a feature with no gain plays no part in the score.

The first [planned comparison](#ranking) uses the setup [chosen on train](#train-lambdamart): [LambdaMART](#learn-from-pairs) on all the [features](#ranking-features), with 3 leaves at a learning rate of 0.1, unjudged candidates as grade 0, and candidates in `product_id` order. It fits on {{out:lambdamart-on-test:queries fitted}} train queries, stops early on {{out:lambdamart-on-test:queries held out for stopping}} others, and ranks each test query's candidates. A gain needs a permutation p-value below {{out:lambdamart-on-test:p-value threshold}}:

[Example: lambdamart-on-test](../examples/lambdamart-on-test.py)

Of {{out:lambdamart-on-test:trees tried}} trees tried, early stopping keeps {{out:lambdamart-on-test:trees kept by early stopping}}. On the queries held out for stopping, LightGBM's own nDCG@10, whose ideal comes from their candidates alone, rises from {{out:lambdamart-on-test:stopping queries' ndcg@10, first tree}} after the first tree to {{out:lambdamart-on-test:stopping queries' ndcg@10, trees kept}} at the trees kept.

The trees use {{out:lambdamart-on-test:features the trees use}} features, but they lean on the cross-encoder, which takes a share of {{out:lambdamart-on-test:share of gain, cross_encoder}} of the gain, ahead of `similarity` at {{out:lambdamart-on-test:share of gain, similarity}}, `name_match` at {{out:lambdamart-on-test:share of gain, name_match}} and `bm25` at {{out:lambdamart-on-test:share of gain, bm25}}. So serving the model means a cross-encoder call for every candidate.

LambdaMART doesn't establish a gain on the test queries: it scores {{out:lambdamart-on-test:lambdamart, test ndcg@10}} nDCG@10, against semantic retrieval's {{out:lambdamart-on-test:semantic, test ndcg@10}}, at a permutation p-value of {{out:lambdamart-on-test:lambdamart, permutation p}} ([all five comparisons](#ranking-decisions)). [Judged@10](#score-every-test-query) is {{out:lambdamart-on-test:lambdamart, test judged@10}} for LambdaMART and {{out:lambdamart-on-test:semantic, test judged@10}} for semantic retrieval.

**Working rule:** Adopt a learned ranker only when its planned test comparison is established. Read its gain importance before you trust it, because the features it leans on are the ones you'll pay for at query time. Early stopping on a few held-out queries keeps very different numbers of trees from one split to the next, from {{out:lambdamart-tree-size-on-train:3 leaves, learning rate 0.1, trees kept per fold}} across the cross-validation folds to {{out:lambdamart-on-test:trees kept by early stopping}} here. A rule of thumb, not a measurement: with this few queries, judge more queries before you tune further, and treat any one stopping point as noise.

## Rerank semantic retrieval with a cross-encoder {#rerank-semantic-with-cross-encoder}

[Semantic retrieval](#search-by-meaning) uses an embedding model, also called a [**bi-encoder**](#turn-text-into-embeddings), which reads the query and each product separately, so product embeddings are computed ahead of time. A [**cross-encoder**](#rerank-with-cross-encoder) reads the query and one product together and outputs one score ([Nogueira and Cho, 2019](https://arxiv.org/abs/1901.04085)). It can relate every query word to every product word, and it pays for that. It is often slower than a Sentence Transformer model, because it computes for each pair rather than each text, and so "Cross Encoders are often used to re-rank the top-k results" ([Sentence Transformers](https://sbert.net/docs/cross_encoder/usage/usage.html)). The store's cross-encoder ([see the opening](#ranking)) is small for a language model, with 149M parameters ([model card](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base)). It is the open model `{{out:cross-encoder-on-semantic:cross-encoder model}}`, whose **manifest**, the file saved with its recording, gives its licence as {{out:cross-encoder-on-semantic:licence in the manifest}}. We chose it because anyone can download it and rerun the recording. `recordings/cross_encoder.py` scored the union of BM25's and semantic retrieval's top 100 for every query (for two queries, its semantic list differs from `lib.semantic`'s by a near-tie at the 100th place).

[Chapter 1](#rerank-with-cross-encoder) reranked the hybrid run. Here the cross-encoder reranks the ranker to beat, semantic retrieval's top {{out:cross-encoder-on-semantic:rerank depth}}: the same products the [LLM rerankers](#llm-pointwise-reranking) read, so the chapter's three rerankers start from identical lists. The chapter fixed that depth before any test result, and doesn't tune it. Reorder the top 20 by the recorded scores and keep the rest in place. That is the second [planned comparison](#ranking), which needs a p-value below {{out:lambdamart-on-test:p-value threshold}}:

[Example: cross-encoder-on-semantic](../examples/cross-encoder-on-semantic.py)

Reranking the top 20 doesn't establish a gain: the rerank scores {{out:cross-encoder-on-semantic:cross-encoder, test ndcg@10}} against {{out:cross-encoder-on-semantic:semantic, test ndcg@10}}, with a permutation p-value of {{out:cross-encoder-on-semantic:cross-encoder, permutation p}} (see [the decisions table](#ranking-decisions)). The top 20 holds the products the LLM rerankers saw for {{out:cross-encoder-on-semantic:queries whose top 20 holds the products the llm rerankers saw}} test queries, and the reranker changes the first product for {{out:cross-encoder-on-semantic:queries whose first product changes}} of them.

[Judged@10](#score-every-test-query) falls from {{out:cross-encoder-on-semantic:semantic, test judged@10}} to {{out:cross-encoder-on-semantic:cross-encoder, test judged@10}}, and the unjudged places in the test top 10s go from {{out:cross-encoder-on-semantic:semantic, unjudged places in the test top 10s}} to {{out:cross-encoder-on-semantic:cross-encoder, unjudged places in the test top 10s}}.

On the train queries, the same rerank scores {{out:rerank-depth-on-train:depth 20, train ndcg@10}} against semantic retrieval's {{out:rerank-depth-on-train:depth 0 (semantic alone), train ndcg@10}} ([depth sweep](#rerank-depth-from-budget)). The train queries are another sample, and their verdict repeats what [chapter 3](#split-changes-the-verdict) found: two close rankers' order can flip between sets of queries.

**Working rule:** Rerank your strongest retrieval, at a depth fixed before you look at test results, and adopt the reranker only on an established gain on held-out queries. The store's general-purpose cross-encoder stays out of the pipeline.

## Score each product with an LLM {#llm-pointwise-reranking}

An LLM can rerank too, in three ways. **Pointwise LLM reranking** is reordering search results by asking a language model to judge each one alone against the query and return a label or a score. The calls can run in parallel, but the model never compares two results directly.

The other two ways do compare them. **Pairwise LLM reranking** is a way to order search results by showing them to a language model two at a time, asking which fits the query better, and combining the answers into a ranking. It usually needs many more calls than judging each result once.

**Listwise LLM reranking** is a way to order search results by showing a language model a list of them in one prompt and asking for the whole order at once. It needs few calls, but the answer can change with the order in which the results are shown. Qin et al. compare it with the other two ([Qin et al., 2024](https://arxiv.org/abs/2306.17563)).

This section tries the first. In one study, on eight datasets from BEIR, a collection of retrieval benchmarks used to test models on data they weren't trained for, pointwise prompts did better with graded answers than with yes or no, because "the lack of intermediate relevance label options may cause the LLM to provide noisy or biased answers" ([Zhuang et al., 2024a](https://arxiv.org/abs/2310.14122)).

The store's LLM, the open model named in [the chapter's opening](#ranking), saw the query and one product at a time: name, class, category, description and attributes ([what the LLM saw](#what-the-llm-saw)). The prompt asks for a label, `exact`, `partial` or `irrelevant`, and "a score from 0 to 100 for how well it matches". Reorder [semantic retrieval](#search-by-meaning)'s top 20 by that score; when two products tie, they keep semantic retrieval's order, a rule fixed with the recording. That reorder is the third [planned comparison](#ranking), held to a p-value below {{out:lambdamart-on-test:p-value threshold}}:

[Example: llm-pointwise-rerank](../examples/llm-pointwise-rerank.py)

The recording made {{out:llm-pointwise-rerank:calls per query}} calls per query, and {{out:llm-pointwise-rerank:answers without a score}} answers came back without a score. The scores are coarse. The median query gets {{out:llm-pointwise-rerank:distinct scores per query, median}} distinct scores for its 20 products, and a share of {{out:llm-pointwise-rerank:share of products scored 100}} of all products score 100. In {{out:llm-pointwise-rerank:queries where most of the reranked top 10 shares its score}} queries, most of the reranked top 10 shares its score with another product, so the tie-break, semantic retrieval's order, decides much of the list.

With this prompt, on these lists, the LLM calls fewer products exact than people did:

| Label | LLM | People |
| --- | --- | --- |
| exact | {{out:llm-pointwise-rerank:products the llm labels exact}} | {{out:llm-pointwise-rerank:products people judged exact}} |
| partial | {{out:llm-pointwise-rerank:products the llm labels partial}} | {{out:llm-pointwise-rerank:products people judged partial}} |
| irrelevant | {{out:llm-pointwise-rerank:products the llm labels irrelevant}} | {{out:llm-pointwise-rerank:products people judged irrelevant}} |
| nobody judged | – | {{out:llm-pointwise-rerank:products nobody judged}} |

On these lists that holds, but [chapter 4](#read-llm-error-direction) shows that the direction of an LLM's disagreement with people changes with the pairs judged and the prompt, so don't carry this one elsewhere.

The pointwise rerank doesn't establish a gain either: it scores {{out:llm-pointwise-rerank:llm pointwise, test ndcg@10}} against {{out:llm-pointwise-rerank:semantic, test ndcg@10}}, at a permutation p-value of {{out:llm-pointwise-rerank:llm pointwise, permutation p}} (see [the decisions table](#ranking-decisions)).

The LLM's order puts more unjudged products into the top 10s: {{out:llm-pointwise-rerank:llm pointwise, unjudged places in the test top 10s}} places instead of {{out:llm-pointwise-rerank:semantic, unjudged places in the test top 10s}}, and [judged@10](#score-every-test-query) falls from {{out:llm-pointwise-rerank:semantic, test judged@10}} to {{out:llm-pointwise-rerank:llm pointwise, test judged@10}}.

**Working rule:** If you rerank pointwise with an LLM, ask for a graded label or a score, count the distinct scores it gives per query, and decide the tie-break in advance: retrieval's order is a safe default. Score the result with human judgments, never with the same LLM's grades.

## Order the 20 products with one LLM prompt {#llm-listwise-reranking}

The third way, a [listwise](#llm-pointwise-reranking) prompt, numbers the candidates and asks the LLM to return the numbers in order of relevance. RankGPT introduced this as permutation generation ([Sun et al., 2023](https://arxiv.org/abs/2304.09542)). A prompt can hold only so many products. A **sliding window**, in reranking with a language model, is a way to sort a list too long for one prompt. The model orders one part of the list at a time, moving up from the bottom in overlapping steps, so good results rise. RankGPT reranks BM25's top 100 this way, with "a window size of 20 and step size of 10" (sections 3.2 and 6.1).

The answer has to be a valid ordering, and that can fail: with moderate LLMs of 2023, such as the 20-billion-parameter Flan-UL2, listwise prompts nearly always fail, through missing, repeated or refused rankings ([Qin et al., 2024](https://arxiv.org/abs/2306.17563)).

The store's [LLM](#ranking) saw {{out:llm-listwise-rerank:products per call}} products per prompt, one window. The prompt shows each product as a short line: name, class, attributes and the first 160 characters of the description. Its last instruction reads: "{{out:llm-listwise-rerank:prompt asks for}}" The JSON schema requires exactly 20 numbers, but not 20 different ones, so the recording repairs any answer with a repeated or missing number and flags it. Reorder [semantic retrieval](#search-by-meaning)'s top 20 by the answer the LLM gave when shown them in semantic order. That rerank is the fourth [planned comparison](#ranking), held to a p-value below {{out:lambdamart-on-test:p-value threshold}}:

[Example: llm-listwise-rerank](../examples/llm-listwise-rerank.py)

The recording made {{out:llm-listwise-rerank:listwise calls, both orders}} listwise calls, two per test query, and {{out:llm-listwise-rerank:answers that needed repair}} answers needed repair. The rerank changes the first product for {{out:llm-listwise-rerank:queries whose first product changes}} queries.

The listwise rerank's gain isn't established: it scores {{out:llm-listwise-rerank:llm listwise, test ndcg@10}} against {{out:llm-listwise-rerank:semantic, test ndcg@10}}, at a permutation p-value of {{out:llm-listwise-rerank:llm listwise, permutation p}} ([all five comparisons](#ranking-decisions)).

[Judged@10](#score-every-test-query) falls here too, from {{out:llm-listwise-rerank:semantic, test judged@10}} to {{out:llm-listwise-rerank:llm listwise, test judged@10}}, with {{out:llm-listwise-rerank:llm listwise, unjudged places in the test top 10s}} unjudged places where semantic retrieval has {{out:llm-listwise-rerank:semantic, unjudged places in the test top 10s}}.

**Working rule:** Check every listwise answer before you use it: count missing, repeated and unknown numbers, and log how many answers needed repair. Constrain the answer's shape with a schema when your runtime supports one. Fix the window, the step and the order you show the products in before you measure, because the order changes the answer, as the [next check](#llm-position-bias) shows.

## Reverse the input to measure positional bias {#llm-position-bias}

**Positional bias**, in a language model, is its tendency to let an item's place in the prompt, such as first or last, affect how it ranks or judges that item. Showing the same items in another order and comparing the answers reveals it. It isn't the click [position bias](#clicks-are-not-judgments) of shoppers, and a [listwise answer](#llm-listwise-reranking) can suffer from it. "Large language models (LLMs) exhibit positional bias in how they use context, which especially complicates listwise ranking" ([Tang et al., 2024](https://arxiv.org/abs/2310.07712)). On TREC DL19, the 2019 queries of TREC's Deep Learning track, a passage-ranking benchmark, gpt-3.5-turbo reranked BM25's top 100 to an nDCG@10 of 65.80 when shown BM25's order, 32.77 when shown it reversed and 25.17 when shown a random order ([Sun et al., 2023, Table 5](https://arxiv.org/abs/2304.09542)). So we show the LLM the same products in two orders and compare its answers. [**Kendall's tau**](#system-order-human-versus-llm) measures how alike two orderings are, from 1 for the same order to −1 for the reverse, by counting the pairs they put the same way round ([chapter 4](#system-order-human-versus-llm)).

The recording sent each test query's listwise prompt to the [same LLM](#ranking) twice. The first prompt showed [semantic retrieval](#search-by-meaning)'s top 20 in semantic order, as the [listwise rerank](#llm-listwise-reranking) used; the second showed them reversed. Out of the {{out:listwise-position-bias:test queries}} test queries, how often will the LLM put the same product first both times? Write your number down.

[Example: listwise-position-bias](../examples/listwise-position-bias.py)

The same product comes first for {{out:listwise-position-bias:queries with the same first product}} of the {{out:listwise-position-bias:test queries}} queries, so the expectation that a capable model finds the same best match whichever way the list comes holds for only a share of {{out:listwise-position-bias:share of queries with the same first product}} of the queries.

The two answers agree with a mean tau of {{out:listwise-position-bias:tau between the two answers, mean}}, and per query the tau runs from {{out:listwise-position-bias:tau between the two answers, lowest}} to {{out:listwise-position-bias:tau between the two answers, highest}}. Their top 10s share {{out:listwise-position-bias:top-10 products in common, mean}} products on average, as few as {{out:listwise-position-bias:top-10 products in common, fewest}}.

The answers also lean toward the order shown. Each answer's tau against its own input order is {{out:listwise-position-bias:tau between the order shown and the answer, semantic order}} for the semantic order and {{out:listwise-position-bias:tau between the order shown and the answer, reversed order}} for the reversed one. An LLM that ignored the order would give the same answer both times, so its reversed answer would have a tau of {{out:listwise-position-bias:the same, if the order shown made no difference}} against the reversed input. The reversed answer sits far nearer its own input order than that: positional bias, for this model, prompt and these queries. The reversed answer scores {{out:listwise-position-bias:reversed answer, test ndcg@10, not a planned comparison}} nDCG@10; it is not a planned comparison, so the chapter doesn't test it.

Three remedies exist. Pairwise ranking prompting asks the LLM about each pair twice, once in each order, and counts a disagreement as a tie ([Qin et al., 2024](https://arxiv.org/abs/2306.17563)). Permutation self-consistency reranks several shuffled orders and aggregates the answers, which raised scores by up to 7 to 18% for GPT-3.5 and 8 to 16% for LLaMA v2 (70B) (Tang et al., 2024). And rerankers fine-tuned for listwise ranking, such as the open RankZephyr, are reported to be "resilient against variations in initial document ordering" ([Pradeep et al., 2023](https://arxiv.org/abs/2312.02724)); the store didn't record one.

**Working rule:** Before you trust a listwise LLM reranker, run each query in at least two orders and report how much the answers agree. When agreement is low, aggregate several orders or ask each pair in both orders, and count those calls against [your budget](#rerank-depth-from-budget). In production, show the products in retrieval's order every time, so that the same list at least gets the same answer.

## Set the rerank depth from a budget {#rerank-depth-from-budget}

A search pipeline runs in stages, each slower and given fewer candidates than the last, and every reranker in this chapter adds one. Multi-stage rankers offer "the ability to trade off quality against latency by controlling the admission of candidates into each pipeline stage" ([Nogueira et al., 2019](https://arxiv.org/abs/1910.14424)). The **rerank depth** is how many of the first search results a reranker, a slower model that is usually more accurate, reorders for each query. A greater depth can rescue good results from further down, but it adds time and cost. So the depth is a budget decision.

Timings vary with hardware and running-time choices ([Peng et al., 2025](https://arxiv.org/abs/2507.06223)), so this section counts what drives them instead: model calls and the text they read, per query, multiplied by the model's size. The store's cross-encoder has 149M parameters ([model card](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base)), and its LLM about 12 billion ([model card](https://ai.google.dev/gemma/docs/core/model_card_4)), some 80 times as many.

At depth 20, count each reranker's model calls and the characters it reads per test query, from the products' text and the recorded prompts, plus the calls two designs the store didn't record would need:

[Example: reranker-prompt-sizes](../examples/reranker-prompt-sizes.py)

| Reranker, top 20 | Model calls per query | Characters read per query |
| --- | --- | --- |
| Cross-encoder | {{out:reranker-prompt-sizes:cross-encoder, model calls per query}} | {{out:reranker-prompt-sizes:cross-encoder, characters read per query, mean}} |
| LLM, pointwise | {{out:reranker-prompt-sizes:llm pointwise, model calls per query}} | {{out:reranker-prompt-sizes:llm pointwise, characters read per query, mean}} |
| LLM, listwise | {{out:reranker-prompt-sizes:llm listwise, model calls per query}} | {{out:reranker-prompt-sizes:llm listwise, characters read per query, mean}} |

Pointwise repeats the instructions and shows each product in full, so it reads the most text, in independent calls. Listwise reads the least, in one call, but must write out 20 numbers in order. Pairwise prompting over all pairs in both orders would take {{out:reranker-prompt-sizes:llm pairwise, every pair in both orders, calls per query}} calls per query, and RankGPT's sliding window over a top 100 would take {{out:reranker-prompt-sizes:llm listwise over the top 100, window 20, step 10, calls per query}}. In one published measurement on [TREC DL19](#llm-position-bias), reranking BM25's top 100 with Flan-T5-XL on one RTX A6000 GPU, pointwise yes-or-no prompting scored 0.650 nDCG@10 at 1.5 seconds per query, and pairwise prompting over all pairs 0.713 at 254.9 seconds, with 9,900 LLM calls ([Zhuang et al., 2024b](https://arxiv.org/abs/2310.09497)). [LambdaMART](#lambdamart-on-test-queries) with the cross-encoder as a feature needs a cross-encoder score for every candidate, a median of {{out:rerank-depth-on-train:pairs per query to score every candidate, median}} pairs per query.

For the cross-encoder, cost grows in step with depth, so the question is where quality stops growing. Sweep the depth on the train queries:

[Example: rerank-depth-on-train](../examples/rerank-depth-on-train.py)

The cross-encoder's gain flattens between 20 and 30, near the depth fixed to match the LLM recording. From semantic retrieval's {{out:rerank-depth-on-train:depth 0 (semantic alone), train ndcg@10}}, reranking the top 5 gives {{out:rerank-depth-on-train:depth 5, train ndcg@10}} and the top 20 {{out:rerank-depth-on-train:depth 20, train ndcg@10}}. The top 30 adds {{out:rerank-depth-on-train:depth 30, change from the depth before}} for half as many pairs again. Deeper, it falls: {{out:rerank-depth-on-train:depth 50, train ndcg@10}} at 50 and {{out:rerank-depth-on-train:depth 75, train ndcg@10}} at 75.

On test, [the depth-20 rerank](#rerank-semantic-with-cross-encoder) didn't establish a gain, so for the store the cheapest reranker, none, is also the one to keep.

**Working rule:** For each reranker you consider, count calls and characters per query at each depth, and set the depth on train queries. A rule of thumb, not a measurement: rerank only as deep as the depth where train nDCG@10 stops improving, because every product past it costs the same and adds nothing. Then time that configuration on your own hardware and traffic, and keep the stage only if it fits the latency budget.

## Distill the cross-encoder into a small ranker {#distill-the-cross-encoder}

A reranker too slow for [the budget](#rerank-depth-from-budget) can teach a fast one. **Distillation** is a way of training a small model, the student, on the outputs of a larger one, the teacher. The small model learns to answer much as the large one does, and costs less to run. Hinton et al. describe it as distilling an ensemble's knowledge into a single model ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)).

A **teacher**, in distillation, is a large model whose outputs a smaller one, the student, is trained to imitate. It can label data that no person has judged. In ranking, its scores become the student's labels, and it can score every candidate. When the two models' scores differ in size, as scores from different architectures often do, the student can learn the margin between two products' scores instead, with a loss called Margin-MSE ([Hofstätter et al., 2020](https://arxiv.org/abs/2010.02666)).

A **student** is a small model trained, by distillation, to imitate the outputs of a larger one, the teacher. The aim is a model that keeps much of the teacher's quality on a task but is cheaper and faster to run. The teacher can be an LLM. RankGPT reports a distilled 440M model outperforming a 3B supervised model on the BEIR benchmark ([Sun et al., 2023](https://arxiv.org/abs/2304.09542); [BEIR](#llm-pointwise-reranking)). In one product-search study of queries with superlatives, lightweight models took over an LLM's interpretations, where reranking with the LLM directly has a prohibitive latency ([Zhu et al., 2025](https://arxiv.org/abs/2511.13994)).

At the store, the teacher is the cross-encoder. The student is a LightGBM regression on the {{out:distilled-ranker-on-test:student features}} [features](#ranking-features) that need no model call beyond the one retrieval already makes: everything but `cross_encoder`. Its label is the teacher's raw score, which a tree regression can match on the teacher's own scale. It ranks the same [candidates](#ranking-features), in `product_id` order, with trees the size [chosen for LambdaMART](#train-lambdamart). First, compare the student with a LambdaMART model trained on human grades with the same features, by cross-validation on the train queries:

[Example: distillation-on-train](../examples/distillation-on-train.py)

On these train queries, with these features, the teacher's labels on every candidate trained a better ranker than people's grades did, with unjudged candidates counted as 0. The student scores {{out:distillation-on-train:student, teacher's labels, train ndcg@10}}, and the teacher's own order of the candidates {{out:distillation-on-train:teacher, train ndcg@10}}.

The model trained on human grades scores {{out:distillation-on-train:lambdarank, human grades, same features, train ndcg@10}}, below semantic retrieval's {{out:distillation-on-train:semantic, train ndcg@10}}, and the student minus it is {{out:distillation-on-train:student minus the human-graded ranker}}, with a permutation p-value of {{out:distillation-on-train:student minus the human-graded ranker, permutation p}}. That is a tuning check on train queries, not evidence.

Then fit the student on the train queries, with early stopping on the same held-out train queries as [LambdaMART](#lambdamart-on-test-queries), and run the last [planned comparison](#ranking), at the same threshold of {{out:lambdamart-on-test:p-value threshold}}:

[Example: distilled-ranker-on-test](../examples/distilled-ranker-on-test.py)

The teacher labels all {{out:distilled-ranker-on-test:train candidates the teacher labels}} train candidates, {{out:distilled-ranker-on-test:of them, judged by nobody}} of them judged by nobody, and early stopping keeps {{out:distilled-ranker-on-test:trees kept by early stopping}} trees.

The student leans on `similarity`, which takes a share of {{out:distilled-ranker-on-test:student's share of gain, similarity}} of the gain, ahead of `name_match` at {{out:distilled-ranker-on-test:student's share of gain, name_match}} and `bm25` at {{out:distilled-ranker-on-test:student's share of gain, bm25}}. On the test candidates, its scores agree with semantic similarity at a mean tau of {{out:distilled-ranker-on-test:tau between student and similarity, mean over test queries}} per query, and with the teacher's at {{out:distilled-ranker-on-test:tau between student and cross_encoder, mean over test queries}}. So the student learned mostly semantic retrieval's order, nudged toward the teacher's by name and BM25 matches.

The student doesn't establish a gain: the distilled ranker scores {{out:distilled-ranker-on-test:distilled, test ndcg@10}} nDCG@10 against semantic retrieval's {{out:distilled-ranker-on-test:semantic, test ndcg@10}}, at a permutation p-value of {{out:distilled-ranker-on-test:distilled, permutation p}} (see [the decisions table](#ranking-decisions)). The teacher's own order of the test candidates, which the chapter didn't plan to test, scores {{out:distilled-ranker-on-test:teacher's own order of the candidates, test ndcg@10, not a planned comparison}}.

[Judged@10](#score-every-test-query) is {{out:distilled-ranker-on-test:distilled, test judged@10}} for the student against {{out:distilled-ranker-on-test:semantic, test judged@10}} for semantic retrieval, and the student's top 10s hold {{out:distilled-ranker-on-test:distilled, unjudged places in the test top 10s}} unjudged places where semantic retrieval has {{out:distilled-ranker-on-test:semantic, unjudged places in the test top 10s}}.

**Working rule:** Distil when a reranker earns an established gain but costs too much per query: label every candidate of your train queries with the teacher, train the student on features you can compute without the teacher, and test the student against your retrieval on held-out queries. Read the student's gain importance: when retrieval's own score dominates it, the student is mostly your retrieval. Use margins between pairs when the student can't match the teacher's scale. The store has no teacher that beats semantic retrieval yet, so it keeps the code and doesn't ship the student.

## What goes wrong in production {#ranking-in-production}

A live ranker computes features and calls models while the shopper waits, with code and model versions that can drift from those it was trained and tested with.

**Features drift between training and serving.** If the live system tokenizes differently, rescales BM25 or upgrades the embedding model, the learned weights meet different numbers, and nothing raises an error. Compute features with one shared code path, and log them with each served ranking.

**Row order leaks into training.** LightGBM's lambdarank starts from the order of its input rows, and a ranking breaks ties somehow. A file sorted by a reranker's score hands the model that reranker's ranking. Sort candidates by an ID, or shuffle them with a fixed seed, before every fit and every scoring.

**Judgments come from a pool.** WANDS judged only the products its own systems put forward ([chapter 2](#pooled-judgments)). Counting unjudged candidates as irrelevant teaches a model to demote whatever those systems didn't find. Check [judged@10](#score-every-test-query) for every ranker you add, and have its unjudged products judged before you trust a gain.

**LLM judges favour LLM rerankers.** In one study, rankings built from LLM assessors place LLM-based rerankers 9 to 17 positions too high on average ([Fröbe et al., 2025](https://eprints.gla.ac.uk/352747)), and using LLMs both to rank and to judge is circular, "illustrating how reliance on LLM-based assessments can distort system rankings" ([Clarke and Dietz, 2024](https://arxiv.org/abs/2412.17156)). Score LLM rerankers with human judgments, as this chapter does.

**An LLM reranker belongs to one model version and one prompt.** A different digest (the hash that identifies the exact weights), quantization (the precision the weights are stored at) or prompt wording can change every answer, and with [positional bias](#llm-position-bias), so can a change in retrieval's order. The LLM recording's manifest records the digest and both prompts verbatim; re-measure whenever either changes.

**A quantized copy can rank slightly worse.** A single 2026 paper, preliminary until others reproduce it, reports that quantizing a reranker or an embedding model to save memory can lower nDCG@10 by a small amount that a coarse test, with few judgments per query, can miss ([Wendlinger et al., 2026, arXiv 2612.39298](https://arxiv.org/abs/2612.39298)). A first check, adapted from the same paper, needs no judgments: before you ship a quantized copy, compare its top 10 with the full-precision copy's on your own queries, and count the queries where the two differ. Then confirm with judgments, because a changed top 10 can be better, worse or equally good.

**Unfamiliar queries can do worse.** A comparison of 22 reranking methods found that LLM rerankers do better on familiar queries, while "their generalization ability to novel queries varies" ([Abdallah et al., 2025](https://arxiv.org/abs/2508.16757)). Watch queries about products and styles newer than the model's training data.

**Every reranker adds a call on the shopper's path.** Count calls and text per query, as in [the budget](#rerank-depth-from-budget), set a timeout, and fall back to retrieval's order when the reranker doesn't answer in time.

**Working rule:** Log features and model versions with every ranking, put candidates in an order that carries no information, score on human judgments, check judged@10, and give each reranking stage a time limit and a fallback.

## Decisions this chapter made {#ranking-decisions}

The chapter made each choice in the list below on the train queries, and only an established planned comparison on the test queries could change the store's search.

The {{out:lambdamart-on-test:planned test comparisons}} planned comparisons, each on nDCG@10 against semantic retrieval's {{out:lambdamart-on-test:semantic, test ndcg@10}}, established below {{out:lambdamart-on-test:p-value threshold}}:


| Measure | [LambdaMART](#lambdamart-on-test-queries) | [Cross-encoder](#rerank-semantic-with-cross-encoder) | [LLM pointwise](#llm-pointwise-reranking) | [LLM listwise](#llm-listwise-reranking) | [Distilled](#distill-the-cross-encoder) |
| --- | --- | --- | --- | --- | --- |
| nDCG@10 | {{out:lambdamart-on-test:lambdamart, test ndcg@10}} | {{out:cross-encoder-on-semantic:cross-encoder, test ndcg@10}} | {{out:llm-pointwise-rerank:llm pointwise, test ndcg@10}} | {{out:llm-listwise-rerank:llm listwise, test ndcg@10}} | {{out:distilled-ranker-on-test:distilled, test ndcg@10}} |
| Mean difference | {{out:lambdamart-on-test:lambdamart, mean difference}} | {{out:cross-encoder-on-semantic:cross-encoder, mean difference}} | {{out:llm-pointwise-rerank:llm pointwise, mean difference}} | {{out:llm-listwise-rerank:llm listwise, mean difference}} | {{out:distilled-ranker-on-test:distilled, mean difference}} |
| Wins / losses / ties | {{out:lambdamart-on-test:lambdamart, wins, losses, ties}} | {{out:cross-encoder-on-semantic:cross-encoder, wins, losses, ties}} | {{out:llm-pointwise-rerank:llm pointwise, wins, losses, ties}} | {{out:llm-listwise-rerank:llm listwise, wins, losses, ties}} | {{out:distilled-ranker-on-test:distilled, wins, losses, ties}} |
| Permutation p | {{out:lambdamart-on-test:lambdamart, permutation p}} | {{out:cross-encoder-on-semantic:cross-encoder, permutation p}} | {{out:llm-pointwise-rerank:llm pointwise, permutation p}} | {{out:llm-listwise-rerank:llm listwise, permutation p}} | {{out:distilled-ranker-on-test:distilled, permutation p}} |
| Established | {{out:lambdamart-on-test:lambdamart, established at 0.01}} | {{out:cross-encoder-on-semantic:cross-encoder, established at 0.01}} | {{out:llm-pointwise-rerank:llm pointwise, established at 0.01}} | {{out:llm-listwise-rerank:llm listwise, established at 0.01}} | {{out:distilled-ranker-on-test:distilled, established at 0.01}} |
| t-test p | {{out:lambdamart-on-test:lambdamart, t-test p}} | {{out:cross-encoder-on-semantic:cross-encoder, t-test p}} | {{out:llm-pointwise-rerank:llm pointwise, t-test p}} | {{out:llm-listwise-rerank:llm listwise, t-test p}} | {{out:distilled-ranker-on-test:distilled, t-test p}} |
| 99% interval | {{out:lambdamart-on-test:lambdamart, 99% interval}} | {{out:cross-encoder-on-semantic:cross-encoder, 99% interval}} | {{out:llm-pointwise-rerank:llm pointwise, 99% interval}} | {{out:llm-listwise-rerank:llm listwise, 99% interval}} | {{out:distilled-ranker-on-test:distilled, 99% interval}} |
| t-test agrees | {{out:lambdamart-on-test:lambdamart, t-test agrees}} | {{out:cross-encoder-on-semantic:cross-encoder, t-test agrees}} | {{out:llm-pointwise-rerank:llm pointwise, t-test agrees}} | {{out:llm-listwise-rerank:llm listwise, t-test agrees}} | {{out:distilled-ranker-on-test:distilled, t-test agrees}} |
| Interval agrees | {{out:lambdamart-on-test:lambdamart, interval agrees}} | {{out:cross-encoder-on-semantic:cross-encoder, interval agrees}} | {{out:llm-pointwise-rerank:llm pointwise, interval agrees}} | {{out:llm-listwise-rerank:llm listwise, interval agrees}} | {{out:distilled-ranker-on-test:distilled, interval agrees}} |

- **{{out:lambdamart-on-test:planned test comparisons}} planned comparisons** against semantic retrieval, on human judgments, established below {{out:lambdamart-on-test:p-value threshold}}.
- **Candidates: the union of BM25's and semantic retrieval's top 100,** in `product_id` order, with score ties broken by `product_id`.
- **LambdaMART: `label_gain=[0, 1, 2]`, unjudged candidates as grade 0, 3 leaves at a learning rate of 0.1,** chosen by cross-validation on train, with early stopping on held-out train queries through `eval_X` and `eval_y`. Its gain isn't established on test, so it isn't used.
- **Rerank depth: semantic retrieval's top 20,** fixed to match the LLM recording; on train, the cross-encoder's curve flattens between 20 and 30. No reranker's gain is established on test, so none is used.
- **LLM rerankers are scored on human judgments only,** and the listwise one is checked in two input orders. Its answer depends on the order shown.
- **Costs are counted, not timed:** calls and characters per query.
- **Distillation: a LightGBM student on the cross-encoder's scores,** with no model call beyond retrieval's. It learns mostly semantic retrieval's order, shows no established gain, and isn't used.
- **The ranker to beat stays semantic retrieval alone,** with BM25, unstemmed, as the baseline.
- **What the chapter showed:** no second stage earned its place; none shows an established gain.
