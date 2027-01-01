---
chapter_id: search-end-to-end
---

# Search, end to end

By the end of this chapter you can build a rough but complete search pipeline for a product catalog, from a shopper's query to an ordered list of products, and measure with one number whether a change to that pipeline helps. Each later chapter takes one part of this pipeline and makes it solid.

Shoppers at an online furniture and home-goods store type queries such as `clear shower curtain` or `48 inch kitchen hood` into its search box. The book follows that store throughout, and calls it the store. The store needs two answers: how good its search is, and whether a change makes it better. You'll face the same two questions with any search system, so the book tries every method on the store, where you can see what each one does to real queries.

The store has what it needs to answer them: a catalog, a set of real queries, and people's judgments of which products match which query. So in this chapter you search the catalog three ways (by matching words, by matching meaning, and by combining the two), reorder the best results with a slower model, and score each version against those judgments. Not every stage improves the score. That is the chapter's main lesson: measure every change.

## Load the store's data {#store-data}

Before you can improve a search system, you need three things: the items it searches, the queries people type, and judgments that say which items match which query. Search engines call the items documents. In this book they are products.

A **judgment** is a rating, by a person or a language model, of how relevant one result is to one query. A collection of them lets you score a search system, and compare changes to it, without showing either to users. Without judgments, you can look at results and form opinions, but you can't tell a fix from a regression.

A **grade**, in search evaluation, is the number that stands for how well a result was judged to match a query, for example 2 for an exact match, 1 for a partial one and 0 for an irrelevant one. Measures of ranking quality are computed from these numbers. In the store's data, each judgment is a label for one pair of a query and a product, and its grade stands for that label.

The store's data, which the book's examples search and score, is real. It is a sample of WANDS, a public product-search dataset that Wayfair published with a paper at ECIR 2022 ([Chen et al., 2022](https://easychair.org/publications/preprint/wm4R)), under the MIT licence ([licence](https://github.com/wayfair/WANDS/blob/main/LICENSE)). The full dataset has 42,994 products, 480 queries and 233,448 judgments ([repository](https://github.com/wayfair/WANDS)). The queries are a stratified sample of real shopper queries from a quarter's search log in 2021, and each label is the majority vote of up to three trained annotators (Chen et al., sections 4.1 and 5). The script `prep/wands_sample.py` draws the book's sample, and the sample's data card, `examples/data/wands/README.md`, says how. Setup code that many examples need lives in the book's shared modules, short files in `examples/lib/` that you can open and read. `lib.store`, one of those modules, loads the sample, and the next example prints what comes back:

[Example: load-the-store](../examples/load-the-store.py)

The sample has {{out:load-the-store:products}} products and {{out:load-the-store:queries}} queries. It splits the queries once, before any ranker runs: {{out:load-the-store:train queries}} train queries for tuning and {{out:load-the-store:test queries}} test queries for reporting. Every score in this book is reported on the test queries, and nothing is tuned on them. A score on queries you tuned on measures how well you fit those queries, not how well search works.

WANDS judged some pairs more than once. The sample keeps one row per pair, {{out:load-the-store:judged pairs}} in all. When a pair's labels differ, it keeps the lower grade and lists the pair in `label_conflicts.csv`, which holds {{out:load-the-store:pairs with conflicting labels}} pairs. Code that scores a ranking reads the judgments through `lib.store.qrels`, which returns them as `{query_id: {product_id: grade}}`. [Chapter 2](#what-relevance-means) reads the judgments closely.

Each judgment is one of three labels, defined by the dataset's authors (Chen et al., section 3.2). Exact means the product fully matches the search query. Partial means it "only matches the target entity of the query, but does not satisfy the modifiers for the query." Irrelevant means the product is not relevant to the query. The book's grades are 2, 1 and 0. Of the judged pairs, {{out:load-the-store:exact pairs}} are exact, {{out:load-the-store:partial pairs}} partial and {{out:load-the-store:irrelevant pairs}} irrelevant.

**Relevant** describes a search result that meets the need behind the query. When judgments have several grades, such as exact, partial and irrelevant, a rule has to say which grades count as relevant. In this book, a relevant product is one judged exact for the query, unless a sentence says otherwise.

Three warnings come with the store's data. First, each query's `query_class` is WANDS's predicted class for it, not a judgment (Chen et al., Table 1): `foutains with brick look` is classed as `Wallpaper`. Treat it as a hint. Second, nobody judged every product for every query. That would have taken about 60 million judgments, so WANDS judged candidates gathered from products shoppers clicked or added to their carts and from several search systems, and stopped when few new exact matches turned up (Chen et al., sections 4.2 and 4.3). A product without a judgment for a query is [**unjudged**](#pooled-judgments): unknown, not irrelevant. Third, nearly every product in the sample, {{out:load-the-store:products judged for at least one query}} of {{out:load-the-store:products}}, is judged for at least one of its queries, so the sample holds fewer distractors than a full catalog would: products that compete for a query's top places without matching it.

**Working rule:** Split your queries into train and test before you change anything. Read test results to understand a ranker, but choose and tune every change on train queries, and report on test. Treat unjudged products as unknown. If you have no judgments yet, collect some before you change the ranking.

## Rank products with BM25 {#rank-with-bm25}

Searching the store's catalog takes two jobs. **Retrieval** is the first stage of search: quickly finding, out of a whole collection, the items that might match a query. It aims not to miss anything relevant, and can leave careful ordering to a later ranking stage. Here the collection is the whole catalog, and the items are its products.

**Ranking** is the step in a search system that puts the retrieved results in order, the most relevant first. The ordered list it produces is called a ranking too. The lexical approach, also called keyword search, does both jobs at once: it compares the words of the query with the words of each product's text, and scores the overlap.

BM25 is a scoring function for keyword search. It ranks documents by the query words they contain, giving rarer words more weight, counting each repeat of a word for less, and marking down long documents. Each of those three parts has a reason. A rare word gets more weight because a word that appears in few products says more about them. Repeating a word adds less and less, up to a cap, which the BM25 literature calls saturation. And a long text is discounted against a short one, so it can't win by containing more words; the parameter `b` sets how much, from 0 (no discount) to 1 (full) ([Robertson and Zaragoza, 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)). [Chapter 5](#bm25-from-scratch) builds the formula by hand.

The book's BM25 runs on bm25s {{version:bm25s}}, a Python library for BM25. By default it scores with the variant of BM25 used by the Lucene search library, with `k1=1.5` (the saturation setting) and `b=0.75` ([bm25s source](https://raw.githubusercontent.com/xhluca/bm25s/0.3.18/bm25s/__init__.py)). Its scores differ a little from the textbook formula, but a reproducibility study on three newswire collections found no significant differences in effectiveness between BM25's variants ([Kamphuis et al., 2020](https://cs.uwaterloo.ca/~jimmylin/publications/Kamphuis_etal_ECIR2020_preprint.pdf)). Before scoring, bm25s splits text into tokens. It lowercases them, keeps words of two or more characters, removes English stopwords such as `and`, and doesn't reduce words to a common stem ([bm25s tokenizer](https://raw.githubusercontent.com/xhluca/bm25s/0.3.18/bm25s/tokenization.py)). The ranker this book uses, `lib.lexical.LexicalSearch`, indexes each product's name, class, category and description, joined into one text.

The store's test query `clear shower curtain` shows BM25 at work. A shopper who types it wants a transparent curtain, and the catalog holds many curtains that aren't clear, plus accessories that share the words. Here are BM25's top 10:

[Example: first-bm25-search](../examples/first-bm25-search.py)

Most of the ten are shower curtains or liners, but the last few are shower curtain hooks. BM25 found the words "shower curtain" in the hooks' names and scored them almost as high as the curtains, because it matches words, not things: it has no idea that a hook isn't a curtain. Nothing printed here says whether the curtains are clear. For that you need the store's judgments.

**Working rule:** Start with BM25 at the library's defaults as your baseline. It needs no training data and no model, and when it goes wrong you can see which words caused it. Leave its parameters alone until you can measure a change on [train queries](#store-data). When shoppers and products use different words for the same thing, add semantic retrieval.

## Check the results against the judgments {#check-against-judgments}

A ranking means little until you know what the shopper wanted. Judgments supply that, one pair at a time. They are better evidence than clicks for this purpose. WANDS's authors note that "User behavior log data suffer from positional biases and would favor the rankings similar to the production system" (Chen et al., section 3.1). A shopper clicks what is shown first, so clicks mostly confirm the ranking you already have.

Next, set each of BM25's top 10 products for `clear shower curtain` beside its judgment. A product nobody judged for this query shows as `unjudged`:

[Example: judge-first-results](../examples/judge-first-results.py)

BM25's top 10 holds {{out:judge-first-results:exact in the top 10}} exact products, {{out:judge-first-results:partial in the top 10}} partial ones, {{out:judge-first-results:irrelevant in the top 10}} irrelevant ones (the hooks) and {{out:judge-first-results:unjudged in the top 10}} unjudged ones. The first result is partial: by [the dataset's definition](#store-data), it matches the thing the shopper asked for, a shower curtain, but not the modifier, clear.

The judgments also tell you what the best possible top 10 would hold. The judges labelled {{out:judge-first-results:products judged for this query}} products for this query, {{out:judge-first-results:exact products judged for this query}} of them exact. So an ideal ranking could fill all ten places with exact products, and BM25 filled {{out:judge-first-results:exact in the top 10}}. That gap is what a metric has to measure.

Reading results this way shows the kind of mistake a ranker makes. Here, BM25 matched the words of an accessory and missed a modifier. An average over many queries hides that, and the mistakes you see are the ones you can fix.

**Working rule:** Before you compute any metric, read the top results of five or ten queries next to their judgments. Look for patterns: accessories, missed modifiers, wrong sizes. When several top results are unjudged, have them judged before you trust a score for that query.

## Score one ranking with nDCG@10 {#score-one-ranking}

To compare rankings, you need one number per ranking. It should reward matching products, and exact ones more than partial ones, and count a product near the top more than one near the bottom, because shoppers read from the top. [**Normalized discounted cumulative gain at 10**](#build-ndcg-from-dcg), nDCG@10, does all three.

In words: each of the top 10 results earns a gain equal to its [grade](#store-data): 2 for exact, 1 for partial, 0 for irrelevant. The gain is divided by a discount that grows with position: log2 of the position plus one, so the first result counts in full and the third counts half. Adding up the discounted gains gives the discounted cumulative gain, DCG. Dividing by the DCG of the best possible top 10 for that query, the ideal DCG, puts the score between 0 and 1, where 1 means no better top 10 exists. An unjudged product earns 0.

```text
DCG@10  = sum over positions i from 1 to 10 of  grade(i) / log2(i + 1)
nDCG@10 = DCG@10 / ideal DCG@10
```

The WANDS paper scores search with nDCG@10 too, with gains of 1.0, 0.5 and 0 for exact, partial and irrelevant (Chen et al., section 6). The book's grades are twice those gains, which doubles both DCG and ideal DCG, so nDCG doesn't change.

Take [BM25's ranking of `clear shower curtain`](#check-against-judgments): a partial product first, then exact and partial curtains, then three irrelevant hooks. Compute DCG, the ideal DCG and their ratio by hand, then compare with `lib.metrics`, the shared module of the book's metrics:

[Example: ndcg-for-one-query](../examples/ndcg-for-one-query.py)

The ranking earns a DCG of {{out:ndcg-for-one-query:dcg@10}}. The best possible top 10 holds only exact products and earns {{out:ndcg-for-one-query:ideal dcg@10}}. Their ratio, {{out:ndcg-for-one-query:ndcg@10}}, matches what `ndcg_at_k` in `lib.metrics` returns: {{out:ndcg-for-one-query:ndcg@10 from lib.metrics}}. The partial product at position 1 costs the most of any single result, because it holds the place with no discount. Each hook costs less, because it sits lower, but together the hooks cost more.

That one number sums up what the judgments showed: a ranking that found the right kind of product and made two kinds of mistake. You can compute it for any ranking of any judged query, and compare.

**Working rule:** Use nDCG@10 as your headline metric when your judgments are graded and the first page of results matters most, as it does in a store's search. When you have only yes-or-no labels, or when shoppers look at one result only, another metric fits better. [Chapter 3](#choose-a-ranking-metric) builds the alternatives and says when to choose each.

## Score every test query {#score-every-test-query}

One query is an anecdote. To judge a ranker, score it on a fixed set of queries and average: in this book, the test queries. In search evaluation, a **run** is the full set of rankings one system returns for a fixed set of queries. It's scored against relevance judgments and compared with another system's run. This book writes a run as `{query_id: [product_id, ...]}`, with each ranking best first. `lib.metrics.evaluate` scores a run against the judgments and returns one row per query.

Next to nDCG@10, `evaluate` reports [**judged@10**](#unjudged-results): the share of the top 10 that has any judgment for the query. Because unjudged products count as grade 0, a low judged@10 means the score is partly a guess. It can't tell an irrelevant product from a relevant one that nobody judged.

Now run [BM25](#rank-with-bm25) on every test query, keep its top 100 products for each, and score the run:

[Example: bm25-test-scores](../examples/bm25-test-scores.py)

Over {{out:bm25-test-scores:test queries}} test queries, BM25 averages an nDCG@10 of {{out:bm25-test-scores:mean ndcg@10}}, with a mean judged@10 of {{out:bm25-test-scores:mean judged@10}}. That average is the store's first measured result, and every later ranker is compared with it.

The average hides a wide spread. Scores run from {{out:bm25-test-scores:lowest ndcg@10}} to {{out:bm25-test-scores:highest ndcg@10}}, with a median of {{out:bm25-test-scores:median ndcg@10}}, and {{out:bm25-test-scores:queries with ndcg@10 of 1}} queries score a perfect 1.

{{fig:bm25-test-query-scores}} draws each test query as one bar, sorted from lowest to highest, with the mean as a dashed line. The bars climb from the lowest score to the highest, and {{out:figure-bm25-test-query-scores:queries below the mean}} of the {{out:bm25-test-scores:test queries}} sit under the mean, so more than half of the queries score under the average.

![Sorted from lowest to highest, more than half of the test queries' nDCG@10 bars sit under the mean line, so the average alone hides the spread.](../examples/figures/bm25-test-query-scores.svg "BM25's nDCG@10 on each test query, sorted, with the mean as a dashed line")

[Example: figure-bm25-test-query-scores](../examples/figure-bm25-test-query-scores.py)

The lowest-scoring query, `{{out:bm25-test-scores:lowest query}}`, has a judged@10 of {{out:bm25-test-scores:judged@10 of the lowest query}}. Another low scorer, `outdoor light fixtures`, has a judged@10 of {{out:bm25-test-scores:judged@10 for outdoor light fixtures}}: BM25's top 5 holds an exact outdoor light, then light bulbs that share the query's words and that nobody judged for this query. A bulb isn't a light fixture, so here the grade of 0 is probably fair. But the metric can't know that, and for another ranker or another query, unjudged products may be good ones.

**Working rule:** Report the mean nDCG@10 over the test queries with mean judged@10 beside it, and read the lowest-scoring queries every time you score a run. When one ranker's judged@10 is lower than another's, find out why before you compare their nDCG: the gap may come from missing judgments, not worse results.

## Search by meaning with embeddings {#search-by-meaning}

Lexical retrieval fails when the shopper's words and the product's words differ, or when shared words mean different things, as with [the hooks that BM25 ranks](#rank-with-bm25) for `clear shower curtain`. **Semantic retrieval** is search that finds documents by meaning instead of shared words, usually by comparing vectors that a model computes for the query and each document. A search for `sofa` can then find a page that only says `couch`.

Those vectors are embeddings. An **embedding** is a list of numbers, a vector, that a trained model computes for a text or another item, such as an image, so that items with similar meanings get nearby vectors. It lets software compare meanings by measuring how close two vectors are. Here the items are texts, the model is a neural network, and nearby vectors are ones that point in similar directions. You embed every product once, ahead of time. At search time, you embed the query and return the products whose vectors are closest to it. With every vector scaled to length 1, closeness is the dot product of two vectors, which equals the cosine of the angle between them.

Embedding the products ahead of time is what makes this fast. In the paper that introduced Sentence-BERT, finding the most similar pair among 10,000 sentences took about 65 hours on a V100 GPU when BERT read every pair. Embedding each sentence once and comparing the embeddings took about 5 seconds, almost all of it spent computing the embeddings: the comparison itself took about 0.01 seconds ([Reimers and Gurevych, 2019](https://arxiv.org/abs/1908.10084)).

The store's embeddings come from the open model `Snowflake/snowflake-arctic-embed-m-v1.5`. Examples never call a model, so that every example runs offline and gives the same output each time. Instead, a **recording**, here the script `recordings/embeddings.py`, runs the model once and saves its vectors, and the examples read them offline through `lib.recorded`. We chose this model because it is open and under the Apache 2.0 licence, so anyone can download the pinned version and rerun the recording. The recording adds to each query the instruction that the model's card asks for ("Represent this sentence for searching relevant passages:") and embeds products as they are ([model card](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5)). The book's semantic retrieval, built as `lib.semantic.SemanticSearch`, multiplies every product vector by the query vector and sorts the results. [Chapter 6](#exact-nearest-neighbours-numpy) builds it step by step.

Every product is a vector of {{out:first-semantic-search:dimensions}} numbers, and semantic retrieval compares the query's vector with each one; here are the ten closest, with their judgments:

[Example: first-semantic-search](../examples/first-semantic-search.py)

On this query, semantic retrieval does better than BM25. Its top 10 holds {{out:first-semantic-search:exact in the top 10}} exact products, against [BM25's {{out:judge-first-results:exact in the top 10}}](#check-against-judgments), and {{out:first-semantic-search:irrelevant in the top 10}} irrelevant ones. Its nDCG@10 is {{out:first-semantic-search:ndcg@10}}, against [BM25's {{out:ndcg-for-one-query:ndcg@10}}](#score-one-ranking). Notice how close the similarities are: the first and the tenth differ by {{out:first-semantic-search:similarity spread in the top 10}}. Semantic retrieval always returns something, ranked by small differences.

One query can mislead, so compare the two rankers on every test query:

[Example: compare-lexical-semantic](../examples/compare-lexical-semantic.py)

Averaged over the test queries, semantic retrieval is ahead: an nDCG@10 of {{out:compare-lexical-semantic:semantic ndcg@10}} against BM25's {{out:compare-lexical-semantic:bm25 ndcg@10}}. Its judged@10, {{out:compare-lexical-semantic:semantic judged@10}}, is also higher than BM25's {{out:compare-lexical-semantic:bm25 judged@10}}, so part of BM25's deficit could come from products nobody judged. For [`outdoor light fixtures`](#score-every-test-query), at least, those products are light bulbs, and a score of 0 is fair.

Semantic retrieval is better on {{out:compare-lexical-semantic:semantic better}} queries, BM25 on {{out:compare-lexical-semantic:bm25 better}}, and {{out:compare-lexical-semantic:tied}} are tied. The store has only {{out:bm25-test-scores:test queries}} test queries, so [chapter 3](#compare-runs-in-a-harness) tests whether a gap like this one is larger than chance.

BM25 is better on {{out:compare-lexical-semantic:of those, bm25 better}} of the {{out:compare-lexical-semantic:test queries with a size in inches}} test queries that give a size in inches. Exact tokens such as sizes and model numbers may favour matching words, but a count this small can't show a pattern. On the train queries that contain a digit, BM25 is better on {{out:bm25-semantic-wins-by-query:queries with a digit, bm25 better}} of {{out:bm25-semantic-wins-by-query:queries with a digit}} ([Find the queries each retriever wins](#queries-each-retriever-wins)), and the embedding model matches digits too, as text ([Check queries that contain digits](#embeddings-match-digits)).

A theoretical result shows where single vectors fall short. Weller et al. prove that an embedding's dimension limits which combinations of top results a single vector can return. On LIMIT, a dataset they built to test that limit, BM25 finds 93.6% of the relevant items in its top 100, and the best single-vector model 18.9%. On a variant of LIMIT with words replaced by synonyms, BM25's score drops by more than 89% ([Weller et al., 2025](https://arxiv.org/abs/2508.21038)). Lexical and semantic retrieval fail in different places.

**Working rule:** Add semantic retrieval when shoppers describe what they want in their own words. Don't assume lexical retrieval wins on exact terms such as sizes, brands and model numbers: before you rely on it there, count which retriever wins the train queries that contain them. On this data, semantic retrieval alone scores highest so far, so it is the ranker to beat.

## Fuse two rankings with reciprocal rank fusion {#fuse-with-rrf}

Because lexical and semantic retrieval fail in different places, [**hybrid retrieval**](#queries-each-retriever-wins) combines a ranking from each, here BM25's and semantic retrieval's, hoping to keep the strengths of both. Their scores can't be added directly, because they sit on different scales (chapter 7 shows why). Reciprocal rank fusion (RRF) avoids the problem by using ranks only. Each product scores, for every ranking that contains it, 1 divided by the sum of a constant and its rank, and the scores add up:

```text
RRF(product) = sum over rankings r of  1 / (k + rank of product in r),   with k = 60
```

The constant k flattens the top: with k = 60, rank 1 earns 1/61 and rank 10 earns 1/70. So a product near the top of both rankings beats one at the very top of only one. The authors fixed k = 60 in a pilot study and found that "the choice was not critical" ([Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)). They fused two kinds of runs: submissions to TREC, the Text REtrieval Conference's shared evaluations, and 30 configurations of one search system. In those experiments, RRF beat the best individual run by 4% to 5% on average in mean average precision (MAP), which averages, over queries, the precision at the position of each relevant result. That's a different setting from fusing one lexical and one semantic ranking, and a later study of hybrid search found that a tuned weighted sum of normalized scores beats RRF ([Bruch et al., 2023](https://arxiv.org/abs/2210.11934)). [Chapter 7](#tune-blend-on-train) tunes both on train queries. Here, RRF runs untuned.

RRF is short enough to write by hand, as two functions: `rrf_scores` scores one query's products, and `reciprocal_rank_fusion` orders them for every query, putting products with equal scores in `product_id` order so that neither ranking wins ties by being passed first. The `hybrid-rrf` example fuses BM25's and semantic retrieval's top 100 for every test query, checks the scores of the two products that `clear shower curtain` puts first, and scores the hybrid run.

[BM25 scores {{out:compare-lexical-semantic:bm25 ndcg@10}} and semantic retrieval {{out:compare-lexical-semantic:semantic ndcg@10}}](#search-by-meaning), so the weaker ranker gets an equal vote. Will its vote drag the fused run down, or will the two cover each other's misses well enough to beat semantic retrieval? Settle on one of three answers before you read the output: above semantic retrieval, between the two, or below BM25.

[Example: hybrid-rrf](../examples/hybrid-rrf.py)

The first fused product, `{{out:hybrid-rrf:first product}}`, is at rank {{out:hybrid-rrf:first product's bm25 rank}} in BM25's ranking and rank {{out:hybrid-rrf:first product's semantic rank}} in semantic retrieval's. Its score adds one term from each ranking, 1/(60 + {{out:hybrid-rrf:first product's bm25 rank}}) + 1/(60 + {{out:hybrid-rrf:first product's semantic rank}}), which works out by hand to {{out:hybrid-rrf:first product's score by hand}}, the same as `rrf_scores` gives.

The second, `{{out:hybrid-rrf:second product}}`, is at rank {{out:hybrid-rrf:second product's bm25 rank}} in BM25's ranking and rank {{out:hybrid-rrf:second product's semantic rank}} in semantic retrieval's, and scores {{out:hybrid-rrf:second product's score from rrf_scores}}, so it comes second.

The hybrid run scores {{out:hybrid-rrf:hybrid ndcg@10}}: above BM25, and below semantic retrieval alone. Query by query, it beats semantic retrieval on {{out:hybrid-rrf:better than semantic}} queries, loses on {{out:hybrid-rrf:worse than semantic}} and ties on {{out:hybrid-rrf:tied with semantic}}. Its judged@10 is {{out:hybrid-rrf:hybrid judged@10}}.

So fusion didn't improve on semantic retrieval here, which isn't the same as making search worse. Why it didn't help is a question for chapter 7, which [checks each retriever before fusing](#check-each-retriever-before-fusing) and [tunes the blend on train queries](#tune-blend-on-train).

If you chose above semantic retrieval, the lesson is that combining two rankings doesn't guarantee a gain. Fusion is a change like any other, and it has to be measured.

**Working rule:** Measure each retriever alone before you fuse them. Use RRF with k = 60 as an untuned default, and keep the fused ranking only if it beats the best single retriever on held-out queries. When one retriever is much weaker, try weighting the rankings or tuning k on train queries instead of accepting equal votes. Chapter 7 tries both on the store's data, and none of the tuned blends it reports on the test queries beats semantic retrieval ([Report the tuned blends on test queries](#report-blends-on-test)).

## Rerank the top 50 with a cross-encoder {#rerank-with-cross-encoder}

Every stage so far has been retrieval, which has to score every product in the catalog for every query and so must be cheap. **Reranking**, in search, is reordering the short list of results that a fast first stage has retrieved, with a slower model that looks more closely at each one. That model would be too slow or costly to run on the whole collection. Here it only sees a few dozen products, so it can afford to look at the query and each product together.

A **cross-encoder** is a model that reads a query and a document together, as one input, and outputs one relevance score for the pair. It has to run on every pair at search time, which is too slow for a large collection, so it's used to rerank a short list of results. It's one kind of reranking model, and it scores each pair independently ([Nogueira and Cho, 2019](https://arxiv.org/abs/1901.04085)). An embedding model reads the product alone, so its vectors can be computed ahead of time. A cross-encoder needs the query, so it can't compute anything ahead of time. The slow side of [the Sentence-BERT comparison](#search-by-meaning) was BERT reading every pair of sentences as a cross-encoder. So a cheaper first stage retrieves the shortlist (Nogueira and Cho, section 2; [Retrieve & Re-Rank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)). In return for its cost, a cross-encoder can relate every word of the query to every word of the product through attention, the part of the model that lets each word draw on the others in its input. [Reimers and Gurevych (2019, section 4.3)](https://arxiv.org/abs/1908.10084) note that BERT can use attention to compare the two sentences directly. In 2019, on the MS MARCO passage benchmark, reranking BM25's top 1,000 passages this way improved MRR@10, a measure of how high the first relevant passage lands, by 27% relative to the best earlier result (Nogueira and Cho).

A cross-encoder is a language model, but not a **large language model (LLM)**. An LLM is a model trained on large amounts of text to generate text in response to a prompt. Later chapters use LLMs to judge, rewrite and rerank. A cross-encoder generates nothing: it outputs one number.

The store's cross-encoder is the open model `Alibaba-NLP/gte-reranker-modernbert-base`, chosen for the same reason as [the embedding model](#search-by-meaning): it is open and under the Apache 2.0 licence, so anyone can rerun the recording. Its recording, `recordings/cross_encoder.py`, saves the model's scores once, for every product in the union of BM25's and semantic retrieval's top 100 for each query, so every product in the hybrid's top 50 has a score. The rerank step reorders the top 50 of [the hybrid run](#fuse-with-rrf), BM25 and semantic retrieval fused with RRF, by those scores, keeps the rest in place, and scores the result, which the book calls the reranked hybrid:

[Example: cross-encoder-rerank](../examples/cross-encoder-rerank.py)

Here the reranker doesn't help. It scores {{out:cross-encoder-rerank:reranked ndcg@10}} against {{out:hybrid-rrf:hybrid ndcg@10}} for the hybrid run it started from. It improves {{out:cross-encoder-rerank:better than hybrid}} queries and hurts {{out:cross-encoder-rerank:worse than hybrid}}. Across the chapter, on the test queries:

| Ranker | nDCG@10 | judged@10 |
| --- | --- | --- |
| BM25 | {{out:compare-lexical-semantic:bm25 ndcg@10}} | {{out:compare-lexical-semantic:bm25 judged@10}} |
| Semantic | {{out:compare-lexical-semantic:semantic ndcg@10}} | {{out:compare-lexical-semantic:semantic judged@10}} |
| Hybrid (RRF, k = 60) | {{out:hybrid-rrf:hybrid ndcg@10}} | {{out:hybrid-rrf:hybrid judged@10}} |
| Reranked hybrid (top 50) | {{out:cross-encoder-rerank:reranked ndcg@10}} | {{out:cross-encoder-rerank:reranked judged@10}} |

One query it made worse, `refrigerator with ice an water in door`, shows how a reranker loses ground:

[Example: rerank-one-query](../examples/rerank-one-query.py)

The cross-encoder buries the first exact product, moving it from rank {{out:rerank-one-query:hybrid rank of the first exact product}} to rank {{out:rerank-one-query:reranked rank of the first exact product}}, and drops this query's nDCG@10 from {{out:rerank-one-query:hybrid ndcg@10}} to {{out:rerank-one-query:reranked ndcg@10}}. The reranked top 5 are refrigerators whose names say `ice maker` or `water dispenser`, and the judges marked them partial: they match the thing asked for, a refrigerator, but not the modifier, ice and water in the door. The first exact product in the hybrid run, a French-door refrigerator, gets the lowest cross-encoder score of the hybrid's top 5.

The judges marked that refrigerator exact, so by the dataset's definition it fully matches the query. Yet its text says nothing about ice or water, so no model that reads only the text could rank it on that modifier. WANDS's judges saw each product's image and web page as well as its name ([annotation guidelines](https://github.com/wayfair/WANDS/raw/main/Product%20Search%20Relevance%20Annotation%20Guidelines.pdf)), which probably let them see what the text doesn't say. A general-purpose reranker has never seen this store's judgments. [Chapter 9](#train-lambdamart) trains rankers on the train queries' judgments.

**Working rule:** Rerank a shortlist, here 50 products, because the cost grows with every pair. Adopt a reranker only when it beats the best retrieval alone on held-out queries. This one didn't improve on the hybrid run or on semantic retrieval, so the store's best pipeline so far is semantic retrieval alone. Before you give up on reranking, try a different depth, or a ranker trained on your own judgments. Neither a different depth nor LambdaMART beats semantic retrieval on the test queries in chapter 9 ([Set the rerank depth from a budget](#rerank-depth-from-budget), [Report LambdaMART on the test queries](#lambdamart-on-test-queries)).

## What goes wrong in production {#search-end-to-end-in-production}

**The tokenizer drops words without telling you.** bm25s's default tokenizer keeps only tokens of two or more characters and doesn't stem words ([bm25s tokenizer](https://raw.githubusercontent.com/xhluca/bm25s/0.3.18/bm25s/tokenization.py)). Run it on a train query and a test query, and count the products it can't match:

[Example: tokenizer-drops-terms](../examples/tokenizer-drops-terms.py)

The `4.5` in `ge top loading washer 4.5` disappears, because `4` and `5` are one character each, so that number plays no part in the ranking. And `chairs` matches only products that say `chairs`: {{out:tokenizer-drops-terms:products with the token chairs}} products do, while {{out:tokenizer-drops-terms:products with chair but not chairs}} say `chair` and never `chairs`, and none of those can match that word of `bistro table and chairs`. Neither case raises an error. [Chapter 5](#split-text-into-terms) shows both problems and [adds stemming](#stem-word-forms).

**Unjudged results look like failures.** A ranker that surfaces products nobody judged gets lower scores than it may deserve, and a ranker that surfaces the judged ones gets an advantage. Report [judged@10](#score-every-test-query) with every score, and have new products judged when it drops.

**Scores from a sample are probably optimistic.** The sample keeps {{out:load-the-store:products}} products, nearly all judged for some query. The full WANDS catalog has 42,994 ([repository](https://github.com/wayfair/WANDS)), and a store's catalog may be far larger, with more near misses competing for the top 10. Nothing in this chapter measures that, but expect lower scores on a full catalog. Don't compare the scores here with the WANDS paper's either: it ran the BM25 of Solr, a search server, over product titles and descriptions (Chen et al.).

**Model outputs belong to one model version.** Product and query embeddings must come from the same model at the same version, or their similarities aren't comparable. Change the model and you re-embed the whole catalog. Each folder in `examples/data/recorded/` has a `manifest.json` that pins the model and its version.

**Reranking costs time on every query.** Product embeddings are computed once. A cross-encoder runs on every pair, for every query, while the shopper waits. In this chapter, a recording script computes the scores ahead of time on a GPU, which hides that cost. Chapter 9 counts what each rerank depth costs ([Set the rerank depth from a budget](#rerank-depth-from-budget)).

**Working rule:** Check the tokens your queries become, track judged@10, and record the model version next to every vector you store.

## Decisions this chapter made {#search-end-to-end-decisions}

These defaults hold until a later chapter tests one on the train queries.

- **Report on test, tune on train.** Every score in this chapter is on the {{out:load-the-store:test queries}} test queries. This chapter tunes nothing; later chapters tune on the {{out:load-the-store:train queries}} train queries only.
- **Headline metric: nDCG@10, with judged@10 beside it.** The grades serve as gains, unjudged products count as grade 0, and judged@10 shows when that assumption carries weight.
- **Baseline: BM25 at bm25s's defaults,** `k1=1.5` and `b=0.75`, over each product's name, class, category and description. Tuning waits until it can be measured on train queries.
- **Semantic retrieval from recorded embeddings** of one open model, compared by dot product of unit-length vectors, so every example runs offline and gives the same output each time. Choosing between models is a later question.
- **Hybrid retrieval: RRF with k = 60 and equal weights, untuned,** as its authors used it.
- **Rerank depth: the hybrid's top 50,** scored by a recorded cross-encoder, so every reranked product has a recorded score. In a live store, depth is a cost decision as much as a quality one.
- **The ranker to beat is semantic retrieval alone,** because on this data neither fusion nor this reranker improved on it. [Chapter 3](#compare-runs-in-a-harness) tests whether gaps like these are larger than chance, in an evaluation harness.
- **What the chapter showed:** a stage that should help, fusion or reranking, did not beat semantic retrieval on this data, so every change is measured before it is kept.
