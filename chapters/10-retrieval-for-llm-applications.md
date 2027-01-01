---
chapter_id: retrieval-for-llm-applications
---

# Retrieval for LLM applications

By the end of this chapter you can measure the retrieval behind an LLM that answers from it: score an answer by the products it cites, check each citation against what retrieval returned, measure the products the LLM reads, choose what to index as one retrievable unit, and read an agent's searches from the record of its tool calls.

Every search at [the store](#store-data) ends in a ranked list of furniture and home goods that shoppers read for themselves. A shopping assistant could answer in words instead. A shopper writes what they want, and an [LLM](#rerank-with-cross-encoder) recommends a few products and cites each one by its ID. The prompt tells the LLM to recommend only the products that search puts in front of it, so the assistant can be no better than its retrieval.

The same holds when an agent does the searching. An **agent** is a program in which a language model chooses its own next step: it calls tools, reads the results and decides when to stop. A fixed pipeline, by contrast, follows steps written in advance. The agent here has one tool, the store's search, so it runs the searches itself and decides how many to run.

So this chapter scores the answers, the citations, the context and the agent's searches against the store's human judgments. Every finding about the LLM holds for this model, these prompts and the {{out:load-the-store:test queries}} [test queries](#store-data), not for LLMs in general. For an answer, the LLM read each product's name, class, category, description and attributes as text, and the agent's search tool shows it less. The human judges also saw each product's image and web page ([what the LLM saw](#what-the-llm-saw)). [Semantic retrieval](#search-by-meaning) ranks by the recorded embeddings of `Snowflake/snowflake-arctic-embed-m-v1.5`, and [BM25](#rank-with-bm25) is the book's unstemmed baseline, `lib.lexical`.

We planned {{out:rag-answers-by-context:planned test comparisons}} comparisons, all on the test queries, before opening any result, and in each, semantic retrieval faces BM25:

1. behind the recorded answers, on the share of each answer's cited products that people judged exact ([Score each answer](#retrieval-bounds-the-answer))
2. behind the agent's search tool, on precision@3 of the products it picks ([Compare the retrievers](#retriever-behind-agent-tool))

The {{out:rag-answers-by-context:planned test comparisons}} planned comparisons split [the book's 0.05](#when-a-difference-is-established), so each needs a paired [permutation test](#permutation-test-on-queries) with a p-value below {{out:rag-answers-by-context:p-value threshold}}. The chapter also reports the [paired t-test](#paired-t-test-on-queries) and a 97.5% [bootstrap interval](#report-the-size-of-a-gap). Anything else on the test queries is a description, or labelled exploratory.

## Put retrieved products in the prompt {#put-retrieved-products-in-the-prompt}

**Retrieval-augmented generation** (RAG) is a design in which a system first searches a collection for passages relevant to a question, then gives them to a language model to answer from. It lets the model use current or private information and cite its sources. It is the design behind a shopping assistant: for each request, a retriever finds a few products in an index, and the LLM writes its answer from them. Lewis et al.'s RAG models keep their non-parametric memory as a dense vector index of Wikipedia, which a pretrained neural retriever searches. Those authors also call two problems of language models on their own open research problems: giving provenance for their decisions, and updating their world knowledge ([Lewis et al., 2020](https://arxiv.org/abs/2005.11401)). A store has both problems: its catalog changes, and an answer should say which products it recommends.

What the retriever finds reaches the model in its prompt. A **prompt** is the input given to a language model: its instructions, the question and any material to work from, such as retrieved documents. The model writes its reply from what the prompt holds and what it learned in training. **Context**, in retrieval-augmented generation, is the retrieved text placed in the prompt beside the question, so that the model can answer from it instead of from memory alone. Here it is the text of the products that search returned.

A prompt can't grow without limit. A **context window** is the most text that a language model can work with at once, counted in [tokens](#turn-text-into-embeddings), the words and pieces of words it reads, with the prompt and the answer together. Anything that doesn't fit has to be shortened or left out. Each model has its own limit, and its own vocabulary of word pieces to count it in.

Why not put the whole catalog in the prompt and skip retrieval? It has to fit, and even when it fits, models don't read a long prompt evenly. Liu et al. found that models often do best when the relevant information sits at the start or end of the input, and that performance degrades significantly when it sits in the middle of a long context ([Liu et al., 2024](https://aclanthology.org/2024.tacl-1.9/)). A later study calls this the lost-in-the-middle (LiM) effect. It finds the effect strongest when inputs occupy up to 50% of a model's context window, and near the limit it gives way to a bias toward the end ([Veseli et al., 2025](https://arxiv.org/abs/2508.07479)). More passages aren't always better either. As Jin et al. gave long-context LLMs more retrieved passages, output quality first improved and then declined, and they count retrieved hard negatives, passages that look relevant but aren't, as a key contributor to the decline ([Jin et al., 2024](https://arxiv.org/abs/2410.05983)). One vendor's engineering post suggests the opposite for small collections: put all of a knowledge base in the prompt when it holds under 200,000 tokens, about 500 pages of material ([Anthropic, 2024](https://www.anthropic.com/news/contextual-retrieval)). That is a vendor's rule of thumb, not a measurement.

The store's LLM is the open model `{{out:catalog-against-the-context:model}}`. Its **recordings**, `recordings/rag_answers.py` and `recordings/agent_trace.py`, made each model call once, as chapter 4's recording did, at temperature 0 with a fixed seed and thinking off ([chapter 9](#ranking)), and saved the replies, which the examples read through `lib.recorded`. Each recording's **manifest**, the file that describes it, gives the model's licence as {{out:catalog-against-the-context:licence in the manifest}}.

The store's recorded answers ([Score each answer](#retrieval-bounds-the-answer)) put five products in each prompt, after these instructions: "{{out:catalog-against-the-context:instructions}}" How many prompts' worth is the catalog? Counting its words as the LLM reads them answers that.

[Example: catalog-against-the-context](../examples/catalog-against-the-context.py)

Even with the book's sample cutting descriptions to about 400 characters ([data card](../examples/data/wands/README.md)), the catalog holds {{out:catalog-against-the-context:words in the catalog as the LLM reads it}} words, and a prompt with five products holds a median of {{out:catalog-against-the-context:words in one prompt with five products, median}} words. The catalog is {{out:catalog-against-the-context:the catalog against one prompt}} larger than one prompt.

Without a tokenizer for this model, the counts are of words. The recording set a context window of {{out:catalog-against-the-context:context window the recording set, in tokens}} tokens. If every word were a single token, the catalog would fill that window {{out:catalog-against-the-context:the catalog against the recording's window, at one token per word}} over, and the vendor's 200,000 tokens {{out:catalog-against-the-context:the catalog against 200,000 tokens, at one token per word}} over. The store has to retrieve.

**Working rule:** Put a few retrieved items in the prompt, not the collection, and choose how many by measuring answers on train queries at several sizes, because more context can help or hurt. The store's recording answered only the test queries, five products each, so five is a fixed setting here, not a measured one. Consider sending the whole collection only when it fits well inside the window, and then test it against retrieval on the same queries.

## Score each answer by the products it cites {#retrieval-bounds-the-answer}

An LLM told to answer from a [context](#put-retrieved-products-in-the-prompt) should recommend only what the context holds, and [the ID check](#check-citations-against-context) tests that it does. If no exact product is in the context, no prompt makes a grounded answer recommend one. Retrieval sets a ceiling on the answer, and what else the context holds matters too.

A **distractor**, in retrieval-augmented generation, is a retrieved item that looks relevant but isn't, such as a passage on the question's subject that doesn't hold the answer. Distractors in the prompt can make the model's answer worse. Cuconasu et al. found that the retriever's highest-scoring documents that aren't directly relevant, ones that don't contain the answer, hurt answers. More surprisingly, adding random documents to the prompt improved LLM accuracy by up to 35% ([Cuconasu et al., 2024](https://arxiv.org/abs/2401.14887)). The store's distractors are products that look right but aren't.

In question answering, Joren et al. found a related pattern. When the context lacked what was needed, the larger models they tested, Gemini 1.5 Pro, GPT 4o and Claude 3.5, often gave incorrect answers instead of abstaining. Smaller ones, Mistral 3 and Gemma 2 among them, often hallucinated or abstained even when the context was sufficient ([Joren et al., 2024](https://arxiv.org/abs/2411.06037)).

A **citation**, in an answer written by a language model, is a reference, attached to a statement, that names the source passage or record said to support it. It lets a reader, or a program, check the statement against its source. Here the statement is a recommendation, and the citation is the product's ID. With judgments, you can score an answer without reading it: look up each cited product's grade. The **exact share** of an answer is the share of its cited products that people judged [exact](#store-data). An answer that cites nothing scores 0, because it gives the shopper nothing that fits, whether or not that was the right call. A separate count of answers that recommend nothing covers that case.

```text
exact share = (cited products judged exact) / (products cited),   0 when the answer cites nothing
```

The store's recording answered each test query three times, with the query following "I'm looking for". Each answer came from a different context of five products: semantic retrieval's top 5, BM25's top 5, or five products drawn at random with a fixed seed. The random context is a floor, a context no retriever chose. The model, the prompt and the query stay the same, so the answers differ only because their contexts do. We read each context as the recording stored it, in the order the LLM read it. The BM25 contexts keep tied products in bm25s's own order, not by `product_id` as `lib.lexical` does, so {{out:rag-answers-by-context:bm25 contexts that differ from lib.lexical}} of the {{out:load-the-store:test queries}} test queries get a context that differs from what `lib.lexical` returns, {{out:rag-answers-by-context:bm25 contexts that differ from lib.lexical only in order}} of them only in order. The recording asked for JSON with the answer and the cited IDs in separate fields. `score_answers` in `lib.generation` scores each answer on the human grades. The comparison of those scores is the first of the chapter's [planned comparisons](#retrieval-for-llm-applications), established if its permutation p-value is below {{out:rag-answers-by-context:p-value threshold}}.

How many answers will recommend nothing, given five random products and a prompt that tells the LLM to say plainly if none of them fit?

[Example: rag-answers-by-context](../examples/rag-answers-by-context.py)

| Measure | Semantic | BM25 | Random |
| --- | --- | --- | --- |
| Contexts with an exact product | {{out:rag-answers-by-context:semantic, contexts with an exact product}} | {{out:rag-answers-by-context:bm25, contexts with an exact product}} | {{out:rag-answers-by-context:random, contexts with an exact product}} |
| Answers that cite an exact product | {{out:rag-answers-by-context:semantic, answers that cite an exact product}} | {{out:rag-answers-by-context:bm25, answers that cite an exact product}} | {{out:rag-answers-by-context:random, answers that cite an exact product}} |
| Products cited | {{out:rag-answers-by-context:semantic, products cited}} | {{out:rag-answers-by-context:bm25, products cited}} | {{out:rag-answers-by-context:random, products cited}} |
| Cited products that are exact | {{out:rag-answers-by-context:semantic, cited products that are exact}} | {{out:rag-answers-by-context:bm25, cited products that are exact}} | {{out:rag-answers-by-context:random, cited products that are exact}} |
| Mean exact share | {{out:rag-answers-by-context:semantic, mean exact share}} | {{out:rag-answers-by-context:bm25, mean exact share}} | {{out:rag-answers-by-context:random, mean exact share}} |
| Answers that recommend nothing | {{out:rag-answers-by-context:semantic, answers that recommend nothing}} | {{out:rag-answers-by-context:bm25, answers that recommend nothing}} | {{out:rag-answers-by-context:random, answers that recommend nothing}} |

With random products, the LLM recommends nothing in {{out:rag-answers-by-context:random, answers that recommend nothing}} of the {{out:load-the-store:test queries}} answers, so this model and prompt did not force a recommendation out of random products. The one product it cites is exact, and the random draw happened to include it. The random contexts also hold {{out:rag-answers-by-context:random, unjudged products in the contexts}} products nobody judged, which count as not exact. We expect few of them to fit, but no judgment says so.

The ceiling holds: {{out:rag-answers-by-context:answers that cite more exact products than their context holds}} answers cite more exact products than their context holds. Near misses are another matter. Where the context held no exact product, the answer still recommended something {{out:rag-answers-by-context:semantic, recommend something, with no exact product in the context}} times with semantic retrieval and {{out:rag-answers-by-context:bm25, recommend something, with no exact product in the context}} times with BM25, rather than say that no product fits exactly.

Every product those answers cite is partial: {{out:rag-answers-by-context:semantic, of those, partial}} of {{out:rag-answers-by-context:semantic, products cited with no exact product in the context}} with semantic retrieval and {{out:rag-answers-by-context:bm25, of those, partial}} of {{out:rag-answers-by-context:bm25, products cited with no exact product in the context}} with BM25, the right kind of product with a modifier wrong. Whether that counts as a failure depends on whether the shopper wants near matches.

The reverse failure is rarer: answers recommend nothing although their context held an exact product, {{out:rag-answers-by-context:semantic, recommend nothing, with an exact product in the context}} with semantic retrieval and {{out:rag-answers-by-context:bm25, recommend nothing, with an exact product in the context}} with BM25.

BM25's contexts hold {{out:rag-answers-by-context:bm25, unjudged products in the contexts}} unjudged products, and semantic retrieval's hold {{out:rag-answers-by-context:semantic, unjudged products in the contexts}}. The score reads only cited products, and BM25's answers cite {{out:rag-answers-by-context:bm25, unjudged products cited}} unjudged product, which counts as not exact.

Semantic retrieval's lead on [nDCG@10](#score-one-ranking) is established ([chapter 3](#compare-runs-in-a-harness)). On the first planned comparison, though, its difference from BM25 in mean exact share, {{out:rag-answers-by-context:answers, semantic over bm25, mean difference}}, isn't established: the permutation p-value is {{out:rag-answers-by-context:answers, semantic over bm25, permutation p}} ([both comparisons](#retrieval-for-llm-applications-decisions)).

**Working rule:** Score every answer by its cited products' human grades, and report beside it how many answers recommend nothing, split by whether the context held an exact product. Keep a random context as a floor whenever you change the model or the prompt: an answer that recommends something from random products has invented a fit. Test a retriever's gain on the answers too, because a gain in ranking needn't carry through.

## Check every citation against the context {#check-citations-against-context}

**Grounding** means basing a model's answer on source text it's given, such as retrieved documents, instead of on what it remembers from training. A grounded answer can be checked against those sources. [The exact share](#retrieval-bounds-the-answer) assumes that the store's answers are grounded in their context, not remembered or invented. Citations say where to check.

**Attribution**, in an answer written by a language model, is whether each statement is supported by the source cited for it. A citation can point to a real source and still fail, because the source doesn't say what the answer claims. Audits find that this happens often. In a 2023 audit of generative search engines, only 51.5% of generated sentences were fully supported by their citations, and only 74.5% of citations supported the sentence they were attached to ([Liu et al., 2023](https://arxiv.org/abs/2304.09848)). On ELI5, the ALCE benchmark's long-form questions from the Reddit forum Explain Like I'm Five, even the best of 2023's models lacked complete citation support 50% of the time ([Gao et al., 2023](https://arxiv.org/abs/2305.14627)).

Check citations at two levels, cheapest first. The first is exact and needs no model: every cited ID must be one the context held. An ID from outside the context names a product the model remembered or made up, and either way the answer isn't grounded. The second level asks whether the cited product's text supports what the answer says about it, which needs a reader ([Check what the cited product supports](#check-citation-support)).

The recording's schema asked for the cited IDs as a list of integers in a field of their own (`schemas` in the manifest). The schema describes the field's form; it says nothing about which IDs go in it, or how many. The check reads each [recorded answer](#retrieval-bounds-the-answer) against its context, and compares the field with the context IDs the answer's text writes out. The text can't reveal an ID from outside the context, which would look like any other number an answer writes, such as a size. That is why the IDs belong in a field:

[Example: citations-inside-the-context](../examples/citations-inside-the-context.py)

Across the {{out:citations-inside-the-context:answers}} recorded answers, the check finds {{out:citations-inside-the-context:answers that cite an ID outside their context}} answers that cite an ID outside their context, {{out:citations-inside-the-context:answers that cite one ID twice}} that cite one ID twice, and {{out:citations-inside-the-context:answers whose text and cited IDs differ}} whose text and field disagree.

{{out:citations-inside-the-context:answers that cite nothing}} answers cite nothing at all. The instruction the answers do break is how many to recommend: {{out:citations-inside-the-context:answers that cite more than three products}} answers cite more than three products, though the prompt says "Recommend up to three".

On this recording, the ID check finds no ungrounded citation. That is the result you want, and no reason to drop the check: it costs a set lookup per answer, and a different model, prompt or context length can fail it. Passing it says only that each recommended product was in front of the model, not that it fits.

**Working rule:** Run the ID check on every answer, offline and before a shopper sees it, and treat an ID outside the context as a failed answer: drop it or retry, and never show it. Ask for citations in a field of their own so that the check doesn't parse prose, and check that the text and the field agree. Count the instructions the answers break, such as the number of recommendations, and enforce in code the ones that matter.

## Check what the cited product supports {#check-citation-support}

The [second level of checking](#check-citations-against-context) asks whether the cited text supports the claim. **Faithfulness** is whether the claims in a generated answer are supported by the context the model was given. It's often scored as the share of claims supported, and it says nothing about whether that context was itself right. In the Ragas documentation's words (its pages name no version; the ones opened were dated 2025-12-09), "A response is considered **faithful** if all its claims can be supported by the retrieved context" ([Ragas documentation](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)). Checking it takes a reader. ALCE uses a model for natural language inference (NLI), the task of deciding whether one text entails another: a T5-11B model fine-tuned on a collection of NLI datasets. A statement's citation recall is 1 only when its citations together entail it ([Gao et al., 2023, sections 3.2 and 3.3](https://arxiv.org/html/2305.14627)). An LLM can judge support too, with limits. In the 2024 RAG track of TREC, the Text REtrieval Conference's shared evaluations, Thakur et al. found that human and GPT-4o predictions matched perfectly on a three-level scale for 56% of judgments made from scratch, and for 72% when people started from GPT-4o's support label and edited it. They also found that an independent human judge correlated more closely with GPT-4o than another person did, so part of the disagreement lies between people ([Thakur et al., 2025](https://arxiv.org/abs/2504.15205)).

Support isn't relevance. A citation can be faithful to the product's text and still recommend the wrong product: the text says what the answer claims, and the product isn't what the shopper asked for. Only the judgments catch that.

Start with one of the store's answers by hand, the one for the test query `medium size chandelier` from the semantic context. Then count the human grades of every product cited in the [recorded answers](#retrieval-bounds-the-answer) from the semantic and BM25 contexts.

[Example: faithful-but-partial](../examples/faithful-but-partial.py)

The answer recommends one chandelier, saying it "is specifically described as a perfect medium-sized lighting fixture". The cited product's description does say `medium-sized` ({{out:faithful-but-partial:the cited product's text says medium-sized}}), so a support check would pass the claim. The store's judges labelled the product {{out:faithful-but-partial:the judges' label}}: by [WANDS's definition](#store-data), the right kind of product, missing a modifier the shopper asked for. They saw its image and product page, which the LLM didn't. Its context held {{out:faithful-but-partial:exact products in this answer's context}} exact products, and the answer recommended neither. For this answer, the citation is faithful, and the recommendation still misses.

Across both retrievers' answers, the {{out:faithful-but-partial:cited products, semantic and bm25 contexts}} cited products break down as {{out:faithful-but-partial:cited products, exact}} exact, {{out:faithful-but-partial:cited products, partial}} partial, {{out:faithful-but-partial:cited products, irrelevant}} irrelevant and {{out:faithful-but-partial:cited products, unjudged}} unjudged. Every cited product that isn't exact is partial, apart from the {{out:faithful-but-partial:cited products, unjudged}} nobody judged: the kind of product the shopper asked for, with a modifier wrong by the judges' reading.

**Working rule:** Score answers on your judgments first, because they say whether a recommendation fits. Add a support check for the claims an answer makes about each product, by an NLI model or an LLM judge. Calibrate that judge on a human sample, as [chapter 4 does](#calibrate-on-a-human-sample) and as ARES does: it uses a small set of human-annotated datapoints for prediction-powered inference (PPI) to mitigate prediction errors, correcting the judge's estimate with the human labels ([Saad-Falcon et al., 2024](https://arxiv.org/abs/2311.09476)). For queries you have no judgments for, a support check is all you have, so say so when you report it.

## Measure the context, then the answer {#measure-the-context}

A RAG system can fail at retrieval or at generation, so measure the context as well as [the answers](#retrieval-bounds-the-answer). Ragas, a framework for evaluating RAG, scores several measures without reference answers: how well retrieval identifies relevant and focused context passages, faithfulness, and the answer's relevance. Its context recall needs a reference ([Es et al., 2024](https://aclanthology.org/2024.eacl-demo.16/)). Its context measures carry [chapter 3's metrics](#count-relevant-in-top-k) over, with an LLM as the judge.

**Context precision** is a score for the passages retrieved to answer a question, used by the Ragas library. At each relevant passage, take the share of results so far that are relevant, then average those shares. It's higher when relevant passages come first. In chapter 3's terms, it is the mean of precision@k over the positions that hold a relevant chunk ([Ragas documentation](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/)).

**Context recall**, in retrieval-augmented generation, is a score for the text retrieved to answer a question: the share of a correct reference answer's claims that the text supports. A low score means that the search missed something the answer needs. Ragas also has an ID-based variant, which compares the retrieved IDs with reference IDs ([Ragas documentation](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/)). With judgments in hand, the reference is the set of exact products, and the ID-based context recall is [recall@k](#count-relevant-in-top-k).

```text
context recall@k    = (exact products in the top k) / (exact products judged for the query)
context precision@k = mean of precision@i over the positions i ≤ k that hold an exact product
```

Which measure tracks the answers? Salemi and Zamani found that relevance labels correlate only weakly with a RAG system's downstream performance, and they score each retrieved passage by the answer the LLM gives from it instead ([Salemi and Zamani, 2024](https://arxiv.org/abs/2404.13781)). **Spearman's rank correlation** shows how closely two sets of scores for the same items agree on their order, by comparing ranks rather than values. It is 1 for the same order, −1 for the reverse and near 0 when the orders are unrelated. Here the items are the contexts of one recording, and each measure's scores are compared with the answers'.

We measure every context a retriever built for the [recorded answers](#retrieval-bounds-the-answer), a semantic and a BM25 one per test query. This example builds context recall and context precision by hand, checks them against `lib.metrics.recall_at_k` and the copies in `lib.generation`, and works through one context:

[Example: context-measures-by-hand](../examples/context-measures-by-hand.py)

Over the {{out:context-measures-by-hand:contexts}} contexts, context recall equals `recall_at_k` every time ({{out:context-measures-by-hand:context recall equals recall_at_k every time}}), and context precision equals `lib.generation`'s ({{out:context-measures-by-hand:context precision equals lib.generation's every time}}).

For the semantic context of `door jewelry organizer`, the grades in order are {{out:context-measures-by-hand:grades in order, door jewelry organizer, semantic}}, where 2 is exact and 1 partial. That gives a precision@5 of {{out:context-measures-by-hand:precision@5}} and a context precision of {{out:context-measures-by-hand:context precision@5}}, lower because the exact products come last.

Correlating each measure with the answer's [exact share](#retrieval-bounds-the-answer) answers that question. This example computes Spearman's correlation as Pearson's correlation of the ranks and checks it against SciPy's `spearmanr`:

[Example: context-measures-against-answers](../examples/context-measures-against-answers.py)

The hand-built Spearman matches SciPy's ({{out:context-measures-against-answers:matches scipy's spearmanr}}).

The weakest correlation with the exact share belongs to {{out:context-measures-against-answers:weakest with the exact share}}, at {{out:context-measures-against-answers:spearman with the exact share, recall@5}}, against {{out:context-measures-against-answers:spearman with the exact share, precision@5}} for precision@5 and {{out:context-measures-against-answers:spearman with the exact share, context precision@5}} for context precision.

Recall@5's denominator shows why. The test queries have {{out:context-measures-by-hand:exact products judged per test query}} exact products judged, so the highest recall@5 a five-product context can reach for the query with the most is {{out:context-measures-by-hand:highest recall@5 possible for the query with the most}}. An answer needs only three recommendations, whatever the number judged. Precision@5 counts how many of the five fit, and context precision also rewards putting them first.

Read these correlations as a description of one recording, not a test. Both sides use the same judgments, and an answer can cite only what its context holds, so some correlation is built in. The contexts also come in pairs, semantic and BM25, from the same queries.

**Working rule:** For a context of fixed size, report the context's precision@k or context precision from your judgments, with recall@k beside it. Use recall when an answer must cover every relevant item, such as every part that fits one appliance. Without judgments, Ragas's LLM-judged versions estimate similar quantities; calibrate them on a human sample before you trust them. Choose k by measuring answers on train queries at several values of k, which takes answers recorded for those queries.

## Choose the retrievable unit {#choose-the-retrievable-unit}

A **retrievable unit** is the piece of text that a search system indexes, scores and returns as one result, such as a whole document, a passage or a sentence. Its size sets how much surrounding text comes back with each match. In a RAG system, it's also what a [context](#measure-the-context) is made of. A long document is usually cut up first. **Chunking** is cutting documents into smaller pieces, called chunks, before indexing them for search, by a fixed number of tokens, by sentence or paragraph, or where the subject changes. A chunk takes up less of a model's prompt than the whole document, but one that is too small can lose what it is about.

Chen et al. call the retrieval unit an often-overlooked design choice, and in their study, indexing propositions, short self-contained statements, beat indexing passages ([Chen et al., 2023](https://arxiv.org/abs/2312.06648)). Beyond that, the studies disagree. One finds that the best size depends on the questions and the embedding model: 64 to 128 tokens for datasets with concise, fact-based answers, and 512 to 1,024 tokens for questions that need broader context ([Bhat et al., 2025](https://arxiv.org/abs/2505.21700)). Another finds that the computational costs of semantic chunking aren't justified by consistent performance gains ([Qu et al., 2024](https://arxiv.org/abs/2410.13070)). A comparison of 36 methods ranks chunking by groups of paragraphs first, and finds that simple fixed-size character chunks performed poorly as baselines ([Shaukat et al., 2026](https://arxiv.org/abs/2603.06976)).

One remedy for a chunk that has lost its subject is to put the subject back. A vendor's engineering post reports that adding chunk-specific context to each chunk before embedding it cut the top-20-chunk retrieval failure rate by 35%. That is the vendor's claim about its own method ([Anthropic, 2024](https://www.anthropic.com/news/contextual-retrieval)).

The store's products are short, partly because the book's sample cuts every description to about 400 characters ([data card](../examples/data/wands/README.md)). Of the descriptions, {{out:retrievable-unit-on-train:descriptions the sample cut short}} end in that cut, and {{out:retrievable-unit-on-train:products with no description}} products have none.

Non-empty descriptions run to a median of {{out:retrievable-unit-on-train:description words, median of the others}} words, and the whole text that search reads runs to at most {{out:retrievable-unit-on-train:product text words per product, most}} words per product. The store's full product pages would be longer.

Even so, each product is a short text about one thing, so cutting it into chunks isn't the store's question. Its question is which part of each product to index. A sentence from a description shows the risk: the last sentence of the chandelier's description, from [the support check](#check-citation-support), reads `{{out:retrievable-unit-on-train:last sentence of product 8171}}`, which never says what the product is.

The recorded embeddings cover each product's whole text, so we try the units with BM25 only, on the {{out:load-the-store:train queries}} train queries, because choosing a unit is tuning. We index five units: the whole product (the text `lib.lexical` indexes), the name alone, the description alone, each of the {{out:retrievable-unit-on-train:description sentences}} description sentences on its own, and each sentence with the product's name, class and category in front, a simple form of adding context to each chunk. The last sentence of a cut description is a fragment. The sentences with the other fields keep every field the whole product has, and a product with no description gets one unit of those fields, the same as its whole text, so the two units differ only in cutting the description. `UnitSearch` in `lib.generation` ranks each product by its best-scoring unit, so each run still lists products. We report the precision@5 and recall@5 a five-product context would have, with judged@5, the share of the top 5 with a judgment. `UnitSearch` orders equal scores by `product_id`, so the code also reverses that rule and counts the train queries whose top 5 changes:

[Example: retrievable-unit-on-train](../examples/retrievable-unit-on-train.py)

| Unit | precision@5 | recall@5 | judged@5 | Top 5 changes with ties reversed |
| --- | --- | --- | --- | --- |
| Whole product | {{out:retrievable-unit-on-train:whole product, train precision@5}} | {{out:retrievable-unit-on-train:whole product, train recall@5}} | {{out:retrievable-unit-on-train:whole product, train judged@5}} | {{out:retrievable-unit-on-train:whole product, train queries whose top 5 changes with ties reversed}} |
| Name only | {{out:retrievable-unit-on-train:name only, train precision@5}} | {{out:retrievable-unit-on-train:name only, train recall@5}} | {{out:retrievable-unit-on-train:name only, train judged@5}} | {{out:retrievable-unit-on-train:name only, train queries whose top 5 changes with ties reversed}} |
| Description only | {{out:retrievable-unit-on-train:description only, train precision@5}} | {{out:retrievable-unit-on-train:description only, train recall@5}} | {{out:retrievable-unit-on-train:description only, train judged@5}} | {{out:retrievable-unit-on-train:description only, train queries whose top 5 changes with ties reversed}} |
| Sentences | {{out:retrievable-unit-on-train:sentences, train precision@5}} | {{out:retrievable-unit-on-train:sentences, train recall@5}} | {{out:retrievable-unit-on-train:sentences, train judged@5}} | {{out:retrievable-unit-on-train:sentences, train queries whose top 5 changes with ties reversed}} |
| Sentences with the other fields | {{out:retrievable-unit-on-train:sentences with the other fields, train precision@5}} | {{out:retrievable-unit-on-train:sentences with the other fields, train recall@5}} | {{out:retrievable-unit-on-train:sentences with the other fields, train judged@5}} | {{out:retrievable-unit-on-train:sentences with the other fields, train queries whose top 5 changes with ties reversed}} |

The highest train precision@5 goes to the {{out:retrievable-unit-on-train:highest train precision@5}}. The fair comparison is with the sentences that carry the other fields: the same fields, the same products within reach, and judged@5 of {{out:retrievable-unit-on-train:sentences with the other fields, train judged@5}} against {{out:retrievable-unit-on-train:whole product, train judged@5}} for the whole product.

Cutting the description into sentences costs {{out:retrievable-unit-on-train:whole product minus sentences with the other fields, train precision@5}} in train precision@5 and {{out:retrievable-unit-on-train:whole product minus sentences with the other fields, train recall@5}} in recall@5. Ties decide part of those gaps: where products tie across the fifth place, the tie rule picks which reach the context, and reversing it changes the top 5 for {{out:retrievable-unit-on-train:sentences with the other fields, train queries whose top 5 changes with ties reversed}} train queries with the sentences with the other fields and {{out:retrievable-unit-on-train:whole product, train queries whose top 5 changes with ties reversed}} with the whole product. Read a gap this size as rough.

The other units also drop fields. The description alone can never return the products that have no description, and bare sentences surface many products nobody judged, so their precision is partly a guess. These are train numbers and untested: they inform a choice and prove nothing.

**Working rule:** When your items are short, index each whole item as one unit, as the store does. When they are long, chunk them, put the item's title in front of every chunk, and choose the chunk size on train queries by the context measures of [the previous section](#measure-the-context). Pass the LLM the whole item, or the chunk with its title, so it knows what it is reading. Before you trust a small gap, count the queries whose top k changes when ties break the other way.

## Read an agent's searches from its trace {#read-agent-searches}

Unlike the [recorded answers](#retrieval-bounds-the-answer), an agent searches for itself: it is an LLM that runs in a loop and acts. It acts through tools. A **tool**, for a language model, is a function that a program lets the model ask for, described by its name, what it does and the arguments it takes. The model writes the request, and the program decides whether to run it.

Each search that the store's agent makes is one such request. A **tool call** is a language model's request to run a named tool, such as a search or a database query, with arguments it has filled in. The program around the model decides whether to allow it, runs the tool and sends back the result.

Repeat that, and the agent has a loop. An **agent loop** is the cycle that runs an AI agent: the language model asks for a tool, the program runs it and sends back the result, and the model decides what to do next, until it gives its final answer. In Ollama, which ran the store's model, an agent loop lets the model decide when to invoke tools and fold their results into its replies ([Ollama documentation](https://docs.ollama.com/capabilities/tool-calling)). `recordings/agent_trace.py` is such a loop. ReAct agents interleave reasoning traces with task-specific actions. On question answering (HotpotQA) and fact verification (Fever), with a Wikipedia API as the tool, they overcome the hallucination and error propagation that are common in chain-of-thought reasoning ([Yao et al., 2023](https://arxiv.org/abs/2210.03629)).

A **trace** is the ordered record of everything one run or request did: for an AI agent, each model reply, tool call and tool result. It lets you see afterwards how the answer was reached and where it went wrong. The store's traces hold each search the agent made, the products the tool returned, the model's raw replies and its three picks.

An agent's searches are queries, and they need not look like a shopper's. In a log of 14 million agent search requests, more than 90% of multi-turn sessions contain at most ten steps, and on average 54% of the query terms a search adds already appear in the accumulated evidence ([Ning et al., 2026](https://arxiv.org/abs/2601.17617)). The agent picks up words from what it has read.

The recording gave the agent each test query as the shopper's request, with one tool, `search`, described as "{{out:agent-searches-in-traces:tool description}}" It may search up to {{out:agent-searches-in-traces:searches allowed}} times, with any wording, then reply with three product IDs. The tool returns no description.

The recording ran twice, with the same model and prompt: once with BM25 behind the tool, and once with semantic retrieval, which embedded the agent's search text with the same embedding model as the products. The traces store each BM25 search's results in bm25s's own tie order, as [the answers' contexts](#retrieval-bounds-the-answer) do, so {{out:agent-searches-in-traces:bm25 searches whose results differ from lib.lexical}} of the {{out:agent-searches-in-traces:bm25, searches}} BM25 searches get results that differ from what `lib.lexical` returns, {{out:agent-searches-in-traces:bm25 searches whose results differ from lib.lexical only in order}} of them only in order. Here is what the agent actually searched for:

[Example: agent-searches-in-traces](../examples/agent-searches-in-traces.py)

The first search is the same under both tools for {{out:agent-searches-in-traces:first searches the same under both tools}} queries, as expected: the agent writes it before the tool has returned anything, from the same prompt and tool description, at temperature 0. It keeps the query as typed for {{out:agent-searches-in-traces:first searches that keep the query as typed}}.

Of the rest, one fixes a misspelling: `tye dye duvet cover` becomes `{{out:agent-searches-in-traces:first search for tye dye duvet cover}}`. Another fixes a real-word error that [chapter 8's corrector](#correct-spelling-from-catalog) misses: `an` becomes `and` in `{{out:agent-searches-in-traces:first search for refrigerator with ice an water in door}}`. Both `an` and `and` are stop words for BM25 ([chapter 5](#split-text-into-terms)), so only semantic retrieval sees that change. The other two become `{{out:agent-searches-in-traces:first search for 48" sliding single track , barn door for laundry}}` and `{{out:agent-searches-in-traces:first search for counter top one cup hot water dispenser}}`.

In {{out:agent-searches-in-traces:traces whose first search returns the answer recording's context}} of the {{out:agent-searches-in-traces:traces}} traces, the first search returns exactly the five products that the [answer recording](#retrieval-bounds-the-answer) put in its context.

The agent rarely looks again. With BM25 it makes {{out:agent-searches-in-traces:bm25, searches}} searches in all, and {{out:agent-searches-in-traces:bm25, traces with one search}} traces stop after one. With semantic retrieval it makes {{out:agent-searches-in-traces:semantic, searches}}, and {{out:agent-searches-in-traces:semantic, traces with one search}} stop after one.

Where do the words of a later search come from? To find out, set each later search against the words already searched, and against the names, classes and attributes the tool had shown:

[Example: agent-later-searches](../examples/agent-later-searches.py)

Later searches add few words of their own. Under BM25, {{out:agent-later-searches:bm25, later searches}} later searches add {{out:agent-later-searches:bm25, words that later searches add}} words, {{out:agent-later-searches:bm25, of those, words the tool had shown}} of them shown by the tool before. Under semantic retrieval, {{out:agent-later-searches:semantic, later searches}} later searches add {{out:agent-later-searches:semantic, words that later searches add}} words, {{out:agent-later-searches:semantic, of those, words the tool had shown}} of them shown before. Counts this small describe these traces; they are not a rate to compare with Ning et al.'s.

**Working rule:** Read the traces before you score an agent. Count its searches per task, compare each search with the shopper's words, and find where added words come from. Add the agent's searches to the queries you test your retriever on, scored with the judgments for the shopper's request or judged afresh, because a retriever tuned on people's queries hasn't been tested on an agent's. Expect an agent that mostly passes the shopper's words through to be bounded by the same retrieval as a RAG answer.

## Compare the retrievers behind the agent's tool {#retriever-behind-agent-tool}

An agent that can search again might seem to make the retriever matter less. One benchmark measured otherwise. BrowseComp-Plus fixes the collection that agents search, so that retrievers can be swapped inside one agent. With BM25, GPT-5 achieves 55.9%, and with the Qwen3-Embedding-8B retriever it reaches 70.1%, making fewer search calls on average, 21.74 against 23.23 ([Chen et al., 2025, Table 1](https://arxiv.org/abs/2508.06600)). Shopping is a classic task for agents. WebShop holds 1.18 million real-world products, and its authors' best model, in 2022, reached a task success rate of 29%, against 59% for human experts ([Yao et al., 2022](https://arxiv.org/abs/2207.01206)). On WebMall, four simulated shops, its authors report that the best agents complete tasks at rates below 65%, on searches for the cheapest product and for vaguely described ones ([Peeters et al., 2025](https://arxiv.org/abs/2508.13024)).

An agent told to pick from its search results should pick only what they return, and its trace shows whether it did. Its picks are then bounded by retrieval, as a RAG answer is.

The store's [recorded agent](#read-agent-searches) searches the catalog up to {{out:agent-searches-in-traces:searches allowed}} times with one tool, then picks three products. Scoring those picks under each tool, by [precision@3](#count-relevant-in-top-k), is the second of the chapter's [planned comparisons](#retrieval-for-llm-applications), established if its permutation p-value is below {{out:rag-answers-by-context:p-value threshold}}. Precision@3 is exact picks divided by 3, so a missing pick counts as a miss. First, count where picks went missing, for each tool: picks the tool never returned, picks nobody judged, traces with fewer than three picks, traces whose searches returned no exact product, and traces that saw an exact product and picked none. Then compare the picks with the tool's own top 3 for the first search, an exploratory check:

[Example: agent-picks-by-tool](../examples/agent-picks-by-tool.py)

The two tools show no established difference in their picks. Precision@3 is {{out:agent-picks-by-tool:semantic, precision@3 of the picks}} with semantic retrieval and {{out:agent-picks-by-tool:bm25, precision@3 of the picks}} with BM25, and the permutation p-value of the difference is {{out:agent-picks-by-tool:agent picks, semantic over bm25, permutation p}} ([both comparisons](#retrieval-for-llm-applications-decisions)). With this model, prompt and these test queries, that isn't evidence that the retriever doesn't matter, only that these queries don't show a difference.

Counted the same way for each tool, the misses come in these kinds. Picks the tool never returned number {{out:agent-picks-by-tool:bm25, picks the tool never returned}} under BM25 and {{out:agent-picks-by-tool:semantic, picks the tool never returned}} under semantic retrieval, so the bound holds. Retrieval also limits the picks: in {{out:agent-picks-by-tool:bm25, traces whose searches returned no exact product}} traces under BM25 and {{out:agent-picks-by-tool:semantic, traces whose searches returned no exact product}} under semantic retrieval, no search returned an exact product at all, so no pick could be exact.

The other misses lie in the picks themselves. Under BM25 the agent saw an exact product and picked none in {{out:agent-picks-by-tool:bm25, traces that saw an exact product and picked none}} traces, against {{out:agent-picks-by-tool:semantic, traces that saw an exact product and picked none}} under semantic retrieval; {{out:agent-picks-by-tool:bm25, picks nobody judged}} of its picks are unjudged, against {{out:agent-picks-by-tool:semantic, picks nobody judged}}; and {{out:agent-picks-by-tool:bm25, traces with fewer than three picks}} traces have fewer than three picks, against {{out:agent-picks-by-tool:semantic, traces with fewer than three picks}}. Unjudged and missing picks both count as misses.

The agent's picks read the same way under each tool. The tool's own top 3 for the first search scores {{out:agent-picks-by-tool:bm25, precision@3 of the first search's top 3}} under BM25 and {{out:agent-picks-by-tool:semantic, precision@3 of the first search's top 3}} under semantic retrieval. Picks measured against that top 3 get permutation p-values of {{out:agent-picks-by-tool:bm25, picks against the top 3, exploratory permutation p}} under BM25 and {{out:agent-picks-by-tool:semantic, picks against the top 3, exploratory permutation p}} under semantic retrieval, and {{out:agent-picks-by-tool:picks against the top 3, p-values below 0.05 uncorrected}} fall below an uncorrected 0.05. We chose the check after seeing test results, so it is never established.

**Working rule:** Test the retriever behind an agent's tool as you test it for people, on the agent's own searches and on its final picks, scored with human judgments. Check that every pick came from a tool result. Count the tasks where the tool never returned a relevant product, because no agent can fix those and only retrieval can.

## What goes wrong in production {#retrieval-for-llm-applications-in-production}

A live assistant answers every shopper with a fresh model call, on a context that retrieval builds for that request.

**The model, the prompt and the context are one system.** A different model version, a reworded prompt, another context size or a different order of products can change every answer. The store's manifests pin the model's digest, the prompts, the answer and tool schemas and the context window. Change any of them and score the answers again, against the same judgments and [the random floor](#retrieval-bounds-the-answer). Keep the raw replies and each context, as the recordings do.

**The citation check belongs on the answer's path.** [The ID check](#check-citations-against-context) is cheap, so run it on every answer before the shopper sees it, and log each failure with the answer and its context.

**Abstentions move with retrieval.** Track the share of answers that recommend nothing. On the store's random contexts, {{out:rag-answers-by-context:random, answers that recommend nothing}} of the {{out:load-the-store:test queries}} answers recommend nothing, so a rise in that share can mean that retrieval or the catalog changed. Read those answers before you assume the model did.

**Product text reaches the prompt.** Product descriptions may come from outside your team, and the LLM reads them as part of its input. [Chapter 4](#judgments-from-people-and-llms-in-production) cites a study in which words and instructions planted in a text misled LLM judges. Test the assistant on products whose text contains instructions before you trust it with a catalog you don't write.

**Longer contexts change the answer.** Raising k lengthens the context and brings in more distractors, and both can hurt ([Liu et al., 2024](https://aclanthology.org/2024.tacl-1.9/); [Jin et al., 2024](https://arxiv.org/abs/2410.05983)). Measure answers at each setting on train queries.

**Agent traffic is a different workload.** In the logs that [Ning et al.](#read-agent-searches) studied, agents send many machine-written queries per task, while the store's agent mostly sent one. One study warns that with agent traffic, caching may lose effectiveness, and query pre-processing may add overhead without improving results ([Pezzuti et al., 2026](https://arxiv.org/abs/2602.17518)). Log agents' searches apart from people's, and test the retriever on both.

**Working rule:** Version the model, prompt and context settings with the answers, check citations on every answer, track abstentions, and keep agents' searches in a test set of their own.

## Decisions this chapter made {#retrieval-for-llm-applications-decisions}

Only an established planned comparison could have changed the store's retriever, and the table's Established row says whether each one is.

The chapter's {{out:rag-answers-by-context:planned test comparisons}} planned comparisons, semantic retrieval minus BM25 on the test queries, established below {{out:rag-answers-by-context:p-value threshold}}:

| Measure | [Answers](#retrieval-bounds-the-answer), mean exact share | [Agent picks](#retriever-behind-agent-tool), precision@3 |
| --- | --- | --- |
| Semantic | {{out:rag-answers-by-context:semantic, mean exact share}} | {{out:agent-picks-by-tool:semantic, precision@3 of the picks}} |
| BM25 | {{out:rag-answers-by-context:bm25, mean exact share}} | {{out:agent-picks-by-tool:bm25, precision@3 of the picks}} |
| Mean difference | {{out:rag-answers-by-context:answers, semantic over bm25, mean difference}} | {{out:agent-picks-by-tool:agent picks, semantic over bm25, mean difference}} |
| Wins / losses / ties | {{out:rag-answers-by-context:answers, semantic over bm25, wins, losses, ties}} | {{out:agent-picks-by-tool:agent picks, semantic over bm25, wins, losses, ties}} |
| Permutation p | {{out:rag-answers-by-context:answers, semantic over bm25, permutation p}} | {{out:agent-picks-by-tool:agent picks, semantic over bm25, permutation p}} |
| Established | {{out:rag-answers-by-context:answers, semantic over bm25, established at 0.025}} | {{out:agent-picks-by-tool:agent picks, semantic over bm25, established at 0.025}} |
| t-test p | {{out:rag-answers-by-context:answers, semantic over bm25, t-test p}} | {{out:agent-picks-by-tool:agent picks, semantic over bm25, t-test p}} |
| 97.5% interval | {{out:rag-answers-by-context:answers, semantic over bm25, 97.5% interval}} | {{out:agent-picks-by-tool:agent picks, semantic over bm25, 97.5% interval}} |
| t-test agrees | {{out:rag-answers-by-context:answers, semantic over bm25, t-test agrees}} | {{out:agent-picks-by-tool:agent picks, semantic over bm25, t-test agrees}} |
| Interval agrees | {{out:rag-answers-by-context:answers, semantic over bm25, interval agrees}} | {{out:agent-picks-by-tool:agent picks, semantic over bm25, interval agrees}} |

- **The context: five whole products from semantic retrieval,** the [ranker to beat](#compare-runs-in-a-harness). Five is the recording's fixed, untested setting. The answers show no established difference between semantic retrieval and BM25, so the retriever rests on chapter 3's established lead in nDCG@10.
- **Answers scored on human grades:** the exact share of what each answer cites, with the answers that recommend nothing counted beside it and a random context as a floor.
- **Citations checked by ID on every answer.** The recording passes the check, and it stays. Support checks, by NLI model or LLM judge, count only when calibrated on a human sample.
- **Context measured by precision@5 and context precision from the judgments,** with recall@5 beside them, because the recall@5 of a five-product context can't reach 1 when a query has more than five exact products.
- **The retrievable unit: the whole product.** It has the highest train precision@5, and cutting descriptions into sentences, even with the other fields in front, costs {{out:retrievable-unit-on-train:whole product minus sentences with the other fields, train precision@5}}.
- **Agent's tool: the same retrievers, tested on the agent's searches and picks.** The picks show no established difference between the tools, and every pick came from what the tool returned.
- **Scope: one model, two prompts, the test queries.** Every finding about the LLM is about `{{out:catalog-against-the-context:model}}` with the recorded prompts. A different model or prompt is a change to score again, as a change of retriever is.
- **What the chapter showed:** A citation check shows that a product was in front of the model, not that it fits, and a ranking gain has to be tested on the answers it feeds.
