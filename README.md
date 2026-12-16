# Multilingual RAG evaluation

**Can a system find the right document and still give the wrong answer?**

Ask in Urdu, Arabic, Spanish or English. The evidence is a set of fictional university policies written in English. Each prediction records what the retriever found, what the reader answered and which passage it cited.

> **متى تفتح المكتبة في عطلة نهاية الأسبوع؟**  
> When does the library **open** on weekends?  
> Retrieved policy P07 says the library **closes** at 17:00. The baseline returns 17:00 with a real citation. The correct response is to abstain.

## Run locally

Python 3.10+ with the standard library is enough for the offline experiment.

```bash
git clone https://github.com/waheedehmad/multilingual-rag-eval.git
cd multilingual-rag-eval
python3 -m unittest -v
python3 rag.py
```

Open **results/report.html** in a browser. Select Arabic and check **Failures only** to inspect the example above. Expand a row to see the answer, reference, citation and top three passages. The full rankings are in **results/predictions.json**.

## Measured offline results

12 policies × 4 languages give 48 answerable cases. Four additional unsupported questions per language test abstention. Both runs use the same rule-based reader that copies a span from the first matching passage.

| Search | Recall@1 | Exact answer + citation | Correct abstentions | Overall correct |
|---|---:|---:|---:|---:|
| BM25 | 12/48 | 12/48 | 13/16 | 25/64 |
| BM25 with glossary | 48/48 | 48/48 | 5/16 | 53/64 |

The glossary recovered 36 answers but introduced eight additional unsupported answers. Plain BM25 returned no evidence for most non-English questions. This made its abstention score look good while it missed every answerable non-English question.

| Query language | BM25 joint | Glossary joint | Glossary abstentions |
|---|---:|---:|---:|
| English | 12/12 | 12/12 | 1/4 |
| Urdu | 0/12 | 12/12 | 2/4 |
| Arabic | 0/12 | 12/12 | 1/4 |
| Spanish | 0/12 | 12/12 | 1/4 |

**Scope.** This is a small synthetic development set. The glossary and extraction rules were written with these examples in view. The four versions of each question share one intent. Treat the scores as a reproducible demonstration of failure modes. Generalization requires independently written questions and unseen policies.

## Run with embeddings and a local LLM

Optional experiments require additional resources. The table above covers only the offline baselines.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install sentence-transformers
python rag.py --dense --out results/dense
```

The first run downloads [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small). The dense retriever uses normalized embeddings with query and passage prefixes. Hybrid search combines plain BM25 and E5 using reciprocal rank fusion with a constant of 60.

For generative evaluation, start [Ollama](https://ollama.com/) locally and pull a model. Use the same model tag for the evaluation.

```bash
ollama pull qwen2.5:3b
python rag.py --ollama qwen2.5:3b --out results/llm
python rag.py --dense --ollama qwen2.5:3b --out results/combined
```

The local reader receives only the question and up to three retrieved passages at 127.0.0.1:11434. It must return a short English source span and one passage ID, or two empty strings. Empty retrieval automatically abstains. Malformed responses stop the run so they cannot silently count as correct abstentions.

## Scoring rules

- **Recall@1 and Recall@5** check whether the single reference passage appears within the cutoff. MRR uses the full returned ranking. nDCG@10 discounts the reference by its rank. A missing reference scores zero.
- **EM** compares the answer after case folding and whitespace normalization. Dates and units must match the source.
- **Cite** requires a nonempty answer and the gold passage ID in the top three and in the citation. It measures reference selection. It cannot establish whether every generated claim follows from the source.
- **Joint** requires both EM and Cite. **Abstain** requires an empty answer and citation on unsupported items. The two metrics use separate denominators.

## Extend the dataset

Each tab-separated row in [benchmark.tsv](benchmark.tsv) defines one intent and four parallel questions. Use a unique ID. For an answerable row, include one English passage and an answer copied verbatim from it. Leave both fields empty for an unsupported row. Keep an untouched test split when tuning a new glossary or reader. The tests include fixture counts, so update those when expanding the file.

## Next experiment

Freeze the glossary, collect paraphrases from independent speakers and compare the local LLM with the extractive reader on identical retrieval results. Track opening versus closing times, fees versus departure times and other cases where a citation is relevant but insufficient. Bootstrap differences by intent to keep parallel translations together.
