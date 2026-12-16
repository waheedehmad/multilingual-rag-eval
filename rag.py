"""Small cross-language RAG experiment. Run python rag.py --help."""
import argparse
import csv
import html
import json
import math
import re
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path
from statistics import mean

DATA = Path(__file__).with_name("benchmark.tsv")
LANGS = ("en", "ur", "ar", "es")
GLOSSARY = """
autumn otoño الخريف خزاں
spring primavera الربيع بہار
scholarship grant beca لمنحة اسکالرشپ وظیفے
housing dorm alojamiento residencia للسكن السكن ہاسٹل
library biblioteca المكتبة لائبریری
loan préstamo استعارة إعارة
book libro كتاب کتاب
laptop portátil المحمول لیپ
weekends fines عطلة ویک
weekdays العمل
closes close shut cierra تغلق بند
fee cuesta رسوم فیس
card tarjeta بطاقة کارڈ
key llave مفتاح چابی
thesis tesis الرسالة تھیسس مقالہ
defense defensa مناقشة دفاع
submission entregar لتسليم جمع
airport aeropuerto المطار ایئرپورٹ
shuttle autobús حافلة بس
"""
ALIASES = {w: line.split()[0] for line in GLOSSARY.strip().splitlines()
           for w in line.split()}
STOP = set("is the a of to at in what when how long does on for do i".split())


def tokens(text, translate=False):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
    return [ALIASES.get(w, w) if translate else w for w in words if w not in STOP]


def load(path=DATA):
    with path.open(encoding="utf8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique intent IDs")
    docs, queries = {}, []
    for row in rows:
        key, source, answer = row["id"], row["passage"], row["answer"]
        if not key or bool(source) != bool(answer) or answer not in source:
            raise ValueError(f"Invalid source or answer for {key}")
        if source:
            docs[key] = source
        for lang in LANGS:
            if not row[lang]:
                raise ValueError(f"Missing {lang} for {key}")
            queries.append((key, lang, row[lang], answer))
    return docs, queries


def bm25(docs, translate=False):
    index = {k: Counter(tokens(v, translate)) for k, v in docs.items()}
    df = Counter(t for bag in index.values() for t in bag)
    avg = mean(bag.total() for bag in index.values())

    def search(question):
        scores = {}
        for key, bag in index.items():
            norm = 1.5 * (0.25 + 0.75 * bag.total() / avg)
            scores[key] = sum(
                math.log((len(index) + 1) / (df[t] + 0.5))
                * bag[t] * 2.5 / (bag[t] + norm)
                for t in set(tokens(question, translate)) if bag[t])
        return [k for k in sorted(scores, key=scores.get, reverse=True) if scores[k]]
    return search


def dense(docs):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    matrix = model.encode(["passage: " + x for x in docs.values()],
                          normalize_embeddings=True)

    def search(question):
        vector = model.encode("query: " + question, normalize_embeddings=True)
        scores = dict(zip(docs, matrix @ vector))
        return sorted(scores, key=scores.get, reverse=True)
    return search


def fuse(*lists):
    scores = Counter()
    for ranking in lists:
        for i, key in enumerate(ranking, 1):
            scores[key] += 1 / (60 + i)
    return sorted(scores, key=scores.get, reverse=True)


def extract(context):
    """A deliberately simple reader for the short policy sentences."""
    for key, text in context.items():
        match = re.search(r"(?: is | at | in )([^.]*)\.$", text)
        if match:
            return match[1], key
    return "", ""


def generate(model, question, context):
    if not context:
        return "", ""
    prompt = ("Answer using only these policies. Copy the shortest exact answer "
              "span including units or Room, and cite its ID. Return JSON with "
              "string keys answer and citation. Use two empty strings when "
              "unsupported.\n" + json.dumps(context) + "\nQuestion: " + question)
    payload = dict(model=model, prompt=prompt, stream=False, format="json",
                   options={"temperature": 0, "seed": 42})
    request = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                     json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        obj = json.loads(json.load(response)["response"])
    answer, citation = obj["answer"], obj["citation"]
    if not isinstance(answer, str) or not isinstance(citation, str):
        raise ValueError("Expected string answer and citation")
    return answer.strip(), citation.strip()


def score(key, gold, ranking, answer, citation):
    if not gold:
        return {"abstain": int(not answer and not citation)}
    rank = ranking.index(key) + 1 if key in ranking else math.inf
    exact = int(" ".join(answer.casefold().split()) == " ".join(gold.casefold().split()))
    cited = int(bool(answer) and citation == key and key in ranking[:3])
    return {"R@1": int(rank == 1), "R@5": int(rank <= 5), "MRR": 1 / rank,
            "nDCG@10": 1 / math.log2(1 + rank) if rank <= 10 else 0,
            "EM": exact, "cite": cited, "joint": cited * exact}


def evaluate(docs, queries, embeddings=False, model=None):
    searches = {"BM25": bm25(docs), "Glossary": bm25(docs, True)}
    if embeddings:
        searches["E5"] = dense(docs)
    for key, lang, question, gold in queries:
        runs = {name: search(question) for name, search in searches.items()}
        if embeddings:
            runs["Hybrid"] = fuse(runs["BM25"], runs["E5"])
        for method, ranking in runs.items():
            context = {k: docs[k] for k in ranking[:3]}
            answer, citation = generate(model, question, context) if model else extract(context)
            yield dict(method=method, lang=lang, intent=key, question=question,
                       gold=gold, ranking=ranking, context=context, answer=answer,
                       citation=citation, scores=score(key, gold, ranking, answer, citation))


def summarize(rows):
    for method in dict.fromkeys(r["method"] for r in rows):
        for lang in ("all", *LANGS):
            group = [r["scores"] for r in rows if r["method"] == method
                     and lang in ("all", r["lang"])]
            metrics = dict.fromkeys(k for result in group for k in result)
            yield method, lang, {k: mean(x[k] for x in group if k in x) for k in metrics}


def report(rows, reader):
    summary = list(summarize(rows))
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multilingual RAG | Evidence review</title>
<style>
body{max-width:1050px;margin:auto;padding:4vw;font:16px/1.6 system-ui;color:#142f38;background:#f6f7f2}
h1{font-size:clamp(32px,5vw,60px);letter-spacing:-.05em;line-height:1.1;margin:15px 0}
b,small{color:#076558}small{font-weight:700;letter-spacing:.14em}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #ccd9d6}
td:first-child,th:first-child{text-align:left}th{background:#14373e;color:white}
tr.total{font-weight:bold;background:#d8ede5}
details,select,button{background:white;border:1px solid #cad9d4;border-radius:8px;padding:12px;margin:6px 0}
summary,select,button{cursor:pointer}select,button{font:inherit}summary span{color:#a13e25}
</style><small>LANGUAGE TECHNOLOGY &nbsp; / &nbsp; RAG EVALUATION</small>
<h1>Did the answer cite the right policy?</h1>"""
    page += f"<p>Fictional university policies · Reader <b>{html.escape(reader)}</b></p>"
    page += "<div style='overflow:auto'><table><tr><th>Search</th><th>Lang</th>"
    page += "".join(f"<th>{k}</th>" for k in summary[0][2]) + "</tr>"
    for method, lang, metrics in summary:
        page += f"<tr class={'total' if lang == 'all' else 'slice'}><td>{method}</td><td>{lang}</td>"
        page += "".join(f"<td>{v:.1%}</td>" for v in metrics.values()) + "</tr>"
    page += """</table></div><p>Joint requires an exact answer and the correct citation.
Only abstention uses the unsupported questions. All other columns use answerable questions.</p>
<h2>Inspect predictions</h2><select id="lang" aria-label="Language">
<option value="">All languages</option><option value="ur">Urdu</option>
<option value="ar">Arabic</option><option value="es">Spanish</option>
<option value="en">English</option></select>
<label><input type="checkbox" id="errors"> Failures only</label> <b id="count"></b>"""
    for r in rows:
        ok = r["scores"].get("joint", r["scores"].get("abstain"))
        page += f"""<details data-lang="{r['lang']}" data-ok="{ok}"><summary>
        {'<b>Pass</b>' if ok else '<span>Fail</span>'} · {r['method']} · {r['lang']} ·
        <bdi>{html.escape(r['question'])}</bdi></summary>"""
        for label, value in [("Expected", r["gold"] or "Abstain"), ("Intent", r["intent"]),
                             ("Answer", r["answer"] or "Abstain"), ("Citation", r["citation"] or "—")]:
            page += f"<b>{label}</b> {html.escape(value)} &nbsp; "
        page += "<ol>" + "".join(f"<li>{html.escape(k+' · '+v)}</li>"
                                 for k, v in r["context"].items()) + "</ol></details>"
    return page + """<script>
function applyFilters(){
 const lang=document.querySelector('#lang').value, errors=document.querySelector('#errors').checked;
 let n=0;
 for(const d of document.querySelectorAll('details')){
 d.hidden=!!((lang && lang!==d.dataset.lang)||(errors && d.dataset.ok==='1'));
 if(!d.hidden)n++;
 }
 document.querySelector('#count').textContent=n+' predictions';
}
document.addEventListener('change',applyFilters);applyFilters()</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true", help="Include E5 and rank fusion")
    parser.add_argument("--ollama", metavar="MODEL", help="Use a local Ollama reader")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = list(evaluate(*load(), args.dense, args.ollama))
    reader = args.ollama or "Extractive baseline"
    for method, lang, scores in summarize(rows):
        print(method, lang, " ".join(f"{k}={v:.3f}" for k, v in scores.items()))
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "report.html").write_text(report(rows, reader), encoding="utf8")
    (args.out / "predictions.json").write_text(
        json.dumps(dict(reader=reader, predictions=rows), ensure_ascii=False, indent=2),
        encoding="utf8")


if __name__ == "__main__":
    main()
