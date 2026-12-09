import json
import os
import time
import warnings
from collections import namedtuple
from typing import Any, Dict, List, Optional, Tuple

import evaluate
import requests
from tqdm import tqdm

from . import const as C

bleu_evaluator = evaluate.load("bleu")


@C.memory.cache
def find_paper(
        title: str, abstract: str, k: int = 3, n_trials: int = 5, bleu_threshold: float = 0.7
) -> Optional[Tuple[str, str, int, str]]:  # title, abstract, n_citations, paper id
    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
    headers = {
        "Accept": "application/json",
        "x-api-key": os.getenv("S2_API_KEY"),
    }
    params = {
        "query": title,
        "limit": k,
        "fields": "title,abstract,citationCount,paperId"
    }

    for _ in range(n_trials):
        response = requests.get(base_url, headers=headers, params=params)

        if response.status_code == 200:
            data = response.json()
            if data["total"] > 0:
                for item in data.get("data", []):
                    abstract_retrieved = item["abstract"]
                    if abstract_retrieved is None:
                        warnings.warn("No abstract retrieved", UserWarning)
                        time.sleep(.2)
                        continue
                    bleu_score = bleu_evaluator.compute(
                        predictions=[abstract_retrieved], references=[abstract], max_order=4
                    )["bleu"]
                    if bleu_score > bleu_threshold:
                        return item["title"], abstract_retrieved, item["citationCount"], item["paperId"]
            else:
                return None
        else:
            warnings.warn(f"Semantic error ({response.status_code}): {response.text}", UserWarning)
            time.sleep(.2)
    return None


@C.memory.cache
def collect_paper_details(paper_id: str) -> Dict[str, Any]:
    fields = "title,abstract,isOpenAccess"
    url = f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}"
    headers = {
        "Accept": "application/json",
        "x-api-key": os.getenv("S2_API_KEY"),
    }
    response = requests.get(url, headers=headers, params={"fields": fields})
    data = response.json()
    return {
        "title": data.get("title"),
        "abstract": data.get("abstract"),
        "is_openaccess": data.get("isOpenAccess")
    }


CitationInfo = namedtuple("CitationInfo", ["paper_id", "context_sentences"])


@C.memory.cache
def retrieve_citations(
        paper_id: str, n_citations: int, limit: int = 200, n_trials: int = 5
) -> List[Tuple[str, List[str]]]:
    base_url = f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}/citations"
    headers = {
        "Accept": "application/json",
        "x-api-key": os.getenv("S2_API_KEY"),
    }

    params = {
        "limit": limit,
        "fields": "citingPaper.paperId,contexts"
    }

    results = []
    offset = 0
    n_fails = 0
    while len(results) < limit and offset < n_citations:
        if n_fails > n_trials:
            return results
        params["offset"] = offset
        response = requests.get(base_url, headers=headers, params=params)
        if response.status_code == 200:
            data = response.json()
            if len(data.get("data", [])) == 0:
                return results
            for item in data.get("data", []):
                citing_paper = item["citingPaper"]
                if len(item.get("contexts", [])) == 0 or citing_paper["paperId"] is None:
                    continue
                results.append(CitationInfo(citing_paper["paperId"], item.get("contexts", [])))
            offset += limit
            n_fails = 0
        else:
            warnings.warn(f"Semantic error ({response.status_code}): {response.text}", UserWarning)
            n_fails += 1
            time.sleep(.2)
    return results[:limit]


@C.memory.cache
def get_api_respoinse(base_url: str, headers: Dict, params: Dict, n_trials: int) -> Dict:
    trials = 0
    while True:
        response = requests.get(base_url, headers=headers, params=params)
        if response.status_code == 200:
            break
        time.sleep(1.)
        trials += 1
        if trials > n_trials:
            raise RuntimeError(f"Too many failures: {response}")
    return response.json()


def load_papers_for_training(
        n_papers: int = 10000, n_paper_per_common_word: int = 500,
        n_trials: int = 5, min_context: int = 50, output_path: str = os.path.join(C.DATA_DIR, "train.jsonl")
):
    if os.path.exists(output_path):
        os.remove(output_path)
    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
    headers = {
        "Accept": "application/json",
        "x-api-key": os.getenv("S2_API_KEY"),
    }
    paper_ids = set()
    pbar = tqdm(total=n_papers, desc="Load golden papers")
    common_words = [
        # stopwords NLTK (except for pronouns, and for verbs, we maintain only those for it/they at present tense or original form)
        "what", "which", "who", "whom", "this", "that", "these", "those", "is", "are", "be", "have", "has", "do",
        "does", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for",
        "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to",
        "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
        "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "can", "will", "just", "don",
        "should", "now",
        # other common simple words
        "slow", "fast", "quick", "late", "future", "soon", "advance", "later", "common",
        "high", "low", "deep", "shallow", "long", "short", "small", "large", "big", "middle", "center",
        "higher", "lower", "deeper", "shallower", "longer", "shorter", "smaller", "larger", "bigger",
        "size", "height", "volume", "depth", "weight", "time", "length", "speed", "rate",
        "measure", "ratio", "probability", "density", "possibility", "feasibility", "applicability", "responsibility",
        "intensive", "intense", "extensive", "strong", "weak", "important",
        "strength", "weakness", "advantage", "disadvantage", "support", "pros", "cons", "benefits", "harms",
        "interesting", "insightful", "in-depth", "effective", "efficient", "important", "essential", "key", "central",
        "metric", "analysis", "review", "examination", "experiment", "test", "research", "performance",
        "analyze", "evaluate", "examine", "perform", "provide", "give", "generate", "yield", "get", "let", "cause", "set",
        "define", "definition", "argue", "argument", "proof", "prove", "disproof", "disprove", "predicate",
        "decide", "determine", "discuss", "discussion", "predict", "prediction", "forecast", "forecasting", "project",
        "evidence", "execute", "demonstration", "execution", "theory", "reason", "effect",
        "system", "data", "human", "image", "text", "space", "time", "program", "list", "group", "cluster",
        "universal", "unusual", "usual", "often", "always", "sometimes", "ordinary", "normal", "abnormal", "general",
        "coarse", "course", "fine", "perfect", "clean", "organized", "organize", "order", "manner", "approach", "method",
        "good", "well", "bad", "better", "worse", "best", "worst", "badly", "quality", "quantity",
        "sense", "sensitivity", "precision", "accuracy", "accurate", "correct", "incorrect", "precise", "accurate",
        "near", "close", "closer", "neighbor", "far", "distance", "remote", "distant",
    ]
    for t in common_words:
        if len(paper_ids) >= n_papers:
            break
        for offset in range(0, n_paper_per_common_word, 100):
            params = {
                "query": t,
                "limit": min(100, n_paper_per_common_word - offset),
                "fields": "title,abstract,year,fieldsOfStudy,citationCount,paperId",
                "sortBy": "citationCount",
                "offset": offset,
            }
            response = get_api_respoinse(base_url, headers, params, n_trials)
            for item in response["data"]:
                if item["paperId"] in paper_ids:
                    continue
                if len(paper_ids) >= 10000:
                    break
                if item["citationCount"] < min_context:
                    continue
                contexts = retrieve_citations(item["paperId"], min_context)
                if len(contexts) < min_context:
                    continue
                paper_ids.add(item["paperId"])
                paper_dict = {
                    "corpus_id": item["paperId"],
                    "semantic_id": item["paperId"],
                    "title": item["title"],
                    "abstract": item["abstract"],
                    "n_citations": item["citationCount"],
                    "contexts": [x._asdict() for x in contexts],
                }
                with open(output_path, "a") as f:
                    f.write(json.dumps(paper_dict) + "\n")

                pbar.update()
                pbar.set_postfix({"word": t})
