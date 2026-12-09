import bisect
import collections
import gzip
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import nltk
import numpy as np
import pandas as pd
import requests
import wget
from datasets import load_dataset, Dataset
from datasets.formatting.formatting import LazyRow
from pyserini.index.lucene import LuceneIndexer
from tqdm import tqdm

from ..utils import const as C, vstore as V
from ..utils.semantic import CitationInfo, bleu_evaluator


# # print(os.getcwd())
# import sys
#
# if sys.path[0].endswith("utils"):
#     sys.path[0] = sys.path[0][:-len("/citeedge/utils")]
# from citeedge.utils import const as C, vstore as V


# import const as C


def download():
    out_path = os.path.join(C.S2ORC_DIR)
    os.makedirs(out_path, exist_ok=True)

    response = requests.get("https://api.semanticscholar.org/datasets/v1/release/latest").json()
    release_id = response["release_id"]
    with open(f'{out_path}/info.json', 'w') as f:
        json.dump({"release_id": release_id}, f, indent=2)

    response = requests.get(f"https://api.semanticscholar.org/datasets/v1/release/{release_id}/dataset/s2orc/",
                            headers={"x-api-key": os.getenv("S2_API_KEY")}).json()
    for url in tqdm(response["files"], "Downloading"):
        match = re.match(r"https://ai2-s2ag.s3.amazonaws.com/staging/(.*)/s2orc/(.*).gz(.*)", url)
        if match is None:
            match = re.match(r"https://ai2-s2ag.s3.amazonaws.com/staging/(.*)/s2orc_v2/(.*).gz(.*)", url)
        print("url", url)
        assert match.group(1) == release_id
        SHARD_ID = match.group(2)
        print(SHARD_ID)
        if os.path.exists(os.path.join(out_path, f"{SHARD_ID}.gz")):
            print(f"Shard {SHARD_ID} already downloaded")
            continue
        wget.download(url, out=os.path.join(out_path, f"{SHARD_ID}.gz"))
        with open(f'{out_path}/info.json', 'w') as f:
            json.dump({"release_id": release_id, "last_shard": SHARD_ID}, f, indent=2)
    print("Downloaded all shards.")


def load_shard(file_path):
    with gzip.open(file_path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.decoder.JSONDecodeError as e:
                raise e


def get_annotation(annotations: Dict, key: str) -> List[Dict]:
    spans = annotations.get(key, "[]")
    if spans is None:
        spans = "[]"
    return json.loads(spans)


def parse_span(span: Dict) -> Tuple[int, int]:
    start = span["start"]
    end = span["end"]
    if not isinstance(start, int):
        start = int(start)
    if not isinstance(end, int):
        end = int(end)
    return start, end


def clean_caches(path: str, shards: List[str]):
    dataset = load_dataset("json", data_files=path, split="train")
    shards = {*shards}
    filtered = dataset.filter(lambda x: x["shard"] in shards, num_proc=10)
    filtered.to_json(path)


def process_paragraph(
        p_id: str, citations: Dict[str, Any], para: str,
        orig_et_al_pattern: re.Pattern, replaced_et_al_pattern: Dict[str, re.Pattern],
        in_group_connector_patterns: List[re.Pattern], c: str) -> List[Tuple[str, str, Dict[str, Any]]]:
    replaced_paragraph = re.sub(orig_et_al_pattern, r"\1" + re.escape(c), para)
    para_sentences = [
        re.sub(replaced_et_al_pattern[c], r"\1.", sent) for sent in nltk.sent_tokenize(replaced_paragraph)
    ]
    para_finder = para
    sent_spans = []
    st = 0
    for sent in para_sentences:
        sent_st = para_finder.index(sent)
        sent_ed = sent_st + len(sent)
        sent_spans.append((st + sent_st, st + sent_ed))
        st += sent_ed
        para_finder = para_finder[sent_ed:]
    extracted_sentences = [para[s:e] for s, e in sent_spans]
    if extracted_sentences != para_sentences:
        raise RuntimeError("Extraction error")

    citations = sorted(citations, key=lambda x: (x["start"], x["end"]))
    prev_end = -1
    citation_groups_per_sentence = defaultdict(list)
    current_group = []
    prev_sent_id = 0
    for citation_info in citations:
        this_start, this_end = citation_info["start"], citation_info["end"]
        this_sent_id = prev_sent_id
        while this_start > sent_spans[this_sent_id][1]:
            this_sent_id += 1
        if prev_end < 0:
            new_group = False
        elif this_start - prev_end > 10:
            new_group = True
        elif this_sent_id != prev_sent_id:
            new_group = True
        else:
            intermediate_span = para[prev_end:this_start + 1]
            new_group = not any(re.fullmatch(p, intermediate_span) for p in in_group_connector_patterns)

        if new_group and current_group:
            citation_groups_per_sentence[this_sent_id].append(current_group)
            current_group = []
        current_group.append({
            "paper_id": citation_info["paper_id"],
            "start": this_start - sent_spans[this_sent_id][0],
            "end": this_end - sent_spans[this_sent_id][0]
        })
        prev_sent_id = this_sent_id
        prev_end = this_end

    if current_group:
        citation_groups_per_sentence[prev_sent_id].append(current_group)

    results = []
    for sent_id, citation_groups in citation_groups_per_sentence.items():
        st, ed = sent_spans[sent_id]
        name = f"{p_id}-{st}-{ed}"
        sent_metadata = {
            "type": "sentence", "name": name, "citation_groups": citation_groups, "para_src": p_id
        }
        if sent_id > 0:
            sent_metadata["prev_sentence"] = extracted_sentences[sent_id - 1]
            # prev_st, prev_ed = sent_spans[sent_id - 1]
            # sent_metadata["prev_sentence"] = para[prev_st:prev_ed]#f"{p_id}-{prev_st}-{prev_ed}"
        if sent_id < len(para_sentences) - 1:
            sent_metadata["next_sentence"] = extracted_sentences[sent_id + 1]
            # next_st, next_ed = sent_spans[sent_id + 1]
            # sent_metadata["next_sentence"] = para[next_st:next_ed]#f"{p_id}-{next_st}-{next_ed}"

        group_positions = []
        for group in citation_groups:
            min_st = min(x["start"] for x in group)
            max_ed = max(x["end"] for x in group)
            group_positions.append({"start": min_st, "end": max_ed})
        sent_metadata["group_positions"] = group_positions
        results.append((name, para_sentences[sent_id], sent_metadata))

    return results


def process_s2orc_citations(resume: bool):
    path = os.path.join(C.S2ORC_DIR, "progress.json")
    paper_path = os.path.join(C.S2ORC_DIR, "all-papers.jsonl")  # id, title, abstract, shard, anno_error
    citation_path = os.path.join(C.S2ORC_DIR, "all-citations.jsonl")
    # id, paper_id, sentence, prev_sentence, next_sentence, citation_groups, n_groups, shard
    relation_path = os.path.join(C.S2ORC_DIR, "all-edges.jsonl")
    # id, cited_paper_id, citing_sentence_id, group_id, item_id, start, end, shard

    candidate_characters = "@#$%"
    candidate_patterns = [re.compile(r"et\s+al" + re.escape(c)) for c in candidate_characters]
    orig_et_al_pattern = re.compile(r"(et\s+al)\.")
    replaced_et_al_pattern = {
        c: re.compile(r"(et\s+al)" + re.escape(c)) for c in candidate_characters
    }
    in_group_connector_patterns = [re.compile(x) for x in [
        r"\s*[,;]?\s*.", r"\s*[,;]?\s*and[^[]"
    ]]

    if os.path.exists(path) and resume:
        with open(path, "r") as f:
            progress = json.load(f)
        clean_caches(paper_path, progress["processed-shards"])
        clean_caches(citation_path, progress["processed-shards"])
        clean_caches(relation_path, progress["processed-shards"])
    else:
        progress = {"processed-shards": [], }
    if not resume and os.path.exists(paper_path):
        os.remove(paper_path)
    if not resume and os.path.exists(citation_path):
        os.remove(citation_path)
    if not resume and os.path.exists(relation_path):
        os.remove(relation_path)

    for file_name in tqdm(os.listdir(C.S2ORC_DIR), "Indexing"):
        if not file_name.endswith(".gz"):
            continue
        if file_name in progress["processed-shards"]:
            continue

        for record in tqdm(load_shard(os.path.join(C.S2ORC_DIR, file_name)), "Citation indexing"):
            paper_id = str(record["corpusid"])
            full_text = record.get("content", {}).get("text")
            annotations = record.get("content", {}).get("annotations", {})
            if full_text is None:
                continue

            # Extract paper content
            title_spans = []
            for item in get_annotation(annotations, "title"):
                start, end = parse_span(item)
                title_spans.append(full_text[start:end])
            abstract_spans = []
            for item in get_annotation(annotations, "abstract"):
                start, end = parse_span(item)
                abstract_spans.append(full_text[start:end])
            title = " ".join(title_spans)
            abstract = " ".join(abstract_spans)

            # Extract citations by paragraphs
            id_to_corpus_id = {}
            for item in get_annotation(annotations, "bibentry"):
                matched_id = item.get("attributes", {}).get("matched_paper_id")
                if matched_id is not None:
                    id_to_corpus_id[item["attributes"]["id"]] = matched_id

            paragraphs = {}
            start_positions = []
            paragraph_spans = []
            annotation_error = False
            for item in get_annotation(annotations, "paragraph"):
                start, end = parse_span(item)
                if end > len(full_text):
                    annotation_error = True
                paragraphs[start, end] = full_text[start:end]
                start_positions.append(start)
                paragraph_spans.append((start, end))

            with open(paper_path, "a") as f:
                f.write(json.dumps({
                    "id": paper_id, "title": title, "abstract": abstract, "shard": file_name,
                    "anno_error": annotation_error
                }) + "\n")
            if annotation_error:
                continue
            start_positions = np.sort(start_positions).tolist()

            citations_in_paragraphs = collections.defaultdict(list)  # paper id, start in paragraph, end in paragraph
            for item in get_annotation(annotations, "bibref"):
                ref_id = item.get("attributes", {}).get("ref_id")
                if ref_id is None or ref_id not in id_to_corpus_id:
                    continue
                start, end = parse_span(item)
                idx = bisect.bisect_right(start_positions, start) - 1
                if 0 <= idx < len(start_positions):
                    p_start, p_end = paragraph_spans[idx]
                    if not p_start <= start <= end <= p_end:
                        idx = -1
                if idx < 0:
                    continue
                p_start, p_end = paragraph_spans[idx]
                citations_in_paragraphs[(p_start, p_end)].append(
                    {"paper_id": id_to_corpus_id[ref_id], "start": start - p_start, "end": end - p_start}
                )

            # Extract citation sentences
            for (p_start, p_end), citations in citations_in_paragraphs.items():
                paragraph = full_text[p_start:p_end]
                c = None
                for c, p in zip(candidate_characters, candidate_patterns):
                    successful = re.search(p, paragraph) is None
                    if successful:
                        break
                if c is None:
                    raise ValueError("Invalid format of et al.")

                sentence_groups = process_paragraph(
                    f"{paper_id}-{p_start}-{p_end}", citations, paragraph,
                    orig_et_al_pattern, replaced_et_al_pattern, in_group_connector_patterns, c
                )
                for name, text, meta in sentence_groups:
                    if meta["citation_groups"]:
                        new_row = {
                            "id": name, "paper_id": paper_id, "sentence": text,
                            "prev_sentence": meta.get("prev_sentence"), "next_sentence": meta.get("next_sentence"),
                            "citation_groups": json.dumps(meta["citation_groups"]),
                            "group_positions": json.dumps(meta["group_positions"]),
                            "n_groups": len(meta["citation_groups"]), "shard": file_name
                        }
                        with open(citation_path, "a") as f:
                            f.write(json.dumps(new_row) + "\n")

                        for gi, group in enumerate(meta["citation_groups"]):
                            for ii, item in enumerate(group):
                                with open(relation_path, "a") as f:
                                    new_row = {
                                        "id": f"{name}-{gi}-{ii}",
                                        "cited_paper_id": str(item["paper_id"]), "start": item["start"],
                                        "end": item["end"],
                                        "group_id": gi, "item_id": ii, "citing_sentence_id": name, "shard": file_name
                                    }
                                    with open(relation_path, "a") as f:
                                        f.write(json.dumps(new_row) + "\n")

        progress["processed-shards"].append(file_name)
        with open(path, "w") as f:
            json.dump(progress, f, indent=2)

    progress["finished"] = True
    with open(path, "w") as f:
        json.dump(progress, f, indent=2)


def collect_statistics():
    paper_path = os.path.join(C.S2ORC_DIR, "all-papers.jsonl")  # id, title, abstract, shard, anno_error
    citation_path = os.path.join(C.S2ORC_DIR, "all-citations.jsonl")
    # id, paper_id, sentence, prev_sentence, next_sentence, citation_groups, n_groups, shard
    relation_path = os.path.join(C.S2ORC_DIR, "all-edges.jsonl")
    # id, cited_paper_id, citing_sentence_id, group_id, item_id, start, end, shard

    count = int(subprocess.check_output(["wc", "-l", paper_path]).split()[0])
    print("There are", count, "papers.")
    count = int(subprocess.check_output(["wc", "-l", citation_path]).split()[0])
    print("There are", count, "citation sentences.")

    paper_dataset: Dataset = load_dataset("json", data_files=[paper_path], split="train", streaming=True)
    ids = set()
    for paper in tqdm(paper_dataset, desc="Collecting paper IDs"):
        ids.add(paper["id"])

    relation_dataset: Dataset = load_dataset("json", data_files=[relation_path], split="train", streaming=True)

    cited_counter = collections.Counter()
    total_relations = 0
    for example in tqdm(relation_dataset, desc="Processing"):
        cited_paper = example["cited_paper_id"]
        if cited_paper not in ids:
            continue
        cited_counter[cited_paper] += 1
        total_relations += 1
    print("There are", total_relations, "in-text citation relations.")
    citation_counts = pd.Series(cited_counter)
    for k in [0, 1, 10, 100]:
        valid = citation_counts >= k
        selected_citation_counts = citation_counts[valid]
        print(
            "Cut", k, valid.mean(), valid.sum(),
            selected_citation_counts.mean(), selected_citation_counts.std(), selected_citation_counts.sum()
        )

    filtered_dataset = relation_dataset.filter(
        lambda item: cited_counter[item["cited_paper_id"]] > 100
    )
    citation_counts.to_frame("ctx-count").reset_index(drop=False).to_csv(
        os.path.join(C.S2ORC_DIR, "citation-ctx-counts.csv"), index=False
    )
    print("There are", len(set(filtered_dataset["citing_sentence_id"])), "citation contexts after filtering.")


def save_paper(paper: LazyRow) -> LazyRow:
    paper_id = paper["id"]
    with open(os.path.join(C.S2ORC_DIR, "by-id", "papers", f"{paper_id}.json"), "w") as f:
        json.dump({k: v for k, v in paper.items()}, f, indent=2)
    return {"id": paper_id}


def save_sentence(citation: LazyRow) -> Dict[str, int]:
    citation_id = citation["id"]
    with open(os.path.join(C.S2ORC_DIR, "by-id", "sentences", f"{citation_id}.json"), "w") as f:
        json.dump({k: v for k, v in citation.items()}, f, indent=2)
    return {"id": citation_id}


def remove_paper(paper: LazyRow) -> LazyRow:
    paper_id = paper["id"]
    path = os.path.join(C.S2ORC_DIR, "by-id", "papers", f"{paper_id}.json")
    if os.path.exists(path):
        os.remove(path)
    return paper


def remove_sentence(citation: LazyRow) -> LazyRow:
    citation_id = citation["id"]
    path = os.path.join(C.S2ORC_DIR, "by-id", "sentences", f"{citation_id}.json")
    if os.path.exists(path):
        os.remove(path)
    return citation


def remove_relations(relation: LazyRow) -> LazyRow:
    path = os.path.join(C.S2ORC_DIR, "by-id", "citations", f"{relation['cited_paper_id']}.jsonl")
    if os.path.exists(path):
        os.remove(path)
    return relation


def separate(min_ctx: int = 100):
    citation_counts = pd.read_csv(os.path.join(C.S2ORC_DIR, "citation-ctx-counts.csv"))
    if os.path.exists(os.path.join(C.S2ORC_DIR, "by-id")):
        all_paper_path = os.path.join(C.S2ORC_DIR, "by-id", "paper-ids.json")
        if os.path.exists(all_paper_path):
            all_paper_ids = load_dataset("json", data_files=[all_paper_path], split="train")
            all_paper_ids.map(remove_paper, num_proc=10)
        all_sentence_path = os.path.join(C.S2ORC_DIR, "by-id", "sentence-ids.json")
        if os.path.exists(all_sentence_path):
            all_sentence_ids = load_dataset("json", data_files=[all_sentence_path], split="train")
            all_sentence_ids.map(remove_sentence, num_proc=10)
        Dataset.from_pandas(citation_counts).map(remove_relations, num_proc=10)
        shutil.rmtree(os.path.join(C.S2ORC_DIR, "by-id"))
    eligible_paper_ids = set(citation_counts.loc[citation_counts["ctx-count"] >= min_ctx, "index"].astype(str))
    os.makedirs(os.path.join(C.S2ORC_DIR, "by-id"))
    os.makedirs(os.path.join(C.S2ORC_DIR, "by-id", "papers"))
    os.makedirs(os.path.join(C.S2ORC_DIR, "by-id", "sentences"))
    os.makedirs(os.path.join(C.S2ORC_DIR, "by-id", "citations"))

    paper_dataset: Dataset = load_dataset(
        "json", data_files=[os.path.join(C.S2ORC_DIR, "all-papers.jsonl")], split="train",# streaming=True
    ).filter(lambda item: str(item["id"]) in eligible_paper_ids, num_proc=10, desc="Filtering papers")
    if len(paper_dataset) != len(eligible_paper_ids):
        raise RuntimeError("Invalid loaded")
    paper_dataset.map(save_paper, num_proc=10, desc="Saving papers")
    paper_dataset.to_json(os.path.join(C.S2ORC_DIR, "by-id", "paper-ids.json"))

    citation_dataset: Dataset = load_dataset(
        "json", data_files=[os.path.join(C.S2ORC_DIR, "all-citations.jsonl")], split="train",  # streaming=True
    ).map(save_sentence, num_proc=10, desc="Saving sentences")
    citation_dataset.to_json(os.path.join(C.S2ORC_DIR, "by-id", "sentence-ids.json"))

    relation_dataset: Dataset = load_dataset(
        "json", data_files=[os.path.join(C.S2ORC_DIR, "all-edges.jsonl")], split="train", streaming=True
    )
    for rel in tqdm(relation_dataset, desc="Saving relations"):
        cited_paper_id = str(rel["cited_paper_id"])
        if cited_paper_id not in eligible_paper_ids:
            continue
        path = os.path.join(C.S2ORC_DIR, "by-id", "citations", f"{cited_paper_id}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps({k: v for k, v in rel.items()}) + "\n")


def index_bm25_corpus():
    index_path = os.path.join(C.S2ORC_DIR, "bm25-index")
    paper_dataset: Dataset = load_dataset(
        "json", data_files=[os.path.join(C.S2ORC_DIR, "all-papers.jsonl")], split="train",
    ).map(
        lambda item: {"id": item["id"], "contents": item["title"] + ". \n##\n" + item["abstract"]},
        num_proc=10, desc="Collecting text"
    )
    temp_path = os.path.join(C.S2ORC_DIR, "temp-papers.jsonl")
    paper_dataset.to_json(temp_path)

    indexer = LuceneIndexer(index_dir=index_path, store_raw=True)
    indexer.index(temp_path)
    # indexer.add_collection(temp_path, generator="DefaultLuceneDocumentGenerator")
    # indexer.close()
    os.remove(temp_path)


@C.memory.cache
def find_paper(
        title: str, abstract: str, k: int = 3, bleu_threshold: float = 0.7
) -> Optional[Tuple[str, str, int, str]]:  # title, abstract, n_citations, paper id
    if title:
        text = title + ". " + abstract
    else:
        text = abstract
    retrieved = V.s2orc_corpus_bm25.search(text, k=k)

    for doc in retrieved:
        retrieved_text = doc.raw
        bleu_score = bleu_evaluator.compute(
            predictions=[retrieved_text], references=[text], max_order=4
        )["bleu"]
        if bleu_score > bleu_threshold:
            retrieved_title, retrieved_abstract = retrieved_text.split(". \n##\n")
            if doc.docid in V.s2orc_citation_counts.index:
                n_counts = V.s2orc_citation_counts[doc.docid]
            else:
                n_counts = 0
            return retrieved_title, retrieved_abstract, n_counts, doc.docid

    return None


@C.memory.cache
def retrieve_citations(
        paper_id: str, n_citations: int,
) -> List[Tuple[str, List[str]]]:
    relation_path = os.path.join(C.S2ORC_DIR, "by-id", "citations", f"{paper_id}.jsonl")
    citations_by_source_paper = defaultdict(list)
    if os.path.exists(relation_path):
        with open(relation_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    citation = json.loads(line)
                    with open(os.path.join(
                            C.S2ORC_DIR, "by-id", "sentences", f"{citation['citing_sentence_id']}.json"
                    ), "r") as f:
                        citing_sentence = json.load(f)
                    citations_by_source_paper[citing_sentence["paper_id"]].append(citing_sentence["sentence"])
    else:
        return []

    results = []
    for paper_id, sentences in citations_by_source_paper.items():
        results.append(CitationInfo(paper_id, sentences))
    return results

