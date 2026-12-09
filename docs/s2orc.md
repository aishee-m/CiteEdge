# Processed S2ORC Dataset with In-text Citations Extracted

This dataset was released as part of the paper *"paper"*.
This dataset is essentially a processed version of [S2ORC](https://aclanthology.org/2020.acl-main.447/) where the 
in-text citation information are extracted.
The processing code is found in the GitHub repository corresponding to the paper: .

## Dataset Summary

This dataset contains
- `papers`: main text and information about all papers where full text is available. 
  - `id` (`str`): S2ORC paper ID
  - `title` (`str`): Title of the paper
  - `abstract` (`str`): Abstract of the paper
  - `shard` (`str`): Source shard of the paper
  - `anno_error` (`bool`): Whether there is annotation error detected. So far we only detect error by whether the last 
    paragraph span is within the length of the paper's full text.
- `citation-sentences`: sentences with citations.
  - `id` (`str`): Sentence reference ID
  - `paper_id` (`str`): Source paper ID of the sentence (corresponding to `id` in `papers`)
  - `sentence` (`str`): Text content of the sentence
  - `prev_sentence` (`str`, optional): Text content of the previous sentence if they are from the same paragraph
  - `next_sentence` (`str`, optional): Text content of the next sentence if they are from the same paragraph
  - `citation_groups` (`str`, JSON-dumped, originally `list[list[dict]]`): The list of citation groups, where each group 
    consists of a list of citation items, and each item consists of
    - `paper_id` (`str`): The cited paper ID (corresponding to `id` in `papers`)
    - `start` (`int`): Start position of citation span in the sentence
    - `end` (`int`): End position of the citation span in the sentence
  - `n_groups` (`int`): Number of citation groups in the sentence, equivalent to the length of `citation_groups`
  - `shard` (`str`): Source shard of the paper of the sentence
- `in-text-citations`: all in-text citation relations. 
  - `id` (`str`): In-text citation relation ID
  - `cited_paper_id` (`str`): The paper ID of the cited paper, corresponding to `id` in `papers`
  - `citing_sentence_id` (`str`): The citation sentence ID of the citing sentence, corresponding to `id` in 
    `citation-sentences`
  - `group_id` (`int`): The group index from `citation_groups` of the corresponding row in `citation-sentences`
  - `item_id` (`int`): The item index from the corresponding group (`group_id`) from `citation_groups` of the 
    corresponding row in `all-cations.jsonl`
  - `start` (`int`): Citation span start position in the corresponding sentence in `citation-sentences` `sentence`
  - `end` (`int`): Citation span end position in the corresponding sentence in `citation-sentences` `sentence`
- `n-cited-sentences`: in-text citation counts by other papers
  - `index`: Paper ID (corresponding to `id` in `papers`); papers without in-text citations found in the corpus are not
    collected in this dataset
  - `ctx-count`: The number of in-text citation items in `in-text-citations` with this paper's ID as the 
    `cited_paper_id`.


## Usage

```python
from datasets import load_dataset
papers = load_dataset("li-jiayu/CiteEdge-S2ORC-citations", "papers", split="train")
citation_sentences = load_dataset("li-jiayu/CiteEdge-S2ORC-citations", "citation-sentences", split="train")
citations = load_dataset("li-jiayu/CiteEdge-S2ORC-citations", "in-text-citations", split="train")
citation_counts = load_dataset("li-jiayu/CiteEdge-S2ORC-citations", "n-cited-sentences", split="train")
```

## Citation

```text
@{...}
```