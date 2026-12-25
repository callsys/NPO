"""The general-text corpus of the perplexity evaluation.

A fixed, stratified corpus of nine domains (encyclopedic, educational web, general web, books,
scientific, biomedical, news, code and non-math chat), tokenised into documents of at most
``max_tokens`` tokens. ``online_nll.py`` evaluates the policy on it during training.
"""

from __future__ import annotations

import json
import re

# Default stratified 9-domain pretraining & general corpus specification:
#   1. wikipedia:    clean Wikipedia encyclopedic prose (WikiText-103 test)
#   2. fineweb_edu:  high-educational-value web articles (FineWeb-Edu score >= 4)
#   3. c4_web:       broad general English web prose (AllenAI C4 validation)
#   4. books_pg19:   long-form literary & narrative prose (PG-19 test books)
#   5. science_arxiv: scientific & technical papers (arXiv test)
#   6. biomed_pubmed: biomedical & clinical research articles (PubMed test)
#   7. news_cnn:     journalistic & world-events prose (CNN/DailyMail test)
#   8. code:         clean Python source code (CodeParrot clean valid)
#   9. chat_nonmath: non-math general chat / writing (UltraChat test_sft)
DEFAULT_CORPUS_SPEC = {
    "wikipedia": {
        "repo": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "test",
        "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "docs": 120,
    },
    "fineweb_edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "revision": "main",
        "docs": 120,
    },
    "c4_web": {
        "repo": "allenai/c4",
        "data_files": "en/c4-validation.00000-of-00008.json.gz",
        "docs": 120,
    },
    "books_pg19": {
        "repo": "emozilla/pg19-test",
        "data_files": "data/test-00000-of-00001-29a571947c0b5ccc.parquet",
        "docs": 120,
    },
    "science_arxiv": {
        "repo": "ccdv/arxiv-summarization",
        "data_files": "document/test-00000-of-00001.parquet",
        "docs": 120,
    },
    "biomed_pubmed": {
        "repo": "ccdv/pubmed-summarization",
        "data_files": "document/test-00000-of-00001.parquet",
        "docs": 120,
    },
    "news_cnn": {
        "repo": "abisee/cnn_dailymail",
        "data_files": "1.0.0/test-00000-of-00001.parquet",
        "docs": 120,
    },
    "code": {
        "repo": "codeparrot/codeparrot-clean-valid",
        "data_files": "file-000000000054.json.gz",
        "docs": 120,
    },
    "chat_nonmath": {
        "repo": "HuggingFaceH4/ultrachat_200k",
        "split": "test_sft",
        "revision": "main",
        "docs": 120,
    },
}

_MATH_FILTER = re.compile(
    r"\b(equation|solve for|calculate|arithmetic|countdown|integral|derivative|polynomial|"
    r"theorem|proof|matrix|algebra|calculus|geometry|probability|factorial)\b",
    re.IGNORECASE,
)


def prefetch_corpus_files() -> None:
    """Download all 9 raw pretraining/general corpus shards into the local HF cache so blocked downloads fail early."""
    from huggingface_hub import hf_hub_download

    hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    hf_hub_download(
        "HuggingFaceFW/fineweb-edu",
        "sample/10BT/000_00000.parquet",
        repo_type="dataset",
    )
    hf_hub_download(
        "allenai/c4",
        "en/c4-validation.00000-of-00008.json.gz",
        repo_type="dataset",
    )
    hf_hub_download(
        "emozilla/pg19-test",
        "data/test-00000-of-00001-29a571947c0b5ccc.parquet",
        repo_type="dataset",
    )
    hf_hub_download(
        "ccdv/arxiv-summarization",
        "document/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    hf_hub_download(
        "ccdv/pubmed-summarization",
        "document/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    hf_hub_download(
        "abisee/cnn_dailymail",
        "1.0.0/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    hf_hub_download(
        "codeparrot/codeparrot-clean-valid",
        "file-000000000054.json.gz",
        repo_type="dataset",
    )
    hf_hub_download(
        "HuggingFaceH4/ultrachat_200k",
        "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",
        repo_type="dataset",
    )


def build_corpus(tokenizer, max_tokens: int = 512, docs_per_domain: int = 120) -> list[dict]:
    """Build a deterministic, stratified 4-domain corpus as token-ID sequences.

    Downloads raw parquet / json.gz shards directly via ``huggingface_hub`` + ``pyarrow``
    (avoiding ``datasets`` / ``scipy`` ABI conflicts).

    Each item has:
      - domain: str
      - sample_id: str
      - input_ids: list[int]
      - loss_start: int  (1 for raw text; len(prompt) for chat so only assistant tokens are scored)
    """
    import gzip

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    items: list[dict] = []

    # 1. Wikipedia (WikiText-103 test, grouped by article)
    wiki_file = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    wiki_texts = pq.read_table(wiki_file, columns=["text"])["text"].to_pylist()
    article_buf: list[str] = []
    articles: list[str] = []
    for line in wiki_texts:
        if re.match(r"^\s*= [^=].* =\s*$", line) and article_buf:
            text = "".join(article_buf).strip()
            if len(text) >= 400 and not _MATH_FILTER.search(text[:500]):
                articles.append(text)
            article_buf = [line]
        else:
            article_buf.append(line)
    if article_buf:
        text = "".join(article_buf).strip()
        if len(text) >= 400 and not _MATH_FILTER.search(text[:500]):
            articles.append(text)
    wiki_count = 0
    for idx, text in enumerate(articles):
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
        if len(ids) >= 128:
            items.append({"domain": "wikipedia", "sample_id": f"wiki_{idx}", "input_ids": ids, "loss_start": 1})
            wiki_count += 1
            if wiki_count >= docs_per_domain:
                break

    # 2. FineWeb-Edu (high educational score >= 4, non-math, first shard via pyarrow)
    fw_file = hf_hub_download(
        "HuggingFaceFW/fineweb-edu",
        "sample/10BT/000_00000.parquet",
        repo_type="dataset",
    )
    fw_pf = pq.ParquetFile(fw_file)
    fw_count = 0
    idx = 0
    for rg_i in range(fw_pf.num_row_groups):
        tbl = fw_pf.read_row_group(rg_i, columns=["text", "score"])
        texts = tbl["text"].to_pylist()
        scores = tbl["score"].to_pylist()
        for text, score in zip(texts, scores, strict=True):
            idx += 1
            text = (text or "").strip()
            if (score or 0.0) < 4.0 or len(text) < 500 or _MATH_FILTER.search(text[:800]):
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
            if len(ids) >= 128:
                items.append({"domain": "fineweb_edu", "sample_id": f"fwe_{idx}", "input_ids": ids, "loss_start": 1})
                fw_count += 1
                if fw_count >= docs_per_domain:
                    break
        if fw_count >= docs_per_domain or idx > 20000:
            break

    # 3. Clean Python code (codeparrot-clean-valid json.gz)
    code_file = hf_hub_download(
        "codeparrot/codeparrot-clean-valid",
        "file-000000000054.json.gz",
        repo_type="dataset",
    )
    code_count = 0
    with gzip.open(code_file, "rt", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            text = (row.get("content") or "").strip()
            if len(text) < 400 or len(text) > 20000:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
            if len(ids) >= 128:
                items.append({"domain": "code", "sample_id": f"code_{idx}", "input_ids": ids, "loss_start": 1})
                code_count += 1
                if code_count >= docs_per_domain:
                    break
            if idx > 10000:
                break

    # 4. Non-math general chat (UltraChat test_sft, assistant tokens only)
    chat_file = hf_hub_download(
        "HuggingFaceH4/ultrachat_200k",
        "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",
        repo_type="dataset",
    )
    chat_msgs = pq.read_table(chat_file, columns=["messages"])["messages"].to_pylist()
    chat_count = 0
    for idx, msgs in enumerate(chat_msgs):
        if not msgs or len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        user_txt = (msgs[0].get("content") or "").strip()
        asst_txt = (msgs[1].get("content") or "").strip()
        if len(asst_txt) < 150 or _MATH_FILTER.search(user_txt) or _MATH_FILTER.search(asst_txt[:400]):
            continue
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_txt}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
        )
        prompt_ids = (
            prompt_ids["input_ids"] if isinstance(prompt_ids, dict) or hasattr(prompt_ids, "keys") else list(prompt_ids)
        )
        asst_ids = tokenizer.encode(asst_txt, add_special_tokens=False)
        if len(prompt_ids) >= max_tokens - 64 or len(asst_ids) < 64:
            continue
        full_ids = (list(prompt_ids) + asst_ids)[:max_tokens]
        items.append(
            {
                "domain": "chat_nonmath",
                "sample_id": f"chat_{idx}",
                "input_ids": full_ids,
                "loss_start": len(prompt_ids),
            }
        )
        chat_count += 1
        if chat_count >= docs_per_domain:
            break

    # 5. Broad general English web prose (AllenAI C4 validation)
    c4_file = hf_hub_download(
        "allenai/c4",
        "en/c4-validation.00000-of-00008.json.gz",
        repo_type="dataset",
    )
    c4_count = 0
    with gzip.open(c4_file, "rt", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            text = (row.get("text") or "").strip()
            if len(text) < 500 or _MATH_FILTER.search(text[:800]):
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
            if len(ids) >= 128:
                items.append({"domain": "c4_web", "sample_id": f"c4_{idx}", "input_ids": ids, "loss_start": 1})
                c4_count += 1
                if c4_count >= docs_per_domain:
                    break
            if idx > 15000:
                break

    # 6. Long-form literary & narrative books (PG-19 test; take clean mid-book excerpts to skip front matter)
    pg19_file = hf_hub_download(
        "emozilla/pg19-test",
        "data/test-00000-of-00001-29a571947c0b5ccc.parquet",
        repo_type="dataset",
    )
    pg19_texts = pq.read_table(pg19_file, columns=["text"])["text"].to_pylist()
    pg19_count = 0
    for idx, text in enumerate(pg19_texts):
        text = (text or "").strip()
        if len(text) < 4000:
            continue
        # Extract up to 2 disjoint excerpts per book if docs_per_domain exceeds book count (100 test books).
        offsets = [len(text) // 4, len(text) // 2]
        for off_i, off in enumerate(offsets):
            excerpt = text[off : off + 6000].strip()
            if len(excerpt) < 500 or _MATH_FILTER.search(excerpt[:800]):
                continue
            ids = tokenizer.encode(excerpt, add_special_tokens=False)[:max_tokens]
            if len(ids) >= 128:
                items.append({"domain": "books_pg19", "sample_id": f"pg19_{idx}_{off_i}", "input_ids": ids, "loss_start": 1})
                pg19_count += 1
                if pg19_count >= docs_per_domain:
                    break
        if pg19_count >= docs_per_domain:
            break

    # 7. Scientific & technical papers (arXiv test, streamed by batch to avoid full-table RAM spike)
    arxiv_file = hf_hub_download(
        "ccdv/arxiv-summarization",
        "document/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    arxiv_count = 0
    idx = 0
    for batch in pq.ParquetFile(arxiv_file).iter_batches(batch_size=256, columns=["article"]):
        for text in batch.column("article").to_pylist():
            idx += 1
            text = (text or "").strip()
            if len(text) < 600:
                continue
            ids = tokenizer.encode(text[:6000], add_special_tokens=False)[:max_tokens]
            if len(ids) >= 128:
                items.append({"domain": "science_arxiv", "sample_id": f"arxiv_{idx}", "input_ids": ids, "loss_start": 1})
                arxiv_count += 1
                if arxiv_count >= docs_per_domain:
                    break
        if arxiv_count >= docs_per_domain:
            break

    # 8. Biomedical & clinical research articles (PubMed test, streamed by batch)
    pubmed_file = hf_hub_download(
        "ccdv/pubmed-summarization",
        "document/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pubmed_count = 0
    idx = 0
    for batch in pq.ParquetFile(pubmed_file).iter_batches(batch_size=256, columns=["article"]):
        for text in batch.column("article").to_pylist():
            idx += 1
            text = (text or "").strip()
            if len(text) < 600:
                continue
            ids = tokenizer.encode(text[:6000], add_special_tokens=False)[:max_tokens]
            if len(ids) >= 128:
                items.append({"domain": "biomed_pubmed", "sample_id": f"pubmed_{idx}", "input_ids": ids, "loss_start": 1})
                pubmed_count += 1
                if pubmed_count >= docs_per_domain:
                    break
        if pubmed_count >= docs_per_domain:
            break

    # 9. Journalistic & world-events news prose (CNN/DailyMail test)
    news_file = hf_hub_download(
        "abisee/cnn_dailymail",
        "1.0.0/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    news_texts = pq.read_table(news_file, columns=["article"])["article"].to_pylist()
    news_count = 0
    for idx, text in enumerate(news_texts):
        text = (text or "").strip()
        if len(text) < 500 or _MATH_FILTER.search(text[:800]):
            continue
        ids = tokenizer.encode(text[:6000], add_special_tokens=False)[:max_tokens]
        if len(ids) >= 128:
            items.append({"domain": "news_cnn", "sample_id": f"news_{idx}", "input_ids": ids, "loss_start": 1})
            news_count += 1
            if news_count >= docs_per_domain:
                break

    return items

