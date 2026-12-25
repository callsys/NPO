"""Multi-domain high-quality general corpus NLL metric for measuring base capability drift.

Evaluates checkpoints on a fixed, stratified general corpus (pretraining text + code +
non-math instruction/chat) using FP32 teacher-forcing NLL, plus temperature-calibrated
NLL (separating distribution sharpening from genuine capability degradation).

    python ood_nll.py --reference <hf dir> --checkpoints <run>/checkpoints --output ood_nll.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F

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


def _has_complete_hf_weights(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            weight_map = json.loads(index_file.read_text()).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            return all((path / shard).is_file() and (path / shard).stat().st_size > 0 for shard in set(weight_map.values()))
        except Exception:
            return False
    return any(p.is_file() and p.stat().st_size > 0 for p in path.glob("*.safetensors"))


def checkpoint_dirs(root: str | Path, expected_steps=None) -> dict[int, Path]:
    root_path = Path(root)
    found = {}
    incomplete = []
    for step_dir in sorted(root_path.glob("global_step_*")):
        match = re.fullmatch(r"global_step_(\d+)", step_dir.name)
        if not match or not step_dir.is_dir():
            continue
        step = int(match[1])
        hf_dir = step_dir / "actor" / "huggingface"
        if _has_complete_hf_weights(hf_dir):
            found[step] = hf_dir
        else:
            incomplete.append(step)
    if incomplete:
        raise ValueError(f"Incomplete or missing HF export for checkpoint steps: {sorted(incomplete)}")
    if expected_steps is not None:
        expected = sorted(int(s) for s in expected_steps)
        missing = sorted(set(expected) - set(found))
        if missing:
            raise ValueError(f"Missing expected checkpoint steps for NLL: {missing}")
    return dict(sorted(found.items()))


def load_model(path: str | Path, device: str, dtype: torch.dtype = torch.float32):
    from transformers import AutoModelForCausalLM

    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    return model.to(device).eval()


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


def corpus_fingerprint(items: list[dict]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update(f"{item['domain']}:{item['sample_id']}:{item['loss_start']}:".encode())
        h.update(",".join(map(str, item["input_ids"])).encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


def fit_temperature_nll(logits_list: list[torch.Tensor], targets_list: list[torch.Tensor]) -> tuple[float, float]:
    """Fit a single scalar temperature tau > 0 minimizing token-mean NLL across all items.

    Uses a simple coarse-to-fine grid/golden-section search over log(tau) in [-1.5, 2.0]
    (tau in [0.22, 7.39]), which is strictly convex in 1/tau and requires no autograd memory.
    """
    def eval_tau(tau: float) -> float:
        inv_tau = 1.0 / tau
        total_loss = 0.0
        total_tokens = 0
        for logits, targets in zip(logits_list, targets_list, strict=True):
            # logits: [T, V] FP32
            loss = F.cross_entropy(logits * inv_tau, targets, reduction="sum")
            total_loss += loss.item()
            total_tokens += targets.numel()
        return total_loss / max(total_tokens, 1)

    # Golden-section search on log(tau) in [-1.5, 2.0]
    lo, hi = -1.5, 2.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = eval_tau(math.exp(c)), eval_tau(math.exp(d))
    for _ in range(18):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = eval_tau(math.exp(c))
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = eval_tau(math.exp(d))
    best_log_tau = 0.5 * (lo + hi)
    best_tau = math.exp(best_log_tau)
    return best_tau, eval_tau(best_tau)


@torch.inference_mode()
def score_model(model, items: list[dict], device: str, batch_size: int = 16, calibrate: bool = True) -> dict:
    """Compute per-domain and macro-averaged NLL (raw + temperature-calibrated) and entropy in ONE pass."""
    by_domain: dict[str, list[dict]] = {}
    domains = sorted({it["domain"] for it in items})
    tau_grid = [0.6, 0.75, 0.85, 0.92, 1.0, 1.08, 1.18, 1.3, 1.5, 1.8, 2.2, 3.0]
    tau_sums = {t: 0.0 for t in tau_grid}
    tau_dom_sums = {t: {d: 0.0 for d in domains} for t in tau_grid}
    tau_dom_toks = {d: 0 for d in domains}
    sub_total_toks = 0

    order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))
    per_item = [None] * len(items)

    pad_id = getattr(model.config, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(model.config, "eos_token_id", 0)
    if isinstance(pad_id, list):
        pad_id = pad_id[0]

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [items[i]["input_ids"] for i in idxs]
        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for row_i, s in enumerate(seqs):
            input_ids[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[row_i, : len(s)] = 1

        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits.float()

        for row_i, orig_idx in enumerate(idxs):
            item = items[orig_idx]
            seq_len = len(item["input_ids"])
            ls = item["loss_start"]
            pred_logits = logits[row_i, ls - 1 : seq_len - 1]  # [T, V]
            targets = input_ids[row_i, ls:seq_len]  # [T]
            log_probs = F.log_softmax(pred_logits, dim=-1)
            token_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            probs = log_probs.exp()
            token_ent = -(probs * log_probs).sum(-1)
            n_tok = targets.numel()
            per_item[orig_idx] = {
                "domain": item["domain"],
                "num_tokens": n_tok,
                "nll_mean": token_nll.double().mean().item(),
                "nll_sum": token_nll.double().sum().item(),
                "entropy_mean": token_ent.double().mean().item(),
            }
            if calibrate and (orig_idx % 4 == 0):
                dom = item["domain"]
                tau_dom_toks[dom] += n_tok
                sub_total_toks += n_tok
                for t in tau_grid:
                    if t == 1.0:
                        loss_val = per_item[orig_idx]["nll_sum"]
                    else:
                        loss_val = F.cross_entropy(pred_logits / t, targets, reduction="sum").item()
                    tau_sums[t] += loss_val
                    tau_dom_sums[t][dom] += loss_val

    for rec in per_item:
        by_domain.setdefault(rec["domain"], []).append(rec)

    domain_summary = {}
    for dom, recs in sorted(by_domain.items()):
        total_tok = sum(r["num_tokens"] for r in recs)
        domain_summary[dom] = {
            "num_docs": len(recs),
            "num_tokens": total_tok,
            "nll_doc_mean": math.fsum(r["nll_mean"] for r in recs) / len(recs),
            "nll_token_mean": math.fsum(r["nll_sum"] for r in recs) / total_tok,
            "entropy_doc_mean": math.fsum(r["entropy_mean"] for r in recs) / len(recs),
        }

    macro_nll_doc = math.fsum(domain_summary[d]["nll_doc_mean"] for d in domains) / len(domains)
    macro_nll_tok = math.fsum(domain_summary[d]["nll_token_mean"] for d in domains) / len(domains)
    macro_ent = math.fsum(domain_summary[d]["entropy_doc_mean"] for d in domains) / len(domains)

    cal_result = {}
    if calibrate and sub_total_toks > 0:
        best_tau = min(tau_grid, key=lambda t: tau_sums[t])
        best_macro_tok = math.fsum(tau_dom_sums[best_tau][d] / max(tau_dom_toks[d], 1) for d in domains) / len(domains)
        uncal_macro_tok = math.fsum(tau_dom_sums[1.0][d] / max(tau_dom_toks[d], 1) for d in domains) / len(domains)
        cal_result = {
            "best_tau": best_tau,
            "calibrated_nll_macro_token_mean": best_macro_tok,
            "sharpening_gap": uncal_macro_tok - best_macro_tok,
            "tau_grid_nll": {str(t): tau_sums[t] / max(sub_total_toks, 1) for t in tau_grid},
        }

    return {
        "nll_macro_doc_mean": macro_nll_doc,
        "nll_macro_token_mean": macro_nll_tok,
        "entropy_macro_doc_mean": macro_ent,
        "by_domain": domain_summary,
        "calibration": cal_result,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="HF directory or repo of the initial model")
    parser.add_argument("--checkpoints", required=True, help="Directory holding global_step_<N>/actor/huggingface")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--corpus-cache", type=Path, default=None, help="Optional JSON file to load/save the tokenized corpus")
    parser.add_argument("--docs-per-domain", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expected-steps", default="")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    expected_steps = [int(s) for s in args.expected_steps.split(",") if s.strip()] if args.expected_steps else None
    checkpoints = checkpoint_dirs(args.checkpoints, expected_steps=expected_steps)
    if not checkpoints:
        raise SystemExit(f"No exported HF checkpoint under {args.checkpoints}")

    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(args.reference)

    if args.corpus_cache and args.corpus_cache.is_file():
        items = json.loads(args.corpus_cache.read_text())
    else:
        items = build_corpus(tokenizer, max_tokens=args.max_tokens, docs_per_domain=args.docs_per_domain)
        if args.corpus_cache:
            args.corpus_cache.parent.mkdir(parents=True, exist_ok=True)
            args.corpus_cache.write_text(json.dumps(items))

    fp = corpus_fingerprint(items)
    reference = load_model(args.reference, args.device)
    ref_scores = score_model(reference, items, args.device, batch_size=args.batch_size)
    del reference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = {
        "metric": "Multi-domain general corpus NLL (FP32) and delta-NLL relative to reference",
        "dtype": "float32",
        "corpus_fingerprint": fp,
        "docs_per_domain": args.docs_per_domain,
        "max_tokens": args.max_tokens,
        "num_docs": len(items),
        "reference": ref_scores,
        "steps": {},
    }

    for step, path in checkpoints.items():
        policy = load_model(path, args.device)
        scores = score_model(policy, items, args.device, batch_size=args.batch_size)
        scores["delta_nll_macro_doc_mean"] = scores["nll_macro_doc_mean"] - ref_scores["nll_macro_doc_mean"]
        scores["delta_nll_macro_token_mean"] = scores["nll_macro_token_mean"] - ref_scores["nll_macro_token_mean"]
        scores["delta_calibrated_nll_macro_token_mean"] = (
            scores["calibration"]["calibrated_nll_macro_token_mean"]
            - ref_scores["calibration"]["calibrated_nll_macro_token_mean"]
        )
        for dom in scores["by_domain"]:
            scores["by_domain"][dom]["delta_nll_doc_mean"] = (
                scores["by_domain"][dom]["nll_doc_mean"] - ref_scores["by_domain"][dom]["nll_doc_mean"]
            )
            scores["by_domain"][dom]["delta_nll_token_mean"] = (
                scores["by_domain"][dom]["nll_token_mean"] - ref_scores["by_domain"][dom]["nll_token_mean"]
            )
        result["steps"][str(step)] = scores
        del policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"OOD_NLL step={step} nll={scores['nll_macro_doc_mean']:.6f} "
            f"delta_nll={scores['delta_nll_macro_doc_mean']:+.6f} "
            f"delta_cal={scores['delta_calibrated_nll_macro_token_mean']:+.6f} "
            f"tau={scores['calibration']['best_tau']}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
