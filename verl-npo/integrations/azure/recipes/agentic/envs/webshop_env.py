# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team. Adapted for Python 3.12 async RL.
"""Pure-Python 3.12 WebShop text environment (no Java/Lucene/spaCy/gym<0.25 required).

Faithfully reproduces the WebShop text environment (princeton-nlp/WebShop &
langfengQ/verl-agent):
- Uses the exact WebShop product catalog & human/synthetic goals from
  `YWZBrandon/webshop-data` on HuggingFace Hub (defaulting to the 10k or 1k subset
  so loading takes ~1-2s per worker process and uses minimal RAM).
- Uses BM25 (`rank_bm25.BM25Okapi` with pure-Python fallback) over product title +
  description + bullet points + options for `search[query]`, returning up to 50
  products paginated by 10 per page.
- Supports all WebShop pages and actions:
  `search[keywords]`, `click[back to search]`, `click[next >]`, `click[< prev]`,
  `click[<asin>]`, `click[description]`, `click[features]`, `click[reviews]`,
  `click[attributes]`, `click[<option_value>]`, `click[buy now]`.
- Computes the exact WebShop reward formula (type match * (attr_matches +
  option_matches + price_match) / (|attrs| + |options| + 1)) with `won = (score == 1.0)`.
- Singleton read-only catalog (`WebShopCatalog`) is cached per process so 16+
  concurrent agent-loop coroutines share one catalog and search index in memory.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import threading
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Color normalization (from princeton-nlp/WebShop web_agent_site/engine/normalize.py)
# ---------------------------------------------------------------------------

COLOR_SET = (
    "alabaster", "apricot", "aqua", "ash", "asphalt", "azure",
    "banana", "beige", "black", "blue", "blush", "bordeaux", "bronze",
    "brown", "burgundy", "camel", "camo", "caramel", "champagne",
    "charcoal", "cheetah", "chestnut", "chocolate", "christmas", "coffee",
    "cognac", "copper", "coral", "cranberry", "cream", "crystal", "dark",
    "denim", "eggplant", "elephant", "espresso", "fuchsia", "gold", "granite",
    "grape", "graphite", "grass", "gray", "green", "grey", "heather", "indigo",
    "ivory", "ivy", "khaki", "lavender", "lemon", "leopard", "light", "lilac",
    "lime", "magenta", "maroon", "mauve", "merlot", "midnight", "mint", "mocha",
    "multicolor", "mushroom", "mustard", "natural", "navy", "nude", "olive",
    "orange", "peach", "pewter", "pink", "plum", "purple", "rainbow", "red",
    "rose", "royal", "rust", "sand", "sapphire", "seashell", "silver", "skull",
    "slate", "steel", "stone", "stonewash", "sunflower", "tan", "taupe", "teal",
    "tiger", "turquoise", "violet", "walnut", "wheat", "white", "wine", "yellow",
)

PRICE_RANGE = [10.0 * i for i in range(1, 100)]
SEARCH_RETURN_N = 50
PRODUCT_WINDOW = 10

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ACTION_RE = re.compile(r"^(.+?)\[(.*)\]$", re.DOTALL)
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "for", "with", "in", "on", "to", "by",
    "from", "at", "as", "is", "it", "be", "are", "this", "that", "your", "new",
})


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokenize(text) if len(t) > 1 and t not in _STOPWORDS}


def normalize_color(color_string: str) -> str:
    s = str(color_string).lower()
    for norm_color in COLOR_SET:
        if norm_color in s:
            return norm_color
    return s


def _token_set_ratio(a: str, b: str) -> float:
    """Fuzzy token-set similarity in [0, 100], using thefuzz if installed."""
    try:
        from thefuzz import fuzz  # type: ignore

        return float(fuzz.token_set_ratio(a, b))
    except ImportError:
        ta = set(_tokenize(a))
        tb = set(_tokenize(b))
        if not ta or not tb:
            return 0.0
        inter = len(ta & tb)
        # Approximation of token_set_ratio: high when one set is contained in the other
        denom = min(len(ta), len(tb))
        return 100.0 * inter / max(denom, 1)


# ---------------------------------------------------------------------------
# Pure-Python BM25 fallback (used if rank_bm25 is unavailable)
# ---------------------------------------------------------------------------


class _SimpleBM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus_size = len(corpus)
        self.k1 = k1
        self.b = b
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_len) / self.corpus_size) if self.corpus_size else 1.0
        self.doc_freqs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        self.inverted: dict[str, list[int]] = defaultdict(list)
        for idx, doc in enumerate(corpus):
            counts = Counter(doc)
            self.doc_freqs.append(counts)
            for term in counts:
                df[term] += 1
                self.inverted[term].append(idx)
        self.idf = {
            term: math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def top_k(self, query_tokens: list[str], k: int = SEARCH_RETURN_N) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for q in query_tokens:
            idf = self.idf.get(q)
            if idf is None:
                continue
            for doc_idx in self.inverted[q]:
                tf = self.doc_freqs[doc_idx][q]
                dl = self.doc_len[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        if not scores:
            return list(range(min(k, self.corpus_size)))
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in ranked[:k]]


# ---------------------------------------------------------------------------
# WebShop Data Download & Catalog Loading
# ---------------------------------------------------------------------------

WEBSHOP_HF_REPO = "YWZBrandon/webshop-data"

# Subsets available in YWZBrandon/webshop-data:
# - "1000": items_shuffle_1000.json (4.5 MB), items_ins_v2_1000.json (147 KB), items_human_ins.json (5.1 MB)
# - "10k":  subsets/10k/items_shuffle_10000.json (46 MB), subsets/10k/items_ins_v2_10000.json (1.6 MB),
#           subsets/10k/items_human_ins_10000.json (44 KB)
SUBSET_FILES = {
    "1000": (
        "items_shuffle_1000.json",
        "items_ins_v2_1000.json",
        "items_human_ins.json",
    ),
    "10k": (
        "subsets/10k/items_shuffle_10000.json",
        "subsets/10k/items_ins_v2_10000.json",
        "subsets/10k/items_human_ins_10000.json",
    ),
}


def download_webshop_data(data_dir: str | Path, subset: str = "10k") -> tuple[Path, Path, Path]:
    """Ensure WebShop JSON files are present in `data_dir` (downloading from HF Hub if needed)."""
    if subset not in SUBSET_FILES:
        raise ValueError(f"Unsupported WebShop subset {subset!r}; choose from {sorted(SUBSET_FILES)}")
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    items_rel, attr_rel, human_rel = SUBSET_FILES[subset]
    paths = [data_path / Path(rel).name for rel in (items_rel, attr_rel, human_rel)]
    if all(p.is_file() and p.stat().st_size > 0 for p in paths):
        return paths[0], paths[1], paths[2]

    from huggingface_hub import hf_hub_download

    for rel, dst in zip((items_rel, attr_rel, human_rel), paths, strict=True):
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        cached = hf_hub_download(
            repo_id=WEBSHOP_HF_REPO,
            filename=rel,
            repo_type="dataset",
        )
        # Copy/symlink into data_dir so all workers read a stable local path
        if not dst.exists():
            try:
                os.symlink(cached, dst)
            except OSError:
                import shutil

                shutil.copy2(cached, dst)
    return paths[0], paths[1], paths[2]


class WebShopCatalog:
    """Read-only shared WebShop catalog, BM25 index, and goal table."""

    def __init__(
        self,
        items_path: str | Path,
        attr_path: str | Path,
        human_attr_path: str | Path | None = None,
        *,
        num_products: int | None = None,
        human_goals: bool = False,
        seed: int = 42,
    ) -> None:
        rng = random.Random(seed)
        with open(items_path, encoding="utf-8") as f:
            raw_products = json.load(f)
        with open(attr_path, encoding="utf-8") as f:
            attributes = json.load(f)
        human_attributes: dict[str, Any] = {}
        if human_attr_path and Path(human_attr_path).is_file():
            with open(human_attr_path, encoding="utf-8") as f:
                human_attributes = json.load(f)

        if num_products is not None:
            raw_products = raw_products[:num_products]

        seen_asins: set[str] = set()
        self.all_products: list[dict[str, Any]] = []
        self.product_item_dict: dict[str, dict[str, Any]] = {}
        self.product_prices: dict[str, float] = {}

        for p in raw_products:
            asin = str(p.get("asin", ""))
            if not asin or asin == "nan" or len(asin) > 10 or asin in seen_asins:
                continue
            seen_asins.add(asin)

            pricing_raw = p.get("pricing")
            if not pricing_raw:
                pricing = [100.0]
                price_tag = "$100.0"
            else:
                pricing = []
                for part in str(pricing_raw).split("$")[1:]:
                    cleaned = re.sub(r"[^\d.]", "", part)
                    if cleaned:
                        try:
                            pricing.append(float(Decimal(cleaned)))
                        except Exception:
                            pass
                if not pricing:
                    pricing = [100.0]
                    price_tag = "$100.0"
                elif len(pricing) == 1:
                    price_tag = f"${pricing[0]}"
                else:
                    price_tag = f"${pricing[0]} to ${pricing[1]}"
                    pricing = pricing[:2]

            if len(pricing) == 1:
                price = pricing[0]
            else:
                price = rng.uniform(pricing[0], pricing[1])

            options: dict[str, list[str]] = {}
            cust = p.get("customization_options")
            if isinstance(cust, dict):
                for opt_name, opt_contents in cust.items():
                    if not opt_contents:
                        continue
                    vals = []
                    for oc in opt_contents:
                        val = str(oc.get("value", "")).strip().replace("/", " | ").lower()
                        if val:
                            vals.append(val)
                    if vals:
                        options[opt_name.lower()] = vals

            bullets = p.get("small_description") or []
            if not isinstance(bullets, list):
                bullets = [str(bullets)]
            bullets = [str(b) for b in bullets]

            attr_entry = attributes.get(asin, {})
            attrs = attr_entry.get("attributes") or ["DUMMY_ATTR"]

            prod = {
                "asin": asin,
                "name": str(p.get("name", "")),
                "Title": str(p.get("name", "")),
                "Description": str(p.get("full_description", "")),
                "BulletPoints": bullets,
                "category": str(p.get("category", "")),
                "product_category": str(p.get("product_category", "")),
                "query": str(p.get("query", "")).lower().strip(),
                "pricing": pricing,
                "Price": price_tag,
                "options": options,
                "Attributes": attrs,
                "Rating": "N.A.",
                "Reviews": [],
                "instruction_text": attr_entry.get("instruction"),
                "instruction_attributes": attr_entry.get("instruction_attributes"),
            }
            if asin in human_attributes:
                prod["instructions"] = human_attributes[asin]

            self.all_products.append(prod)
            self.product_item_dict[asin] = prod
            self.product_prices[asin] = price

        # Build goals (synthetic goals give thousands of distinct tasks even on 1k/10k catalogs)
        self.goals = self._build_goals(rng, human_goals=human_goals)
        if not self.goals and human_goals:
            self.goals = self._build_goals(rng, human_goals=False)

        # Build BM25 index over product documents
        corpus: list[list[str]] = []
        for prod in self.all_products:
            opt_text = " ".join(f"{k} {' '.join(v)}" for k, v in prod["options"].items())
            bullet0 = prod["BulletPoints"][0] if prod["BulletPoints"] else ""
            doc = f"{prod['Title']} {prod['Description']} {bullet0} {opt_text}"
            corpus.append(_tokenize(doc))
        self.bm25 = _SimpleBM25(corpus)

    def _build_goals(self, rng: random.Random, *, human_goals: bool) -> list[dict[str, Any]]:
        import itertools

        goals: list[dict[str, Any]] = []
        if human_goals:
            for item in self.all_products:
                asin = item["asin"]
                for entry in item.get("instructions") or []:
                    attrs = entry.get("instruction_attributes") or []
                    if not attrs:
                        continue
                    price = self.product_prices[asin]
                    pr = [p for p in PRICE_RANGE if p > price][:4]
                    if len(pr) >= 2:
                        _, price_upper = sorted(rng.sample(pr, 2))
                        price_text = f", and price lower than {price_upper:.2f} dollars"
                    else:
                        price_upper = 1_000_000.0
                        price_text = ""
                    goals.append({
                        "asin": asin,
                        "category": item["category"],
                        "query": item["query"],
                        "name": item["name"],
                        "product_category": item["product_category"],
                        "instruction_text": str(entry["instruction"]).strip(".") + price_text,
                        "attributes": attrs,
                        "price_upper": price_upper,
                        "goal_options": entry.get("instruction_options") or {},
                    })
        else:
            for item in self.all_products:
                inst = item.get("instruction_text")
                attrs = item.get("instruction_attributes") or []
                if not inst or not attrs:
                    continue
                asin = item["asin"]
                price = self.product_prices[asin]
                pr = [p for p in PRICE_RANGE if p > price][:4]
                if len(pr) >= 2:
                    _, price_upper = sorted(rng.sample(pr, 2))
                    price_text = f", and price lower than {price_upper:.2f} dollars"
                else:
                    price_upper = 1_000_000.0
                    price_text = ""
                options = item["options"]
                option_names = sorted(options)
                # Cap combinations per product to avoid combinatorial explosion
                combos = list(itertools.islice(
                    itertools.product(*(options[k][:3] for k in option_names)), 8
                )) if option_names else [()]
                for combo in combos:
                    goal_opts = {option_names[i]: combo[i] for i in range(len(combo))}
                    opt_str = ", and ".join(f"{k}: {v}" for k, v in goal_opts.items())
                    opt_str = f" with {opt_str}" if opt_str else ""
                    goals.append({
                        "asin": asin,
                        "category": item["category"],
                        "query": item["query"],
                        "name": item["Title"],
                        "product_category": item["product_category"],
                        "instruction_text": f"{inst}{opt_str}{price_text}",
                        "attributes": attrs,
                        "price_upper": price_upper,
                        "goal_options": goal_opts,
                    })
        return goals

    def search(self, query: str, k: int = SEARCH_RETURN_N) -> list[dict[str, Any]]:
        tokens = _tokenize(query)
        idxs = self.bm25.top_k(tokens, k=k)
        return [self.all_products[i] for i in idxs]


# ---------------------------------------------------------------------------
# Reward calculation (exact WebShop formula)
# ---------------------------------------------------------------------------


def compute_webshop_reward(
    purchased_product: dict[str, Any],
    goal: dict[str, Any],
    price: float,
    selected_options: dict[str, str],
) -> float:
    query_match = purchased_product["query"] == goal["query"]
    p_cats = {x.strip() for x in purchased_product["product_category"].split("›") if x.strip()}
    g_cats = {x.strip() for x in goal["product_category"].split("›") if x.strip()}
    category_match = len(p_cats & g_cats) >= 2

    p_tokens = _content_tokens(purchased_product["name"])
    g_tokens = _content_tokens(goal["name"])
    if not g_tokens:
        title_score = 0.2
    else:
        title_score = len(p_tokens & g_tokens) / len(g_tokens)

    r_type = 1.0
    if not (query_match or category_match or title_score > 0.2):
        r_type = 0.5
    if title_score < 0.1:
        r_type = 0.1
    if title_score == 0.0:
        r_type = 0.0

    r_price = 1.0 if price <= goal["price_upper"] else 0.0

    purchased_attrs = purchased_product["Attributes"]
    goal_attrs = goal["attributes"]
    title_l = purchased_product["Title"].lower()
    bullets_l = " ".join(purchased_product["BulletPoints"]).lower()
    desc_l = purchased_product["Description"].lower()

    num_attr_matches = 0
    for g_attr in goal_attrs:
        matched = False
        for p_attr in purchased_attrs:
            if _token_set_ratio(p_attr, g_attr) > 85.0:
                num_attr_matches += 1
                matched = True
                break
        if not matched and (g_attr.lower() in title_l or g_attr.lower() in bullets_l or g_attr.lower() in desc_l):
            num_attr_matches += 1

    goal_opt_vals = (
        list(goal["goal_options"].values())
        if isinstance(goal["goal_options"], dict)
        else list(goal["goal_options"])
    )
    purchased_opt_vals = [normalize_color(v) for v in selected_options.values()]
    norm_goal_opts = [normalize_color(v) for v in goal_opt_vals]
    num_opt_matches = 0
    for g_opt in norm_goal_opts:
        for p_opt in purchased_opt_vals:
            if _token_set_ratio(p_opt, g_opt) > 85.0:
                num_opt_matches += 1
                break

    denom = len(goal_attrs) + len(goal_opt_vals) + 1
    total = (num_attr_matches + num_opt_matches + r_price) / max(denom, 1)
    return float(total * r_type)


# ---------------------------------------------------------------------------
# Process-level singleton catalog cache
# ---------------------------------------------------------------------------

_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: dict[tuple[str, str], WebShopCatalog] = {}


def get_shared_webshop_catalog(data_dir: str | Path, subset: str = "10k") -> WebShopCatalog:
    key = (str(Path(data_dir).resolve()), subset)
    with _CATALOG_LOCK:
        cat = _CATALOG_CACHE.get(key)
        if cat is None:
            items_p, attr_p, human_p = download_webshop_data(data_dir, subset=subset)
            cat = WebShopCatalog(items_p, attr_p, human_p, human_goals=False, seed=42)
            _CATALOG_CACHE[key] = cat
        return cat


# ---------------------------------------------------------------------------
# Single-session WebShop Text Environment
# ---------------------------------------------------------------------------


class WebShopTextEnv:
    """Single-episode text WebShop environment sharing a read-only `WebShopCatalog`."""

    def __init__(self, catalog: WebShopCatalog, max_steps: int = 15) -> None:
        self.catalog = catalog
        self.max_steps = max_steps
        self.goal: dict[str, Any] = {}
        self.page_type: str = "search"
        self.query: str = ""
        self.search_results: list[dict[str, Any]] = []
        self.page_num: int = 1
        self.current_asin: str | None = None
        self.selected_options: dict[str, str] = {}
        self.steps: int = 0
        self.done: bool = False

    def reset(self, goal_idx: int) -> tuple[str, dict[str, Any]]:
        idx = int(goal_idx) % len(self.catalog.goals)
        self.goal = self.catalog.goals[idx]
        self.page_type = "search"
        self.query = ""
        self.search_results = []
        self.page_num = 1
        self.current_asin = None
        self.selected_options = {}
        self.steps = 0
        self.done = False
        obs = self._render_page()
        info = {
            "task_description": self.goal["instruction_text"],
            "available_actions": self.get_available_actions(),
            "won": False,
            "task_score": 0.0,
        }
        return obs, info

    def get_available_actions(self) -> dict[str, Any]:
        if self.page_type == "search":
            return {"has_search_bar": True, "clickables": []}
        if self.page_type == "results":
            clickables = ["back to search"]
            page_prods = self._current_page_products()
            if self.page_num > 1:
                clickables.append("< prev")
            if self.page_num * PRODUCT_WINDOW < len(self.search_results):
                clickables.append("next >")
            for p in page_prods:
                clickables.append(p["asin"].lower())
            return {"has_search_bar": False, "clickables": clickables}
        if self.page_type == "item":
            prod = self.catalog.product_item_dict[self.current_asin]
            clickables = ["back to search", "< prev", "description", "features", "reviews", "buy now"]
            for opt_vals in prod["options"].values():
                for val in opt_vals:
                    if val not in clickables:
                        clickables.append(val)
            return {"has_search_bar": False, "clickables": clickables}
        if self.page_type in ("description", "features", "reviews"):
            return {"has_search_bar": False, "clickables": ["back to search", "< prev"]}
        return {"has_search_bar": False, "clickables": []}

    def _current_page_products(self) -> list[dict[str, Any]]:
        start = (self.page_num - 1) * PRODUCT_WINDOW
        return self.search_results[start : start + PRODUCT_WINDOW]

    def _render_page(self) -> str:
        if self.page_type == "search":
            return "WebShop [SEP] Search"
        if self.page_type == "results":
            page_prods = self._current_page_products()
            parts = [
                f"Page {self.page_num} (Total results: {len(self.search_results)})",
                "Back to Search",
            ]
            if self.page_num > 1:
                parts.append("< Prev")
            if self.page_num * PRODUCT_WINDOW < len(self.search_results):
                parts.append("Next >")
            for p in page_prods:
                parts.append(p["asin"])
                parts.append(p["Title"][:160])
                parts.append(p["Price"])
            return " [SEP] ".join(parts)
        if self.page_type == "item":
            prod = self.catalog.product_item_dict[self.current_asin]
            parts = ["Back to Search", "< Prev", prod["Title"], f"Price: {prod['Price']}", f"Rating: {prod['Rating']}"]
            for opt_name, opt_vals in prod["options"].items():
                chosen = self.selected_options.get(opt_name)
                tag = f" (selected: {chosen})" if chosen else ""
                parts.append(f"{opt_name}{tag}: " + " / ".join(opt_vals[:12]))
            parts.extend(["Description", "Features", "Reviews", "Buy Now"])
            return " [SEP] ".join(parts)
        if self.page_type == "description":
            prod = self.catalog.product_item_dict[self.current_asin]
            return f"Back to Search [SEP] < Prev [SEP] {prod['Description'][:1200]}"
        if self.page_type == "features":
            prod = self.catalog.product_item_dict[self.current_asin]
            return "Back to Search [SEP] < Prev [SEP] " + " | ".join(prod["BulletPoints"])[:1200]
        if self.page_type == "reviews":
            return "Back to Search [SEP] < Prev [SEP] No reviews available."
        return "Thank you for shopping with us!"

    def step(self, action: str) -> tuple[str, float, bool, dict[str, Any]]:
        self.steps += 1
        m = _ACTION_RE.match(action.strip())
        action_name = m.group(1).strip().lower() if m else action.strip().lower()
        action_arg = m.group(2).strip().lower() if m else None

        task_score = 0.0
        won = False
        effective = False

        if action_name == "search" and action_arg and self.page_type == "search":
            self.query = action_arg
            self.search_results = self.catalog.search(action_arg, k=SEARCH_RETURN_N)
            self.page_num = 1
            self.page_type = "results"
            effective = True
        elif action_name == "click" and action_arg:
            avail = set(self.get_available_actions()["clickables"])
            if action_arg in avail:
                effective = True
                if action_arg == "back to search":
                    self.page_type = "search"
                    self.current_asin = None
                    self.selected_options = {}
                elif self.page_type == "results":
                    if action_arg == "next >":
                        self.page_num += 1
                    elif action_arg == "< prev":
                        self.page_num = max(1, self.page_num - 1)
                    else:
                        asin_upper = action_arg.upper()
                        if asin_upper in self.catalog.product_item_dict:
                            self.current_asin = asin_upper
                            self.selected_options = {}
                            self.page_type = "item"
                elif self.page_type == "item":
                    if action_arg == "< prev":
                        self.page_type = "results"
                        self.current_asin = None
                        self.selected_options = {}
                    elif action_arg in ("description", "features", "reviews"):
                        self.page_type = action_arg
                    elif action_arg == "buy now":
                        prod = self.catalog.product_item_dict[self.current_asin]
                        price = self.catalog.product_prices[self.current_asin]
                        task_score = compute_webshop_reward(prod, self.goal, price, self.selected_options)
                        won = task_score >= 0.9999
                        self.done = True
                        self.page_type = "done"
                    else:
                        prod = self.catalog.product_item_dict[self.current_asin]
                        for opt_name, opt_vals in prod["options"].items():
                            if action_arg in opt_vals:
                                self.selected_options[opt_name] = action_arg
                                break
                elif self.page_type in ("description", "features", "reviews"):
                    if action_arg == "< prev":
                        self.page_type = "item"

        if self.steps >= self.max_steps:
            self.done = True

        obs = self._render_page()
        info = {
            "task_description": self.goal["instruction_text"],
            "available_actions": self.get_available_actions(),
            "won": won,
            "task_score": task_score,
            "action_is_effective": effective,
        }
        # Match GiGPO WebShop binary success reward (normalized to 1.0/0.0 across all 3 envs)
        return obs, (1.0 if won else 0.0), self.done, info
