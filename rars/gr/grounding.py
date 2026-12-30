"""Fast sparse prefix compatibility, self-distillation cache building, and deep grounding."""

from __future__ import annotations

import math
import pickle
import random
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .backbone import exact_chunked_ce, fork_past_key_values, sharded_contrastive_loss
from .compatibility import (
    CJK_RUN_PATTERN,
    COLOR_ALIASES,
    NEGATION_STOP,
    NEGATORS,
    NUMBER_PATTERN,
    LexicalCatalog,
    QueryConstraints,
    _cjk_ngrams,
    _contains_lexeme,
    canonical_measurements,
    normalize_text,
    tokenize,
)
from .data import PROMPT, Catalog, _tokenize_catalog_str, synthesize_catalog_text
from .prefix import build_prefix_assignments

_STOP_EN = frozenset(
    {
        "for",
        "with",
        "and",
        "the",
        "of",
        "in",
        "to",
        "a",
        "an",
        "on",
        "by",
        "from",
        "set",
        "pack",
        "new",
        "pcs",
        "pc",
        "count",
        "ct",
        "piece",
        "pieces",
        "item",
    }
)
_EXTRA_STOP_EN = _STOP_EN | frozenset(
    {
        "use",
        "using",
        "great",
        "best",
        "perfect",
        "quality",
        "premium",
        "pro",
        "plus",
        "ultra",
        "super",
        "max",
        "deluxe",
        "upgraded",
        "latest",
        "version",
        "compatible",
        "replacement",
        "fits",
        "fit",
        "style",
        "design",
        "color",
        "model",
        "series",
        "type",
        "size",
        "gift",
        "gifts",
        "home",
        "indoor",
        "outdoor",
        "accessories",
        "accessory",
        "supply",
        "supplies",
        "kit",
    }
)
_STOP_ES = frozenset(
    {
        "para",
        "con",
        "de",
        "la",
        "el",
        "en",
        "y",
        "del",
        "los",
        "las",
        "un",
        "una",
        "por",
        "al",
        "o",
        "u",
        "unidades",
        "unidad",
        "uds",
        "pcs",
    }
)
_PUNCT_SEP_RE = re.compile(r"[,;/|()\[\]{}\"'!?~`•·★☆【】（）「」『』]+")
_MEAS_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:in|inch|ft|mm|cm|m|ml|oz|fl|lb|lbs|gb|tb|mb|w|v|mah|hz|kg|g|l|pcs|pack|pk|x|cm2|mm2|ah|db|k|ghz|mhz|años|ano|meses)$"
)
_SKU_RE = re.compile(r"^(?=.*[a-z])(?=.*\d)[a-z0-9_-]{6,}$")
_ES_ACCENT = str.maketrans("áéíóúü", "aeiouu")
_GENERIC_ATTRS = frozenset(
    {
        "generic",
        "unbranded",
        "unknown",
        "multicolor",
        "multi",
        "assorted",
        "other",
        "none",
        "n/a",
        "sin marca",
    }
)


class FastQueryCompiler:
    """Fast O(|query|) exact compiler equivalent to LexicalCatalog.compile()."""

    def __init__(self, lex: LexicalCatalog):
        self.lex = lex
        self.unicode_nfkc = lex.unicode_nfkc
        self.enable_measurements = lex.enable_measurements
        self.enable_negation = lex.enable_negation
        self.max_lexical_features = lex.max_lexical_features
        self.lexical_idf = lex.lexical_idf

        self.color_aliases: list[tuple[str, tuple[str, ...]]] = []
        for canonical, aliases in COLOR_ALIASES.items():
            norm_aliases = tuple(
                normalize_text(a, unicode_nfkc=self.unicode_nfkc) for a in aliases
            )
            self.color_aliases.append((canonical, norm_aliases))

        self.ascii_brand_rank: dict[str, int] = {}
        self.max_ascii_words = 1
        self.nonascii_2gram: dict[str, list[tuple[int, str]]] = defaultdict(list)
        self.nonascii_short: list[tuple[int, str]] = []
        for rank_i, brand in enumerate(lex.brands):
            if any(ord(ch) > 127 for ch in brand):
                if len(brand) >= 2:
                    self.nonascii_2gram[brand[:2]].append((rank_i, brand))
                else:
                    self.nonascii_short.append((rank_i, brand))
            else:
                self.ascii_brand_rank[brand] = rank_i
                n_w = brand.count(" ") + 1
                if n_w > self.max_ascii_words:
                    self.max_ascii_words = n_w
        self.max_ascii_words = min(self.max_ascii_words, 6)

    def compile(self, query: str) -> QueryConstraints:
        normalized = normalize_text(query, unicode_nfkc=self.unicode_nfkc)
        tokens = tokenize(query, unicode_nfkc=self.unicode_nfkc)
        has_nonascii = any(ord(ch) > 127 for ch in normalized)

        colors = tuple(
            sorted(
                canonical
                for canonical, aliases in self.color_aliases
                if any(_contains_lexeme(normalized, alias) for alias in aliases)
            )
        )
        numbers = tuple(sorted(set(NUMBER_PATTERN.findall(normalized))))
        measurements = (
            canonical_measurements(query, unicode_nfkc=self.unicode_nfkc)
            if self.enable_measurements
            else ()
        )
        excluded = []
        if self.enable_negation:
            for index, token in enumerate(tokens[:-1]):
                if token not in NEGATORS:
                    continue
                candidate = tokens[index + 1]
                if candidate not in NEGATION_STOP and len(candidate) >= 2:
                    excluded.append(candidate)

        brand_hits: dict[str, int] = {}
        words = normalized.split(" ") if normalized else []
        n_w = len(words)
        max_w = min(n_w, self.max_ascii_words)
        ab_map = self.ascii_brand_rank
        for i in range(n_w):
            cur = words[i]
            r = ab_map.get(cur)
            if r is not None:
                brand_hits[cur] = r
            for span in range(2, max_w + 1):
                if i + span > n_w:
                    break
                cur = cur + " " + words[i + span - 1]
                r = ab_map.get(cur)
                if r is not None:
                    brand_hits[cur] = r
        if has_nonascii:
            na2 = self.nonascii_2gram
            for i in range(len(normalized) - 1):
                cands = na2.get(normalized[i : i + 2])
                if cands is not None:
                    for r, br in cands:
                        if br not in brand_hits and br in normalized:
                            brand_hits[br] = r
            for r, br in self.nonascii_short:
                if br not in brand_hits and br in normalized:
                    brand_hits[br] = r
        brands = (
            tuple(b for b, _ in sorted(brand_hits.items(), key=lambda kv: kv[1])[:2])
            if brand_hits
            else ()
        )

        lexical_candidates: set[str] = set()
        if self.max_lexical_features > 0:
            lexical_candidates.update(
                f"g:{gram}"
                for gram in _cjk_ngrams(normalized, unicode_nfkc=self.unicode_nfkc)
            )
            lexical_candidates.update(
                f"t:{token}"
                for token in tokens
                if len(token) >= 3
                and not token.isdigit()
                and not CJK_RUN_PATTERN.search(token)
            )
        lexical = tuple(
            sorted(
                (key for key in lexical_candidates if key in self.lexical_idf),
                key=lambda key: (-self.lexical_idf[key], key),
            )[: self.max_lexical_features]
        )
        return QueryConstraints(
            colors=colors,
            numbers=numbers,
            measurements=measurements,
            brands=brands,
            excluded=tuple(sorted(set(excluded))),
            lexical=lexical,
        )


class FastPrefixCompatibility:
    """Sparse thread-safe prefix compatibility scorer exact to LexicalCatalog."""

    def __init__(
        self,
        catalog: Catalog,
        *,
        max_lexical_features: int = 10,
        lexical_weight: float = 2.2,
        max_lexical_df_ratio: float = 0.04,
        unicode_nfkc: bool = True,
        enable_measurements: bool = True,
        enable_negation: bool = False,
    ):
        item_path = str(catalog.directory / f"{catalog.dataset}.item.json")
        self.lex = LexicalCatalog(
            item_path,
            max_lexical_features=int(max_lexical_features),
            lexical_weight=float(lexical_weight),
            max_lexical_df_ratio=float(max_lexical_df_ratio),
            unicode_nfkc=unicode_nfkc,
            enable_measurements=enable_measurements,
            enable_negation=enable_negation,
        )
        self.lexical_weight = float(lexical_weight)
        self.n_items = self.lex.item_count
        self.assignments = build_prefix_assignments(catalog.codes)
        self.n_rows = [len(a.key_to_row) for a in self.assignments]
        self.item_to_row = [a.item_to_row for a in self.assignments]
        self.key_to_row = [a.key_to_row for a in self.assignments]
        self.compiler = FastQueryCompiler(self.lex)
        self._tls = threading.local()

    def _get_buffers(self):
        bufs = getattr(self._tls, "bufs", None)
        if bufs is None:
            item_attr = np.zeros(self.n_items, dtype=np.float32)
            item_lex = np.zeros(self.n_items, dtype=np.float32)
            pref_bufs = [np.full(nr, -np.inf, dtype=np.float32) for nr in self.n_rows]
            bufs = (item_attr, item_lex, pref_bufs)
            self._tls.bufs = bufs
        return bufs

    def compile_queries(self, raw_queries: list[str], n_threads: int = 8):
        if n_threads <= 1 or len(raw_queries) < 64:
            return [self.compiler.compile(q) for q in raw_queries]
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            return list(ex.map(self.compiler.compile, raw_queries))

    def prefix_scores_from_constraints(
        self, constraints: QueryConstraints, lexical_weight: float | None = None
    ):
        """Return None or (base_val, d0_dense, (ur1, uv1), (ur2, uv2), (ur3, uv3))."""
        if constraints.count == 0:
            return None
        lw = self.lexical_weight if lexical_weight is None else float(lexical_weight)
        lex = self.lex

        if constraints.excluded:
            item_sc = lex.item_scores(constraints, lexical_weight=lw)
            base_val = float(item_sc.min())
            nz = np.flatnonzero(item_sc > base_val + 1e-7)
            _, _, pref_bufs = self._get_buffers()
            d0 = np.full(self.n_rows[0], base_val, dtype=np.float32)
            if nz.size > 0:
                np.maximum.at(d0, self.item_to_row[0][nz], item_sc[nz])
            sparse_out = [d0]
            for d in (1, 2, 3):
                if nz.size == 0:
                    sparse_out.append(
                        (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
                    )
                else:
                    r = self.item_to_row[d][nz]
                    pb = pref_bufs[d]
                    np.maximum.at(pb, r, item_sc[nz])
                    ur = np.unique(r)
                    uv = pb[ur].copy()
                    pb[ur] = -np.inf
                    sparse_out.append((ur, uv))
            return (base_val, sparse_out[0], sparse_out[1], sparse_out[2], sparse_out[3])

        item_attr, item_lex, pref_bufs = self._get_buffers()
        sc_cnt = constraints.structured_count
        base_val = 0.0
        attr_parts = []
        if sc_cnt > 0:
            n_020 = (
                len(constraints.colors)
                + len(constraints.numbers)
                + len(constraints.measurements)
            )
            n_025 = len(constraints.brands)
            base_val = float(-(0.20 * n_020 + 0.25 * n_025) / sc_cnt)
            for c in constraints.colors:
                rows = lex.color_to_items.get(c)
                if rows is not None and rows.size > 0:
                    item_attr[rows] += 1.20
                    attr_parts.append(rows)
            for num in constraints.numbers:
                rows = lex.number_to_items.get(num)
                if rows is not None and rows.size > 0:
                    item_attr[rows] += 1.20
                    attr_parts.append(rows)
            for meas in constraints.measurements:
                rows = lex.measurement_to_items.get(meas)
                if rows is not None and rows.size > 0:
                    item_attr[rows] += 1.20
                    attr_parts.append(rows)
            for br in constraints.brands:
                rows = lex.brand_to_items.get(br)
                if rows is not None and rows.size > 0:
                    item_attr[rows] += 1.25
                    attr_parts.append(rows)

        lex_parts = []
        denom = 0.0
        if constraints.lexical and lw != 0.0:
            for feat in constraints.lexical:
                rows = lex.lexical_to_items[feat]
                w = lex.lexical_idf[feat]
                item_lex[rows] += w
                denom += w
                if rows.size > 0:
                    lex_parts.append(rows)

        all_parts = attr_parts + lex_parts
        if not all_parts:
            d0 = np.full(self.n_rows[0], base_val, dtype=np.float32)
            empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
            return (base_val, d0, empty, empty, empty)

        nz = np.unique(
            all_parts[0] if len(all_parts) == 1 else np.concatenate(all_parts)
        )
        vals = np.full(nz.size, base_val, dtype=np.float32)
        if attr_parts:
            vals += item_attr[nz] / float(sc_cnt)
            item_attr[nz] = 0.0
        if lex_parts and denom > 0.0:
            vals += (lw / float(denom)) * item_lex[nz]
            item_lex[nz] = 0.0

        d0 = np.full(self.n_rows[0], base_val, dtype=np.float32)
        np.maximum.at(d0, self.item_to_row[0][nz], vals)

        sparse_out = [d0]
        for d in (1, 2, 3):
            r = self.item_to_row[d][nz]
            pb = pref_bufs[d]
            np.maximum.at(pb, r, vals)
            ur = np.unique(r)
            uv = pb[ur].copy()
            pb[ur] = -np.inf
            sparse_out.append((ur, uv))
        return (base_val, sparse_out[0], sparse_out[1], sparse_out[2], sparse_out[3])

    def prefix_scores_for_query(
        self, raw_query: str, lexical_weight: float | None = None
    ):
        return self.prefix_scores_from_constraints(
            self.compiler.compile(raw_query), lexical_weight=lexical_weight
        )


class FastTrieRowCache:
    """Cache (trie_id, depth, prefix) -> (child_codes, prefix_row_indices)."""

    def __init__(self, compat: FastPrefixCompatibility):
        self.key_to_row = compat.key_to_row
        self._cache: dict[tuple[int, int, tuple[int, ...]], tuple] = {}

    def get(self, trie, depth: int, pref: tuple[int, ...]):
        key = (id(trie), depth, pref)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        ch = trie.children(depth, pref)
        if not ch:
            res = (None, None)
        else:
            k2r = self.key_to_row[depth]
            ch_arr = np.asarray(ch, dtype=np.int64)
            rows_arr = np.asarray(
                [k2r.get(pref + (c,), -1) for c in ch], dtype=np.int64
            )
            res = (ch_arr, rows_arr)
        if len(self._cache) < 600000:
            self._cache[key] = res
        return res


def lookup_sparse_bias(psc_entry, depth: int, ra: np.ndarray) -> np.ndarray:
    """Look up sparse prefix compatibility values for row indices ``ra``."""
    base_val = psc_entry[0]
    if depth == 0:
        d0 = psc_entry[1]
        return np.where(ra >= 0, d0[np.maximum(ra, 0)], 0.0)
    ur, uv = psc_entry[depth + 1]
    out = np.where(ra >= 0, base_val, 0.0).astype(np.float32)
    if ur.size == 0:
        return out
    valid = ra >= 0
    if not valid.any():
        return out
    ra_v = ra[valid]
    idx = np.searchsorted(ur, ra_v)
    hit = idx < ur.size
    if hit.any():
        idx_c = np.minimum(idx, ur.size - 1)
        exact = hit & (ur[idx_c] == ra_v)
        if exact.any():
            v_indices = np.flatnonzero(valid)[exact]
            out[v_indices] = uv[idx_c[exact]]
    return out


def _clean_tokens(text: str, locale: str) -> list[str]:
    if not text:
        return []
    s = _PUNCT_SEP_RE.sub(" ", text).lower()
    if locale == "jp":
        toks = _tokenize_catalog_str(s, "jp")
    else:
        toks = [t.strip(".-+*&:_") for t in s.split()]
    out = []
    for t in toks:
        if not t:
            continue
        if locale != "jp" and _SKU_RE.match(t) and not _MEAS_RE.match(t):
            continue
        if len(t) > 24 and locale != "jp":
            continue
        out.append(t)
    return out


def _dedup_preserve(toks: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for t in toks:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _clean_attr(s: str, locale: str) -> str:
    toks = _clean_tokens(s or "", locale)
    if not toks or len(toks) > 3:
        return ""
    res = " ".join(toks)
    if res in _GENERIC_ATTRS:
        return ""
    return res


def _finalize_query(parts: list[str], locale: str, rng: random.Random) -> str:
    parts = _dedup_preserve([p.strip().lower() for p in parts if p and p.strip()])
    if not parts:
        return ""
    if locale == "jp":
        sep = " " if rng.random() < 0.55 else ""
        raw = sep.join(parts)
        return re.sub(r"\s+", " ", raw).strip()[:45].strip()
    raw = " ".join(parts)
    raw = re.sub(r"\s+", " ", raw).strip()
    if locale == "es" and rng.random() < 0.25:
        raw = raw.translate(_ES_ACCENT)
    words = raw.split()[:7]
    return " ".join(words)[:75].strip()


def _synthesize_generic_us_queries(
    items: list, train_records: list[dict], n_queries: int, seed: int
) -> list[str]:
    """Synthesize realistic multi-item US queries strictly from item.json and train.json."""
    rng = random.Random(seed)
    train_set = {r["raw_query"].strip().lower() for r in train_records}

    tok_df: Counter = Counter()
    brand_df: Counter = Counter()
    cat_tok_df: dict[tuple[int, int, int], Counter] = defaultdict(Counter)
    cat_items: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    cat_colors: dict[tuple[int, int, int], Counter] = defaultdict(Counter)
    cat_major_brands: dict[tuple[int, int, int], Counter] = defaultdict(Counter)
    cat_meas: dict[tuple[int, int, int], Counter] = defaultdict(Counter)
    sid2item = {}

    item_toks_cache = []
    for idx, it in enumerate(items):
        sid, c3, title, brand, color, _ = it
        sid2item[tuple(sid)] = it
        toks = _clean_tokens(title, "us")
        uniq_t = set(toks)
        for t in uniq_t:
            tok_df[t] += 1
            cat_tok_df[c3][t] += 1
        b_str = _clean_attr(brand, "us")
        if b_str:
            brand_df[b_str] += 1
        c_str = _clean_attr(color, "us")
        if c_str and len(c_str.split()) <= 2:
            cat_colors[c3][c_str] += 1
        for t in uniq_t:
            if _MEAS_RE.match(t):
                cat_meas[c3][t] += 1
        cat_items[c3].append(idx)
        item_toks_cache.append((toks, b_str, c_str))

    for idx, it in enumerate(items):
        c3 = it[1]
        b_str = item_toks_cache[idx][1]
        if b_str and brand_df[b_str] >= 18:
            cat_major_brands[c3][b_str] += 1

    obscure_brand_toks = [
        set(b_str.split()) if (b_str and brand_df[b_str] < 18) else set()
        for _, b_str, _ in item_toks_cache
    ]

    cat_top_colors = {
        c: [k for k, cnt in cnts.most_common(12) if cnt >= 3]
        for c, cnts in cat_colors.items()
    }
    cat_top_brands = {
        c: [k for k, cnt in cnts.most_common(15) if cnt >= 3]
        for c, cnts in cat_major_brands.items()
    }
    cat_top_meas = {
        c: [k for k, cnt in cnts.most_common(12) if cnt >= 3]
        for c, cnts in cat_meas.items()
    }

    cat_train_qs: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    tr_with_c3 = []
    for r in train_records:
        q = r["raw_query"].strip().lower()
        if not q:
            continue
        c3 = None
        for s in r.get("pos_sids", ()):
            it = sid2item.get(tuple(s))
            if it is not None:
                c3 = it[1]
                break
        if c3 is not None:
            cat_train_qs[c3].append(q)
        tr_with_c3.append((q, c3, r))

    valid_cats = [c for c, idxs in cat_items.items() if len(idxs) >= 5]
    if not valid_cats:
        valid_cats = [c for c, idxs in cat_items.items() if idxs]
    cat_weights = np.array(
        [len(cat_items[c]) ** 0.75 for c in valid_cats], dtype=np.float64
    )
    cat_probs = cat_weights / max(float(cat_weights.sum()), 1e-12)
    np_rng = np.random.default_rng(seed + 17)

    seen = set(train_set)
    out: list[str] = []

    def _try_add(q: str) -> bool:
        if not q or len(q) < 4:
            return False
        ws = q.split()
        if len(ws) < 2 or len(ws) > 7:
            return False
        if q in seen:
            return False
        seen.add(q)
        out.append(q)
        return True

    # Mix A (35%): compositional variants of training queries.
    n_a = int(n_queries * 0.35)
    attempts = 0
    while len(out) < n_a and tr_with_c3 and attempts < max(n_a * 12, 200):
        attempts += 1
        base_q, c3, _ = tr_with_c3[rng.randrange(len(tr_with_c3))]
        words = base_q.split()
        if not words:
            continue
        mode = rng.random()
        cand = None
        if mode < 0.25 and len(words) >= 3:
            di = rng.randrange(len(words))
            cand = words[:di] + words[di + 1 :]
        elif mode < 0.48 and c3 is not None and cat_top_colors.get(c3):
            col = rng.choice(cat_top_colors[c3])
            if col not in base_q:
                cand = (words[:5] + [col]) if rng.random() < 0.65 else ([col] + words[:5])
        elif mode < 0.68 and c3 is not None and len(cat_train_qs[c3]) >= 2:
            q2 = rng.choice(cat_train_qs[c3])
            w2 = [
                t
                for t in q2.split()
                if t not in _STOP_EN and t not in words and tok_df.get(t, 0) >= 5
            ]
            if w2:
                if len(words) >= 3 and rng.random() < 0.5:
                    ri = rng.randrange(len(words))
                    cand = words[:ri] + [rng.choice(w2)] + words[ri + 1 :]
                else:
                    cand = words[:4] + [rng.choice(w2)]
        elif mode < 0.84 and c3 is not None and cat_items.get(c3):
            idx = rng.choice(cat_items[c3])
            toks, _, _ = item_toks_cache[idx]
            obs = obscure_brand_toks[idx]
            cands = [
                t
                for t in toks[:10]
                if t not in _STOP_EN
                and t not in obs
                and t not in words
                and tok_df[t] >= 5
                and cat_tok_df[c3][t] >= 3
                and len(t) >= 3
            ]
            if cands:
                cand = words[:5] + [rng.choice(cands)]
        elif mode < 0.93 and c3 is not None and cat_top_meas.get(c3):
            ms = rng.choice(cat_top_meas[c3])
            if ms not in base_q:
                cand = words[:5] + [ms]
        elif c3 is not None and cat_top_brands.get(c3):
            br = rng.choice(cat_top_brands[c3])
            if br not in base_q:
                cand = [br] + words[:4]
        if cand:
            _try_add(_finalize_query(cand, "us", rng))

    n_got_a = len(out)

    # Mix B (35%): shared-category multi-item concept queries.
    target_b = n_got_a + int(n_queries * 0.35)
    if valid_cats and target_b > len(out):
        draw_count = max(int(n_queries * 1.8), 200)
        cat_draws = np_rng.choice(len(valid_cats), size=draw_count, p=cat_probs)
        for draw_c in cat_draws:
            if len(out) >= target_b:
                break
            c3 = valid_cats[int(draw_c)]
            idx = rng.choice(cat_items[c3])
            toks, _, c_str = item_toks_cache[idx]
            obs = obscure_brand_toks[idx]
            shared = [
                t
                for t in toks
                if t not in obs
                and tok_df[t] >= 5
                and cat_tok_df[c3][t] >= 3
                and len(t) >= 2
            ]
            content = [
                t for t in shared if t not in _EXTRA_STOP_EN and tok_df[t] <= 12000
            ]
            if len(content) < 2:
                content = [t for t in shared if t not in _STOP_EN]
            if len(content) < 2:
                continue
            k = min(
                rng.choices([2, 3, 4, 5], weights=[0.26, 0.38, 0.25, 0.11])[0],
                len(content),
            )
            if rng.random() < 0.55 and len(shared) >= k:
                st = rng.randint(0, max(0, min(len(shared) - k, 4)))
                picked = shared[st : st + k]
            else:
                pool = content[:10]
                k2 = min(k, len(pool))
                idxs = sorted(rng.sample(range(len(pool)), k2))
                picked = [pool[i] for i in idxs]
            if c_str and rng.random() < 0.14 and c_str not in picked:
                picked.append(c_str)
            _try_add(_finalize_query(picked, "us", rng))

    # Mix C (20%): brand-stripped catalog grounding queries.
    target_c = len(out) + int(n_queries * 0.20)
    order = list(range(len(items)))
    rng.shuffle(order)
    ptr = 0
    while len(out) < target_c and order and ptr < len(order) * 2:
        idx = order[ptr % len(order)]
        ptr += 1
        toks, _, c_str = item_toks_cache[idx]
        obs = obscure_brand_toks[idx]
        clean = [t for t in toks if t not in obs and tok_df[t] >= 3 and len(t) >= 2]
        content = [t for t in clean if t not in _STOP_EN]
        if len(content) < 2:
            continue
        k = min(
            rng.choices([3, 4, 5, 6], weights=[0.30, 0.35, 0.23, 0.12])[0],
            len(content),
        )
        pool = content[:12]
        k2 = min(k, len(pool))
        idxs = sorted(rng.sample(range(len(pool)), k2))
        picked = [pool[i] for i in idxs]
        if c_str and rng.random() < 0.16 and c_str not in picked:
            picked.append(c_str)
        _try_add(_finalize_query(picked, "us", rng))

    # Mix D (remaining ~10%): major-brand + generic product queries.
    major_indices = [
        i
        for i, (_, b_str, _) in enumerate(item_toks_cache)
        if b_str and brand_df[b_str] >= 18
    ]
    rng.shuffle(major_indices)
    attempts = 0
    max_d_attempts = max((n_queries - len(out)) * 10, 200)
    while len(out) < n_queries and major_indices and attempts < max_d_attempts:
        attempts += 1
        idx = major_indices[attempts % len(major_indices)]
        toks, b_str, c_str = item_toks_cache[idx]
        b_set = set(b_str.split())
        content = [
            t
            for t in toks
            if t not in b_set and t not in _STOP_EN and tok_df[t] >= 5 and len(t) >= 2
        ]
        if len(content) < 2:
            continue
        k = rng.choices([2, 3, 4], weights=[0.40, 0.40, 0.20])[0]
        pool = content[:10]
        k2 = min(k, len(pool))
        idxs = sorted(rng.sample(range(len(pool)), k2))
        picked = [b_str] + [pool[i] for i in idxs]
        if c_str and rng.random() < 0.15 and c_str not in picked:
            picked.append(c_str)
        _try_add(_finalize_query(picked, "us", rng))

    # Fallback for tiny smoke catalogs so requested count is always satisfied.
    fallback_tries = 0
    while len(out) < n_queries and items and fallback_tries < max(n_queries * 5, 50):
        fallback_tries += 1
        it = items[rng.randrange(len(items))]
        raw_q = synthesize_catalog_text(it, "us", rng)
        if raw_q.startswith(PROMPT):
            raw_q = raw_q[len(PROMPT) :]
        raw_q = raw_q.strip().lower()
        if raw_q and raw_q not in seen:
            seen.add(raw_q)
            out.append(raw_q)

    rng.shuffle(out)
    return out


def _make_clean_item_query(item_tuple, locale: str, rng: random.Random) -> str:
    _, _, title, brand, color, _ = item_tuple
    toks = _clean_tokens(title, locale)
    if not toks:
        return ""
    stops = _STOP_EN if locale == "us" else (_STOP_ES if locale == "es" else frozenset())
    content = [t for t in toks if t not in stops and (len(t) >= 2 or locale == "jp")]
    if not content:
        content = toks

    b_str = _clean_attr(brand, locale)
    c_str = _clean_attr(color, locale)
    p_brand = 0.16 if locale == "us" else (0.24 if locale == "es" else 0.10)
    p_color = 0.13 if locale == "us" else (0.09 if locale == "es" else 0.05)

    r = rng.random()
    if r < 0.20 and len(content) >= 2:
        k = rng.randint(1, min(3, len(content)))
        idxs = sorted(rng.sample(range(len(content)), k))
        picked = [content[i] for i in idxs]
    elif r < 0.45 and len(toks) >= 2:
        max_len = 5 if locale == "es" else 6
        span_len = rng.randint(2, min(max_len, len(toks)))
        max_start = max(0, min(len(toks) - span_len, 4))
        st = rng.randint(0, max_start) if max_start > 0 else 0
        picked = toks[st : st + span_len]
    elif r < 0.85 and len(content) >= 2:
        max_len = 4 if locale == "es" else 5
        k = rng.randint(2, min(max_len, len(content)))
        idxs = sorted(rng.sample(range(len(content)), k))
        picked = [content[i] for i in idxs]
    else:
        k = rng.randint(1, min(3, len(content)))
        picked = content[:k] if rng.random() < 0.6 else rng.sample(content, k)
        if b_str:
            picked = [b_str] + picked

    if b_str and rng.random() < p_brand and b_str not in " ".join(picked):
        picked = ([b_str] + picked) if rng.random() < 0.75 else (picked + [b_str])
    if c_str and rng.random() < p_color and c_str not in " ".join(picked):
        picked = (picked + [c_str]) if rng.random() < 0.7 else ([c_str] + picked)
    return _finalize_query(picked, locale, rng)


def _make_shared_cat_query(cat_items: list, locale: str, rng: random.Random) -> str:
    if len(cat_items) < 2:
        return ""
    it1, it2 = rng.sample(cat_items, 2)
    stops = _STOP_EN if locale == "us" else (_STOP_ES if locale == "es" else frozenset())
    t1 = [
        t
        for t in _clean_tokens(it1[2], locale)
        if t not in stops and (len(t) >= 2 or locale == "jp")
    ]
    t2_set = {
        t
        for t in _clean_tokens(it2[2], locale)
        if t not in stops and (len(t) >= 2 or locale == "jp")
    }
    shared = _dedup_preserve([t for t in t1 if t in t2_set])
    if not shared:
        return ""
    picked = shared[: rng.randint(1, min(4, len(shared)))]
    if len(picked) < 3 or rng.random() < 0.65:
        extra = [t for t in t1 if t not in picked]
        if extra:
            picked.extend(rng.sample(extra, min(rng.randint(1, 2), len(extra))))
    b_str = _clean_attr(it1[3], locale)
    c_str = _clean_attr(it1[4], locale)
    if b_str and rng.random() < (0.14 if locale == "us" else 0.18):
        picked = [b_str] + picked
    if c_str and rng.random() < (0.12 if locale == "us" else 0.08):
        picked = picked + [c_str]
    return _finalize_query(picked, locale, rng)


def _make_train_variation_query(
    tr_rec: dict,
    sid2item: dict,
    cat_brands: dict,
    cat_colors: dict,
    locale: str,
    rng: random.Random,
) -> str:
    base_q = tr_rec["raw_query"].strip().lower()
    if not base_q:
        return ""
    pos_sids = tr_rec["pos_sids"]
    it = None
    for s in rng.sample(pos_sids, min(3, len(pos_sids))):
        if s in sid2item:
            it = sid2item[s]
            break
    c3 = it[1] if it is not None else None
    words = (
        _tokenize_catalog_str(base_q, "jp") if locale == "jp" else base_q.split()
    )
    if not words:
        return ""

    mode = rng.random()
    if mode < 0.30 and len(words) >= 3:
        drop_i = rng.randrange(len(words))
        return _finalize_query(words[:drop_i] + words[drop_i + 1 :], locale, rng)
    if mode < 0.58 and c3 is not None and cat_colors.get(c3):
        col = rng.choice(cat_colors[c3])
        if col not in base_q:
            cand = (words + [col]) if rng.random() < 0.7 else ([col] + words)
            return _finalize_query(cand, locale, rng)
    if mode < 0.82 and c3 is not None and cat_brands.get(c3):
        br = rng.choice(cat_brands[c3])
        if br not in base_q:
            return _finalize_query([br] + words[:5], locale, rng)
    if it is not None:
        stops = _STOP_EN if locale == "us" else (_STOP_ES if locale == "es" else frozenset())
        t_toks = [
            t
            for t in _clean_tokens(it[2], locale)
            if t not in stops and t not in base_q and (len(t) >= 3 or locale == "jp")
        ]
        if t_toks:
            return _finalize_query(words + [rng.choice(t_toks[:8])], locale, rng)
    return ""


def _synthesize_multilingual_queries(
    items: list, train_records: list[dict], locale: str, n_queries: int, seed: int
) -> list[str]:
    """Synthesize locale-aware queries for ES and JP strictly from item.json and train.json."""
    rng = random.Random(seed)
    train_q_set = {r["raw_query"].strip().lower() for r in train_records}
    sid2item = {it[0]: it for it in items}
    cat_to_items: dict[tuple[int, int, int], list] = defaultdict(list)
    cat_brands: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    cat_colors: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    for it in items:
        c3 = it[1]
        cat_to_items[c3].append(it)
        b_str = _clean_attr(it[3], locale)
        c_str = _clean_attr(it[4], locale)
        if b_str:
            cat_brands[c3].append(b_str)
        if c_str:
            cat_colors[c3].append(c_str)
    valid_cats = [c for c, lst in cat_to_items.items() if len(lst) >= 2]

    seen = set(train_q_set)
    out: list[str] = []

    def _try_add(q: str) -> bool:
        min_len = 2 if locale == "jp" else 3
        if not q or len(q) < min_len or q in seen:
            return False
        seen.add(q)
        out.append(q)
        return True

    n_item = int(n_queries * 0.50)
    n_cat = int(n_queries * 0.25)

    attempts = 0
    while len(out) < n_item and items and attempts < max(n_item * 8, 200):
        attempts += 1
        _try_add(_make_clean_item_query(items[rng.randrange(len(items))], locale, rng))

    target_cat = len(out) + n_cat
    attempts = 0
    while len(out) < target_cat and valid_cats and attempts < max(n_cat * 10, 200):
        attempts += 1
        c3 = valid_cats[rng.randrange(len(valid_cats))]
        _try_add(_make_shared_cat_query(cat_to_items[c3], locale, rng))

    attempts = 0
    max_var_attempts = max((n_queries - len(out)) * 12, 200)
    while len(out) < n_queries and train_records and attempts < max_var_attempts:
        attempts += 1
        tr = train_records[rng.randrange(len(train_records))]
        _try_add(
            _make_train_variation_query(
                tr, sid2item, cat_brands, cat_colors, locale, rng
            )
        )

    fallback_tries = 0
    while len(out) < n_queries and items and fallback_tries < max(n_queries * 5, 50):
        fallback_tries += 1
        raw_q = synthesize_catalog_text(items[rng.randrange(len(items))], locale, rng)
        if raw_q.startswith(PROMPT):
            raw_q = raw_q[len(PROMPT) :]
        _try_add(raw_q.strip().lower())

    rng.shuffle(out)
    return out


def synthesize_self_distill_queries(
    catalog: Catalog,
    train_records: list[dict],
    n_queries: int,
    seed: int = 2021,
) -> list[str]:
    """Synthesize unseen self-distillation queries from static catalog and training data."""
    items = catalog.load_catalog_items()
    if not items or n_queries <= 0:
        return []
    if catalog.locale == "us":
        return _synthesize_generic_us_queries(items, train_records, n_queries, seed)
    return _synthesize_multilingual_queries(
        items, train_records, catalog.locale, n_queries, seed
    )


def _chunked_eos_logp_no_grad(
    h_scaled: torch.Tensor,
    lm_weight: torch.Tensor,
    eos_id: int,
    chunk_size: int = 512,
) -> torch.Tensor:
    n_rows = h_scaled.shape[0]
    out = torch.empty((n_rows,), device=h_scaled.device, dtype=torch.float32)
    w_mm = lm_weight.to(h_scaled.dtype)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        logits = F.linear(h_scaled[start:end], w_mm)
        lse = torch.logsumexp(logits.float(), dim=-1)
        out[start:end] = logits[:, eos_id].float() - lse
    return out


def _build_sid_to_category(catalog: Catalog) -> dict[tuple[int, ...], tuple[int, int, int]]:
    mapping: dict[tuple[int, ...], tuple[int, int, int]] = {}
    for product, path in catalog.categories.items():
        if len(path) >= 3:
            row = catalog.product_to_id[product]
            mapping[tuple(int(v) for v in catalog.codes[row])] = (
                int(path[0]),
                int(path[1]),
                int(path[2]),
            )
    return mapping


@torch.inference_mode()
def build_self_distill_cache(
    model,
    tokenizer,
    catalog: Catalog,
    trie_index,
    sid_table: torch.Tensor,
    eos_id: int,
    train_records: list[dict],
    cache_path: Path,
    *,
    n_queries: int,
    k_lex: int = 10,
    df_ratio: float = 0.04,
    comp_weight: float = 1.85,
    lexical_weight: float = 2.2,
    depth_weights=(0.8, 1.0, 1.4, 2.4),
    beam_size: int = 48,
    category_width: int = 3,
    batch_size: int = 96,
    top_k_keep: int = 24,
    score_temp: float = 1.0,
    max_gap: float = 9.0,
    use_bf16: bool = True,
    seed: int = 2021,
    rank: int = 0,
    world: int = 1,
    device: torch.device | None = None,
) -> Path:
    """Score synthesized queries with the model's all-level compatibility beam search."""
    from .arpp import _chunk_sid_logp_no_grad, _select_cache_indices

    t0 = time.perf_counter()
    if device is None:
        device = next(model.parameters()).device
    amp_enabled = bool(use_bf16) and device.type == "cuda"
    model.eval()

    raw_queries = synthesize_self_distill_queries(
        catalog, train_records, int(n_queries), seed=int(seed)
    )
    my_queries = raw_queries[rank::world]

    compat = FastPrefixCompatibility(
        catalog,
        max_lexical_features=int(k_lex),
        lexical_weight=float(lexical_weight),
        max_lexical_df_ratio=float(df_ratio),
    )
    lookup = FastTrieRowCache(compat)
    dw = [float(x) for x in depth_weights]
    n_threads = 1 if device.type == "cpu" or len(my_queries) < 64 else 8
    compiled = compat.compile_queries(my_queries, n_threads=n_threads)
    eff_bs = min(int(batch_size), 4) if device.type == "cpu" else int(batch_size)
    starts = list(range(0, len(my_queries), max(1, eff_bs)))
    avail_cats = sorted(catalog.category_items)
    avail_cats_t = torch.tensor(avail_cats, dtype=torch.long, device=device)

    executor = ThreadPoolExecutor(max_workers=n_threads) if n_threads > 1 else None
    shard_res = []

    def _compute_batch_pref(st: int):
        end = min(st + eff_bs, len(my_queries))
        if executor is not None:
            return [
                executor.submit(
                    compat.prefix_scores_from_constraints, c, float(lexical_weight)
                )
                for c in compiled[st:end]
            ]
        return [
            compat.prefix_scores_from_constraints(c, float(lexical_weight))
            for c in compiled[st:end]
        ]

    try:
        cur_futs = _compute_batch_pref(starts[0]) if starts else None
        for bi, start in enumerate(starts):
            batch_q = my_queries[start : start + eff_bs]
            bsz = len(batch_q)
            next_futs = (
                _compute_batch_pref(starts[bi + 1]) if (bi + 1 < len(starts)) else None
            )

            enc = tokenizer(
                [PROMPT + q for q in batch_q],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            input_ids = enc["input_ids"].to(device, non_blocking=(device.type == "cuda"))
            attention_mask = enc["attention_mask"].to(
                device, non_blocking=(device.type == "cuda")
            )

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
            ):
                enc_h = model.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                ).last_hidden_state
                first_h, past_kv, cat_logits = model.latent_rollout(
                    enc_h, attention_mask, return_cat_emb=False
                )

            k_cat = min(int(category_width), len(avail_cats))
            top_idx = (
                torch.topk(cat_logits[2].float().index_select(1, avail_cats_t), k=k_cat, dim=-1)
                .indices.cpu()
                .tolist()
            )
            tries = [
                trie_index.union_trie([avail_cats[i] for i in row]) for row in top_idx
            ]

            batch_pref_sc = (
                [f.result() for f in cur_futs] if executor is not None else cur_futs
            )
            cur_futs = next_futs

            cur_codes = [[()] for _ in range(bsz)]
            cur_scores = [np.zeros(1, dtype=np.float32) for _ in range(bsz)]
            offsets = list(range(bsz + 1))
            cur_h, cur_enc, cur_mask = first_h, enc_h, attention_mask

            for depth in range(4):
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
                ):
                    lp = _chunk_sid_logp_no_grad(
                        model.scale_decoder_hidden(cur_h),
                        model.lm_head.weight,
                        sid_table[depth],
                        chunk_size=512,
                    ).cpu().numpy()
                w_d = float(comp_weight) * dw[depth]
                next_codes, next_scores, gp, gc, new_off = [], [], [], [], [0]

                for b in range(bsz):
                    rs, re_ = offsets[b], offsets[b + 1]
                    q_lp = lp[rs:re_]
                    q_prev = cur_scores[b]
                    q_prefs = cur_codes[b]
                    tb = tries[b]
                    psc_b = batch_pref_sc[b]

                    if psc_b is not None and w_d != 0.0:
                        p_parts, c_parts, r_parts = [], [], []
                        for li, pref in enumerate(q_prefs):
                            ch_arr, rows_arr = lookup.get(tb, depth, pref)
                            if ch_arr is not None:
                                p_parts.append(
                                    np.full(ch_arr.shape[0], li, dtype=np.int64)
                                )
                                c_parts.append(ch_arr)
                                r_parts.append(rows_arr)
                        if not p_parts:
                            ch_arr, rows_arr = lookup.get(
                                trie_index.full_trie, depth, q_prefs[0]
                            )
                            pa = np.zeros(ch_arr.shape[0], dtype=np.int64)
                            ca, ra = ch_arr, rows_arr
                        else:
                            pa = np.concatenate(p_parts)
                            ca = np.concatenate(c_parts)
                            ra = np.concatenate(r_parts)
                        bias = lookup_sparse_bias(psc_b, depth, ra)
                        cs = q_prev[pa] + q_lp[pa, ca] + w_d * bias
                    else:
                        cp, cc = [], []
                        for li, pref in enumerate(q_prefs):
                            ch = tb.children(depth, pref)
                            if ch:
                                cp.extend([li] * len(ch))
                                cc.extend(ch)
                        if not cp:
                            ch = trie_index.full_trie.children(depth, q_prefs[0])
                            cp = [0] * len(ch)
                            cc = list(ch)
                        pa = np.asarray(cp, dtype=np.int64)
                        ca = np.asarray(cc, dtype=np.int64)
                        cs = q_prev[pa] + q_lp[pa, ca]

                    k = min(int(beam_size), cs.shape[0])
                    if k < cs.shape[0]:
                        part = np.argpartition(-cs, k - 1)[:k]
                        order = part[np.argsort(-cs[part])]
                    else:
                        order = np.argsort(-cs)
                    sp, sc, ss = pa[order], ca[order], cs[order]
                    next_codes.append(
                        [q_prefs[int(pi)] + (int(ci),) for pi, ci in zip(sp, sc)]
                    )
                    next_scores.append(ss)
                    gp.extend((rs + sp).tolist())
                    gc.extend(sc.tolist())
                    new_off.append(new_off[-1] + k)

                cur_codes, cur_scores, offsets = next_codes, next_scores, new_off
                pt = torch.tensor(gp, dtype=torch.long, device=device)
                ct = torch.tensor(gc, dtype=torch.long, device=device)
                past_kv = _select_cache_indices(past_kv, pt)
                cur_enc = cur_enc.index_select(0, pt)
                cur_mask = cur_mask.index_select(0, pt)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
                ):
                    cur_h = model.decoder(
                        input_ids=sid_table[depth].index_select(0, ct).unsqueeze(1),
                        past_key_values=past_kv,
                        encoder_hidden_states=cur_enc,
                        encoder_attention_mask=cur_mask,
                        use_cache=True,
                        return_dict=True,
                    ).last_hidden_state[:, -1, :]

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
            ):
                eos_lp = _chunked_eos_logp_no_grad(
                    model.scale_decoder_hidden(cur_h),
                    model.lm_head.weight,
                    int(eos_id),
                    chunk_size=512,
                ).cpu().numpy()

            for b in range(bsz):
                rs, re_ = offsets[b], offsets[b + 1]
                fs = cur_scores[b] + eos_lp[rs:re_]
                order = np.argsort(-fs)[: int(top_k_keep)]
                sids_k = [cur_codes[b][int(i)] for i in order]
                sc_k = [float(fs[int(i)]) for i in order]
                shard_res.append((batch_q[b], sids_k, sc_k))

            if rank == 0 and ((bi + 1) % 100 == 0 or (bi + 1) == len(starts)):
                dt = time.perf_counter() - t0
                done_q = min(start + bsz, len(my_queries))
                print(
                    f"  [SELF_CACHE] {done_q}/{len(my_queries)} per-rank queries "
                    f"({done_q / max(dt, 1e-3):.1f} q/s, {dt:.1f}s)",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    sid_to_cat = _build_sid_to_category(catalog)
    shard_recs = []
    for raw_q, sids_k, sc_k in shard_res:
        if not sids_k:
            continue
        s_max = sc_k[0]
        sid_w: dict[tuple[int, ...], float] = {}
        sid_g: dict[tuple[int, ...], float] = {}
        sid_sc: dict[tuple[int, ...], float] = {}
        cat_w = [defaultdict(float) for _ in range(3)]
        for rank_i, (sid, sc) in enumerate(zip(sids_k, sc_k)):
            if rank_i >= 12 and sc < s_max - float(max_gap):
                break
            w = math.exp(max(sc - s_max, -20.0) / max(float(score_temp), 0.15))
            sid_w[sid] = w
            sid_sc[sid] = float(sc - s_max)
            sid_g[sid] = (
                3.0
                if (rank_i < 3 or sc >= s_max - 1.2)
                else (2.0 if sc >= s_max - 3.5 else 1.0)
            )
            c3 = sid_to_cat.get(sid)
            if c3 is not None:
                for d in range(3):
                    cat_w[d][c3[d]] += w
        if not sid_w or not cat_w[2]:
            continue
        tot = sum(sid_w.values())
        pos_sids = list(sid_w.keys())
        pos_masses = [sid_w[s] / tot for s in pos_sids]
        pos_grades = [sid_g[s] for s in pos_sids]
        slt_scores = [sid_sc[s] for s in pos_sids]
        pm = [defaultdict(float) for _ in range(4)]
        for s, m in zip(pos_sids, pos_masses):
            pm[0][(s[0],)] += m
            pm[1][(s[0], s[1])] += m
            pm[2][(s[0], s[1], s[2])] += m
            pm[3][s] += m
        cat_dist = []
        for d in range(3):
            ct = sum(cat_w[d].values())
            cat_dist.append({k_: v_ / ct for k_, v_ in cat_w[d].items()})
        shard_recs.append(
            {
                "raw_query": raw_q,
                "pos_sids": pos_sids,
                "pos_masses": pos_masses,
                "pos_grades": pos_grades,
                "slt_scores": slt_scores,
                "prefix_masses": [dict(pm[d]) for d in range(4)],
                "cat_dist": cat_dist,
                "neg_sids": [],
                "same_cat_neg_set": set(),
                "cross_neg_cats": ([], [], []),
                "_is_pseudo": True,
            }
        )

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if world > 1:
        part_path = cache_path.parent / f".tmp_{cache_path.stem}_rank{rank}.pkl"
        with part_path.open("wb") as f:
            pickle.dump(shard_recs, f, protocol=pickle.HIGHEST_PROTOCOL)
        dist.barrier()
        if rank == 0:
            merged = []
            for r in range(world):
                pp = cache_path.parent / f".tmp_{cache_path.stem}_rank{r}.pkl"
                with pp.open("rb") as f:
                    merged.extend(pickle.load(f))
                try:
                    pp.unlink()
                except OSError:
                    pass
            with cache_path.open("wb") as f:
                pickle.dump(merged, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(
                f"[SELF_CACHE DONE] {len(merged)} records -> {cache_path} "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        dist.barrier()
    else:
        with cache_path.open("wb") as f:
            pickle.dump(shard_recs, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[SELF_CACHE DONE] {len(shard_recs)} records -> {cache_path} "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return cache_path


class _DeepGroundingModule(nn.Module):
    """Teacher-forced multi-view SID grounding wrapper for catalog, training, and cache queries."""

    def __init__(
        self,
        base_model,
        sid_table: torch.Tensor,
        eos_id: int,
        *,
        lm_chunk: int = 256,
        world: int = 1,
    ):
        super().__init__()
        self.base_model = base_model
        self.register_buffer(
            "sid_table_buf", sid_table.long().detach().clone(), persistent=False
        )
        self.eos_id = int(eos_id)
        self.lm_chunk = int(lm_chunk)
        self.world = int(world)

    def forward_catalog(self, batch: dict):
        cat_ids = batch["input_ids"]
        cat_mask = batch["attention_mask"]
        sid_5 = batch["sid_5"]
        cat_tgts = batch["cat_targets"]
        bsz = cat_ids.shape[0]

        enc_h = self.base_model.encoder(
            input_ids=cat_ids, attention_mask=cat_mask, return_dict=True
        ).last_hidden_state
        first_h, past_kv, cat_logits, cat_embs = self.base_model.latent_rollout(
            enc_h, cat_mask, return_cat_emb=True
        )
        rest_out = self.base_model.decoder(
            inputs_embeds=self.base_model.shared(sid_5[:, :4]),
            past_key_values=past_kv,
            encoder_hidden_states=enc_h,
            encoder_attention_mask=cat_mask,
            use_cache=False,
            return_dict=True,
        )
        all_h = torch.cat([first_h.unsqueeze(1), rest_out.last_hidden_state], dim=1)
        all_h_scaled = self.base_model.scale_decoder_hidden(all_h)
        ones_w = torch.ones(bsz * 5, device=cat_ids.device, dtype=torch.float32)
        sid_loss = exact_chunked_ce(
            all_h_scaled.reshape(bsz * 5, -1),
            self.base_model.lm_head.weight,
            sid_5.reshape(bsz * 5),
            ones_w,
            denom=5.0 * float(bsz),
            chunk_size=self.lm_chunk,
            label_smoothing=0.02,
        )
        cls_loss = sid_loss.new_zeros(())
        con_loss = sid_loss.new_zeros(())
        for d in range(3):
            tgt_d = cat_tgts[:, d]
            cls_loss = cls_loss + F.cross_entropy(
                cat_logits[d].float(), tgt_d, label_smoothing=0.05
            )
            class_w = self.base_model.category_heads[d].classifier.weight
            con_loss = (
                con_loss
                + sharded_contrastive_loss(
                    cat_embs[d],
                    tgt_d.unsqueeze(1),
                    class_w,
                    temperature=0.1,
                    world=self.world,
                )
                / 3.0
            )
        total = sid_loss + 0.50 * cls_loss + 0.10 * con_loss
        return total, {"cat_sid": float(sid_loss.detach())}

    def forward_query(
        self,
        batch: dict,
        *,
        batch_records: list[dict],
        slot_weights: list[float] | None,
        cat_kl_weight: float,
        cat_margin_weight: float,
        cat_con_weight: float,
    ):
        from .arpp import compute_category_loss

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        sampled_sids = batch["sampled_sids"]  # [B, K, 4]
        bsz, k_pos, _ = sampled_sids.shape
        device = input_ids.device

        enc_h = self.base_model.encoder(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state
        first_h, past_kv, cat_logits, cat_embs = self.base_model.latent_rollout(
            enc_h, attention_mask, return_cat_emb=True
        )
        cat_loss, cat_stats = compute_category_loss(
            self.base_model,
            cat_logits,
            cat_embs,
            batch_records,
            cat_kl_weight=cat_kl_weight,
            cat_con_weight=cat_con_weight,
            cat_margin_weight=cat_margin_weight,
            i_cat_margin_weight=0.0,
            cat_temperature=0.1,
            world=self.world,
        )

        if k_pos > 1:
            rep_idx = torch.arange(
                bsz, device=device, dtype=torch.long
            ).repeat_interleave(k_pos)
            enc_h_rep = enc_h.index_select(0, rep_idx)
            enc_m_rep = attention_mask.index_select(0, rep_idx)
            first_h_rep = first_h.index_select(0, rep_idx)
            past_kv_rep = fork_past_key_values(past_kv, rep_idx)
        else:
            enc_h_rep, enc_m_rep, first_h_rep, past_kv_rep = (
                enc_h,
                attention_mask,
                first_h,
                past_kv,
            )

        sids_flat = sampled_sids.reshape(bsz * k_pos, 4)
        sid_4_ids = torch.stack(
            [self.sid_table_buf[d, sids_flat[:, d]] for d in range(4)], dim=1
        )
        dec_out = self.base_model.decoder(
            inputs_embeds=self.base_model.shared(sid_4_ids),
            past_key_values=past_kv_rep,
            encoder_hidden_states=enc_h_rep,
            encoder_attention_mask=enc_m_rep,
            use_cache=False,
            return_dict=True,
        )
        all_h = torch.cat(
            [first_h_rep.unsqueeze(1), dec_out.last_hidden_state], dim=1
        )
        eos_col = torch.full(
            (bsz * k_pos, 1), self.eos_id, device=device, dtype=torch.long
        )
        target_ids = torch.cat([sid_4_ids, eos_col], dim=1).reshape(bsz * k_pos * 5)
        h_scaled = self.base_model.scale_decoder_hidden(
            all_h.reshape(bsz * k_pos * 5, -1)
        )
        if slot_weights is not None and len(slot_weights) == k_pos:
            sw = torch.tensor(slot_weights, device=device, dtype=torch.float32)
            sw = sw / sw.mean().clamp_min(1e-6)
            row_w = sw.view(1, k_pos, 1).expand(bsz, k_pos, 5).reshape(-1)
        else:
            row_w = torch.ones(bsz * k_pos * 5, device=device, dtype=torch.float32)

        sid_nll = exact_chunked_ce(
            h_scaled,
            self.base_model.lm_head.weight,
            target_ids,
            row_w,
            denom=float(bsz * k_pos * 5),
            chunk_size=self.lm_chunk,
        )
        total = sid_nll + cat_loss
        return total, {"sid_nll": float(sid_nll.detach()), "cat_kl": cat_stats["cat_kl"]}

    def forward(self, batch: dict, *, step_mode: str = "query", **kwargs):
        if step_mode == "catalog":
            return self.forward_catalog(batch)
        return self.forward_query(batch, **kwargs)


def _precompute_sampling_probs(
    records: list[dict],
    tr_pos_cnt: Counter,
    *,
    is_real: bool,
    mass_power: float = 2.8,
) -> list[np.ndarray]:
    probs_list = []
    for r in records:
        sids = r["pos_sids"]
        if is_real:
            gs = r.get("pos_grades") or [2.0] * len(sids)
            w = np.array(
                [
                    (float(g) ** 1.3) * ((1.0 + tr_pos_cnt.get(s, 0)) ** 0.35)
                    for s, g in zip(sids, gs)
                ],
                dtype=np.float64,
            )
        else:
            ms = r.get("pos_masses") or [1.0] * len(sids)
            w = np.array(
                [max(float(m), 1e-8) ** float(mass_power) for m in ms],
                dtype=np.float64,
            )
        s = float(w.sum())
        probs_list.append(
            (w / s) if s > 0 else np.full(len(sids), 1.0 / max(len(sids), 1))
        )
    return probs_list


def _sample_k_sids(
    records: list[dict],
    probs_list: list[np.ndarray],
    idxs: np.ndarray,
    k_pos: int,
    np_rng: np.random.Generator,
    *,
    anchor_top1: bool = False,
) -> np.ndarray:
    out = np.zeros((len(idxs), k_pos, 4), dtype=np.int64)
    for i, ridx in enumerate(idxs):
        sids = records[int(ridx)]["pos_sids"]
        p = probs_list[int(ridx)]
        n = len(sids)
        if k_pos == 1:
            c = 0 if anchor_top1 else int(np_rng.choice(n, p=p))
            out[i, 0] = sids[c]
        elif anchor_top1 and n >= 2:
            out[i, 0] = sids[0]
            p_rem = p[1:].copy()
            s_rem = float(p_rem.sum())
            if s_rem > 1e-12:
                p_rem /= s_rem
            else:
                p_rem = np.full(n - 1, 1.0 / (n - 1), dtype=np.float64)
            cs = np_rng.choice(
                n - 1, size=k_pos - 1, replace=(n - 1 < k_pos - 1), p=p_rem
            )
            for k, c in enumerate(cs, start=1):
                out[i, k] = sids[1 + int(c)]
        else:
            cs = np_rng.choice(n, size=k_pos, replace=(n < k_pos), p=p)
            for k, c in enumerate(cs):
                out[i, k] = sids[int(c)]
    return out


def run_deep_grounding(
    catalog: Catalog,
    init_ckpt: Path,
    tokenizer,
    pseudo_records: list[dict],
    real_records: list[dict],
    output_dir: Path,
    dg_cfg: dict,
    *,
    sid_table: torch.Tensor,
    sid_table_cpu: np.ndarray,
    eos_id: int,
    seed: int = 2021,
    use_bf16: bool = True,
    max_steps: int = -1,
    rank: int = 0,
    world: int = 1,
    local_rank: int = 0,
    device: torch.device | None = None,
) -> Path:
    """Run teacher-forced multi-view SID grounding from a clean Stage-1 checkpoint."""
    from .arpp import _load_init_model, _set_dropout_rate
    from .train import ModelEMA, _seed_everything

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu = device.type == "cpu"
    amp_enabled = bool(use_bf16) and (not cpu)
    if not cpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    loc = catalog.locale

    def _loc_get(key: str, default):
        m = dg_cfg.get(f"{key}_by_locale") or {}
        return m.get(loc, dg_cfg.get(key, default))

    epochs = int(_loc_get("epochs", 20))
    steps_per_epoch = int(_loc_get("steps_per_epoch", 550))
    global_batch = int(_loc_get("batch_size", 640))
    max_per_dev = int(_loc_get("max_per_device_batch", 160))
    per_device_batch = max(1, global_batch // world)
    grad_accum = 1
    if max_steps > 0:
        per_device_batch = min(per_device_batch, 4)
        epochs = 1
        steps_per_epoch = max(1, min(int(max_steps), 3))
    elif per_device_batch > max_per_dev:
        grad_accum = math.ceil(per_device_batch / max_per_dev)
        per_device_batch = max(1, per_device_batch // grad_accum)
    k_pos = int(_loc_get("k_pos", 2))
    lr = float(_loc_get("learning_rate", 7.5e-5))
    cat_lr_mult = float(_loc_get("cat_lr_mult", 0.85))
    min_lr_ratio = float(_loc_get("min_lr_ratio", 0.06))
    warmup_ratio = float(_loc_get("warmup_ratio", 0.08))
    weight_decay = float(_loc_get("weight_decay", 0.01))
    max_grad_norm = float(_loc_get("max_grad_norm", 1.0))
    catalog_ratio = float(_loc_get("catalog_ratio", 0.25))
    real_ratio = float(_loc_get("real_ratio", 0.16))
    catalog_prior_power = float(_loc_get("catalog_prior_power", 0.15))
    pseudo_mass_power = float(_loc_get("pseudo_mass_power", 2.8))
    top1_weight = float(_loc_get("top1_weight", 6.0))
    anchor_top1 = bool(_loc_get("anchor_top1", True))
    dropout_rate = float(_loc_get("dropout", 0.0))
    query_drop_prob = float(_loc_get("query_drop_prob", 0.0))
    cat_kl_weight = float(_loc_get("cat_kl_weight", 0.45))
    cat_margin_weight = float(_loc_get("cat_margin_weight", 0.45))
    cat_con_weight = float(_loc_get("cat_con_weight", 0.10))
    ema_decay = float(_loc_get("ema_decay", 0.996))
    lm_chunk = 512 if loc == "us" else 256

    _seed_everything(seed + 37 * rank)
    mode_rng = random.Random(seed + 1009)
    np_rng = np.random.default_rng(seed + 97 * rank)
    py_rng = random.Random(seed + 131 * rank)

    items = catalog.load_catalog_items()
    tr_pos_cnt: Counter = Counter()
    for r in real_records:
        for s in r["pos_sids"]:
            tr_pos_cnt[s] += 1

    item_w = np.array(
        [(1.0 + tr_pos_cnt.get(it[0], 0)) ** catalog_prior_power for it in items],
        dtype=np.float64,
    )
    item_p = item_w / max(float(item_w.sum()), 1e-12)
    real_probs = _precompute_sampling_probs(real_records, tr_pos_cnt, is_real=True)
    pseudo_probs = _precompute_sampling_probs(
        pseudo_records, tr_pos_cnt, is_real=False, mass_power=pseudo_mass_power
    )

    model = _load_init_model(Path(init_ckpt), device)
    if dropout_rate >= 0.0:
        _set_dropout_rate(model, dropout_rate)

    no_decay = ("bias", "layer_norm", "LayerNorm")
    pgs = []
    for is_cat in (False, True):
        for is_nd in (False, True):
            ps = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad
                and n.startswith("category_heads") == is_cat
                and (any(x in n for x in no_decay) or p.ndim <= 1) == is_nd
            ]
            if ps:
                mult = cat_lr_mult if is_cat else 1.0
                pgs.append(
                    {
                        "params": ps,
                        "lr": lr * mult,
                        "weight_decay": 0.0 if is_nd else weight_decay,
                        "lr_mult": mult,
                    }
                )
    optimizer = torch.optim.AdamW(pgs, lr=lr, betas=(0.9, 0.999), eps=1e-8)

    raw_mod = _DeepGroundingModule(
        model, sid_table, eos_id, lm_chunk=lm_chunk, world=world
    ).to(device)
    train_mod = (
        DDP(
            raw_mod,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            bucket_cap_mb=128,
        )
        if world > 1
        else raw_mod
    )
    ema = (
        ModelEMA(model, decay=ema_decay)
        if (rank == 0 and ema_decay > 0.0 and max_steps <= 0)
        else None
    )

    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    step = 0
    t_all = time.perf_counter()

    slot_weights = (
        [top1_weight] + [1.0] * max(0, k_pos - 1) if (anchor_top1 and k_pos > 1) else None
    )

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        raw_mod.train()
        acc_cat = acc_real = acc_pseudo = acc_kl = 0.0
        n_cat = n_real = n_pseudo = 0
        for st_i in range(steps_per_epoch):
            r_mode = (
                (st_i % 3) / 3.0
                if max_steps > 0
                else mode_rng.random()
            )
            if r_mode < catalog_ratio and items:
                mode = "catalog"
            elif r_mode < catalog_ratio + real_ratio and real_records:
                mode = "real"
            elif pseudo_records:
                mode = "pseudo"
            elif real_records:
                mode = "real"
            else:
                mode = "catalog"

            optimizer.zero_grad(set_to_none=True)
            for acc_i in range(grad_accum):
                is_sync = acc_i + 1 == grad_accum
                ctx = (
                    train_mod.no_sync()
                    if (world > 1 and not is_sync)
                    else torch.enable_grad()
                )
                with ctx:
                    if mode == "catalog":
                        idxs = np_rng.choice(
                            len(items), size=per_device_batch, replace=True, p=item_p
                        )
                        chosen = [items[int(i)] for i in idxs]
                        texts = [
                            synthesize_catalog_text(it, loc, py_rng) for it in chosen
                        ]
                        enc = tokenizer(
                            texts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=96,
                        )
                        sid_5 = torch.tensor(
                            [
                                [
                                    int(sid_table_cpu[0, it[0][0]]),
                                    int(sid_table_cpu[1, it[0][1]]),
                                    int(sid_table_cpu[2, it[0][2]]),
                                    int(sid_table_cpu[3, it[0][3]]),
                                    int(eos_id),
                                ]
                                for it in chosen
                            ],
                            dtype=torch.long,
                            device=device,
                        )
                        cat_t = torch.tensor(
                            [[it[1][0], it[1][1], it[1][2]] for it in chosen],
                            dtype=torch.long,
                            device=device,
                        )
                        cb = {
                            "input_ids": enc["input_ids"].to(
                                device, non_blocking=not cpu
                            ),
                            "attention_mask": enc["attention_mask"].to(
                                device, non_blocking=not cpu
                            ),
                            "sid_5": sid_5,
                            "cat_targets": cat_t,
                        }
                        with torch.amp.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=amp_enabled,
                        ):
                            loss, st = train_mod(cb, step_mode="catalog")
                        acc_cat += st["cat_sid"]
                        n_cat += 1
                    else:
                        is_p = mode == "pseudo"
                        src_recs = pseudo_records if is_p else real_records
                        src_probs = pseudo_probs if is_p else real_probs
                        idxs = np_rng.integers(0, len(src_recs), size=per_device_batch)
                        brecs = [src_recs[int(i)] for i in idxs]
                        dp = min(query_drop_prob, 0.05) if is_p else query_drop_prob
                        texts = []
                        for rec in brecs:
                            q_txt = rec["raw_query"]
                            if dp > 0.0:
                                ws = q_txt.split()
                                if len(ws) > 2:
                                    kept = [w for w in ws if py_rng.random() >= dp]
                                    if kept:
                                        q_txt = " ".join(kept)
                            texts.append(PROMPT + q_txt)
                        enc = tokenizer(
                            texts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=96,
                        )
                        sids_np = _sample_k_sids(
                            src_recs,
                            src_probs,
                            idxs,
                            k_pos,
                            np_rng,
                            anchor_top1=(is_p and anchor_top1),
                        )
                        qb = {
                            "input_ids": enc["input_ids"].to(
                                device, non_blocking=not cpu
                            ),
                            "attention_mask": enc["attention_mask"].to(
                                device, non_blocking=not cpu
                            ),
                            "sampled_sids": torch.as_tensor(
                                sids_np, dtype=torch.long, device=device
                            ),
                        }
                        with torch.amp.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=amp_enabled,
                        ):
                            loss, st = train_mod(
                                qb,
                                step_mode="query",
                                batch_records=brecs,
                                slot_weights=(slot_weights if is_p else None),
                                cat_kl_weight=cat_kl_weight,
                                cat_margin_weight=cat_margin_weight,
                                cat_con_weight=cat_con_weight,
                            )
                        if is_p:
                            acc_pseudo += st["sid_nll"]
                            n_pseudo += 1
                        else:
                            acc_real += st["sid_nll"]
                            n_real += 1
                        acc_kl += st["cat_kl"]
                    (loss / float(grad_accum)).backward()

            if step < warmup_steps:
                sc = float(step + 1) / float(warmup_steps)
            else:
                prog = min(
                    1.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps)
                )
                sc = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
                    1.0 + math.cos(math.pi * prog)
                )
            for pg in optimizer.param_groups:
                pg["lr"] = lr * pg["lr_mult"] * sc
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if math.isfinite(float(gn)):
                optimizer.step()
                if ema is not None:
                    ema.update(model)
            step += 1

        if rank == 0:
            n_q_steps = max(n_real + n_pseudo, 1)
            print(
                f"[GROUNDING EP {ep:02d}/{epochs:02d}] lr={optimizer.param_groups[0]['lr']:.2e} "
                f"cat={acc_cat/max(n_cat,1):.3f} pseudo={acc_pseudo/max(n_pseudo,1):.3f} "
                f"real={acc_real/max(n_real,1):.3f} cat_kl={acc_kl/n_q_steps:.3f} "
                f"ep_s={time.perf_counter()-ep_t0:.1f}s total={time.perf_counter()-t_all:.0f}s",
                flush=True,
            )

    grounded_dir = Path(output_dir) / "grounded"
    if rank == 0:
        backup = None
        if ema is not None and ema.num_updates > 0:
            backup = ema.swap_in(model)
        try:
            grounded_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(grounded_dir))
            tokenizer.save_pretrained(str(grounded_dir))
        finally:
            if backup is not None:
                ema.swap_out(model, backup)
    if world > 1:
        dist.barrier()
    return grounded_dir
