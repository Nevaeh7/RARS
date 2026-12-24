"""ESCI pair training with query-level relevance distributions and catalog indexing."""

import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from rars.common import read_json, sha256

from .tree import PrefixCatalog

GRADES = {"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.0}
PROMPT = "<retrieval>"

_JP_SEG_RE = re.compile(
    r"[A-Za-z0-9]+(?:\.[0-9]+)?|[\u30a0-\u30ff]+|[\u4e00-\u9fff]+|[\u3040-\u309f]+"
)
_PUNCT_STRIP = ",.;:()[]{}|/\"'!?*-+~`&"


def parse_code(tokens):
    if len(tokens) != 4:
        raise ValueError("Expected four SID tokens")
    values = []
    for letter, token in zip("abcd", tokens):
        match = re.fullmatch(rf"<{letter}_(\d+)>", token)
        if not match or not 0 <= int(match[1]) < 256:
            raise ValueError(f"Invalid SID token: {token}")
        values.append(int(match[1]))
    return tuple(values)


def is_validation(query, fraction=0.1, seed=42):
    digest = hashlib.sha256(f"{seed}\0{query}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / (1 << 64) < fraction


def build_sid_token_table(tokenizer, device=None):
    """Map (depth, codeword) in [0..3] x [0..255] to atomic tokenizer IDs."""
    vocab = tokenizer.get_vocab()
    table = np.zeros((4, 256), dtype=np.int64)
    for depth, letter in enumerate("abcd"):
        for code in range(256):
            tok = f"<{letter}_{code}>"
            if tok in vocab:
                table[depth, code] = int(vocab[tok])
    tensor = torch.from_numpy(table)
    return tensor.to(device) if device is not None else tensor


def _tokenize_catalog_str(text: str, locale: str):
    if not text:
        return []
    if locale == "jp":
        return [tok for tok in _JP_SEG_RE.findall(text) if tok]
    out = []
    for word in text.split():
        word = word.strip(_PUNCT_STRIP)
        if word:
            out.append(word)
    return out


def synthesize_catalog_text(item_tuple, locale: str, rng) -> str:
    """Synthesize query-like or compact item text from static item.json metadata."""
    _, _, title, brand, color, bullet = item_tuple
    joiner = " "
    r = rng.random()

    if r < 0.25:
        parts = []
        if brand and brand.lower() not in title.lower()[: len(brand) + 6]:
            parts.append(brand)
        if title:
            parts.append(title[:160])
        if color and color.lower() not in title.lower():
            parts.append(color)
        txt = " ".join(parts)
    else:
        toks = _tokenize_catalog_str(title, locale)
        if r < 0.62 and len(toks) >= 2:
            min_len = min(3, len(toks))
            span_len = rng.randint(min_len, min(7, len(toks)))
            max_start = len(toks) - span_len
            if max_start > 0 and rng.random() < 0.70:
                start = rng.randint(0, max(0, max_start // 2))
            else:
                start = rng.randint(0, max_start) if max_start > 0 else 0
            span = toks[start : start + span_len]
            if (
                brand
                and rng.random() < 0.50
                and brand.lower() not in " ".join(span).lower()
            ):
                span = [brand] + span
            if (
                color
                and rng.random() < 0.20
                and color.lower() not in " ".join(span).lower()
            ):
                span = span + [color]
            txt = joiner.join(span)
        elif r < 0.85 and len(toks) >= 2:
            raw_pool = []
            if brand:
                raw_pool.extend(_tokenize_catalog_str(brand, locale))
            raw_pool.extend([t for t in toks if len(t) >= 3 or locale == "jp"])
            if color:
                raw_pool.extend(_tokenize_catalog_str(color, locale))
            pool, seen_low = [], set()
            for tok in raw_pool:
                low = tok.lower()
                if low not in seen_low:
                    seen_low.add(low)
                    pool.append(tok)
            if len(pool) < 2:
                pool = toks
            min_k = min(3, len(pool))
            k = rng.randint(min_k, min(6, len(pool)))
            idxs = sorted(rng.sample(range(len(pool)), k))
            picked = [pool[i] for i in idxs]
            if rng.random() < 0.25:
                rng.shuffle(picked)
            txt = joiner.join(picked)
        else:
            btoks = _tokenize_catalog_str(bullet, locale)
            if len(toks) >= 1 and len(btoks) >= 2:
                k1 = rng.randint(1, min(3, len(toks)))
                k2 = rng.randint(2, min(4, len(btoks)))
                s1 = toks[:k1]
                b_start = rng.randint(0, len(btoks) - k2)
                s2 = btoks[b_start : b_start + k2]
                picked = s1 + s2
                if (
                    brand
                    and rng.random() < 0.35
                    and brand.lower() not in " ".join(picked).lower()
                ):
                    picked = [brand] + picked
                txt = joiner.join(picked)
            else:
                txt = title[:120] if title else brand

    if rng.random() < 0.90:
        txt = txt.lower()
    return PROMPT + txt.strip()


class Catalog:
    def __init__(self, directory, index_path):
        self.directory = Path(directory)
        self.dataset = self.directory.name
        self.locale = self.dataset.split("_")[-1] if "_" in self.dataset else "us"
        self.product_to_id = read_json(self.directory / "product_id_to_index.json")
        self.indices = read_json(index_path)
        count = len(self.product_to_id)
        if set(self.product_to_id.values()) != set(range(count)) or set(
            self.indices
        ) != {str(i) for i in range(count)}:
            raise ValueError(
                "Product rows and SID rows must be identical contiguous IDs"
            )
        self.codes = np.asarray(
            [parse_code(self.indices[str(i)]) for i in range(count)], dtype=np.int64
        )
        self.prefix = PrefixCatalog(self.codes)
        raw_categories = read_json(self.directory / "product_categories.json")
        self.category_names = [{} for _ in range(3)]
        self.categories = {}
        # Assign category IDs in input order and save the mapping with each checkpoint.
        for product, path in raw_categories.items():
            if product not in self.product_to_id:
                raise ValueError(f"Unknown category product: {product}")
            result = []
            for depth, name in enumerate(path[:3]):
                mapping = self.category_names[depth]
                if name not in mapping:
                    mapping[name] = len(mapping)
                result.append(mapping[name])
            self.categories[product] = result
        self.category_sizes = [len(level) for level in self.category_names]
        if any(n == 0 for n in self.category_sizes):
            raise ValueError("Three nonempty category levels are required")
        self.category_items = defaultdict(list)
        sid_representatives = {}
        for product, path in self.categories.items():
            row = self.product_to_id[product]
            sid = tuple(self.indices[str(row)])
            sid_representatives[sid] = (row, path)
        # A shared SID uses the category path of its last catalog representative.
        for row, path in sid_representatives.values():
            if len(path) == 3:
                self.category_items[path[2]].append(row)

    def data_hashes(self):
        names = (
            "product_id_to_index.json",
            "product_categories.json",
            f"{self.dataset}.item.json",
        )
        return {name: sha256(self.directory / name) for name in names}

    def category_children(self):
        result = []
        for depth in (1, 2):
            groups = [set() for _ in range(self.category_sizes[depth - 1])]
            for path in self.categories.values():
                if len(path) > depth:
                    groups[path[depth - 1]].add(path[depth])
            result.append([sorted(group) for group in groups])
        return result

    def new_tokens(self):
        tokens = {PROMPT}
        tokens.update(token for sid in self.indices.values() for token in sid)
        tokens.update(
            f"<class_{d}_{i}>"
            for d, n in enumerate(self.category_sizes)
            for i in range(n)
        )
        return sorted(tokens)

    def documents(self, judgments):
        documents = {}
        for product, grade in judgments:
            product = str(product)
            if grade not in GRADES:
                raise ValueError(f"Unknown ESCI grade {grade}")
            if product not in self.product_to_id:
                raise ValueError(f"Judged product missing from catalog: {product}")
            if GRADES[grade] == 0 or len(self.categories.get(product, [])) < 3:
                continue
            row_id = self.product_to_id[product]
            row = dict(
                document=product,
                weight=GRADES[grade],
                category=self.categories[product],
                code=self.codes[row_id].tolist(),
                sid="".join(self.indices[str(row_id)]),
            )
            if product not in documents or row["weight"] > documents[product]["weight"]:
                documents[product] = row
        return sorted(documents.values(), key=lambda r: r["document"])

    def load_catalog_items(self):
        """Load static catalog metadata from item.json for multi-task SID indexing."""
        items_path = self.directory / f"{self.dataset}.item.json"
        if not items_path.is_file():
            return []
        raw_items = read_json(items_path)
        seen_idx = set()
        records = []
        for product, idx in self.product_to_id.items():
            idx_s = str(idx)
            if idx_s in seen_idx:
                continue
            meta = raw_items.get(idx_s)
            if not meta:
                continue
            cate = self.categories.get(str(product))
            if not cate or len(cate) < 3:
                continue
            seen_idx.add(idx_s)
            title = str(meta.get("product_title") or "").strip()
            brand = str(meta.get("product_brand") or "").strip()
            color = str(meta.get("product_color") or "").strip()
            bullet = str(meta.get("product_bullet_point") or "").strip()
            if not title and not brand:
                continue
            sid_tuple = tuple(int(v) for v in self.codes[idx])
            records.append(
                (
                    sid_tuple,
                    (int(cate[0]), int(cate[1]), int(cate[2])),
                    title[:240],
                    brand[:60],
                    color[:40],
                    bullet[:200],
                )
            )
        return records


class TrainDataset(Dataset):
    """Pair-level dataset with precomputed query-level tree and category targets."""

    def __init__(
        self,
        catalog: Catalog,
        tokenizer=None,
        *,
        split: str = "all",
        validation_fraction: float = 0.1,
        split_seed: int = 42,
        leaf_grade_power: float = 0.35,
        tree_grade_power: float = 1.0,
        max_length: int = 128,
        limit_queries: int = 0,
    ):
        raw = read_json(catalog.directory / f"{catalog.dataset}.train.json")
        self.catalog = catalog
        self.new_tokens = catalog.new_tokens()
        self.query_info = []
        self.records = self.query_info
        self.pairs = []

        legal_map = {}
        legal_rows = []

        def get_legal_id(prefix):
            lid = legal_map.get(prefix)
            if lid is not None:
                return lid
            ch = catalog.prefix.children(prefix)
            row = np.zeros(256, dtype=np.bool_)
            if ch:
                row[list(ch)] = True
            lid = len(legal_rows)
            legal_map[prefix] = lid
            legal_rows.append(row)
            return lid

        for query, judgments in raw.items():
            if split == "train" and is_validation(
                query, validation_fraction, split_seed
            ):
                continue
            if split == "valid" and not is_validation(
                query, validation_fraction, split_seed
            ):
                continue
            docs = catalog.documents(judgments)
            if not docs:
                continue

            qid = len(self.query_info)
            q_ids = (
                np.asarray(
                    tokenizer.encode(
                        PROMPT + query, truncation=True, max_length=max_length
                    ),
                    dtype=np.int64,
                )
                if tokenizer is not None
                else None
            )

            unique_cates = sorted({tuple(d["category"][:3]) for d in docs})
            cat_dist_raw = [defaultdict(float) for _ in range(3)]
            for d in docs:
                w = float(d["weight"])
                for depth in range(3):
                    cat_dist_raw[depth][int(d["category"][depth])] += w
            cat_dist = []
            for depth in range(3):
                tot_c = sum(cat_dist_raw[depth].values())
                c_ids = np.array(sorted(cat_dist_raw[depth].keys()), dtype=np.int64)
                c_ws = np.array(
                    [cat_dist_raw[depth][k] / tot_c for k in c_ids], dtype=np.float32
                )
                cat_dist.append((c_ids, c_ws))

            sid_w = defaultdict(float)
            for d in docs:
                sid_t = tuple(int(v) for v in d["code"])
                sid_w[sid_t] += float(d["weight"]) ** float(tree_grade_power)
            total_tw = sum(sid_w.values())
            tree_children = defaultdict(lambda: defaultdict(float))
            for sid_t, sw in sorted(sid_w.items()):
                mass = sw / total_tw
                for depth in range(4):
                    tree_children[sid_t[:depth]][sid_t[depth]] += mass

            tree_rows = []
            prefix_branch_info = {}
            for parent in sorted(tree_children.keys(), key=lambda p: (len(p), p)):
                cm = tree_children[parent]
                pmass = sum(cm.values())
                lid = get_legal_id(parent)
                p3 = (-1, -1, -1)
                if len(parent) == 1:
                    p3 = (parent[0], -1, -1)
                elif len(parent) == 2:
                    p3 = (parent[0], parent[1], -1)
                elif len(parent) == 3:
                    p3 = parent
                c_codes = sorted(cm.keys())
                c_probs = [cm[c] / pmass for c in c_codes]
                tree_rows.append((len(parent), p3, lid, pmass, c_codes, c_probs))
                prefix_branch_info[parent] = (lid, c_codes, c_probs)

            self.query_info.append(
                {
                    "raw_query": query,
                    "input_ids": q_ids,
                    "unique_cates": np.asarray(unique_cates, dtype=np.int64),
                    "cat_dist": cat_dist,
                    "tree_rows": tree_rows,
                    "prefix_branch_info": prefix_branch_info,
                }
            )

            for d in docs:
                sid_t = tuple(int(v) for v in d["code"])
                c3 = (int(d["category"][0]), int(d["category"][1]), int(d["category"][2]))
                w = float(d["weight"])
                pw = w ** float(leaf_grade_power) if leaf_grade_power != 0.0 else 1.0
                tw_pair = w ** float(tree_grade_power)
                self.pairs.append((qid, sid_t, c3, pw, tw_pair))

            if limit_queries and len(self.query_info) >= limit_queries:
                break

        if not self.query_info:
            raise ValueError(f"Empty {split} query split")

        mean_pw = sum(x[3] for x in self.pairs) / max(len(self.pairs), 1)
        mean_tw = sum(x[4] for x in self.pairs) / max(len(self.pairs), 1)
        self.pairs = [
            (q, s, c, pw / mean_pw, tw / mean_tw) for (q, s, c, pw, tw) in self.pairs
        ]
        self.legal_table = torch.from_numpy(np.stack(legal_rows, axis=0))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return self.pairs[index]


class Collator:
    """Deduplicates encoder inputs to unique queries per minibatch."""

    def __init__(
        self,
        dataset: TrainDataset,
        tokenizer,
        sid_table_cpu: np.ndarray,
        *,
        objective: str = "rars",
        pad_q_multiple: int = 8,
        query_drop_prob: float = 0.08,
        max_length: int = 128,
    ):
        self.qinfo = dataset.query_info
        self.tokenizer = tokenizer
        self.pad_token_id = int(tokenizer.pad_token_id)
        self.eos_id = int(tokenizer.eos_token_id)
        self.sid_table_cpu = sid_table_cpu
        self.objective = str(objective)
        self.pad_q_multiple = int(pad_q_multiple)
        self.query_drop_prob = float(query_drop_prob)
        self.max_length = int(max_length)

    def __call__(self, batch):
        batch_size = len(batch)
        qids = [x[0] for x in batch]
        sids = [x[1] for x in batch]
        pws = [x[3] for x in batch]
        tws = [x[4] for x in batch]

        seen_q = {}
        uniq_qids = []
        pair_to_uniq = np.empty(batch_size, dtype=np.int64)
        for b, q in enumerate(qids):
            u = seen_q.get(q)
            if u is None:
                u = len(uniq_qids)
                seen_q[q] = u
                uniq_qids.append(q)
            pair_to_uniq[b] = u
        num_uniq = len(uniq_qids)

        uniq_arrs = []
        for q in uniq_qids:
            arr = self.qinfo[q]["input_ids"]
            if arr is None:
                arr = np.asarray(
                    self.tokenizer.encode(
                        PROMPT + self.qinfo[q]["raw_query"],
                        truncation=True,
                        max_length=self.max_length,
                    ),
                    dtype=np.int64,
                )
            if self.query_drop_prob > 0.0:
                words = self.qinfo[q]["raw_query"].split()
                if len(words) > 2:
                    kept = [w for w in words if random.random() >= self.query_drop_prob]
                    if not kept:
                        kept = [random.choice(words)]
                    if len(kept) < len(words):
                        arr = np.asarray(
                            self.tokenizer.encode(
                                PROMPT + " ".join(kept),
                                truncation=True,
                                max_length=self.max_length,
                            ),
                            dtype=np.int64,
                        )
            uniq_arrs.append(arr)

        max_q = max(len(a) for a in uniq_arrs)
        if self.pad_q_multiple > 1:
            max_q = (
                (max_q + self.pad_q_multiple - 1) // self.pad_q_multiple
            ) * self.pad_q_multiple

        uniq_input_ids = np.full((num_uniq, max_q), self.pad_token_id, dtype=np.int64)
        uniq_attn_mask = np.zeros((num_uniq, max_q), dtype=np.int64)
        for u, arr in enumerate(uniq_arrs):
            length = len(arr)
            uniq_input_ids[u, :length] = arr
            uniq_attn_mask[u, :length] = 1

        max_gu = max(len(self.qinfo[q]["unique_cates"]) for q in uniq_qids)
        uniq_group_cates = np.full((num_uniq, 3, max_gu), -100, dtype=np.int64)
        uniq_soft_u = [[], [], []]
        uniq_soft_c = [[], [], []]
        uniq_soft_w = [[], [], []]
        for u, q in enumerate(uniq_qids):
            uc = self.qinfo[q]["unique_cates"]
            uniq_group_cates[u, :, : len(uc)] = uc.T
            cd = self.qinfo[q]["cat_dist"]
            for depth in range(3):
                c_ids, c_ws = cd[depth]
                uniq_soft_u[depth].extend([u] * len(c_ids))
                uniq_soft_c[depth].extend(c_ids.tolist())
                uniq_soft_w[depth].extend(c_ws.tolist())

        sid_4_tok_ids = np.empty((batch_size, 4), dtype=np.int64)
        target_5_tok_ids = np.empty((batch_size, 5), dtype=np.int64)
        for b, sid in enumerate(sids):
            for depth in range(4):
                tid = int(self.sid_table_cpu[depth, sid[depth]])
                sid_4_tok_ids[b, depth] = tid
                target_5_tok_ids[b, depth] = tid
            target_5_tok_ids[b, 4] = self.eos_id

        out = {
            "batch_size": batch_size,
            "num_uniq_q": num_uniq,
            "uniq_input_ids": torch.from_numpy(uniq_input_ids),
            "uniq_attention_mask": torch.from_numpy(uniq_attn_mask),
            "pair_to_uniq": torch.from_numpy(pair_to_uniq),
            "sid_4_tok_ids": torch.from_numpy(sid_4_tok_ids),
            "target_5_tok_ids": torch.from_numpy(target_5_tok_ids),
            "pair_weights": torch.tensor(pws, dtype=torch.float32),
            "ar_tree_weights": torch.tensor(tws, dtype=torch.float32),
            "uniq_group_cates": torch.from_numpy(uniq_group_cates),
            "uniq_soft_u": [torch.tensor(x, dtype=torch.long) for x in uniq_soft_u],
            "uniq_soft_c": [torch.tensor(x, dtype=torch.long) for x in uniq_soft_c],
            "uniq_soft_w": [torch.tensor(x, dtype=torch.float32) for x in uniq_soft_w],
        }

        if self.objective == "rars":
            t_qids, t_depths, t_parents, t_legal_ids, t_weights = [], [], [], [], []
            t_pos_rows, t_pos_codes, t_pos_probs = [], [], []
            row_idx = 0
            for u, q in enumerate(uniq_qids):
                for depth, p3, lid, pmass, c_codes, c_probs in self.qinfo[q][
                    "tree_rows"
                ]:
                    t_qids.append(u)
                    t_depths.append(depth)
                    t_parents.append(p3)
                    t_legal_ids.append(lid)
                    t_weights.append(pmass)
                    t_pos_rows.extend([row_idx] * len(c_codes))
                    t_pos_codes.extend(c_codes)
                    t_pos_probs.extend(c_probs)
                    row_idx += 1
            out.update(
                {
                    "tree_qids": torch.tensor(t_qids, dtype=torch.long),
                    "tree_depths": torch.tensor(t_depths, dtype=torch.long),
                    "tree_parents": torch.tensor(t_parents, dtype=torch.long),
                    "tree_legal_ids": torch.tensor(t_legal_ids, dtype=torch.long),
                    "tree_weights": torch.tensor(t_weights, dtype=torch.float32),
                    "tree_pos_rows": torch.tensor(t_pos_rows, dtype=torch.long),
                    "tree_pos_codes": torch.tensor(t_pos_codes, dtype=torch.long),
                    "tree_pos_probs": torch.tensor(t_pos_probs, dtype=torch.float32),
                }
            )
        else:
            ar_legal_ids = np.empty((batch_size, 4), dtype=np.int64)
            ar_pos_b = [[], [], [], []]
            ar_pos_c = [[], [], [], []]
            ar_pos_p = [[], [], [], []]
            for b, (q, sid) in enumerate(zip(qids, sids)):
                pbi = self.qinfo[q]["prefix_branch_info"]
                for depth in range(4):
                    lid, c_codes, c_probs = pbi[sid[:depth]]
                    ar_legal_ids[b, depth] = lid
                    ar_pos_b[depth].extend([b] * len(c_codes))
                    ar_pos_c[depth].extend(c_codes)
                    ar_pos_p[depth].extend(c_probs)
            out.update(
                {
                    "ar_legal_ids": torch.from_numpy(ar_legal_ids),
                    "ar_pos_b": [torch.tensor(x, dtype=torch.long) for x in ar_pos_b],
                    "ar_pos_c": [torch.tensor(x, dtype=torch.long) for x in ar_pos_c],
                    "ar_pos_p": [
                        torch.tensor(x, dtype=torch.float32) for x in ar_pos_p
                    ],
                }
            )
        return out


class CatalogBatchSampler:
    """Deterministic multi-rank infinite sampler for static catalog SID indexing."""

    def __init__(
        self,
        items,
        locale: str,
        tokenizer,
        sid_table_cpu: np.ndarray,
        *,
        rank: int = 0,
        world: int = 1,
        batch_size: int = 96,
        seed: int = 31337,
    ):
        self.items = items
        self.n = len(items)
        self.locale = locale
        self.tokenizer = tokenizer
        self.sid_table_cpu = sid_table_cpu
        self.eos_id = int(tokenizer.eos_token_id)
        self.rank = int(rank)
        self.world = int(world)
        self.batch_size = min(int(batch_size), max(1, self.n // max(1, self.world)))
        self.global_batch = self.batch_size * self.world
        self.seed = int(seed)
        self.rng = random.Random(self.seed + 10007 * self.rank)
        self.epoch = 0
        self.pos = 0
        self._reshuffle()

    def _reshuffle(self):
        gen = torch.Generator()
        gen.manual_seed(self.seed + 7919 * self.epoch)
        self.perm = torch.randperm(self.n, generator=gen).tolist()
        self.n_usable = (self.n // self.global_batch) * self.global_batch
        self.pos = 0
        self.epoch += 1

    def next_batch(self, device):
        if self.pos + self.global_batch > self.n_usable:
            self._reshuffle()
        start = self.pos + self.rank * self.batch_size
        self.pos += self.global_batch
        chosen = [self.items[i] for i in self.perm[start : start + self.batch_size]]
        texts = [synthesize_catalog_text(it, self.locale, self.rng) for it in chosen]
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=96, return_tensors="pt"
        )
        sid_labels = torch.tensor(
            [
                [
                    int(self.sid_table_cpu[0, it[0][0]]),
                    int(self.sid_table_cpu[1, it[0][1]]),
                    int(self.sid_table_cpu[2, it[0][2]]),
                    int(self.sid_table_cpu[3, it[0][3]]),
                    self.eos_id,
                ]
                for it in chosen
            ],
            dtype=torch.long,
        )
        cat_targets = torch.tensor(
            [[it[1][0], it[1][1], it[1][2]] for it in chosen], dtype=torch.long
        )
        return {
            "cat_input_ids": enc["input_ids"].to(device, non_blocking=True),
            "cat_attention_mask": enc["attention_mask"].to(device, non_blocking=True),
            "cat_sid_labels": sid_labels.to(device, non_blocking=True),
            "cat_targets": cat_targets.to(device, non_blocking=True),
        }
