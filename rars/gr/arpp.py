"""RARS-AR++: online beam-mined competing-tree training over semantic identifier hierarchies."""

from __future__ import annotations

import copy
import math
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from rars.common import fresh_directory, read_json, sha256, write_json

from .backbone import exact_chunked_ce, sharded_contrastive_loss
from .data import (
    PROMPT,
    Catalog,
    CatalogBatchSampler,
    build_sid_token_table,
    is_validation,
    synthesize_catalog_text,
)
from .grounding import (
    FastPrefixCompatibility,
    build_self_distill_cache,
    lookup_sparse_bias,
    run_deep_grounding,
)
from .model import model_class


class FastTrie:
    """Compact four-level SID trie over integer code tuples in [0..255]."""

    def __init__(self, codes: np.ndarray):
        self.d0: tuple[int, ...] = ()
        self.d1: dict[tuple[int, ...], tuple[int, ...]] = {}
        self.d2: dict[tuple[int, ...], tuple[int, ...]] = {}
        self.d3: dict[tuple[int, ...], tuple[int, ...]] = {}
        if len(codes) == 0:
            return
        s0: set[int] = set()
        s1: dict[tuple[int, ...], set[int]] = defaultdict(set)
        s2: dict[tuple[int, ...], set[int]] = defaultdict(set)
        s3: dict[tuple[int, ...], set[int]] = defaultdict(set)
        for row in np.asarray(codes, dtype=np.int64):
            a, b, c, d = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            s0.add(a)
            s1[(a,)].add(b)
            s2[(a, b)].add(c)
            s3[(a, b, c)].add(d)
        self.d0 = tuple(sorted(s0))
        self.d1 = {k: tuple(sorted(v)) for k, v in s1.items()}
        self.d2 = {k: tuple(sorted(v)) for k, v in s2.items()}
        self.d3 = {k: tuple(sorted(v)) for k, v in s3.items()}

    def children(self, depth: int, prefix: tuple[int, ...]) -> tuple[int, ...]:
        if depth == 0:
            return self.d0
        if depth == 1:
            return self.d1.get(prefix, ())
        if depth == 2:
            return self.d2.get(prefix, ())
        if depth == 3:
            return self.d3.get(prefix, ())
        return ()


class CategoryTrieIndex:
    """Cached category-union tries over a Catalog."""

    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.full_trie = FastTrie(catalog.codes)
        self._cache: dict[tuple[int, ...], FastTrie] = {}

    def union_trie(self, categories) -> FastTrie:
        key = tuple(sorted({int(c) for c in categories}))
        if not key:
            return self.full_trie
        trie = self._cache.get(key)
        if trie is None:
            rows = []
            for cat_id in key:
                rows.extend(self.catalog.category_items.get(cat_id, ()))
            if not rows:
                trie = self.full_trie
            else:
                trie = FastTrie(self.catalog.codes[np.asarray(rows, dtype=np.int64)])
            if len(self._cache) >= 512:
                self._cache.clear()
            self._cache[key] = trie
        return trie


def _extract_cache_layers(sub_cache):
    """Extract per-layer (key, value) tensors from a DynamicCache."""
    if hasattr(sub_cache, "layers"):
        return [(layer.keys, layer.values) for layer in sub_cache.layers]
    return list(zip(sub_cache.key_cache, sub_cache.value_cache))


def _clone_detach_cache(past_kv):
    """Deep-copy detached EncoderDecoderCache or legacy tuple cache."""
    if isinstance(past_kv, EncoderDecoderCache):
        sa = DynamicCache()
        ca = DynamicCache()
        for idx, (k, v) in enumerate(_extract_cache_layers(past_kv.self_attention_cache)):
            if k is not None:
                sa.update(k.detach().clone(), v.detach().clone(), idx)
        for idx, (k, v) in enumerate(_extract_cache_layers(past_kv.cross_attention_cache)):
            if k is not None:
                ca.update(k.detach().clone(), v.detach().clone(), idx)
        out = EncoderDecoderCache(sa, ca)
        for idx, val in getattr(past_kv, "is_updated", {}).items():
            out.is_updated[idx] = val
        return out
    return tuple(tuple(t.detach().clone() for t in layer) for layer in past_kv)


def _select_cache_indices(past_kv, indices: torch.Tensor):
    """Select beam rows from an EncoderDecoderCache or tuple cache."""
    if isinstance(past_kv, EncoderDecoderCache):
        if hasattr(past_kv, "batch_select_indices"):
            past_kv.batch_select_indices(indices)
            return past_kv
        if hasattr(past_kv, "reorder_cache"):
            past_kv.reorder_cache(indices)
            return past_kv
        sa = DynamicCache()
        ca = DynamicCache()
        for idx, (k, v) in enumerate(_extract_cache_layers(past_kv.self_attention_cache)):
            if k is not None:
                sa.update(k.index_select(0, indices), v.index_select(0, indices), idx)
        for idx, (k, v) in enumerate(_extract_cache_layers(past_kv.cross_attention_cache)):
            if k is not None:
                ca.update(k.index_select(0, indices), v.index_select(0, indices), idx)
        out = EncoderDecoderCache(sa, ca)
        for idx, val in getattr(past_kv, "is_updated", {}).items():
            out.is_updated[idx] = val
        return out
    return tuple(tuple(t.index_select(0, indices) for t in layer) for layer in past_kv)


class _ChunkedExactGatherLogP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_scaled, lm_weight, gather_ids, chunk_size: int):
        n_rows = hidden_scaled.shape[0]
        k_cols = gather_ids.shape[1]
        dtype_mm = hidden_scaled.dtype
        w_mm = lm_weight.to(dtype_mm)
        out = torch.empty((n_rows, k_cols), device=hidden_scaled.device, dtype=torch.float32)
        lse_all = torch.empty((n_rows, 1), device=hidden_scaled.device, dtype=torch.float32)
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            logits = F.linear(hidden_scaled[start:end], w_mm)
            lse = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
            lse_all[start:end] = lse
            out[start:end] = logits.gather(1, gather_ids[start:end]).float() - lse
        ctx.save_for_backward(hidden_scaled, lm_weight, gather_ids, lse_all)
        ctx.chunk_size = chunk_size
        return out

    @staticmethod
    def backward(ctx, grad_out):
        hidden_scaled, lm_weight, gather_ids, lse_all = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        n_rows = hidden_scaled.shape[0]
        dtype_mm = hidden_scaled.dtype
        w_mm = lm_weight.to(dtype_mm)
        grad_out_f = grad_out.float()
        grad_sum = grad_out_f.sum(dim=-1, keepdim=True)
        grad_h = torch.empty_like(hidden_scaled) if ctx.needs_input_grad[0] else None
        grad_w = (
            torch.zeros_like(lm_weight, dtype=torch.float32)
            if ctx.needs_input_grad[1]
            else None
        )
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            h_c = hidden_scaled[start:end]
            g_c = gather_ids[start:end]
            logits = F.linear(h_c, w_mm).float()
            grad_logits = -torch.exp(logits - lse_all[start:end]) * grad_sum[start:end]
            grad_logits.scatter_add_(1, g_c, grad_out_f[start:end])
            gl_mm = grad_logits.to(dtype_mm)
            if grad_h is not None:
                grad_h[start:end] = torch.matmul(gl_mm, w_mm)
            if grad_w is not None:
                grad_w.add_(torch.matmul(gl_mm.T, h_c).float())
        if grad_w is not None:
            grad_w = grad_w.to(lm_weight.dtype)
        return grad_h, grad_w, None, None


def chunked_exact_gather_logp(
    hidden_scaled: torch.Tensor,
    lm_weight: torch.Tensor,
    gather_ids: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    if hidden_scaled.shape[0] == 0:
        return hidden_scaled.new_empty((0, gather_ids.shape[1]), dtype=torch.float32)
    return _ChunkedExactGatherLogP.apply(
        hidden_scaled, lm_weight, gather_ids, int(chunk_size)
    )


def _chunk_sid_logp_no_grad(
    h_scaled: torch.Tensor,
    lm_weight: torch.Tensor,
    sid_ids_1d: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    n_rows = h_scaled.shape[0]
    k_cols = sid_ids_1d.shape[0]
    out = torch.empty((n_rows, k_cols), device=h_scaled.device, dtype=torch.float32)
    w_mm = lm_weight.to(h_scaled.dtype)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        logits = F.linear(h_scaled[start:end], w_mm)
        lse = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
        out[start:end] = logits.index_select(-1, sid_ids_1d).float() - lse
    return out


def load_arpp_records(
    catalog: Catalog,
    *,
    split: str = "all",
    validation_fraction: float = 0.0,
    split_seed: int = 42,
    limit_queries: int = 0,
) -> list[dict]:
    """Load query-level RARS-AR++ training records, including judged irrelevant items."""
    raw = read_json(catalog.directory / f"{catalog.dataset}.train.json")
    sid_to_cat: dict[tuple[int, ...], list[int]] = {}
    for product, path in catalog.categories.items():
        if len(path) >= 3:
            row = catalog.product_to_id[product]
            sid_to_cat[tuple(int(v) for v in catalog.codes[row])] = path[:3]

    records = []
    for query, judgments in raw.items():
        if split == "train" and is_validation(query, validation_fraction, split_seed):
            continue
        if split == "valid" and not is_validation(query, validation_fraction, split_seed):
            continue
        docs = catalog.documents(judgments)
        if not docs:
            continue

        pos_map: dict[tuple[int, ...], float] = {}
        pos_grade_map: dict[tuple[int, ...], float] = {}
        cat_dist = [defaultdict(float) for _ in range(3)]
        for doc in docs:
            sid_t = tuple(int(v) for v in doc["code"])
            w = float(doc["weight"])
            pos_map[sid_t] = pos_map.get(sid_t, 0.0) + w
            pos_grade_map[sid_t] = max(pos_grade_map.get(sid_t, 0.0), w)
            for d in range(3):
                cat_dist[d][int(doc["category"][d])] += w

        tot_w = sum(pos_map.values())
        pos_sids = sorted(pos_map.keys())
        pos_masses = [pos_map[s] / tot_w for s in pos_sids]
        pos_grades = [pos_grade_map[s] for s in pos_sids]

        prefix_masses = [defaultdict(float) for _ in range(4)]
        for s, m in zip(pos_sids, pos_masses):
            prefix_masses[0][(s[0],)] += m
            prefix_masses[1][(s[0], s[1])] += m
            prefix_masses[2][(s[0], s[1], s[2])] += m
            prefix_masses[3][s] += m

        pos_set = set(pos_sids)
        neg_set: set[tuple[int, ...]] = set()
        for product, grade in judgments:
            if grade != "I":
                continue
            pid = str(product)
            if pid not in catalog.product_to_id:
                continue
            row_id = catalog.product_to_id[pid]
            ns = tuple(int(v) for v in catalog.codes[row_id])
            if ns not in pos_set:
                neg_set.add(ns)
        neg_sids = sorted(neg_set)

        pos_c1 = set(cat_dist[1].keys())
        pos_c2 = set(cat_dist[2].keys())
        same_cat_neg: set[tuple[int, ...]] = set()
        cross_c1: set[int] = set()
        cross_c2: set[int] = set()
        for ns in neg_sids:
            cate = sid_to_cat.get(ns)
            if cate and len(cate) >= 3:
                if cate[2] in pos_c2:
                    same_cat_neg.add(ns)
                else:
                    cross_c2.add(int(cate[2]))
                if cate[1] not in pos_c1:
                    cross_c1.add(int(cate[1]))

        records.append(
            {
                "raw_query": query,
                "pos_sids": pos_sids,
                "pos_masses": pos_masses,
                "pos_grades": pos_grades,
                "prefix_masses": [dict(pm) for pm in prefix_masses],
                "cat_dist": [dict(cd) for cd in cat_dist],
                "neg_sids": neg_sids,
                "same_cat_neg_set": same_cat_neg,
                "cross_neg_cats": ([], sorted(cross_c1), sorted(cross_c2)),
            }
        )
        if limit_queries and len(records) >= limit_queries:
            break
    if not records:
        raise ValueError("No trainable RARS-AR++ queries found")
    return records


@torch.no_grad()
def mine_beam_candidates(
    model,
    enc_hidden: torch.Tensor,
    enc_mask: torch.Tensor,
    first_h: torch.Tensor,
    past_kv,
    cat_logits_c2: torch.Tensor,
    batch_records: list[dict],
    trie_index: CategoryTrieIndex,
    sid_table: torch.Tensor,
    *,
    mine_beam: int = 32,
    mine_trie: str = "pred_plus_pos",
    category_top_k: int = 3,
    use_bf16: bool = True,
    lm_chunk: int = 512,
    mine_eval_mode: bool = True,
):
    """Collect high-scoring competing prefixes at depths 1..4 from the current decoder."""
    was_training = model.training
    if mine_eval_mode and was_training:
        model.eval()
    try:
        batch_size = enc_hidden.shape[0]
        device = enc_hidden.device
        amp_enabled = use_bf16 and device.type == "cuda"

        if mine_trie == "full":
            tries = [trie_index.full_trie] * batch_size
        else:
            k_cat = min(max(category_top_k, 5), cat_logits_c2.shape[-1])
            top_c = torch.topk(
                cat_logits_c2.detach().float(), k=k_cat, dim=-1
            ).indices.cpu().tolist()
            tries = []
            for b in range(batch_size):
                if mine_trie == "hybrid" and (b % 2 == 1):
                    tries.append(trie_index.full_trie)
                    continue
                cats = list(top_c[b][:category_top_k])
                if mine_trie in ("pred_plus_pos", "hybrid"):
                    cats.extend(batch_records[b]["cat_dist"][2].keys())
                elif mine_trie == "pred_c5":
                    cats = list(top_c[b][:5])
                trie_b = trie_index.union_trie(cats)
                if not trie_b.d0:
                    trie_b = trie_index.full_trie
                tries.append(trie_b)

        cur_codes = [[()] for _ in range(batch_size)]
        cur_scores_cpu = [np.zeros(1, dtype=np.float32) for _ in range(batch_size)]
        beam_offsets = list(range(batch_size + 1))

        cur_h = first_h.detach()
        cur_enc = enc_hidden.detach()
        cur_mask = enc_mask
        cur_kv = _clone_detach_cache(past_kv)

        mined = [[[] for _ in range(4)] for _ in range(batch_size)]

        for depth in range(4):
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
            ):
                h_scaled = model.scale_decoder_hidden(cur_h)
                logp_256 = _chunk_sid_logp_no_grad(
                    h_scaled, model.lm_head.weight, sid_table[depth], chunk_size=lm_chunk
                )
            logp_np = logp_256.cpu().numpy()

            next_codes_all = []
            next_scores_all = []
            gather_parent_rows = []
            gather_next_codes = []
            new_offsets = [0]

            for b in range(batch_size):
                rs, re_ = beam_offsets[b], beam_offsets[b + 1]
                trie_b = tries[b]
                q_logp = logp_np[rs:re_]
                q_prev = cur_scores_cpu[b]
                q_prefs = cur_codes[b]

                cand_p = []
                cand_c = []
                for li, pref in enumerate(q_prefs):
                    ch = trie_b.children(depth, pref)
                    if ch:
                        cand_p.extend([li] * len(ch))
                        cand_c.extend(ch)
                if not cand_p:
                    ch = trie_index.full_trie.children(depth, q_prefs[0])
                    cand_p = [0] * len(ch)
                    cand_c = list(ch)

                p_arr = np.asarray(cand_p, dtype=np.int64)
                c_arr = np.asarray(cand_c, dtype=np.int64)
                cand_scores = q_prev[p_arr] + q_logp[p_arr, c_arr]

                n_cand = cand_scores.shape[0]
                k_keep = min(mine_beam, n_cand)
                if k_keep < n_cand:
                    part = np.argpartition(-cand_scores, k_keep - 1)[:k_keep]
                    order = part[np.argsort(-cand_scores[part])]
                else:
                    order = np.argsort(-cand_scores)

                sel_p = p_arr[order]
                sel_c = c_arr[order]
                sel_s = cand_scores[order]

                new_prefs = [
                    q_prefs[int(pi)] + (int(ci),) for pi, ci in zip(sel_p, sel_c)
                ]
                mined[b][depth] = new_prefs
                next_codes_all.append(new_prefs)
                next_scores_all.append(sel_s)

                if depth < 3:
                    gather_parent_rows.extend((rs + sel_p).tolist())
                    gather_next_codes.extend(sel_c.tolist())
                    new_offsets.append(new_offsets[-1] + k_keep)

            if depth == 3:
                break

            cur_codes = next_codes_all
            cur_scores_cpu = next_scores_all
            beam_offsets = new_offsets

            parent_tensor = torch.tensor(
                gather_parent_rows, device=device, dtype=torch.long
            )
            tok_code_tensor = torch.tensor(
                gather_next_codes, device=device, dtype=torch.long
            )
            next_input_ids = (
                sid_table[depth].index_select(0, tok_code_tensor).unsqueeze(1)
            )

            cur_kv = _select_cache_indices(cur_kv, parent_tensor)
            cur_enc = cur_enc.index_select(0, parent_tensor)
            cur_mask = cur_mask.index_select(0, parent_tensor)

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
            ):
                dec_out = model.decoder(
                    input_ids=next_input_ids,
                    past_key_values=cur_kv,
                    encoder_hidden_states=cur_enc,
                    encoder_attention_mask=cur_mask,
                    use_cache=True,
                    return_dict=True,
                )
            cur_h = dec_out.last_hidden_state[:, -1, :]
            cur_kv = dec_out.past_key_values

        return mined
    finally:
        if mine_eval_mode and was_training:
            model.train()


def build_candidate_trees(
    batch_records: list[dict],
    mined_per_query: list,
    *,
    include_eos: bool = True,
    grade_power: float = 1.0,
    leaf_grade_power: float = 0.0,
    include_judged_neg: bool = True,
) -> list[dict]:
    """Union mined beam candidates with all ground-truth relevant prefixes into prefix-closed trees."""
    eff_leaf_p = leaf_grade_power if leaf_grade_power > 0.0 else grade_power
    trees = []
    for rec, mined in zip(batch_records, mined_per_query):
        if grade_power == 1.0:
            pm = rec["prefix_masses"]
        else:
            raw_sw = defaultdict(float)
            for s, w in zip(rec["pos_sids"], rec["pos_masses"]):
                raw_sw[s] = w**grade_power
            tot = sum(raw_sw.values())
            pm = [defaultdict(float) for _ in range(4)]
            for s, w in raw_sw.items():
                m = w / tot
                pm[0][(s[0],)] += m
                pm[1][(s[0], s[1])] += m
                pm[2][(s[0], s[1], s[2])] += m
                pm[3][s] += m

        grades_src = rec.get("pos_grades")
        if eff_leaf_p != grade_power:
            raw_lw = {}
            if grades_src is not None:
                for s, m_orig, g in zip(rec["pos_sids"], rec["pos_masses"], grades_src):
                    raw_lw[s] = (
                        (float(g) ** eff_leaf_p)
                        * max(m_orig, 1e-6)
                        / max(float(g), 1e-6)
                    )
            else:
                for s, w in zip(rec["pos_sids"], rec["pos_masses"]):
                    raw_lw[s] = w**eff_leaf_p
            ltot = sum(raw_lw.values())
            leaf_pm = {s: v / max(ltot, 1e-12) for s, v in raw_lw.items()}
        else:
            leaf_pm = pm[3]

        grade_map = {}
        if grades_src is not None:
            for s, g in zip(rec["pos_sids"], grades_src):
                grade_map[s] = float(g)
        else:
            for s in rec["pos_sids"]:
                grade_map[s] = 2.0

        sets: list[set[tuple[int, ...]]] = [set(), set(), set(), set()]
        for d in range(4):
            sets[d].update(mined[d])
            sets[d].update(pm[d].keys())
        if include_judged_neg:
            neg_sids = rec.get("neg_sids")
            if neg_sids:
                sets[3].update(neg_sids)
        for d in (3, 2, 1):
            for p in sets[d]:
                sets[d - 1].add(p[:-1])

        levels = [sorted(sets[d]) for d in range(4)]
        pack_depths_max = 4 if include_eos else 3
        node_to_pack_idx: dict[tuple[int, ...], int] = {}
        pack_nodes: list[tuple[int, ...]] = []
        for d in range(pack_depths_max):
            for p in levels[d]:
                node_to_pack_idx[p] = len(pack_nodes)
                pack_nodes.append(p)

        level_parent_idx = []
        level_child_code = []
        level_target_mass = []
        level_pack_parent = []

        idx_maps = [{p: i for i, p in enumerate(levels[d])} for d in range(4)]
        for d in range(4):
            p_idx, c_code, t_mass, pp_idx = [], [], [], []
            pm_d = leaf_pm if d == 3 else pm[d]
            for p in levels[d]:
                c_code.append(p[-1])
                t_mass.append(pm_d.get(p, 0.0))
                if d == 0:
                    p_idx.append(0)
                    pp_idx.append(-1)
                else:
                    par = p[:-1]
                    p_idx.append(idx_maps[d - 1][par])
                    pp_idx.append(node_to_pack_idx[par])
            level_parent_idx.append(p_idx)
            level_child_code.append(c_code)
            level_target_mass.append(t_mass)
            level_pack_parent.append(pp_idx)

        trees.append(
            {
                "levels": levels,
                "pack_nodes": pack_nodes,
                "node_to_pack_idx": node_to_pack_idx,
                "level_parent_idx": level_parent_idx,
                "level_child_code": level_child_code,
                "level_target_mass": level_target_mass,
                "level_pack_parent": level_pack_parent,
                "leaf_grades": [grade_map.get(p, 0.0) for p in levels[3]],
            }
        )
    return trees


def tree_packed_decoder_forward(
    model,
    enc_hidden: torch.Tensor,
    enc_mask: torch.Tensor,
    past_kv,
    trees: list[dict],
    sid_table: torch.Tensor,
    *,
    use_grad_checkpoint: bool = False,
    pad_multiple: int = 32,
) -> torch.Tensor:
    """Run one single packed T5/mT5 decoder call for all internal tree nodes of the batch."""
    batch_size = enc_hidden.shape[0]
    device = enc_hidden.device
    latent = model.num_latent_steps
    raw_max = max((len(t["pack_nodes"]) for t in trees), default=0)
    if raw_max == 0:
        return enc_hidden.new_empty((batch_size, 0, enc_hidden.shape[-1]))
    m_max = (
        ((raw_max + pad_multiple - 1) // pad_multiple) * pad_multiple
        if pad_multiple > 1
        else raw_max
    )

    tok_codes = np.zeros((batch_size, m_max), dtype=np.int64)
    depths = np.ones((batch_size, m_max), dtype=np.int64)
    allowed = np.zeros((batch_size, m_max, latent + m_max), dtype=np.bool_)
    allowed[:, :, :latent] = True

    for b, t in enumerate(trees):
        nodes = t["pack_nodes"]
        n2i = t["node_to_pack_idx"]
        for i, path in enumerate(nodes):
            d = len(path)
            tok_codes[b, i] = path[-1]
            depths[b, i] = d
            for k in range(1, d + 1):
                allowed[b, i, latent + n2i[path[:k]]] = True

    tok_codes_t = torch.as_tensor(tok_codes, device=device)
    depths_t = torch.as_tensor(depths, device=device)
    allowed_t = torch.as_tensor(allowed, device=device)

    input_ids = sid_table[(depths_t - 1).clamp(0, 3), tok_codes_t]

    q_pos = latent + depths_t - 1
    k_pos = torch.cat(
        [
            torch.arange(latent, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1),
            q_pos,
        ],
        dim=1,
    )
    rel_pos = k_pos[:, None, :] - q_pos[:, :, None]

    self_attn_0 = model.decoder.block[0].layer[0].SelfAttention
    buckets = self_attn_0._relative_position_bucket(
        rel_pos,
        bidirectional=False,
        num_buckets=self_attn_0.relative_attention_num_buckets,
        max_distance=self_attn_0.relative_attention_max_distance,
    )
    bias = self_attn_0.relative_attention_bias(buckets).permute(0, 3, 1, 2)
    bias = bias.masked_fill(~allowed_t[:, None, :, :], torch.finfo(bias.dtype).min)

    def _run_decoder(inputs_embeds, enc_h, enc_m, pos_bias, *kv_flat):
        n_layers = len(model.decoder.block)
        s_cache = DynamicCache()
        c_cache = DynamicCache()
        for idx in range(n_layers):
            s_cache.update(kv_flat[4 * idx], kv_flat[4 * idx + 1], idx)
            c_cache.update(kv_flat[4 * idx + 2], kv_flat[4 * idx + 3], idx)
        kv_copy = EncoderDecoderCache(s_cache, c_cache)
        for idx in range(n_layers):
            kv_copy.is_updated[idx] = True

        def _override_bias(_module, args, kwargs):
            kwargs["position_bias"] = pos_bias
            return args, kwargs

        handle = self_attn_0.register_forward_pre_hook(_override_bias, with_kwargs=True)
        try:
            out = model.decoder(
                inputs_embeds=inputs_embeds,
                past_key_values=kv_copy,
                encoder_hidden_states=enc_h,
                encoder_attention_mask=enc_m,
                use_cache=True,
                return_dict=True,
            )
        finally:
            handle.remove()
        return out.last_hidden_state

    kv_tensors = []
    if isinstance(past_kv, EncoderDecoderCache):
        sa_layers = _extract_cache_layers(past_kv.self_attention_cache)
        ca_layers = _extract_cache_layers(past_kv.cross_attention_cache)
        for (sk, sv), (ck, cv) in zip(sa_layers, ca_layers):
            kv_tensors.extend([sk, sv, ck, cv])
    else:
        for layer in past_kv:
            kv_tensors.extend([layer[0], layer[1], layer[2], layer[3]])

    inputs_embeds = model.shared(input_ids)
    if use_grad_checkpoint and model.training:
        return checkpoint(
            _run_decoder,
            inputs_embeds,
            enc_hidden,
            enc_mask,
            bias,
            *kv_tensors,
            use_reentrant=False,
        )
    return _run_decoder(inputs_embeds, enc_hidden, enc_mask, bias, *kv_tensors)


class OnlineSelfTeacher:
    """Online self-teacher combining frozen autoregressive scores with catalog compatibility."""

    def __init__(
        self,
        ref_model,
        catalog: Catalog,
        trie_index: CategoryTrieIndex,
        sid_table: torch.Tensor,
        sid_table_cpu: np.ndarray,
        *,
        k_lex: int = 16,
        df_ratio: float = 0.22,
        comp_weight: float = 2.0,
        lexical_weight: float = 4.5,
        teacher_depth_weights=(0.6, 1.2, 1.6, 2.6),
        sib_weight: float = 1.0,
        sib_depth_weights=(0.6, 1.2, 1.5, 2.2),
        sib_temp: float = 1.0,
        pseudo_teacher_temp: float = 0.70,
        lm_chunk: int = 256,
        max_parents_per_q: int = 96,
        real_margin_mse: bool = True,
        mask_real_i_sib: bool = True,
        real_pos_sib_boost: float = 0.25,
    ):
        self.ref_model = ref_model
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad_(False)

        self.catalog = catalog
        self.trie_index = trie_index
        self.sid_table = sid_table
        self.sid_table_cpu = sid_table_cpu
        self.comp_weight = float(comp_weight)
        self.teacher_dw = [float(x) for x in teacher_depth_weights]
        self.sib_weight = float(sib_weight)
        self.sib_dw = [float(x) for x in sib_depth_weights]
        self.sib_temp = max(float(sib_temp), 0.15)
        self.pseudo_teacher_temp = max(float(pseudo_teacher_temp), 0.15)
        self.lm_chunk = int(lm_chunk)
        self.max_parents_per_q = int(max_parents_per_q)
        self.real_margin_mse = bool(real_margin_mse)
        self.mask_real_i_sib = bool(mask_real_i_sib)
        self.real_pos_sib_boost = float(real_pos_sib_boost)

        self.compat = FastPrefixCompatibility(
            catalog,
            max_lexical_features=int(k_lex),
            lexical_weight=float(lexical_weight),
            max_lexical_df_ratio=float(df_ratio),
            unicode_nfkc=True,
            enable_measurements=True,
            enable_negation=False,
        )
        self.assignments = self.compat.assignments
        self._trie_row_cache: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] = {}

    def _prefix_scores(self, query: str):
        return self.compat.prefix_scores_for_query(query)

    def _children_rows(self, depth: int, prefix: tuple[int, ...]):
        key = (depth, prefix)
        cached = self._trie_row_cache.get(key)
        if cached is not None:
            return cached
        children = self.trie_index.full_trie.children(depth, prefix)
        if not children:
            return None, None
        k2r = self.assignments[depth].key_to_row
        ch_arr = np.asarray(children, dtype=np.int64)
        rows_arr = np.asarray(
            [k2r.get(prefix + (int(c),), -1) for c in children], dtype=np.int64
        )
        if len(self._trie_row_cache) >= 200000:
            self._trie_row_cache.clear()
        self._trie_row_cache[key] = (ch_arr, rows_arr)
        return ch_arr, rows_arr

    @staticmethod
    def _build_real_prefix_sets(rec: dict):
        pos_grade = [{}, {}, {}, {}]
        p_sids = rec.get("pos_sids") or ()
        p_grades = rec.get("pos_grades") or [2.0] * len(p_sids)
        for s, g in zip(p_sids, p_grades):
            gf = float(g)
            for d in range(4):
                pref = s[: d + 1]
                if gf > pos_grade[d].get(pref, 0.0):
                    pos_grade[d][pref] = gf
        pure_neg = [set(), set(), set(), set()]
        for ns in rec.get("neg_sids") or ():
            for d in range(4):
                pref = ns[: d + 1]
                if pref not in pos_grade[d]:
                    pure_neg[d].add(pref)
        return pos_grade, pure_neg

    @staticmethod
    def build_monotonic_real_teacher_scores(
        leaves: list[tuple[int, ...]],
        pos_gmap: dict[tuple[int, ...], float],
        neg_set: set[tuple[int, ...]],
        teacher_scores: np.ndarray,
    ):
        """Build rank-monotonic teacher scores respecting ESCI grades (E > S > C > Unjudged > I)."""
        n_l = len(leaves)
        centered = teacher_scores - float(np.median(teacher_scores))
        clipped = np.clip(centered, -2.0, 2.0)
        ts_real = np.empty(n_l, dtype=np.float64)
        for i_l, u in enumerate(leaves):
            g = pos_gmap.get(u, -1.0)
            sc_c = float(clipped[i_l])
            if g >= 2.5:
                ts_real[i_l] = 4.5 + 0.30 * sc_c
            elif g >= 1.5:
                ts_real[i_l] = 2.5 + 0.30 * sc_c
            elif g > 0.0:
                ts_real[i_l] = 1.0 + 0.25 * sc_c
            elif u in neg_set:
                ts_real[i_l] = -4.5 + 0.15 * sc_c
            else:
                ts_real[i_l] = min(0.25, 0.20 * sc_c)
        return ts_real

    def _compute_ref_leaf_cum_lp(self, ref_first_h, ref_packed_h, trees):
        device = ref_first_h.device
        n_q = len(trees)
        parent_to_edges = defaultdict(list)
        for pi, t in enumerate(trees):
            for d in range(4):
                for ci, (pp, code) in enumerate(
                    zip(t["level_pack_parent"][d], t["level_child_code"][d])
                ):
                    parent_to_edges[(pi, pp)].append((d, ci, code))

        active_parents = list(parent_to_edges.keys())
        n_parents = len(active_parents)
        max_k = max(len(parent_to_edges[k]) for k in active_parents)

        gather_ids_np = np.zeros((n_parents, max_k), dtype=np.int64)
        root_rows, root_p = [], []
        pack_rows, pack_p, pack_n = [], [], []
        q_depth_flat_idx = [[[] for _ in range(4)] for _ in range(n_q)]

        for row_i, (pi, pp) in enumerate(active_parents):
            if pp == -1:
                root_rows.append(row_i)
                root_p.append(pi)
            else:
                pack_rows.append(row_i)
                pack_p.append(pi)
                pack_n.append(pp)
            base = row_i * max_k
            for slot_j, (d, ci, code) in enumerate(parent_to_edges[(pi, pp)]):
                gather_ids_np[row_i, slot_j] = int(self.sid_table_cpu[d, code])
                q_depth_flat_idx[pi][d].append((ci, base + slot_j))

        parent_h = ref_first_h.new_empty((n_parents, ref_first_h.shape[-1]))
        if root_rows:
            parent_h[torch.tensor(root_rows, device=device)] = ref_first_h[
                torch.tensor(root_p, device=device)
            ]
        if pack_rows:
            parent_h[torch.tensor(pack_rows, device=device)] = ref_packed_h[
                torch.tensor(pack_p, device=device), torch.tensor(pack_n, device=device)
            ]

        gather_ids = torch.as_tensor(gather_ids_np, device=device)
        parent_h_scaled = self.ref_model.scale_decoder_hidden(parent_h)
        parent_logp = chunked_exact_gather_logp(
            parent_h_scaled,
            self.ref_model.lm_head.weight,
            gather_ids,
            chunk_size=self.lm_chunk,
        )
        flat_logp = parent_logp.reshape(-1)

        prev_cum_all = None
        prev_offsets = [0] * (n_q + 1)
        for d in range(4):
            idx_list = []
            p_global_list = []
            offsets = [0]
            for pi, t in enumerate(trees):
                pairs = q_depth_flat_idx[pi][d]
                pairs.sort(key=lambda x: x[0])
                idx_list.extend(x[1] for x in pairs)
                if d > 0:
                    poff = prev_offsets[pi]
                    p_global_list.extend(poff + par_i for par_i in t["level_parent_idx"][d])
                offsets.append(offsets[-1] + len(pairs))
            step_lp = flat_logp.index_select(
                0, torch.tensor(idx_list, dtype=torch.long, device=device)
            )
            if d == 0:
                cum_all = step_lp
            else:
                cum_all = (
                    prev_cum_all.index_select(
                        0, torch.tensor(p_global_list, dtype=torch.long, device=device)
                    )
                    + step_lp
                )
            prev_cum_all = cum_all
            prev_offsets = offsets

        cum_cpu = prev_cum_all.float().cpu().numpy()
        return [cum_cpu[prev_offsets[pi] : prev_offsets[pi + 1]] for pi in range(n_q)]

    def rescore_and_sibling_kl(
        self,
        student_model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        stu_first_h: torch.Tensor,
        stu_packed_h: torch.Tensor,
        batch_records: list[dict],
        trees: list[dict],
        *,
        query_weights: list[float] | None = None,
        use_bf16: bool = True,
    ):
        device = stu_packed_h.device
        zero = stu_packed_h.new_zeros((), dtype=torch.float32)
        amp_enabled = use_bf16 and device.type == "cuda"
        batch_size = len(batch_records)
        if batch_size == 0:
            return zero, {"sib": 0.0, "sib_n": 0.0}

        psc_list = [self._prefix_scores(rec["raw_query"]) for rec in batch_records]
        real_prefix_info = {}
        if self.mask_real_i_sib or self.real_pos_sib_boost > 0.0:
            for b, rec in enumerate(batch_records):
                if not rec.get("_is_pseudo", False):
                    real_prefix_info[b] = self._build_real_prefix_sets(rec)

        with torch.no_grad():
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
            ):
                ref_enc_h = self.ref_model.encoder(
                    input_ids=input_ids, attention_mask=attention_mask, return_dict=True
                ).last_hidden_state
                ref_first_h, ref_past_kv, _ = self.ref_model.latent_rollout(
                    ref_enc_h, attention_mask, return_cat_emb=False
                )
                ref_packed_h = tree_packed_decoder_forward(
                    self.ref_model,
                    ref_enc_h,
                    attention_mask,
                    ref_past_kv,
                    trees,
                    self.sid_table,
                    use_grad_checkpoint=False,
                    pad_multiple=32,
                )
                ref_leaf_lps = self._compute_ref_leaf_cum_lp(
                    ref_first_h, ref_packed_h, trees
                )

        cw = self.comp_weight
        tau = self.pseudo_teacher_temp
        for rec, t, psc, ref_lp in zip(batch_records, trees, psc_list, ref_leaf_lps):
            is_pseudo = bool(rec.get("_is_pseudo", False))
            if (not is_pseudo) and (not self.real_margin_mse):
                continue
            leaves = t["levels"][3]
            n_l = len(leaves)
            if n_l == 0:
                continue
            teacher_scores = ref_lp.astype(np.float64, copy=True)
            if psc is not None:
                for d in range(4):
                    w_d = cw * self.teacher_dw[d]
                    if w_d == 0.0:
                        continue
                    k2r_d = self.assignments[d].key_to_row
                    rows_d = np.asarray(
                        [k2r_d.get(u if d == 3 else u[: d + 1], -1) for u in leaves],
                        dtype=np.int64,
                    )
                    teacher_scores += w_d * lookup_sparse_bias(psc, d, rows_d)
            if is_pseudo:
                t["leaf_teacher_scores"] = teacher_scores.tolist()
                ex = np.exp((teacher_scores - teacher_scores.max()) / tau)
                ex = ex / max(float(ex.sum()), 1e-12)
                pm = [defaultdict(float) for _ in range(4)]
                for u, wf in zip(leaves, ex):
                    wf = float(wf)
                    pm[0][(u[0],)] += wf
                    pm[1][(u[0], u[1])] += wf
                    pm[2][(u[0], u[1], u[2])] += wf
                    pm[3][u] += wf
                for d in range(4):
                    raw_m = [float(pm[d].get(pref, 0.0)) for pref in t["levels"][d]]
                    sm = sum(raw_m)
                    if sm > 1e-12:
                        t["level_target_mass"][d] = [x / sm for x in raw_m]
            else:
                pos_gmap = {}
                for ps, pg in zip(rec["pos_sids"], rec["pos_grades"]):
                    pos_gmap[ps] = max(pos_gmap.get(ps, 0.0), float(pg))
                neg_set = set(rec.get("neg_sids") or ())
                ts_real = self.build_monotonic_real_teacher_scores(
                    leaves, pos_gmap, neg_set, teacher_scores
                )
                t["leaf_teacher_scores"] = ts_real.tolist()

        if self.sib_weight <= 0.0:
            return zero, {"sib": 0.0, "sib_n": 0.0}

        total_sib = zero
        n_total_parents = 0
        cw = self.comp_weight

        for d in (0, 1, 2, 3):
            dw_sib = self.sib_dw[d]
            w_bias_d = cw * self.teacher_dw[d]
            if dw_sib <= 0.0 or w_bias_d <= 0.0:
                continue

            stu_b_list = []
            pack_list = []
            pw_list = []
            ch_list = []
            bias_list = []
            i_mask_list = []

            for b, (t, psc) in enumerate(zip(trees, psc_list)):
                if psc is None:
                    continue
                if d == 0:
                    prefs = [()]
                    masses = [1.0]
                else:
                    prefs = t["levels"][d - 1]
                    masses = t["level_target_mass"][d - 1]
                    if not prefs:
                        continue
                if len(prefs) > self.max_parents_per_q:
                    order = np.argsort(masses)[::-1][: self.max_parents_per_q]
                    cand_iter = [(prefs[i], masses[i]) for i in order]
                else:
                    cand_iter = list(zip(prefs, masses))
                max_m = max(float(max((m for _, m in cand_iter), default=1.0)), 1e-6)
                n2p = t["node_to_pack_idx"]
                rinfo = real_prefix_info.get(b)
                pos_g_d = rinfo[0][d] if rinfo is not None else None
                pure_neg_d = rinfo[1][d] if rinfo is not None else None

                for pref, m_val in cand_iter:
                    ch_arr, rows_arr = self._children_rows(d, pref)
                    if ch_arr is None or ch_arr.size < 2:
                        continue
                    b_vals = (w_bias_d * lookup_sparse_bias(psc, d, rows_arr)).astype(
                        np.float32
                    )
                    i_codes = None
                    if rinfo is not None:
                        if self.mask_real_i_sib and pure_neg_d:
                            ic = [
                                int(c)
                                for c in ch_arr
                                if (pref + (int(c),)) in pure_neg_d
                            ]
                            if ic and len(ic) < ch_arr.size:
                                i_codes = ic
                        if self.real_pos_sib_boost > 0.0 and pos_g_d:
                            for idx_c, c in enumerate(ch_arr):
                                g_c = pos_g_d.get(pref + (int(c),), 0.0)
                                if g_c > 0.0:
                                    b_vals[idx_c] += float(self.real_pos_sib_boost) * (
                                        g_c / 3.0
                                    )
                    if (i_codes is None) and float(b_vals.max() - b_vals.min()) < 0.05:
                        continue
                    pack_idx = -1 if d == 0 else n2p.get(pref)
                    if pack_idx is None:
                        continue
                    qw_b = float(query_weights[b]) if query_weights is not None else 1.0
                    stu_b_list.append(b)
                    pack_list.append(pack_idx)
                    pw_list.append(qw_b * (0.20 + 0.80 * (float(m_val) / max_m)))
                    ch_list.append(ch_arr)
                    bias_list.append(b_vals)
                    i_mask_list.append(i_codes)

            n_rows = len(stu_b_list)
            if n_rows == 0:
                continue
            n_total_parents += n_rows

            valid_mask_np = np.zeros((n_rows, 256), dtype=np.bool_)
            tgt_valid_np = np.zeros((n_rows, 256), dtype=np.bool_)
            bias_256_np = np.zeros((n_rows, 256), dtype=np.float32)
            for row_i, (ch_arr, b_vals, ic) in enumerate(
                zip(ch_list, bias_list, i_mask_list)
            ):
                valid_mask_np[row_i, ch_arr] = True
                tgt_valid_np[row_i, ch_arr] = True
                bias_256_np[row_i, ch_arr] = b_vals
                if ic:
                    for c_neg in ic:
                        tgt_valid_np[row_i, c_neg] = False
                        bias_256_np[row_i, c_neg] = 0.0

            stu_b_t = torch.tensor(stu_b_list, dtype=torch.long, device=device)
            pack_t = torch.tensor(pack_list, dtype=torch.long, device=device)
            pw_t = torch.tensor(pw_list, dtype=torch.float32, device=device)
            valid_mask = torch.as_tensor(valid_mask_np, device=device)
            tgt_valid_mask = torch.as_tensor(tgt_valid_np, device=device)
            bias_256 = torch.as_tensor(bias_256_np, device=device)
            sid_ids_d = self.sid_table[d]

            stu_h = stu_first_h[stu_b_t] if d == 0 else stu_packed_h[stu_b_t, pack_t]
            stu_h_scaled = student_model.scale_decoder_hidden(stu_h)
            w_stu_d = student_model.lm_head.weight.index_select(0, sid_ids_d)
            stu_logits = F.linear(stu_h_scaled, w_stu_d.to(stu_h_scaled.dtype)).float()
            stu_logp = F.log_softmax(stu_logits.masked_fill(~valid_mask, -1e9), dim=-1)

            with torch.no_grad():
                ref_h = (
                    ref_first_h[stu_b_t] if d == 0 else ref_packed_h[stu_b_t, pack_t]
                )
                ref_h_scaled = self.ref_model.scale_decoder_hidden(ref_h)
                w_ref_d = self.ref_model.lm_head.weight.index_select(0, sid_ids_d)
                ref_logits = F.linear(ref_h_scaled.float(), w_ref_d.float())
                ref_logp = F.log_softmax(
                    ref_logits.masked_fill(~valid_mask, -1e9), dim=-1
                )
                tgt_logits = ref_logp + (bias_256 / self.sib_temp)
                tgt_masked = tgt_logits.masked_fill(~tgt_valid_mask, -1e9)
                tgt_p = torch.where(
                    tgt_valid_mask,
                    F.softmax(tgt_masked, dim=-1),
                    torch.zeros_like(tgt_masked),
                )
                tgt_logp = F.log_softmax(tgt_masked, dim=-1)

            kl_terms = torch.where(
                tgt_valid_mask, tgt_p * (tgt_logp - stu_logp), torch.zeros_like(tgt_p)
            )
            loss_d = (pw_t * kl_terms.sum(dim=-1)).sum() / pw_t.sum().clamp_min(1e-6)
            total_sib = total_sib + dw_sib * loss_d

        sib_loss = self.sib_weight * total_sib
        return sib_loss, {
            "sib": float(sib_loss.detach()),
            "sib_n": float(n_total_parents) / max(batch_size, 1),
        }


def compute_rars_arpp_loss(
    model,
    first_h: torch.Tensor,
    packed_h: torch.Tensor,
    trees: list[dict],
    sid_table_cpu: np.ndarray,
    eos_id: int,
    *,
    batch_records: list[dict] | None = None,
    depth_weights=(1.0, 1.0, 1.0, 1.0),
    temperatures=(1.0, 1.0, 1.0, 1.0),
    include_eos: bool = True,
    pair_weight: float = 0.8,
    pair_margin: float = 0.5,
    pair_temp: float = 1.5,
    pair_dcg_lambda: bool = True,
    margin_mse_weight: float = 0.35,
    margin_mse_scale: float = 0.6,
    i_neg_weight: float = 0.30,
    i_neg_div_ratio: float = 0.35,
    i_neg_temp: float = 2.0,
    i_neg_margin: float = 1.0,
    i_neg_div_margin: float = 0.5,
    i_same_cat_mult: float = 1.5,
    query_weights: list[float] | None = None,
    lm_chunk: int = 256,
):
    """Compute competing-tree KL, pairwise/margin-MSE ranking, and prefix-safe irrelevant-item margins."""
    batch_size = first_h.shape[0]
    device = first_h.device

    parent_to_edges = defaultdict(list)
    for b, t in enumerate(trees):
        for d in range(4):
            for ci, (pp, code) in enumerate(
                zip(t["level_pack_parent"][d], t["level_child_code"][d])
            ):
                parent_to_edges[(b, pp)].append((d, ci, code))
        if include_eos:
            for ci, p in enumerate(t["levels"][3]):
                leaf_pi = t["node_to_pack_idx"][p]
                parent_to_edges[(b, leaf_pi)].append((4, ci, -1))

    active_parents = list(parent_to_edges.keys())
    n_parents = len(active_parents)
    max_k = max(len(parent_to_edges[k]) for k in active_parents)

    gather_ids_np = np.zeros((n_parents, max_k), dtype=np.int64)
    root_rows, root_b = [], []
    pack_rows, pack_b, pack_p = [], [], []
    q_depth_flat_idx = [
        [[] for _ in range(5 if include_eos else 4)] for _ in range(batch_size)
    ]

    for row_i, (b, pp) in enumerate(active_parents):
        if pp == -1:
            root_rows.append(row_i)
            root_b.append(b)
        else:
            pack_rows.append(row_i)
            pack_b.append(b)
            pack_p.append(pp)
        base = row_i * max_k
        for slot_j, (d, ci, code) in enumerate(parent_to_edges[(b, pp)]):
            gather_ids_np[row_i, slot_j] = (
                eos_id if d == 4 else int(sid_table_cpu[d, code])
            )
            q_depth_flat_idx[b][d].append((ci, base + slot_j))

    parent_h = first_h.new_empty((n_parents, first_h.shape[-1]))
    if root_rows:
        parent_h[torch.tensor(root_rows, device=device)] = first_h[
            torch.tensor(root_b, device=device)
        ]
    if pack_rows:
        parent_h[torch.tensor(pack_rows, device=device)] = packed_h[
            torch.tensor(pack_b, device=device), torch.tensor(pack_p, device=device)
        ]

    gather_ids = torch.as_tensor(gather_ids_np, device=device)
    parent_h_scaled = model.scale_decoder_hidden(parent_h)
    parent_logp = chunked_exact_gather_logp(
        parent_h_scaled,
        model.lm_head.weight,
        gather_ids,
        chunk_size=lm_chunk,
    )
    flat_logp = parent_logp.reshape(-1)

    total_ctree_loss = first_h.new_zeros((), dtype=torch.float32)
    depth_losses = [0.0, 0.0, 0.0, 0.0]
    total_pair = first_h.new_zeros((), dtype=torch.float32)
    total_mmse = first_h.new_zeros((), dtype=torch.float32)
    total_ineg = first_h.new_zeros((), dtype=torch.float32)
    qw = (
        [1.0] * batch_size
        if query_weights is None
        else [float(x) for x in query_weights]
    )
    qw_sum = max(sum(qw), 1e-6)

    prev_cum_all = None
    prev_offsets = [0] * (batch_size + 1)
    step_lp_by_depth = []
    offsets_by_depth = []
    final_scores_all = None
    final_eos_lp_all = None

    for d in range(4):
        idx_list = []
        p_global_list = []
        target_list = []
        offsets = [0]
        for b, t in enumerate(trees):
            pairs = q_depth_flat_idx[b][d]
            pairs.sort(key=lambda x: x[0])
            idx_list.extend(x[1] for x in pairs)
            tm = np.asarray(t["level_target_mass"][d], dtype=np.float32)
            s_tm = float(tm.sum())
            if s_tm > 0:
                tm = tm / s_tm
            target_list.append(tm)
            if d > 0:
                poff = prev_offsets[b]
                p_global_list.extend(poff + pi for pi in t["level_parent_idx"][d])
            offsets.append(offsets[-1] + len(pairs))

        idx_t = torch.tensor(idx_list, dtype=torch.long, device=device)
        step_lp = flat_logp.index_select(0, idx_t)
        step_lp_by_depth.append(step_lp)
        offsets_by_depth.append(offsets)

        if d == 0:
            cum_all = step_lp
        else:
            p_t = torch.tensor(p_global_list, dtype=torch.long, device=device)
            cum_all = prev_cum_all.index_select(0, p_t) + step_lp

        scores_all = cum_all
        eos_lp_all = None
        if d == 3 and include_eos:
            eos_list = []
            for b in range(batch_size):
                ep = q_depth_flat_idx[b][4]
                ep.sort(key=lambda x: x[0])
                eos_list.extend(x[1] for x in ep)
            eos_lp_all = flat_logp.index_select(
                0, torch.tensor(eos_list, dtype=torch.long, device=device)
            )
            scores_all = cum_all + eos_lp_all
        if d == 3:
            final_scores_all = scores_all
            final_eos_lp_all = eos_lp_all

        target_all = torch.as_tensor(np.concatenate(target_list), device=device)
        tau = float(temperatures[d])
        w_d = float(depth_weights[d])

        kl_sum_d = first_h.new_zeros((), dtype=torch.float32)
        for b in range(batch_size):
            wb = qw[b]
            s0, s1 = offsets[b], offsets[b + 1]
            sc = scores_all[s0:s1]
            tg = target_all[s0:s1]
            pm = tg > 0
            lq = F.log_softmax(sc / tau, dim=0)
            kl_b = (tg[pm] * (tg[pm].clamp_min(1e-30).log() - lq[pm])).sum()
            kl_sum_d = kl_sum_d + wb * kl_b

            if d == 3:
                if pair_weight > 0.0:
                    if pair_dcg_lambda and ("leaf_teacher_scores" in trees[b]):
                        ts = torch.as_tensor(
                            trees[b]["leaf_teacher_scores"],
                            device=device,
                            dtype=torch.float32,
                        )
                        if ts.numel() > 1 and float(ts.max() - ts.min()) > 0.3:
                            order = torch.argsort(ts, descending=True)
                            ranks = torch.empty_like(order, dtype=torch.float32)
                            ranks[order] = torch.arange(
                                ts.numel(), device=device, dtype=torch.float32
                            )
                            disc = 1.0 / torch.log2(ranks + 2.0)
                            diff_ts = ts.unsqueeze(1) - ts.unsqueeze(0)
                            pmask = (ranks < 24.0).unsqueeze(1) & (diff_ts > 0.25)
                            if pmask.any():
                                w_dcg = (disc.unsqueeze(1) - disc.unsqueeze(0)).clamp_min(
                                    0.05
                                )
                                w_ij = (w_dcg * diff_ts.clamp_max(6.0))[pmask]
                                diff_s = (sc.unsqueeze(1) - sc.unsqueeze(0))[pmask]
                                pair_b = (
                                    w_ij * F.softplus((pair_margin - diff_s) / pair_temp)
                                ).sum() / w_ij.sum().clamp_min(1e-6)
                                total_pair = total_pair + wb * pair_b / qw_sum
                    else:
                        g_t = torch.as_tensor(
                            trees[b]["leaf_grades"], device=device, dtype=torch.float32
                        )
                        diff_g = g_t.unsqueeze(1) - g_t.unsqueeze(0)
                        pmask = diff_g > 0.25
                        if pmask.any():
                            gain = torch.pow(2.0, g_t) - 1.0
                            w_ij = (gain.unsqueeze(1) - gain.unsqueeze(0))[pmask]
                            diff_s = (sc.unsqueeze(1) - sc.unsqueeze(0))[pmask]
                            pair_b = (
                                w_ij * F.softplus((pair_margin - diff_s) / pair_temp)
                            ).sum() / w_ij.sum().clamp_min(1e-6)
                            total_pair = total_pair + wb * pair_b / qw_sum
                if margin_mse_weight > 0.0 and ("leaf_teacher_scores" in trees[b]):
                    ts = torch.as_tensor(
                        trees[b]["leaf_teacher_scores"],
                        device=device,
                        dtype=torch.float32,
                    )
                    n_l = ts.numel()
                    if n_l > 1 and float(ts.max() - ts.min()) > 0.3:
                        k_sel = min(24, n_l)
                        top_t = torch.topk(ts, k_sel).indices
                        top_s = torch.topk(sc.detach(), k_sel).indices
                        act = torch.unique(torch.cat([top_t, top_s]))
                        ts_a = ts.index_select(0, act)
                        sc_a = sc.index_select(0, act)
                        ord_a = torch.argsort(ts_a, descending=True)
                        rk_a = torch.empty_like(ord_a, dtype=torch.float32)
                        rk_a[ord_a] = torch.arange(
                            act.numel(), device=device, dtype=torch.float32
                        )
                        dt_a = ts_a.unsqueeze(1) - ts_a.unsqueeze(0)
                        amask = (rk_a < 24.0).unsqueeze(1) & (dt_a > 0.25)
                        if amask.any():
                            target_ds = float(margin_mse_scale) * dt_a[amask].clamp_max(
                                8.0
                            )
                            pred_ds = (sc_a.unsqueeze(1) - sc_a.unsqueeze(0))[amask]
                            w_a = (
                                (1.0 / torch.log2(rk_a + 2.0))
                                .unsqueeze(1)
                                .expand_as(dt_a)[amask]
                            )
                            mmse_b = (
                                w_a
                                * F.smooth_l1_loss(
                                    pred_ds, target_ds, beta=1.0, reduction="none"
                                )
                            ).sum() / w_a.sum().clamp_min(1e-6)
                            total_mmse = total_mmse + wb * mmse_b / qw_sum

        kl_mean_d = kl_sum_d / qw_sum
        total_ctree_loss = total_ctree_loss + w_d * kl_mean_d
        depth_losses[d] = float(kl_mean_d.detach())
        prev_cum_all = cum_all
        prev_offsets = offsets

    if i_neg_weight > 0.0 and batch_records is not None and final_scores_all is not None:
        div_ratio = min(max(float(i_neg_div_ratio), 0.0), 1.0)
        i_temp = max(float(i_neg_temp), 0.25)
        for b, (rec, t) in enumerate(zip(batch_records, trees)):
            wb = qw[b]
            if wb <= 0.0 or rec.get("_is_pseudo", False):
                continue
            neg_sids = rec.get("neg_sids")
            if not neg_sids:
                continue
            neg_set = set(neg_sids)
            same_set = rec.get("same_cat_neg_set") or set()
            leaves = t["levels"][3]
            pos_local_idx, pos_weights = [], []
            neg_local_idx, neg_weights = [], []
            tm3 = t["level_target_mass"][3]
            gr3 = t["leaf_grades"]
            for j, u in enumerate(leaves):
                if gr3[j] > 0.0 and tm3[j] > 0.0:
                    pos_local_idx.append(j)
                    pos_weights.append(float(tm3[j]))
                elif u in neg_set:
                    neg_local_idx.append(j)
                    neg_weights.append(
                        float(i_same_cat_mult) if u in same_set else 1.0
                    )
            if not pos_local_idx or not neg_local_idx:
                continue

            pos_prefs = [set(p[: d + 1] for p in rec["pos_sids"]) for d in range(4)]
            anc_idx = [[], [], [], []]
            div_depths = []
            pidx3 = t["level_parent_idx"][3]
            pidx2 = t["level_parent_idx"][2]
            pidx1 = t["level_parent_idx"][1]
            for j in neg_local_idx:
                u = leaves[j]
                d_div = 0
                for d in range(4):
                    if u[: d + 1] in pos_prefs[d]:
                        d_div = d + 1
                    else:
                        break
                d_div = min(d_div, 3)
                div_depths.append(d_div)
                i3 = j
                i2 = pidx3[i3]
                i1 = pidx2[i2]
                i0 = pidx1[i1]
                anc_idx[0].append(offsets_by_depth[0][b] + i0)
                anc_idx[1].append(offsets_by_depth[1][b] + i1)
                anc_idx[2].append(offsets_by_depth[2][b] + i2)
                anc_idx[3].append(offsets_by_depth[3][b] + i3)

            step_lps = torch.stack(
                [
                    step_lp_by_depth[d].index_select(
                        0, torch.tensor(anc_idx[d], dtype=torch.long, device=device)
                    )
                    for d in range(4)
                ],
                dim=1,
            )
            dd_t = torch.tensor(div_depths, dtype=torch.long, device=device)
            suffix_mask = torch.arange(4, device=device).unsqueeze(0) >= dd_t.unsqueeze(
                1
            )
            safe_step_lps = torch.where(suffix_mask, step_lps, step_lps.detach())
            s_neg_safe = safe_step_lps.sum(dim=1)
            if include_eos and final_eos_lp_all is not None:
                s_neg_safe = s_neg_safe + final_eos_lp_all.index_select(
                    0, torch.tensor(anc_idx[3], dtype=torch.long, device=device)
                )

            s0_leaf = offsets_by_depth[3][b]
            sc_pos = final_scores_all.index_select(
                0,
                torch.tensor(
                    [s0_leaf + i for i in pos_local_idx],
                    dtype=torch.long,
                    device=device,
                ),
            )
            w_pos = torch.tensor(pos_weights, dtype=torch.float32, device=device)
            w_pos = w_pos / w_pos.sum().clamp_min(1e-12)
            w_neg = torch.tensor(neg_weights, dtype=torch.float32, device=device)
            w_neg = w_neg / w_neg.sum().clamp_min(1e-12)

            diff_path = (
                s_neg_safe.unsqueeze(0) - sc_pos.unsqueeze(1)
            ) / i_temp + float(i_neg_margin)
            l_path_b = (
                w_pos.unsqueeze(1) * w_neg.unsqueeze(0) * F.softplus(diff_path)
            ).sum()

            l_div_b = l_path_b.new_zeros(())
            if div_ratio > 0.0:
                par_pos_nodes = [defaultdict(list) for _ in range(4)]
                for d in range(4):
                    tmd = t["level_target_mass"][d]
                    for pi, pref in enumerate(t["levels"][d]):
                        if tmd[pi] > 0.0:
                            par_pos_nodes[d][pref[:-1]].append((pi, float(tmd[pi])))
                div_terms = []
                div_ws = []
                for k_i, (j, d_div) in enumerate(zip(neg_local_idx, div_depths)):
                    u = leaves[j]
                    sib_pos = par_pos_nodes[d_div].get(u[:d_div])
                    if not sib_pos:
                        continue
                    off_d = offsets_by_depth[d_div][b]
                    p_ids = torch.tensor(
                        [off_d + x[0] for x in sib_pos], dtype=torch.long, device=device
                    )
                    p_ws = torch.tensor(
                        [x[1] for x in sib_pos], dtype=torch.float32, device=device
                    )
                    p_ws = p_ws / p_ws.sum().clamp_min(1e-12)
                    pos_sib_lp = (
                        p_ws * step_lp_by_depth[d_div].index_select(0, p_ids)
                    ).sum()
                    neg_div_lp = step_lps[k_i, d_div]
                    div_terms.append(
                        F.softplus(
                            (neg_div_lp - pos_sib_lp) / i_temp + float(i_neg_div_margin)
                        )
                    )
                    div_ws.append(neg_weights[k_i])
                if div_terms:
                    dw_t = torch.tensor(div_ws, dtype=torch.float32, device=device)
                    l_div_b = (dw_t * torch.stack(div_terms)).sum() / dw_t.sum().clamp_min(
                        1e-12
                    )
            l_ineg_b = (1.0 - div_ratio) * l_path_b + div_ratio * l_div_b
            total_ineg = total_ineg + wb * l_ineg_b / qw_sum

    loss = (
        total_ctree_loss
        + pair_weight * total_pair
        + margin_mse_weight * total_mmse
        + float(i_neg_weight) * total_ineg
    )
    return loss, {
        "ctree": float(total_ctree_loss.detach()),
        "kl_d1": depth_losses[0],
        "kl_d2": depth_losses[1],
        "kl_d3": depth_losses[2],
        "kl_d4": depth_losses[3],
        "pair": float(total_pair.detach()),
        "mmse": float(total_mmse.detach()),
        "ineg": float(total_ineg.detach()),
        "avg_nodes": sum(len(t["pack_nodes"]) for t in trees) / max(batch_size, 1),
    }


def compute_category_loss(
    model,
    cat_logits: list[torch.Tensor],
    cat_embs: list[torch.Tensor],
    batch_records: list[dict],
    *,
    cat_kl_weight: float = 0.20,
    cat_con_weight: float = 0.05,
    cat_margin_weight: float = 0.20,
    i_cat_margin_weight: float = 0.08,
    cat_temperature: float = 0.1,
    query_weights: list[float] | None = None,
    world: int = 1,
):
    """Compute category soft KL, margin, contrastive, and cross-category negative losses."""
    batch_size = cat_logits[0].shape[0]
    device = cat_logits[0].device
    qw = (
        np.ones(batch_size, dtype=np.float32)
        if query_weights is None
        else np.asarray(query_weights, dtype=np.float32)
    )
    qw_sum = max(float(qw.sum()), 1e-6)
    total_kl = cat_logits[0].new_zeros((), dtype=torch.float32)
    total_con = cat_logits[0].new_zeros((), dtype=torch.float32)
    total_margin = cat_logits[0].new_zeros((), dtype=torch.float32)
    total_i_cat = cat_logits[0].new_zeros((), dtype=torch.float32)

    for d in range(3):
        logits_d = cat_logits[d].float()
        logp_d = F.log_softmax(logits_d, dim=-1)
        pos_lists = []
        max_g = 0
        b_idx, c_idx, w_vals, qw_vals = [], [], [], []
        for b, rec in enumerate(batch_records):
            wb = float(qw[b])
            cd = rec["cat_dist"][d]
            ids = list(cd.keys())
            ws = np.asarray(list(cd.values()), dtype=np.float32)
            ws = ws / max(float(ws.sum()), 1e-12)
            pos_lists.append(ids if wb > 0.0 else [])
            if wb > 0.0 and len(ids) > max_g:
                max_g = len(ids)
            if wb > 0.0:
                b_idx.extend([b] * len(ids))
                c_idx.extend(ids)
                w_vals.extend(ws.tolist())
                qw_vals.extend([wb] * len(ids))

        if not b_idx:
            continue
        b_t = torch.tensor(b_idx, dtype=torch.long, device=device)
        c_t = torch.tensor(c_idx, dtype=torch.long, device=device)
        w_t = torch.tensor(w_vals, dtype=torch.float32, device=device)
        qw_t = torch.tensor(qw_vals, dtype=torch.float32, device=device)
        kl_d = (
            qw_t * w_t * (w_t.clamp_min(1e-30).log() - logp_d[b_t, c_t])
        ).sum() / qw_sum
        total_kl = total_kl + kl_d

        if cat_margin_weight > 0.0:
            pos_mask = torch.zeros_like(logits_d, dtype=torch.bool)
            pos_mask[b_t, c_t] = True
            k_neg = min(8, logits_d.shape[-1] - 1)
            if k_neg > 0:
                neg_top = (
                    logits_d.masked_fill(pos_mask, -1e9).topk(k_neg, dim=-1).values
                )
                pos_scores = logits_d[b_t, c_t].unsqueeze(1)
                m_loss = (
                    (
                        (qw_t * w_t).unsqueeze(1)
                        * F.softplus(neg_top[b_t] - pos_scores + 0.5)
                    )
                    .mean(dim=1)
                    .sum()
                    / qw_sum
                )
                total_margin = total_margin + m_loss

        if i_cat_margin_weight > 0.0 and d >= 1:
            ib_list, ic_list, iw_list = [], [], []
            for b, rec in enumerate(batch_records):
                wb = float(qw[b])
                if wb <= 0.0 or rec.get("_is_pseudo", False) or (not pos_lists[b]):
                    continue
                cnc = rec.get("cross_neg_cats")
                if not cnc or not cnc[d]:
                    continue
                chosen = cnc[d] if len(cnc[d]) <= 6 else random.sample(cnc[d], 6)
                inv_k = wb / float(len(chosen))
                ib_list.extend([b] * len(chosen))
                ic_list.extend(chosen)
                iw_list.extend([inv_k] * len(chosen))
            if ib_list:
                pos_mean_b = logits_d.new_zeros((batch_size,), dtype=torch.float32)
                pos_mean_b.scatter_add_(0, b_t, w_t * logits_d[b_t, c_t])
                ib_t = torch.tensor(ib_list, dtype=torch.long, device=device)
                ic_t = torch.tensor(ic_list, dtype=torch.long, device=device)
                iw_t = torch.tensor(iw_list, dtype=torch.float32, device=device)
                d_mult = 1.5 if d == 2 else 0.5
                i_cat_d = (
                    d_mult
                    * (
                        iw_t
                        * F.softplus(logits_d[ib_t, ic_t] - pos_mean_b[ib_t] + 0.7)
                    ).sum()
                    / qw_sum
                )
                total_i_cat = total_i_cat + i_cat_d

        if cat_con_weight > 0.0 and max_g > 0:
            group_ids = np.full((batch_size, max_g), -100, dtype=np.int64)
            for b, ids in enumerate(pos_lists):
                if ids:
                    group_ids[b, : len(ids)] = ids
            class_w = model.category_heads[d].classifier.weight
            total_con = (
                total_con
                + sharded_contrastive_loss(
                    cat_embs[d],
                    torch.as_tensor(group_ids, device=device),
                    class_w,
                    temperature=cat_temperature,
                    world=world,
                )
                / 3.0
            )

    loss = (
        cat_kl_weight * total_kl
        + cat_con_weight * total_con
        + cat_margin_weight * total_margin
        + i_cat_margin_weight * total_i_cat
    )
    return loss, {
        "cat_kl": float(total_kl.detach()),
        "cat_con": float(total_con.detach()),
        "cat_margin": float(total_margin.detach()),
        "i_cat": float(total_i_cat.detach()),
    }


class RARSARPPTrainingModule(nn.Module):
    """Training wrapper for RARS-AR++ competing-tree supervision and catalog indexing."""

    def __init__(
        self,
        base_model,
        trie_index: CategoryTrieIndex,
        sid_table: torch.Tensor,
        sid_table_cpu: np.ndarray,
        eos_id: int,
        arpp_cfg: dict,
        *,
        self_teacher: OnlineSelfTeacher | None = None,
        use_bf16: bool = True,
        world: int = 1,
    ):
        super().__init__()
        self.base_model = base_model
        self.trie_index = trie_index
        self.register_buffer(
            "sid_table_buf", sid_table.long().detach().clone(), persistent=False
        )
        self.sid_table_cpu = sid_table_cpu
        self.eos_id = int(eos_id)
        self.cfg = arpp_cfg
        self.self_teacher = self_teacher
        self.use_bf16 = bool(use_bf16)
        self.world = int(world)

    def forward_catalog(self, batch: dict):
        cat_ids = batch["cat_input_ids"]
        cat_mask = batch["cat_attention_mask"]
        sid_5 = batch["cat_sid_labels"]
        cat_tgts = batch["cat_targets"]
        batch_c = cat_ids.shape[0]
        cat_ls = float(self.cfg.get("catalog_label_smoothing", 0.05))
        lm_chunk = int(self.cfg.get("lm_chunk_size", 256))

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
        ones_w = torch.ones(batch_c * 5, device=cat_ids.device, dtype=torch.float32)
        sid_loss = exact_chunked_ce(
            all_h_scaled.reshape(batch_c * 5, -1),
            self.base_model.lm_head.weight,
            sid_5.reshape(batch_c * 5),
            ones_w,
            denom=5.0 * float(batch_c),
            chunk_size=lm_chunk,
            label_smoothing=cat_ls * 0.4,
        )
        cls_loss = sid_loss.new_zeros(())
        con_loss = sid_loss.new_zeros(())
        for d in range(3):
            tgt_d = cat_tgts[:, d]
            cls_loss = cls_loss + F.cross_entropy(
                cat_logits[d].float(), tgt_d, label_smoothing=cat_ls
            )
            class_w = self.base_model.category_heads[d].classifier.weight
            con_loss = (
                con_loss
                + sharded_contrastive_loss(
                    cat_embs[d],
                    tgt_d.unsqueeze(1),
                    class_w,
                    temperature=float(self.cfg.get("cat_temperature", 0.1)),
                    world=self.world,
                )
                / 3.0
            )
        total = sid_loss + 0.50 * cls_loss + 0.10 * con_loss
        return total, {"idx": float(sid_loss.detach())}

    def forward(
        self,
        batch,
        *,
        step_mode: str = "query",
        batch_records: list[dict] | None = None,
        query_weights: list[float] | None = None,
    ):
        if step_mode == "catalog":
            return self.forward_catalog(batch)

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        cfg = self.cfg

        enc_h = self.base_model.encoder(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state
        first_h, past_kv, cat_logits, cat_embs = self.base_model.latent_rollout(
            enc_h, attention_mask, return_cat_emb=True
        )

        mined = mine_beam_candidates(
            self.base_model,
            enc_h,
            attention_mask,
            first_h,
            past_kv,
            cat_logits[2],
            batch_records,
            self.trie_index,
            self.sid_table_buf,
            mine_beam=int(cfg.get("mine_beam", 100)),
            mine_trie=str(cfg.get("mine_trie", "pred_plus_pos")),
            category_top_k=int(cfg.get("category_width", 3)),
            use_bf16=self.use_bf16,
            lm_chunk=int(cfg.get("lm_chunk_size", 256)),
            mine_eval_mode=bool(cfg.get("mine_eval_mode", True)),
        )
        trees = build_candidate_trees(
            batch_records,
            mined,
            include_eos=bool(cfg.get("include_eos", True)),
            grade_power=float(cfg.get("grade_power", 1.0)),
            leaf_grade_power=float(cfg.get("leaf_grade_power", 2.6)),
            include_judged_neg=bool(cfg.get("include_judged_neg", True)),
        )
        populate_cached_teacher_signals(
            batch_records,
            trees,
            pseudo_teacher_temp=float(cfg.get("pseudo_teacher_temp", 0.75)),
            slt_neg_gap=float(cfg.get("slt_neg_gap", 4.0)),
        )

        packed_h = tree_packed_decoder_forward(
            self.base_model,
            enc_h,
            attention_mask,
            past_kv,
            trees,
            self.sid_table_buf,
            use_grad_checkpoint=bool(cfg.get("grad_checkpoint", False)),
            pad_multiple=32,
        )

        sib_loss = first_h.new_zeros((), dtype=torch.float32)
        sib_stats = {"sib": 0.0, "sib_n": 0.0}
        if self.self_teacher is not None:
            sib_loss, sib_stats = self.self_teacher.rescore_and_sibling_kl(
                self.base_model,
                input_ids,
                attention_mask,
                first_h,
                packed_h,
                batch_records,
                trees,
                query_weights=query_weights,
                use_bf16=self.use_bf16,
            )

        arpp_loss, arpp_stats = compute_rars_arpp_loss(
            self.base_model,
            first_h,
            packed_h,
            trees,
            self.sid_table_cpu,
            self.eos_id,
            batch_records=batch_records,
            depth_weights=tuple(cfg.get("depth_weights", (0.8, 1.2, 1.6, 2.6))),
            temperatures=tuple(cfg.get("temperatures", (1.0, 1.0, 1.0, 1.0))),
            include_eos=bool(cfg.get("include_eos", True)),
            pair_weight=float(cfg.get("pair_weight", 0.8)),
            pair_margin=float(cfg.get("pair_margin", 0.5)),
            pair_temp=float(cfg.get("pair_temp", 1.15)),
            pair_dcg_lambda=bool(cfg.get("pair_dcg_lambda", True)),
            margin_mse_weight=float(cfg.get("margin_mse_weight", 0.35)),
            margin_mse_scale=float(cfg.get("margin_mse_scale", 0.55)),
            i_neg_weight=float(cfg.get("i_neg_weight", 0.08)),
            i_neg_div_ratio=float(cfg.get("i_neg_div_ratio", 0.35)),
            i_neg_temp=float(cfg.get("i_neg_temp", 2.0)),
            i_neg_margin=float(cfg.get("i_neg_margin", 1.0)),
            i_neg_div_margin=float(cfg.get("i_neg_div_margin", 0.5)),
            i_same_cat_mult=float(cfg.get("i_same_cat_mult", 1.5)),
            query_weights=query_weights,
            lm_chunk=int(cfg.get("lm_chunk_size", 256)),
        )

        cat_loss, cat_stats = compute_category_loss(
            self.base_model,
            cat_logits,
            cat_embs,
            batch_records,
            cat_kl_weight=float(cfg.get("cat_kl_weight", 0.20)),
            cat_con_weight=float(cfg.get("cat_con_weight", 0.05)),
            cat_margin_weight=float(cfg.get("cat_margin_weight", 0.20)),
            i_cat_margin_weight=float(cfg.get("i_cat_margin_weight", 0.08)),
            cat_temperature=float(cfg.get("cat_temperature", 0.1)),
            query_weights=query_weights,
            world=self.world,
        )

        ctree_w = float(cfg.get("ctree_weight", 1.0))
        total_loss = ctree_w * arpp_loss + cat_loss + sib_loss
        comps = {
            "loss": float(total_loss.detach()),
            **arpp_stats,
            **cat_stats,
            **sib_stats,
        }
        self.base_model.last_components = comps
        if not torch.isfinite(total_loss):
            raise FloatingPointError("Non-finite RARS-AR++ objective")
        return total_loss, comps


def _set_dropout_rate(model: nn.Module, rate: float):
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = float(rate)


def _sample_catalog_pseudo_records(
    catalog_items: list, locale: str, count: int, rng: random.Random
) -> list[dict]:
    """Synthesize catalog pseudo-query records on the fly for online self-distillation."""
    if not catalog_items or count <= 0:
        return []
    n_items = len(catalog_items)
    records = []
    for _ in range(count):
        it = catalog_items[rng.randrange(n_items)]
        sid, c3 = it[0], it[1]
        raw_q = synthesize_catalog_text(it, locale, rng)
        if raw_q.startswith(PROMPT):
            raw_q = raw_q[len(PROMPT) :]
        records.append(
            {
                "raw_query": raw_q.strip(),
                "pos_sids": [sid],
                "pos_masses": [1.0],
                "pos_grades": [3.0],
                "prefix_masses": [
                    {(sid[0],): 1.0},
                    {(sid[0], sid[1]): 1.0},
                    {(sid[0], sid[1], sid[2]): 1.0},
                    {sid: 1.0},
                ],
                "cat_dist": [{int(c3[0]): 1.0}, {int(c3[1]): 1.0}, {int(c3[2]): 1.0}],
                "neg_sids": [],
                "same_cat_neg_set": set(),
                "cross_neg_cats": ([], [], []),
                "_is_pseudo": True,
            }
        )
    return records


def _load_init_model(init_ckpt: Path, device: torch.device):
    config = AutoConfig.from_pretrained(str(init_ckpt))
    raw_cfg = init_ckpt / "config.json"
    if raw_cfg.is_file():
        tied = read_json(raw_cfg).get(
            "tie_word_embeddings", config.model_type != "mt5"
        )
        config.tie_word_embeddings = bool(tied)
    elif config.model_type == "mt5":
        config.tie_word_embeddings = False
    model = model_class(config).from_pretrained(str(init_ckpt), config=config)
    model.encoder.set_input_embeddings(model.shared)
    model.decoder.set_input_embeddings(model.shared)
    if hasattr(model, "tree_head"):
        del model.tree_head
    return model.to(device)


def _load_checkpoint_tokenizer(ckpt_dir: Path):
    use_fast = not (ckpt_dir / "spiece.model").is_file()
    return AutoTokenizer.from_pretrained(str(ckpt_dir), use_fast=use_fast)


def populate_cached_teacher_signals(
    batch_records: list[dict],
    trees: list[dict],
    *,
    pseudo_teacher_temp: float = 0.75,
    slt_neg_gap: float = 4.0,
) -> None:
    """Populate 4-depth target masses and leaf ranking scores from cached self-teacher scores."""
    tau = max(float(pseudo_teacher_temp), 0.15)
    gap = max(float(slt_neg_gap), 3.0)
    for rec, t in zip(batch_records, trees):
        if not rec.get("_is_pseudo", False):
            continue
        slt_scores = rec.get("slt_scores")
        if not slt_scores:
            continue
        pos_sids = rec["pos_sids"]
        if len(slt_scores) != len(pos_sids):
            continue
        smap = {s: float(sc) for s, sc in zip(pos_sids, slt_scores)}
        min_s = min(smap.values())
        neg_s = min_s - gap
        leaves = t["levels"][3]
        t["leaf_teacher_scores"] = [smap.get(p, neg_s) for p in leaves]
        pos_vals = np.array([smap[s] for s in pos_sids], dtype=np.float64)
        pos_vals = (pos_vals - pos_vals.max()) / tau
        ex = np.exp(pos_vals)
        ex = ex / max(float(ex.sum()), 1e-12)
        pm = [defaultdict(float) for _ in range(4)]
        for s, w in zip(pos_sids, ex):
            wf = float(w)
            pm[0][(s[0],)] += wf
            pm[1][(s[0], s[1])] += wf
            pm[2][(s[0], s[1], s[2])] += wf
            pm[3][s] += wf
        for d in range(4):
            raw_m = [float(pm[d].get(pref, 0.0)) for pref in t["levels"][d]]
            sm = sum(raw_m)
            if sm > 1e-12:
                t["level_target_mass"][d] = [x / sm for x in raw_m]


class CachedRecordSampler:
    """Deterministic multi-rank infinite sampler over cached pseudo-query records."""

    def __init__(
        self,
        records: list[dict],
        *,
        rank: int = 0,
        world: int = 1,
        per_device_batch: int = 18,
        seed: int = 307,
    ):
        self.records = records
        self.n = len(records)
        self.rank = int(rank)
        self.world = int(world)
        self.batch_size = max(1, int(per_device_batch))
        self.global_batch = self.batch_size * self.world
        self.seed = int(seed)
        self.epoch = 0
        self.pos = 0
        self._reshuffle()

    def _reshuffle(self):
        rng = random.Random(self.seed + 7919 * self.epoch)
        self.perm = list(range(self.n))
        rng.shuffle(self.perm)
        while len(self.perm) < self.global_batch:
            self.perm.extend(self.perm[: self.global_batch - len(self.perm)])
        self.n_usable = (len(self.perm) // self.global_batch) * self.global_batch
        self.pos = 0
        self.epoch += 1

    def next_batch(self) -> list[dict]:
        if self.pos + self.global_batch > self.n_usable:
            self._reshuffle()
        start = self.pos + self.rank * self.batch_size
        self.pos += self.global_batch
        return [
            self.records[i] for i in self.perm[start : start + self.batch_size]
        ]


def _resolve_arpp_locale_cfg(arpp_cfg: dict, locale: str) -> dict:
    """Resolve any `<key>_by_locale` overrides into a flat stage config dictionary."""
    resolved = {}
    for key, val in arpp_cfg.items():
        if key.endswith("_by_locale"):
            continue
        if isinstance(val, dict):
            resolved[key] = dict(val)
        elif isinstance(val, list):
            resolved[key] = list(val)
        else:
            resolved[key] = val
    for key, val in arpp_cfg.items():
        if key.endswith("_by_locale") and isinstance(val, dict) and locale in val:
            base_key = key[: -len("_by_locale")]
            override = val[locale]
            if isinstance(override, dict) and isinstance(resolved.get(base_key), dict):
                merged = dict(resolved[base_key])
                merged.update(override)
                resolved[base_key] = merged
            else:
                resolved[base_key] = override
    return resolved


def _run_arpp_stage(
    catalog: Catalog,
    trie_index: CategoryTrieIndex,
    records: list[dict],
    cat_items: list,
    index_path: Path,
    stage_output: Path,
    settings: dict,
    cfg: dict,
    *,
    init_ckpt: Path,
    ref_ckpt: Path | None,
    pseudo_records: list[dict] | None,
    seed: int,
    max_steps: int,
    rank: int,
    world: int,
    local_rank: int,
    dev: torch.device,
) -> dict | None:
    """Execute one competing-tree RARS-AR++ training stage."""
    from .train import ModelEMA, _move_batch, _seed_everything

    cpu = dev.type == "cpu"
    use_bf16 = (not cpu) and bool(settings.get("bf16", True))
    if not cpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    _seed_everything(seed + rank)

    if max_steps > 0 and cpu:
        cfg = dict(cfg)
        cfg["mine_beam"] = min(int(cfg.get("mine_beam", 100)), 4)
    epochs = int(cfg.get("epochs", 12))
    global_batch = int(cfg.get("batch_size", 20))
    grad_accum = int(cfg.get("gradient_accumulation", 2))
    max_per_dev = int(cfg.get("max_per_device_batch", 8))
    per_device_batch = max(1, global_batch // world)
    eff_grad_accum = grad_accum
    if max_steps <= 0 and per_device_batch > max_per_dev:
        split_factor = math.ceil(per_device_batch / max_per_dev)
        per_device_batch = max(1, per_device_batch // split_factor)
        eff_grad_accum = grad_accum * split_factor

    lr = float(cfg.get("learning_rate", 2.5e-5))
    enc_lr_mult = float(cfg.get("enc_lr_mult", 1.0))
    cat_lr_mult = float(cfg.get("cat_lr_mult", 0.25))
    ln_lr_mult = float(cfg.get("ln_lr_mult", 0.5))
    min_lr_ratio = float(cfg.get("min_lr_ratio", 0.05))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.08))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.5))
    dropout_rate = float(cfg.get("dropout", 0.0))
    pseudo_per_batch = int(cfg.get("pseudo_per_batch", 16))
    max_per_dev_pseudo = int(cfg.get("max_per_device_pseudo", 18))
    real_weight = float(cfg.get("real_weight", 0.70))
    pseudo_weight = float(cfg.get("pseudo_weight", 0.75))
    pseudo_final_ratio = float(cfg.get("pseudo_final_ratio", 0.40))
    catalog_weight = float(cfg.get("catalog_weight", 0.30))
    catalog_final_ratio = float(cfg.get("catalog_final_ratio", 0.15))
    catalog_every = int(cfg.get("catalog_every", 1))
    global_catalog_batch = int(cfg.get("catalog_batch_size", 128))
    per_device_catalog_batch = max(1, global_catalog_batch // world)
    ema_decay = float(cfg.get("ema_decay", 0.996))
    ema_every = int(cfg.get("ema_every", 1))
    save_ema = bool(cfg.get("save_ema", True))
    max_length = int(settings.get("max_length", 128))
    query_drop_prob = float(cfg.get("query_drop_prob", 0.0))
    opt_steps_per_ep_cap = int(cfg.get("opt_steps_per_epoch", 0))

    init_ckpt = Path(init_ckpt)
    if not (init_ckpt / "config.json").is_file():
        raise FileNotFoundError(
            f"RARS-AR++ initialization checkpoint missing config.json: {init_ckpt}"
        )
    tokenizer = _load_checkpoint_tokenizer(init_ckpt)
    model = _load_init_model(init_ckpt, dev)
    expected_index_sha = sha256(index_path)
    if getattr(model.config, "rars_index_sha256", None) != expected_index_sha:
        raise ValueError("Init checkpoint was trained with a different SID index")
    if getattr(model.config, "rars_category_mapping", None) != catalog.category_names:
        raise ValueError("Init checkpoint category mapping differs from the catalog")
    if getattr(model.config, "rars_data_sha256", None) != catalog.data_hashes():
        raise ValueError("Init checkpoint catalog data hashes differ from current data")
    model.config.rars_objective = "rars_arpp"
    if dropout_rate >= 0.0:
        _set_dropout_rate(model, dropout_rate)

    sid_table = build_sid_token_table(tokenizer, dev)
    sid_table_cpu = sid_table.cpu().numpy()
    eos_id = int(tokenizer.eos_token_id)

    self_teacher = None
    if bool(cfg.get("online_self_teacher", True)):
        if ref_ckpt is not None and Path(ref_ckpt) != init_ckpt:
            ref_model = _load_init_model(Path(ref_ckpt), dev).eval()
        else:
            ref_model = copy.deepcopy(model).to(dev).eval()
        self_teacher = OnlineSelfTeacher(
            ref_model,
            catalog,
            trie_index,
            sid_table,
            sid_table_cpu,
            k_lex=int(cfg.get("teacher_k_lex", 16)),
            df_ratio=float(cfg.get("teacher_df_ratio", 0.22)),
            comp_weight=float(cfg.get("teacher_comp_weight", 2.0)),
            lexical_weight=float(cfg.get("teacher_lex_weight", 4.0)),
            teacher_depth_weights=tuple(
                cfg.get("teacher_depth_weights", (0.6, 1.2, 1.6, 2.4))
            ),
            sib_weight=float(cfg.get("sib_weight", 0.9)),
            sib_depth_weights=tuple(
                cfg.get("sib_depth_weights", (0.5, 1.0, 1.4, 2.2))
            ),
            sib_temp=float(cfg.get("sib_temp", 1.0)),
            pseudo_teacher_temp=float(cfg.get("pseudo_teacher_temp", 0.70)),
            lm_chunk=int(cfg.get("lm_chunk_size", 256)),
            max_parents_per_q=int(cfg.get("sib_max_parents", 96)),
            real_margin_mse=bool(cfg.get("real_margin_mse", True)),
            mask_real_i_sib=bool(cfg.get("mask_real_i_sib", True)),
            real_pos_sib_boost=float(cfg.get("real_pos_sib_boost", 0.25)),
        )

    raw_mod = RARSARPPTrainingModule(
        model,
        trie_index,
        sid_table,
        sid_table_cpu,
        eos_id,
        cfg,
        self_teacher=self_teacher,
        use_bf16=use_bf16,
        world=world,
    ).to(dev)

    if world > 1:
        train_mod = DDP(
            raw_mod,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            bucket_cap_mb=128,
        )
    else:
        train_mod = raw_mod

    no_decay = ("bias", "layer_norm", "LayerNorm")
    enc_decay, enc_nodecay = [], []
    dec_decay, dec_nodecay = [], []
    cat_decay, cat_nodecay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_nd = any(nd in name for nd in no_decay) or param.ndim <= 1
        if "category_heads" in name:
            (cat_nodecay if is_nd else cat_decay).append(param)
        elif name.startswith("encoder."):
            (enc_nodecay if is_nd else enc_decay).append(param)
        else:
            (dec_nodecay if is_nd else dec_decay).append(param)

    param_groups = []
    for plist, mult, wd in (
        (enc_decay, enc_lr_mult, weight_decay),
        (enc_nodecay, enc_lr_mult * ln_lr_mult, 0.0),
        (dec_decay, 1.0, weight_decay),
        (dec_nodecay, ln_lr_mult, 0.0),
        (cat_decay, cat_lr_mult, weight_decay),
        (cat_nodecay, cat_lr_mult, 0.0),
    ):
        if plist:
            param_groups.append(
                {"params": plist, "lr": lr * mult, "weight_decay": wd, "lr_mult": mult}
            )
    ar_linear_params = enc_decay + dec_decay
    ar_ln_params = enc_nodecay + dec_nodecay
    cat_params = cat_decay + cat_nodecay
    optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)

    cat_sampler = None
    if catalog_weight > 0.0 and len(cat_items) >= world:
        cat_sampler = CatalogBatchSampler(
            cat_items,
            catalog.locale,
            tokenizer,
            sid_table_cpu,
            rank=rank,
            world=world,
            batch_size=min(per_device_catalog_batch, per_device_batch)
            if max_steps > 0
            else min(per_device_catalog_batch, 128),
            seed=seed + 41337,
        )

    if pseudo_per_batch > 0 and (pseudo_records or (self_teacher is not None and cat_items)):
        per_device_pseudo = max(1, pseudo_per_batch // world)
        if max_steps > 0:
            per_device_pseudo = min(per_device_pseudo, per_device_batch)
        else:
            per_device_pseudo = min(per_device_pseudo, max_per_dev_pseudo)
    else:
        per_device_pseudo = 0

    pseudo_sampler = (
        CachedRecordSampler(
            pseudo_records,
            rank=rank,
            world=world,
            per_device_batch=per_device_pseudo,
            seed=seed + 307,
        )
        if (pseudo_records and per_device_pseudo > 0)
        else None
    )

    n_rec = len(records)
    micro_batch_global = per_device_batch * world
    steps_per_epoch_micro = max(1, math.ceil(n_rec / micro_batch_global))
    if opt_steps_per_ep_cap > 0 and max_steps <= 0:
        steps_per_epoch_micro = min(
            steps_per_epoch_micro, opt_steps_per_ep_cap * eff_grad_accum
        )
    steps_per_epoch = max(1, math.ceil(steps_per_epoch_micro / eff_grad_accum))
    total_steps = max_steps if max_steps > 0 else max(1, steps_per_epoch * epochs)
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(
            max(
                float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)),
                0.0,
            ),
            1.0,
        )
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * prog)
        )

    ema = (
        ModelEMA(model, decay=ema_decay)
        if (rank == 0 and ema_decay > 0.0 and save_ema and max_steps <= 0)
        else None
    )

    if not cpu:
        torch.cuda.reset_peak_memory_stats(dev)

    train_start = time.time()
    global_step = 0
    epochs_done = 0.0
    last_ep_loss = 0.0
    rng_aug = random.Random(seed + 997 * rank)

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        raw_mod.train()
        rng_ep = random.Random(seed + 1009 * epoch)
        perm = list(range(n_rec))
        rng_ep.shuffle(perm)
        pad_n = steps_per_epoch_micro * micro_batch_global
        while len(perm) < pad_n:
            perm.extend(perm[: pad_n - len(perm)])

        prog_ep = float(epoch - 1) / float(max(1, epochs - 1))
        cat_w_now = catalog_weight * (
            catalog_final_ratio
            + (1.0 - catalog_final_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog_ep))
        )
        pseudo_w_now = pseudo_weight * (
            pseudo_final_ratio
            + (1.0 - pseudo_final_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog_ep))
        )

        optimizer.zero_grad(set_to_none=True)
        a_loss = a_ctree = a_pair = a_mmse = a_ineg = a_sib = a_idx = 0.0
        n_batches = n_idx = 0
        stop_now = False

        for micro_i in range(steps_per_epoch_micro):
            base_i = micro_i * micro_batch_global + rank * per_device_batch
            batch_idx = perm[base_i : base_i + per_device_batch]
            real_recs = [records[i] for i in batch_idx]
            if pseudo_sampler is not None:
                pseudo_recs = pseudo_sampler.next_batch()
            else:
                pseudo_recs = _sample_catalog_pseudo_records(
                    cat_items, catalog.locale, per_device_pseudo, rng_aug
                )
            batch_recs = real_recs + pseudo_recs
            q_weights = [real_weight] * len(real_recs) + [pseudo_w_now] * len(
                pseudo_recs
            )

            texts = []
            for rec in batch_recs:
                q_txt = rec["raw_query"]
                if query_drop_prob > 0.0 and not rec.get("_is_pseudo", False):
                    toks = q_txt.split()
                    if len(toks) > 2:
                        kept = [t for t in toks if rng_aug.random() >= query_drop_prob]
                        if kept:
                            q_txt = " ".join(kept)
                texts.append(PROMPT + q_txt)
            enc = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            batch_tensors = _move_batch(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                },
                dev,
            )

            is_sync = ((micro_i + 1) % eff_grad_accum == 0) or (
                micro_i + 1 == steps_per_epoch_micro
            )

            if (
                cat_sampler is not None
                and cat_w_now > 0.0
                and is_sync
                and (global_step % max(1, catalog_every) == 0)
            ):
                cb = cat_sampler.next_batch(dev)
                cat_ctx = train_mod.no_sync() if world > 1 else torch.enable_grad()
                with cat_ctx:
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        c_loss, c_comps = train_mod(cb, step_mode="catalog")
                    (cat_w_now * c_loss).backward()
                a_idx += c_comps["idx"]
                n_idx += 1

            ctx = (
                train_mod.no_sync()
                if (world > 1 and not is_sync)
                else torch.enable_grad()
            )
            with ctx:
                with torch.amp.autocast(
                    device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    loss, comps = train_mod(
                        batch_tensors,
                        step_mode="query",
                        batch_records=batch_recs,
                        query_weights=q_weights,
                    )
                    (loss / float(eff_grad_accum)).backward()

            a_loss += comps["loss"]
            a_ctree += comps["ctree"]
            a_pair += comps["pair"]
            a_mmse += comps["mmse"]
            a_ineg += comps["ineg"]
            a_sib += comps["sib"]
            n_batches += 1

            if is_sync:
                scale = lr_scale(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * pg["lr_mult"] * scale
                gn_ar = (
                    torch.nn.utils.clip_grad_norm_(ar_linear_params, max_grad_norm)
                    if ar_linear_params
                    else torch.tensor(0.0)
                )
                gn_ln = (
                    torch.nn.utils.clip_grad_norm_(ar_ln_params, max_grad_norm * 0.5)
                    if ar_ln_params
                    else torch.tensor(0.0)
                )
                gn_cat = (
                    torch.nn.utils.clip_grad_norm_(cat_params, max_grad_norm)
                    if cat_params
                    else torch.tensor(0.0)
                )
                if all(math.isfinite(float(g)) for g in (gn_ar, gn_ln, gn_cat)):
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if ema is not None and (global_step % max(1, ema_every) == 0):
                    ema.update(model, steps=max(1, ema_every))
                if max_steps > 0 and global_step >= max_steps:
                    stop_now = True
                    break

        ep_loss_local = a_loss / max(n_batches, 1)
        if world > 1:
            t_loss = torch.tensor([ep_loss_local], device=dev, dtype=torch.float64)
            dist.all_reduce(t_loss, op=dist.ReduceOp.SUM)
            ep_loss_avg = float(t_loss.item() / world)
        else:
            ep_loss_avg = float(ep_loss_local)
        last_ep_loss = ep_loss_avg
        epochs_done = (
            float(global_step) / float(steps_per_epoch) if stop_now else float(epoch)
        )

        if rank == 0:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"[AR++ EP {epoch:02d}/{epochs:02d}] step={global_step} lr={cur_lr:.2e} "
                f"loss={ep_loss_avg:.4f} (ctree={a_ctree/max(n_batches,1):.4f} "
                f"pair={a_pair/max(n_batches,1):.4f} mmse={a_mmse/max(n_batches,1):.4f} "
                f"ineg={a_ineg/max(n_batches,1):.4f} sib={a_sib/max(n_batches,1):.4f} "
                f"idx={a_idx/max(n_idx,1):.4f}) ep_s={time.time()-ep_start:.1f}s",
                flush=True,
            )

        if stop_now:
            break

    receipt = None
    if rank == 0:
        backup = None
        checkpoint_selection = "final"
        if ema is not None and ema.num_updates > 0:
            backup = ema.swap_in(model)
            checkpoint_selection = "final_ema"
        try:
            final_dir = stage_output / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(final_dir))
            tokenizer.save_pretrained(str(final_dir))
            for name, param in model.named_parameters():
                if not torch.isfinite(param).all():
                    raise FloatingPointError("Nonfinite saved parameter: " + name)
        finally:
            if backup is not None:
                ema.swap_out(model, backup)

        receipt = dict(
            status="smoke_passed" if max_steps > 0 else "complete",
            objective="rars_arpp",
            init_ckpt=str(init_ckpt),
            optimizer_steps=global_step,
            epochs=epochs_done,
            seed=seed,
            world_size=world,
            queries=len(records),
            dataset=catalog.dataset,
            settings=settings,
            final_components=model.last_components,
            metrics={
                "train_loss": last_ep_loss,
                "train_runtime": round(time.time() - train_start, 2),
            },
            index_sha256=expected_index_sha,
            data_sha256=model.config.rars_data_sha256,
            checkpoint_selection=checkpoint_selection,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(dev) if not cpu else 0,
            torch=torch.__version__,
        )
        write_json(stage_output / "training.json", receipt)

    del optimizer, train_mod, raw_mod, self_teacher, model
    if not cpu:
        torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()
    return receipt


def train_arpp(
    directory,
    index_path,
    output,
    settings,
    *,
    init_ckpt,
    seed: int = 42,
    device: str = "cuda:0",
    max_steps: int = -1,
    limit_queries: int = 0,
):
    """Train RARS-AR++ with optional self-distillation caching and deep grounding."""
    from .train import _distributed_context, _seed_everything

    rank, world, local_rank, dev = _distributed_context(device)
    cpu = dev.type == "cpu"

    if not cpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    output = Path(output)
    if rank == 0:
        output = fresh_directory(output)
    if world > 1:
        dist.barrier()

    _seed_everything(seed + rank)

    catalog = Catalog(directory, index_path)
    trie_index = CategoryTrieIndex(catalog)
    arpp_cfg = _resolve_arpp_locale_cfg(dict(settings.get("rars_arpp") or {}), catalog.locale)
    split = str(settings.get("split", "all"))
    validation_fraction = float(settings.get("validation_fraction", 0.0))
    use_bf16 = (not cpu) and bool(settings.get("bf16", True))

    init_ckpt = Path(init_ckpt)
    if not (init_ckpt / "config.json").is_file():
        raise FileNotFoundError(
            f"RARS-AR++ initialization checkpoint missing config.json: {init_ckpt}"
        )

    records = load_arpp_records(
        catalog,
        split=split,
        validation_fraction=validation_fraction,
        limit_queries=limit_queries,
    )
    cat_items = catalog.load_catalog_items()

    rounds = int(arpp_cfg.get("self_distill_rounds", 0))
    grounding_cfg = dict(arpp_cfg.get("grounding") or {})
    use_grounding = bool(grounding_cfg.get("enabled", False))
    keep_cache = bool(arpp_cfg.get("keep_cache", False))
    cache_cfg = dict(arpp_cfg.get("self_cache") or {})

    if rounds <= 0 and not use_grounding:
        return _run_arpp_stage(
            catalog,
            trie_index,
            records,
            cat_items,
            Path(index_path),
            output,
            settings,
            arpp_cfg,
            init_ckpt=init_ckpt,
            ref_ckpt=init_ckpt,
            pseudo_records=None,
            seed=seed,
            max_steps=max_steps,
            rank=rank,
            world=world,
            local_rank=local_rank,
            dev=dev,
        )

    tokenizer = _load_checkpoint_tokenizer(init_ckpt)
    sid_table = build_sid_token_table(tokenizer, dev)
    sid_table_cpu = sid_table.cpu().numpy()
    eos_id = int(tokenizer.eos_token_id)
    stages_dir = output / "stages"
    created_caches: list[Path] = []

    def _build_cache(ckpt_dir: Path, cache_name: str, n_q: int, c_seed: int) -> list[dict]:
        eff_n = max(4, int(limit_queries)) if max_steps > 0 else int(n_q)
        eff_beam = (
            min(int(cache_cfg.get("beam_size", 48)), 4)
            if (max_steps > 0 and cpu)
            else int(cache_cfg.get("beam_size", 48))
        )
        c_model = _load_init_model(ckpt_dir, dev).eval()
        c_path = build_self_distill_cache(
            c_model,
            tokenizer,
            catalog,
            trie_index,
            sid_table,
            eos_id,
            records,
            stages_dir / f"{cache_name}.pkl",
            n_queries=eff_n,
            k_lex=int(arpp_cfg.get("teacher_k_lex", 10)),
            df_ratio=float(arpp_cfg.get("teacher_df_ratio", 0.04)),
            comp_weight=float(arpp_cfg.get("teacher_comp_weight", 1.85)),
            lexical_weight=float(arpp_cfg.get("teacher_lex_weight", 2.2)),
            depth_weights=tuple(
                cache_cfg.get("depth_weights", (0.8, 1.0, 1.4, 2.4))
            ),
            beam_size=eff_beam,
            category_width=int(arpp_cfg.get("category_width", 3)),
            batch_size=int(cache_cfg.get("batch_size", 96)),
            top_k_keep=int(cache_cfg.get("top_k_keep", 24)),
            score_temp=float(cache_cfg.get("score_temp", 1.0)),
            use_bf16=use_bf16,
            seed=c_seed,
            rank=rank,
            world=world,
            device=dev,
        )
        del c_model
        if not cpu:
            torch.cuda.empty_cache()
        created_caches.append(c_path)
        with c_path.open("rb") as f:
            return pickle.load(f)

    teacher_ckpt = init_ckpt
    if rounds >= 2:
        r1_n = int(arpp_cfg.get("round1_cache_queries", 800000))
        r1_recs = _build_cache(init_ckpt, "round1_self_cache", r1_n, seed + 101)
        r1_cfg = dict(arpp_cfg)
        r1_overrides = dict(arpp_cfg.get("round1_overrides") or {})
        r1_cfg.update(r1_overrides)
        r1_out = stages_dir / "round1_teacher"
        _run_arpp_stage(
            catalog,
            trie_index,
            records,
            cat_items,
            Path(index_path),
            r1_out,
            settings,
            r1_cfg,
            init_ckpt=init_ckpt,
            ref_ckpt=init_ckpt,
            pseudo_records=r1_recs,
            seed=seed + 11,
            max_steps=max_steps,
            rank=rank,
            world=world,
            local_rank=local_rank,
            dev=dev,
        )
        teacher_ckpt = r1_out / "final"
        del r1_recs

    final_n = int(arpp_cfg.get("cache_queries", 1200000))
    pseudo_recs = _build_cache(teacher_ckpt, "self_distill_cache", final_n, seed + 202)

    stage_init_ckpt = init_ckpt
    if use_grounding:
        stage_init_ckpt = run_deep_grounding(
            catalog,
            init_ckpt,
            tokenizer,
            pseudo_recs,
            records,
            stages_dir,
            grounding_cfg,
            sid_table=sid_table,
            sid_table_cpu=sid_table_cpu,
            eos_id=eos_id,
            seed=seed,
            use_bf16=use_bf16,
            max_steps=max_steps,
            rank=rank,
            world=world,
            local_rank=local_rank,
            device=dev,
        )

    receipt = _run_arpp_stage(
        catalog,
        trie_index,
        records,
        cat_items,
        Path(index_path),
        output,
        settings,
        arpp_cfg,
        init_ckpt=stage_init_ckpt,
        ref_ckpt=teacher_ckpt,
        pseudo_records=pseudo_recs,
        seed=seed,
        max_steps=max_steps,
        rank=rank,
        world=world,
        local_rank=local_rank,
        dev=dev,
    )

    if rank == 0 and not keep_cache:
        for cp in created_caches:
            try:
                if cp.is_file():
                    cp.unlink()
            except OSError:
                pass
    if world > 1:
        dist.barrier()
    return receipt
