"""RARS model definitions and training wrapper."""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, MT5EncoderModel, T5EncoderModel

from .backbone import (
    LatentMT5,
    LatentT5,
    exact_chunked_ce,
    fork_past_key_values,
    sharded_contrastive_loss,
)
from .tree import ParentConditionedHead, parent_weighted_kl_fast


class RARSMixin:
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        if isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        if isinstance(module, ParentConditionedHead):
            module.reset_parameters()

    def __init__(self, config):
        super().__init__(config)
        self.tree_head = ParentConditionedHead(config.d_model, config.rars_tree_rank)
        self.tree_head.apply(self._init_weights)
        self.last_components = {}
        self.post_init()


class RARST5(RARSMixin, LatentT5):
    pass


class RARSMT5(RARSMixin, LatentMT5):
    pass


class RARSTrainingModule(nn.Module):
    """Training wrapper for RARS and RARS-AR with unique-query deduplication."""

    def __init__(
        self,
        base_model,
        legal_table: torch.Tensor,
        sid_table: torch.Tensor,
        *,
        objective: str = "rars",
        lambda_tree: float = 0.75,
        tree_negatives: int = 32,
        tree_temp: float = 1.0,
        ar_leaf_weight: float = 1.0,
        ar_eos_weight: float = 0.0,
        alpha_cls: float = 0.30,
        cat_margin_weight: float = 0.25,
        beta_con: float = 0.05,
        leaf_label_smoothing: float = 0.02,
        neftune_alpha: float = 2.0,
        ce_chunk_size: int = 640,
        world: int = 1,
    ):
        super().__init__()
        self.base_model = base_model
        self.objective = str(objective)
        self.lambda_tree = float(lambda_tree)
        self.tree_negatives = int(tree_negatives)
        self.tree_temp = float(tree_temp)
        self.ar_leaf_weight = float(ar_leaf_weight)
        self.ar_eos_weight = float(ar_eos_weight)
        self.alpha_cls = float(alpha_cls)
        self.cat_margin_weight = float(cat_margin_weight)
        self.beta_con = float(beta_con)
        self.leaf_ls = float(leaf_label_smoothing)
        self.neftune_alpha = float(neftune_alpha)
        self.ce_chunk_size = int(ce_chunk_size)
        self.world = int(world)
        self.register_buffer("legal_table", legal_table, persistent=False)
        self.register_buffer(
            "sid_table_buf", sid_table.long().detach().clone(), persistent=False
        )

    def _encode(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        if self.training and self.neftune_alpha > 0.0:
            emb = self.base_model.shared(input_ids)
            dims = (
                attention_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
                * float(emb.shape[-1])
            )
            mag = self.neftune_alpha / torch.sqrt(dims)
            noise = torch.empty_like(emb).uniform_(-1.0, 1.0) * mag.unsqueeze(-1).to(
                emb.dtype
            )
            emb = emb + noise * attention_mask.unsqueeze(-1).to(emb.dtype)
            return self.base_model.encoder(
                inputs_embeds=emb, attention_mask=attention_mask, return_dict=True
            ).last_hidden_state
        return self.base_model.encoder(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state

    def forward_catalog(self, batch: dict, cat_ls: float = 0.05):
        cat_ids = batch["cat_input_ids"]
        cat_mask = batch["cat_attention_mask"]
        sid_5 = batch["cat_sid_labels"]
        cat_tgts = batch["cat_targets"]
        batch_c = cat_ids.shape[0]

        enc_h = self._encode(cat_ids, cat_mask)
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
            chunk_size=self.ce_chunk_size,
            label_smoothing=cat_ls * 0.4,
        )
        cls_loss = sid_loss.new_zeros(())
        con_loss = sid_loss.new_zeros(())
        for d in range(3):
            tgt_d = cat_tgts[:, d]
            cls_loss = cls_loss + F.cross_entropy(
                cat_logits[d].float(), tgt_d, label_smoothing=cat_ls
            )
            if self.beta_con > 0.0:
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
        total = sid_loss + 0.30 * cls_loss + self.beta_con * con_loss
        return total, {
            "idx": float(sid_loss.detach()),
            "idx_cls": float(cls_loss.detach()),
        }

    def forward(self, batch: dict, step_mode: str = "query", cat_ls: float = 0.05):
        if step_mode == "catalog":
            return self.forward_catalog(batch, cat_ls=cat_ls)

        batch_size = batch["batch_size"]
        num_uniq = batch["num_uniq_q"]
        uniq_ids = batch["uniq_input_ids"]
        uniq_mask = batch["uniq_attention_mask"]
        p2u = batch["pair_to_uniq"]
        sid_4 = batch["sid_4_tok_ids"]

        # 1. Encode unique queries once and broadcast to pair instances.
        enc_h_uniq = self._encode(uniq_ids, uniq_mask)
        enc_h = enc_h_uniq.index_select(0, p2u)
        attn_mask = uniq_mask.index_select(0, p2u)

        # 2. Deduplicated 3-step latent rollout on unique queries -> fork KV to pairs.
        first_h_u, past_kv_u, cat_logits_u, cat_embs_u = (
            self.base_model.latent_rollout(enc_h_uniq, uniq_mask, return_cat_emb=True)
        )
        first_h = first_h_u.index_select(0, p2u)
        past_kv = fork_past_key_values(past_kv_u, p2u)

        rest_out = self.base_model.decoder(
            inputs_embeds=self.base_model.shared(sid_4),
            past_key_values=past_kv,
            encoder_hidden_states=enc_h,
            encoder_attention_mask=attn_mask,
            use_cache=False,
            return_dict=True,
        )
        all_h = torch.cat([first_h.unsqueeze(1), rest_out.last_hidden_state], dim=1)
        all_h_scaled = self.base_model.scale_decoder_hidden(all_h)

        pair_w = batch["pair_weights"]
        if self.objective == "rars":
            h_flat = all_h_scaled.reshape(batch_size * 5, -1)
            tgt_flat = batch["target_5_tok_ids"].reshape(batch_size * 5)
            w_flat = pair_w.unsqueeze(1).expand(batch_size, 5).reshape(batch_size * 5)
            leaf_loss = exact_chunked_ce(
                h_flat,
                self.base_model.lm_head.weight,
                tgt_flat,
                w_flat,
                denom=5.0 * float(batch_size),
                chunk_size=self.ce_chunk_size,
                label_smoothing=self.leaf_ls,
            )
            tree_loss = leaf_loss.new_zeros(())
            if self.base_model.tree_head is not None and self.lambda_tree > 0.0:
                with torch.amp.autocast(
                    device_type=enc_h_uniq.device.type, enabled=False
                ):
                    mask_f = uniq_mask.unsqueeze(-1).float()
                    q_feat = (enc_h_uniq.float() * mask_f).sum(dim=1) / mask_f.sum(
                        dim=1
                    ).clamp_min(1.0)
                    t_logits = self.base_model.tree_head(
                        q_feat,
                        batch["tree_qids"],
                        batch["tree_depths"],
                        batch["tree_parents"],
                    )
                n_rows = t_logits.shape[0]
                t_targets = t_logits.new_zeros((n_rows, 256), dtype=torch.float32)
                t_targets[batch["tree_pos_rows"], batch["tree_pos_codes"]] = batch[
                    "tree_pos_probs"
                ]
                t_legal = self.legal_table.index_select(0, batch["tree_legal_ids"])
                tree_loss = parent_weighted_kl_fast(
                    t_logits,
                    t_targets,
                    batch["tree_weights"],
                    t_legal,
                    batch_size=num_uniq,
                    negatives=self.tree_negatives,
                    temp=self.tree_temp,
                )
        else:
            ar_tw = batch["ar_tree_weights"]
            lm_rows = self.base_model.lm_head.weight.index_select(
                0, self.sid_table_buf.reshape(-1)
            ).view(4, 256, -1)
            ar_legal_ids = batch["ar_legal_ids"]
            tree_loss = all_h_scaled.new_zeros((), dtype=torch.float32)
            for d in range(4):
                h_d = all_h_scaled[:, d, :]
                lg_d = F.linear(h_d, lm_rows[d].to(h_d.dtype)).float()
                if self.tree_temp != 1.0:
                    lg_d = lg_d / self.tree_temp
                legal_d = self.legal_table.index_select(0, ar_legal_ids[:, d])
                tgt_d = lg_d.new_zeros((batch_size, 256), dtype=torch.float32)
                tgt_d[batch["ar_pos_b"][d], batch["ar_pos_c"][d]] = batch["ar_pos_p"][d]
                pos_d = tgt_d > 0.0
                active_d = legal_d | pos_d
                non_single = active_d.sum(dim=-1) > 1
                if non_single.any():
                    logp_d = F.log_softmax(
                        lg_d[non_single].masked_fill(~active_d[non_single], -torch.inf),
                        dim=-1,
                    )
                    t_ns = tgt_d[non_single]
                    ent_d = -(t_ns * t_ns.clamp_min(1e-30).log()).sum(dim=-1)
                    ce_d = -(t_ns * logp_d.masked_fill(~pos_d[non_single], 0.0)).sum(
                        dim=-1
                    )
                    tree_loss = tree_loss + (
                        (ce_d - ent_d) * ar_tw[non_single]
                    ).sum() / float(batch_size)

            leaf_loss = tree_loss.new_zeros(())
            if self.ar_eos_weight > 0.0:
                eos_loss = exact_chunked_ce(
                    all_h_scaled[:, 4, :],
                    self.base_model.lm_head.weight,
                    batch["target_5_tok_ids"][:, 4],
                    pair_w,
                    denom=float(batch_size),
                    chunk_size=self.ce_chunk_size,
                )
                leaf_loss = leaf_loss + self.ar_eos_weight * eos_loss
            if self.ar_leaf_weight > 0.0:
                h_flat = all_h_scaled.reshape(batch_size * 5, -1)
                tgt_flat = batch["target_5_tok_ids"].reshape(batch_size * 5)
                w_flat = (
                    pair_w.unsqueeze(1).expand(batch_size, 5).reshape(batch_size * 5)
                )
                full_leaf = exact_chunked_ce(
                    h_flat,
                    self.base_model.lm_head.weight,
                    tgt_flat,
                    w_flat,
                    denom=5.0 * float(batch_size),
                    chunk_size=self.ce_chunk_size,
                    label_smoothing=self.leaf_ls,
                )
                leaf_loss = leaf_loss + self.ar_leaf_weight * full_leaf

        # 3. Deduplicated category routing on unique queries U:
        #    (a) Unmasked relevance-weighted soft KL
        #    (b) Top-8 hard-negative route margin on L2/L3
        #    (c) Exact O(U*C) global-batch contrastive averaged across 3 levels
        cls_loss = leaf_loss.new_zeros(())
        cm_loss = leaf_loss.new_zeros(())
        con_loss = leaf_loss.new_zeros(())
        uniq_group_cates = batch["uniq_group_cates"]
        for d in range(3):
            logits_d = cat_logits_u[d].float()
            su = batch["uniq_soft_u"][d]
            sc = batch["uniq_soft_c"][d]
            sw = batch["uniq_soft_w"][d]
            if self.alpha_cls > 0.0:
                logp_d = F.log_softmax(logits_d, dim=-1)
                ent = -(sw * sw.clamp_min(1e-30).log()).sum() / float(num_uniq)
                ce = -(sw * logp_d[su, sc]).sum() / float(num_uniq)
                cls_loss = cls_loss + (ce - ent)
            if self.cat_margin_weight > 0.0 and d >= 1:
                pos_mask = torch.zeros_like(logits_d, dtype=torch.bool)
                pos_mask[su, sc] = True
                k_neg = min(8, logits_d.shape[-1] - 1)
                if k_neg > 0:
                    neg_top = logits_d.masked_fill(pos_mask, -1e9).topk(
                        k_neg, dim=-1
                    ).values
                    pos_sc = logits_d[su, sc].unsqueeze(1)
                    viol = F.softplus(neg_top[su] - pos_sc + 0.5).mean(dim=1)
                    m_d = (sw * viol).sum() / float(num_uniq)
                    cm_loss = cm_loss + (1.5 if d == 2 else 0.5) * m_d
            if self.beta_con > 0.0:
                class_w = self.base_model.category_heads[d].classifier.weight
                con_loss = (
                    con_loss
                    + sharded_contrastive_loss(
                        cat_embs_u[d],
                        uniq_group_cates[:, d, :],
                        class_w,
                        temperature=0.1,
                        world=self.world,
                    )
                    / 3.0
                )

        total_loss = (
            leaf_loss
            + self.lambda_tree * tree_loss
            + self.alpha_cls * cls_loss
            + self.cat_margin_weight * cm_loss
            + self.beta_con * con_loss
        )
        comps = {
            "loss": float(total_loss.detach()),
            "leaf": float(leaf_loss.detach()),
            "tree": float(tree_loss.detach()),
            "category": float(cls_loss.detach()),
            "category_margin": float(cm_loss.detach()),
            "contrastive": float(con_loss.detach()),
        }
        self.base_model.last_components = comps
        if not torch.isfinite(total_loss):
            raise FloatingPointError("Non-finite RARS objective")
        return total_loss, comps


def configure(config, category_sizes, settings):
    if config.model_type not in ("t5", "mt5"):
        raise ValueError("RARS requires a T5 or mT5 encoder-decoder backbone")
    if config.model_type == "mt5":
        config.tie_word_embeddings = False
    config.rars_latent_steps = 3
    config.rars_category_sizes = list(category_sizes)
    config.rars_objective = settings.get("objective", "rars")
    config.rars_base_weight = settings.get("base_weight", 0.1)
    config.rars_tree_weight = settings["tree_weight"]
    config.rars_tree_rank = settings["tree_rank"]
    config.rars_sibling_negatives = settings["sibling_negatives"]
    return config


def model_class(config):
    return RARST5 if config.model_type == "t5" else RARSMT5


def _load_encoder_init_weights(model, encoder_init_source: str) -> int:
    """Initialize encoder and shared token embeddings from a retrieval-pretrained checkpoint."""
    if model.config.model_type == "t5":
        enc_cls = T5EncoderModel
    elif model.config.model_type == "mt5":
        enc_cls = MT5EncoderModel
    else:
        enc_cls = AutoModel
    enc_model = enc_cls.from_pretrained(str(encoder_init_source))
    enc_sd = enc_model.state_dict()
    named_p = dict(model.named_parameters())
    loaded = 0
    with torch.no_grad():
        emb_tensor = enc_sd.get("encoder.embed_tokens.weight")
        if emb_tensor is None:
            emb_tensor = enc_sd.get("shared.weight")
        if emb_tensor is not None:
            n_tok = min(model.shared.weight.shape[0], emb_tensor.shape[0])
            model.shared.weight[:n_tok].copy_(
                emb_tensor[:n_tok].to(
                    device=model.shared.weight.device, dtype=model.shared.weight.dtype
                )
            )
            loaded += 1
        for key, value in enc_sd.items():
            if key in ("shared.weight", "encoder.embed_tokens.weight"):
                continue
            target_key = key if key.startswith("encoder.") else f"encoder.{key}"
            if target_key in named_p and named_p[target_key].shape == value.shape:
                named_p[target_key].copy_(
                    value.to(
                        device=named_p[target_key].device,
                        dtype=named_p[target_key].dtype,
                    )
                )
                loaded += 1
    del enc_model
    return loaded


def _set_module_dropout(module: nn.Module, rate: float) -> None:
    if rate < 0.0:
        return
    for sub in module.modules():
        if isinstance(sub, nn.Dropout):
            sub.p = float(rate)


def load_pretrained(
    source,
    tokenizer,
    catalog,
    settings,
    *,
    encoder_init_source=None,
):
    config = configure(
        AutoConfig.from_pretrained(source), catalog.category_sizes, settings
    )
    config.rars_category_children = catalog.category_children()
    model = model_class(config).from_pretrained(source, config=config)
    if encoder_init_source:
        _load_encoder_init_weights(model, str(encoder_init_source))
    orig_vocab = model.shared.num_embeddings
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model.encoder.set_input_embeddings(model.shared)
    model.decoder.set_input_embeddings(model.shared)

    untie_map = settings.get("untie_lm_head_by_locale") or {}
    untie_lm_head = bool(
        untie_map.get(catalog.locale, settings.get("untie_lm_head", False))
    )
    if untie_lm_head and bool(model.config.tie_word_embeddings):
        scale = float(model.model_dim) ** -0.5
        with torch.no_grad():
            new_w = (
                model.shared.weight.detach().float() * scale
            ).to(model.shared.weight.dtype).clone()
        model.config.tie_word_embeddings = False
        model.lm_head.weight = nn.Parameter(new_w)
        model.encoder.set_input_embeddings(model.shared)
        model.decoder.set_input_embeddings(model.shared)

    if (
        config.model_type == "mt5"
        and model.shared.weight.data_ptr() == model.lm_head.weight.data_ptr()
    ):
        raise ValueError("mT5 input/output weights must remain untied")
    # Initialize newly added category heads, tree head, and untied output rows with std=0.02.
    with torch.no_grad():
        for m in model.category_heads.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if getattr(model, "tree_head", None) is not None:
            model.tree_head.reset_parameters()
        if len(tokenizer) > orig_vocab:
            if bool(model.config.tie_word_embeddings):
                model.tie_weights()
            else:
                nn.init.normal_(model.lm_head.weight[orig_vocab:], mean=0.0, std=0.02)
                nn.init.normal_(model.shared.weight[orig_vocab:], mean=0.0, std=1.0)
        elif bool(model.config.tie_word_embeddings):
            model.tie_weights()
    model.encoder.set_input_embeddings(model.shared)
    model.decoder.set_input_embeddings(model.shared)

    enc_drop_map = settings.get("enc_dropout_by_locale") or {}
    dec_drop_map = settings.get("dec_dropout_by_locale") or {}
    cat_drop_map = settings.get("cat_dropout_by_locale") or {}
    enc_drop = float(enc_drop_map.get(catalog.locale, settings.get("enc_dropout", -1.0)))
    dec_drop = float(dec_drop_map.get(catalog.locale, settings.get("dec_dropout", -1.0)))
    cat_drop = float(cat_drop_map.get(catalog.locale, settings.get("cat_dropout", -1.0)))
    _set_module_dropout(model.encoder, enc_drop)
    _set_module_dropout(model.decoder, dec_drop)
    _set_module_dropout(model.category_heads, cat_drop)
    return model


def load_retriever(checkpoint, device):
    ckpt_path = Path(checkpoint)
    config = AutoConfig.from_pretrained(str(ckpt_path))
    raw_cfg = ckpt_path / "config.json"
    if raw_cfg.is_file():
        tied = json.loads(raw_cfg.read_text(encoding="utf-8")).get(
            "tie_word_embeddings", config.model_type != "mt5"
        )
        config.tie_word_embeddings = bool(tied)
    elif config.model_type == "mt5":
        config.tie_word_embeddings = False
    model = (
        model_class(config)
        .from_pretrained(str(ckpt_path), config=config)
        .to(device)
        .eval()
    )
    model.encoder.set_input_embeddings(model.shared)
    model.decoder.set_input_embeddings(model.shared)
    if hasattr(model, "tree_head"):
        del model.tree_head
    return model
