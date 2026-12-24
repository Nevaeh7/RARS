"""Latent category-routing T5/mT5 backbones and exact chunked/sharded losses."""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from transformers.modeling_outputs import Seq2SeqLMOutput
from transformers.models.mt5.modeling_mt5 import MT5ForConditionalGeneration
from transformers.models.t5.modeling_t5 import T5ForConditionalGeneration


def exact_chunked_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    row_weights: torch.Tensor,
    denom: float,
    chunk_size: int = 640,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Memory-bounded exact FP32 cross-entropy over large vocabularies (e.g. mT5 250k)."""
    n_rows = hidden.shape[0]
    if n_rows == 0:
        return hidden.new_zeros((), dtype=torch.float32)
    w_cast = weight.to(hidden.dtype)
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        logits = F.linear(hidden[start:end], w_cast).float()
        ce = F.cross_entropy(
            logits,
            targets[start:end],
            reduction="none",
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )
        total = total + (ce * row_weights[start:end].float()).sum()
    return total / float(denom)


def sharded_contrastive_loss(
    local_q_emb: torch.Tensor,
    local_group_cates: torch.Tensor,
    class_w: torch.Tensor,
    temperature: float = 0.1,
    world: int = 1,
) -> torch.Tensor:
    """Exact O(B * C) global-batch multi-positive contrastive loss across ranks."""
    num_classes = class_w.shape[0]
    valid_m = local_group_cates != -100
    valid_ids = local_group_cates[valid_m]
    counts = torch.bincount(valid_ids, minlength=num_classes).to(
        dtype=torch.float32, device=local_q_emb.device
    )
    if world > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    q_norm = F.normalize(local_q_emb.float(), dim=-1)
    w_norm = F.normalize(class_w.float(), dim=-1)
    logits = torch.matmul(q_norm, w_norm.T) / float(temperature)

    log_counts = torch.where(
        counts > 0.0,
        counts.clamp_min(1.0).log(),
        torch.full_like(counts, -torch.inf),
    )
    normalizer = (logits + log_counts.unsqueeze(0)).logsumexp(dim=-1)
    safe_ids = local_group_cates.clamp_min(0)
    pos_sum = logits.gather(1, safe_ids).masked_fill(~valid_m, 0.0).sum(dim=1)
    pos_cnt = valid_m.sum(dim=1)
    active = pos_cnt > 0
    if not active.any():
        return local_q_emb.float().sum() * 0.0
    return (normalizer[active] - pos_sum[active] / pos_cnt[active].float()).mean()


def multi_positive_contrastive_loss(
    query_emb, group_emb, group_mask=None, temperature=0.07
):
    b_size, dim = query_emb.shape
    _, group_len, _ = group_emb.shape

    query_norm = F.normalize(query_emb, dim=-1)
    group_norm = F.normalize(group_emb, dim=-1)
    group_flat = group_norm.view(-1, dim)

    logits = torch.matmul(query_norm, group_flat.T) / temperature
    block_mask = (
        torch.eye(b_size, device=query_emb.device)
        .repeat_interleave(group_len, dim=1)
        .bool()
    )

    if group_mask is not None:
        flat_valid_mask = group_mask.view(-1).unsqueeze(0)
        final_pos_mask = block_mask & flat_valid_mask
        logits = logits.masked_fill(~flat_valid_mask, -torch.inf)
    else:
        final_pos_mask = block_mask

    if not final_pos_mask.any():
        return query_emb.sum() * 0
    log_probs = F.log_softmax(logits.float(), dim=1)
    counts = final_pos_mask.sum(1)
    per_query = -(log_probs.masked_fill(~final_pos_mask, 0)).sum(1) / counts.clamp_min(
        1
    )
    return per_query[counts > 0].mean()


def fork_past_key_values(past_kv, indices: torch.Tensor):
    """Expand deduplicated unique-query KV caches to pair-level batch indices."""
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    if isinstance(past_kv, EncoderDecoderCache):
        sa = DynamicCache()
        ca = DynamicCache()
        if hasattr(past_kv.self_attention_cache, "layers"):
            for idx, layer in enumerate(past_kv.self_attention_cache.layers):
                if layer.keys is not None:
                    sa.update(
                        layer.keys.index_select(0, indices),
                        layer.values.index_select(0, indices),
                        idx,
                    )
            for idx, layer in enumerate(past_kv.cross_attention_cache.layers):
                if layer.keys is not None:
                    ca.update(
                        layer.keys.index_select(0, indices),
                        layer.values.index_select(0, indices),
                        idx,
                    )
        else:
            for idx, (k, v) in enumerate(
                zip(
                    past_kv.self_attention_cache.key_cache,
                    past_kv.self_attention_cache.value_cache,
                )
            ):
                sa.update(k.index_select(0, indices), v.index_select(0, indices), idx)
            for idx, (k, v) in enumerate(
                zip(
                    past_kv.cross_attention_cache.key_cache,
                    past_kv.cross_attention_cache.value_cache,
                )
            ):
                ca.update(k.index_select(0, indices), v.index_select(0, indices), idx)
        return EncoderDecoderCache(sa, ca)
    return tuple(tuple(t.index_select(0, indices) for t in layer) for layer in past_kv)


class CategoryClassifier(nn.Module):
    def __init__(self, hidden_size, num_classes, dropout=0.1):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        embedding = self.projector(x)
        logits = self.classifier(embedding)
        return logits, embedding


class LatentDecoderMixin:
    def __init__(self, config):
        super().__init__(config)
        self.num_latent_steps = config.rars_latent_steps
        self.category_heads = nn.ModuleList(
            [CategoryClassifier(config.d_model, n) for n in config.rars_category_sizes]
        )
        self.alpha = self.beta = getattr(config, "rars_base_weight", 0.1)
        self.loss_fct = CrossEntropyLoss(ignore_index=-100)
        self.category_heads.apply(self._init_weights)
        self.post_init()

    def scale_decoder_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.config.tie_word_embeddings:
            return hidden * (self.model_dim**-0.5)
        return hidden

    def latent_rollout(
        self,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
        return_cat_emb: bool = False,
    ):
        batch_size = encoder_hidden.shape[0]
        start_ids = torch.full(
            (batch_size, 1),
            self.config.decoder_start_token_id,
            device=encoder_hidden.device,
            dtype=torch.long,
        )
        current_embeds = self.shared(start_ids)
        past_key_values = None
        cat_logits = []
        cat_embs = []
        for i in range(self.num_latent_steps):
            out = self.decoder(
                inputs_embeds=current_embeds,
                past_key_values=past_key_values,
                encoder_hidden_states=encoder_hidden,
                encoder_attention_mask=encoder_mask,
                use_cache=True,
                return_dict=True,
            )
            last_h = out.last_hidden_state
            past_key_values = out.past_key_values
            logits, emb = self.category_heads[i](last_h.squeeze(1))
            cat_logits.append(logits)
            if return_cat_emb:
                cat_embs.append(emb)
            current_embeds = last_h
        first_h = current_embeds[:, 0, :]
        if return_cat_emb:
            return first_h, past_key_values, cat_logits, cat_embs
        return first_h, past_key_values, cat_logits

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        decoder_input_ids=None,
        past_key_values=None,
        encoder_outputs=None,
        labels=None,
        use_cache=None,
        return_dict=None,
        category_labels=None,
        group_category_labels=None,
        **kwargs,
    ):
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                **kwargs,
            )
        is_inference_start = (past_key_values is None) or (
            isinstance(past_key_values, tuple) and len(past_key_values) == 0
        )

        if not is_inference_start and hasattr(past_key_values, "get_seq_length"):
            if past_key_values.get_seq_length() == 0:
                is_inference_start = True

        if labels is not None:
            return self._forward_training(
                input_ids,
                attention_mask,
                decoder_input_ids,
                labels,
                category_labels,
                group_category_labels,
                encoder_outputs,
                return_dict,
                **kwargs,
            )

        if is_inference_start:
            return self._forward_inference_start(
                decoder_input_ids, encoder_outputs, attention_mask, return_dict
            )

        return self._forward_inference_step(
            decoder_input_ids,
            past_key_values,
            encoder_outputs,
            attention_mask,
            return_dict,
        )

    def _forward_training(
        self,
        input_ids,
        attention_mask,
        decoder_input_ids,
        labels,
        category_labels,
        group_category_labels,
        encoder_outputs,
        return_dict,
        **kwargs,
    ):
        if decoder_input_ids is None and labels is not None:
            decoder_input_ids = self._shift_right(labels)

        decoder_inputs_embeds = self.shared(decoder_input_ids)
        current_input_embeds = decoder_inputs_embeds[:, 0:1, :]
        past_key_values = None

        total_category_loss = torch.tensor(0.0, device=decoder_input_ids.device)
        total_contrastive_loss = torch.tensor(0.0, device=decoder_input_ids.device)

        for i in range(self.num_latent_steps):
            outputs = self.decoder(
                inputs_embeds=current_input_embeds,
                past_key_values=past_key_values,
                encoder_hidden_states=encoder_outputs.last_hidden_state,
                encoder_attention_mask=attention_mask,
                use_cache=True,
                return_dict=True,
            )
            last_hidden_state = outputs.last_hidden_state
            past_key_values = outputs.past_key_values
            current_latent_state = last_hidden_state.squeeze(1)

            if category_labels is not None:
                step_logits, step_query_emb = self.category_heads[i](
                    current_latent_state
                )
                step_target = category_labels[:, i]
                valid = step_target != -100
                step_ce_loss = (
                    self.loss_fct(step_logits[valid], step_target[valid])
                    if valid.any()
                    else step_logits.sum() * 0
                )
                total_category_loss += step_ce_loss

                if group_category_labels is not None:
                    step_group_ids = group_category_labels[:, i, :]
                    valid_mask = step_group_ids != -100
                    safe_group_ids = step_group_ids.clone()
                    safe_group_ids[~valid_mask] = 0
                    class_weights = self.category_heads[i].classifier.weight
                    step_group_embs = F.embedding(safe_group_ids, class_weights)
                    step_contra_loss = multi_positive_contrastive_loss(
                        query_emb=step_query_emb,
                        group_emb=step_group_embs,
                        group_mask=valid_mask,
                        temperature=0.1,
                    )
                    total_contrastive_loss += step_contra_loss

            current_input_embeds = last_hidden_state

        logits_first_token = self.lm_head(
            self.scale_decoder_hidden(current_input_embeds)
        )
        text_inputs_embeds = decoder_inputs_embeds[:, 1:, :]
        lm_logits_rest = None
        if text_inputs_embeds.shape[1] > 0:
            outputs = self.decoder(
                inputs_embeds=text_inputs_embeds,
                past_key_values=past_key_values,
                encoder_hidden_states=encoder_outputs.last_hidden_state,
                encoder_attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            lm_logits_rest = self.lm_head(
                self.scale_decoder_hidden(outputs.last_hidden_state)
            )

        lm_logits = (
            torch.cat([logits_first_token, lm_logits_rest], dim=1)
            if lm_logits_rest is not None
            else logits_first_token
        )
        lm_loss = self.loss_fct(lm_logits.view(-1, lm_logits.size(-1)), labels.view(-1))
        final_loss = lm_loss.clone()
        if category_labels is not None:
            final_loss += self.alpha * total_category_loss
        if group_category_labels is not None:
            final_loss += self.beta * total_contrastive_loss

        if not return_dict:
            return (final_loss, lm_logits)

        output = Seq2SeqLMOutput(
            loss=final_loss,
            logits=lm_logits,
            past_key_values=None,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
        )
        output.loss_lm = lm_loss
        output.loss_category = self.alpha * total_category_loss
        output.loss_contrastive = self.beta * total_contrastive_loss
        return output

    def _forward_inference_start(
        self, decoder_input_ids, encoder_outputs, attention_mask, return_dict
    ):
        current_input_embeds = self.shared(decoder_input_ids)
        past_key_values = None
        for _ in range(self.num_latent_steps):
            outputs = self.decoder(
                inputs_embeds=current_input_embeds,
                past_key_values=past_key_values,
                encoder_hidden_states=encoder_outputs.last_hidden_state,
                encoder_attention_mask=attention_mask,
                use_cache=True,
                return_dict=True,
            )
            current_input_embeds = outputs.last_hidden_state
            past_key_values = outputs.past_key_values

        lm_logits = self.lm_head(self.scale_decoder_hidden(current_input_embeds))
        if not return_dict:
            return (lm_logits, past_key_values)

        return Seq2SeqLMOutput(
            logits=lm_logits,
            past_key_values=past_key_values,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
        )

    def _forward_inference_step(
        self,
        decoder_input_ids,
        past_key_values,
        encoder_outputs,
        attention_mask,
        return_dict,
    ):
        outputs = self.decoder(
            input_ids=decoder_input_ids,
            past_key_values=past_key_values,
            encoder_hidden_states=encoder_outputs.last_hidden_state,
            encoder_attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
        lm_logits = self.lm_head(self.scale_decoder_hidden(outputs.last_hidden_state))
        if not return_dict:
            return (lm_logits, outputs.past_key_values)

        return Seq2SeqLMOutput(
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
        )


class LatentT5(LatentDecoderMixin, T5ForConditionalGeneration):
    pass


class LatentMT5(LatentDecoderMixin, MT5ForConditionalGeneration):
    pass
