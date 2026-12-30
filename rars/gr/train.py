"""Train RARS and RARS-AR models with deduplicated query encoding, EMA, and catalog indexing."""

import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

from rars.common import fresh_directory, sha256, write_json

from .data import (
    Catalog,
    CatalogBatchSampler,
    Collator,
    TrainDataset,
    build_sid_token_table,
)
from .model import RARSTrainingModule, load_pretrained


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = {
            k: v.detach().float().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, steps: int = 1):
        decay = self.decay ** max(1, int(steps))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
        self.num_updates += 1

    @torch.no_grad()
    def swap_in(self, model: torch.nn.Module):
        backup = {}
        state = model.state_dict()
        for k, shadow_v in self.shadow.items():
            backup[k] = state[k].detach().clone()
            state[k].copy_(shadow_v.to(dtype=state[k].dtype, device=state[k].device))
        return backup

    @torch.no_grad()
    def swap_out(self, model: torch.nn.Module, backup: dict):
        state = model.state_dict()
        for k, val in backup.items():
            state[k].copy_(val)


def _move_batch(batch: dict, device: torch.device) -> dict:
    non_blocking = device.type == "cuda"
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=non_blocking)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(device, non_blocking=non_blocking) for x in v]
        else:
            out[k] = v
    return out


def _distributed_context(device_arg: str):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        if device_arg == "cpu" or not torch.cuda.is_available():
            raise RuntimeError("Distributed training requires CUDA GPUs")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        return rank, world, local_rank, device
    if device_arg == "cpu":
        return 0, 1, 0, torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable; pass --device cpu for a smoke test"
        )
    return 0, 1, 0, torch.device(device_arg)


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _locale_setting(settings: dict, locale: str, key: str, default):
    by_loc = settings.get(f"{key}_by_locale") or {}
    if locale in by_loc:
        return by_loc[locale]
    return settings.get(key, default)


def train(
    directory,
    index_path,
    output,
    settings,
    *,
    source,
    encoder_init_source=None,
    seed=42,
    device="cuda:0",
    max_steps=-1,
    limit_queries=0,
):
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

    objective = str(settings.get("objective", "rars"))
    if objective not in ("rars", "rars_ar"):
        raise ValueError(f"Unsupported objective: {objective}")
    split = str(settings.get("split", "all"))
    epochs = int(settings["epochs"])
    global_batch = int(settings["batch_size"])
    grad_accum = int(settings.get("gradient_accumulation", 1))
    per_device_batch = max(1, global_batch // (world * grad_accum))
    lr = float(settings["learning_rate"])
    min_lr_ratio = float(settings.get("min_lr_ratio", 0.0))
    warmup_ratio = float(settings.get("warmup_ratio", 0.05))
    weight_decay = float(settings.get("weight_decay", 0.02))
    max_grad_norm = float(settings.get("max_grad_norm", 2.0))
    spike_rollback = bool(settings.get("spike_rollback", True))
    lambda_tree = float(
        settings.get("ar_tree_weight", 0.50)
        if objective == "rars_ar"
        else settings.get("tree_weight", 0.75)
    )
    tree_negatives = int(settings.get("sibling_negatives", 32))
    tree_temp = float(settings.get("tree_temp", 1.0))
    leaf_grade_power = float(settings.get("leaf_grade_power", 0.35))
    tree_grade_power = float(settings.get("tree_grade_power", 1.0))
    ar_leaf_weight = float(settings.get("ar_leaf_weight", 1.0))
    ar_eos_weight = float(settings.get("ar_eos_weight", 0.0))
    alpha_cls = float(settings.get("alpha_cls", 0.30))
    cat_margin_weight = float(settings.get("cat_margin_weight", 0.25))
    beta_con = float(settings.get("beta_con", 0.05))
    leaf_ls = float(settings.get("leaf_label_smoothing", 0.02))
    neftune_alpha = float(settings.get("neftune_alpha", 2.0))
    query_drop_prob = float(settings.get("query_drop_prob", 0.08))
    catalog_weight = float(settings.get("catalog_weight", 0.35))
    catalog_final_ratio = float(settings.get("catalog_final_ratio", 0.25))
    catalog_every = int(settings.get("catalog_every", 2))
    catalog_ls = float(settings.get("catalog_label_smoothing", 0.05))
    ce_chunk_size = int(settings.get("ce_chunk_size", 640))
    ema_decay = float(settings.get("ema_decay", 0.998))
    ema_every = int(settings.get("ema_every", 4))
    max_length = int(settings.get("max_length", 128))
    num_workers = 0 if (cpu or max_steps > 0) else int(settings.get("num_workers", 4))
    use_bf16 = (not cpu) and bool(settings.get("bf16", True))

    catalog = Catalog(directory, index_path)
    loc = catalog.locale
    epochs = int(_locale_setting(settings, loc, "epochs", settings["epochs"]))
    lr = float(_locale_setting(settings, loc, "learning_rate", settings["learning_rate"]))
    encoder_lr_mult = float(_locale_setting(settings, loc, "encoder_lr_mult", 1.0))
    cat_lr_mult = float(_locale_setting(settings, loc, "cat_lr_mult", 1.0))
    embed_lr_mult = float(_locale_setting(settings, loc, "embed_lr_mult", 1.0))
    head_lr_mult = float(_locale_setting(settings, loc, "head_lr_mult", 1.0))
    leaf_grade_power = float(
        _locale_setting(settings, loc, "leaf_grade_power", leaf_grade_power)
    )
    neftune_alpha = float(_locale_setting(settings, loc, "neftune_alpha", neftune_alpha))
    query_drop_prob = float(
        _locale_setting(settings, loc, "query_drop_prob", query_drop_prob)
    )
    catalog_weight = float(
        _locale_setting(settings, loc, "catalog_weight", catalog_weight)
    )
    catalog_final_ratio = float(
        _locale_setting(settings, loc, "catalog_final_ratio", catalog_final_ratio)
    )
    catalog_every = int(_locale_setting(settings, loc, "catalog_every", catalog_every))
    global_catalog_batch = int(
        _locale_setting(settings, loc, "catalog_batch_size", 192)
    )
    per_device_catalog_batch = max(1, global_catalog_batch // world)
    use_fast = Path(source).is_dir() and not (Path(source) / "spiece.model").is_file()
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=use_fast)
    tokenizer.add_tokens(catalog.new_tokens())

    # Initialize backbone identically across ranks before wrapping in DDP.
    _seed_everything(seed)
    model = load_pretrained(
        source,
        tokenizer,
        catalog,
        settings,
        encoder_init_source=encoder_init_source,
    )
    model.config.rars_category_mapping = catalog.category_names
    model.config.rars_index_sha256 = sha256(index_path)
    model.config.rars_dataset = catalog.dataset
    model.config.rars_data_sha256 = catalog.data_hashes()
    model = model.to(dev)
    _seed_everything(seed + rank)

    sid_table = build_sid_token_table(tokenizer, dev)
    sid_table_cpu = sid_table.cpu().numpy()

    dataset = TrainDataset(
        catalog,
        tokenizer=tokenizer,
        split=split,
        validation_fraction=float(settings.get("validation_fraction", 0.1)),
        leaf_grade_power=leaf_grade_power,
        tree_grade_power=tree_grade_power,
        max_length=max_length,
        limit_queries=limit_queries,
    )
    legal_table_dev = dataset.legal_table.to(dev)

    raw_mod = RARSTrainingModule(
        model,
        legal_table_dev,
        sid_table,
        objective=objective,
        lambda_tree=lambda_tree,
        tree_negatives=tree_negatives,
        tree_temp=tree_temp,
        ar_leaf_weight=ar_leaf_weight,
        ar_eos_weight=ar_eos_weight,
        alpha_cls=alpha_cls,
        cat_margin_weight=cat_margin_weight,
        beta_con=beta_con,
        leaf_label_smoothing=leaf_ls,
        neftune_alpha=neftune_alpha,
        ce_chunk_size=ce_chunk_size,
        world=world,
    ).to(dev)

    if objective == "rars_ar" and getattr(model, "tree_head", None) is not None:
        for param in model.tree_head.parameters():
            param.requires_grad_(False)

    need_unused = catalog_weight > 0.0 and objective == "rars"
    if world > 1:
        train_mod = DDP(
            raw_mod,
            device_ids=[local_rank],
            find_unused_parameters=need_unused,
            bucket_cap_mb=128,
        )
    else:
        train_mod = raw_mod

    no_decay = ("bias", "layer_norm", "LayerNorm")
    embed_names = ("shared.weight", "embed_tokens.weight")
    untied = not bool(model.config.tie_word_embeddings)
    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    seen_ids: set[int] = set()
    for name, param in raw_mod.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        is_nd = any(nd in name for nd in no_decay) or param.ndim <= 1
        is_embed = any(en in name for en in embed_names)
        if is_embed:
            mult = embed_lr_mult
            wd = 0.0 if (is_nd or embed_lr_mult != 1.0) else weight_decay
        elif untied and "lm_head" in name:
            mult = head_lr_mult
            wd = 0.0 if is_nd else weight_decay
        elif "category_heads" in name:
            mult = cat_lr_mult
            wd = 0.0 if is_nd else weight_decay
        elif "base_model.encoder." in name:
            mult = encoder_lr_mult
            wd = 0.0 if is_nd else weight_decay
        else:
            mult = 1.0
            wd = 0.0 if is_nd else weight_decay
        grouped.setdefault((mult, wd), []).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": plist, "lr": lr * mult, "weight_decay": wd}
            for (mult, wd), plist in grouped.items()
        ],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    collator = Collator(
        dataset,
        tokenizer,
        sid_table_cpu,
        objective=objective,
        query_drop_prob=query_drop_prob,
        max_length=max_length,
    )
    sampler = (
        DistributedSampler(
            dataset, num_replicas=world, rank=rank, shuffle=True, seed=seed
        )
        if world > 1
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=per_device_batch,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(not cpu),
        collate_fn=collator,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    cat_sampler = None
    if catalog_weight > 0.0:
        cat_items = catalog.load_catalog_items()
        if len(cat_items) >= world:
            cat_sampler = CatalogBatchSampler(
                cat_items,
                catalog.locale,
                tokenizer,
                sid_table_cpu,
                rank=rank,
                world=world,
                batch_size=min(per_device_catalog_batch, per_device_batch)
                if max_steps > 0
                else per_device_catalog_batch,
                seed=seed + 31337,
            )

    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum))
    total_steps = max_steps if max_steps > 0 else max(1, steps_per_epoch * epochs)
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(
            max(
                float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)),
                0.0,
            ),
            1.0,
        )
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = (
        ModelEMA(model, decay=ema_decay)
        if (rank == 0 and ema_decay > 0.0 and max_steps <= 0)
        else None
    )

    if not cpu:
        torch.cuda.reset_peak_memory_stats(dev)

    train_start = time.time()
    global_step = 0
    raw_mod.train()
    best_ep_loss = float("inf")
    healthy_snap = None
    healthy_ema = None
    healthy_opt = None
    lr_mult = 1.0
    rollback_count = 0
    epochs_done = 0.0
    last_ep_loss = 0.0

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        if sampler is not None:
            sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)

        a_loss = a_leaf = a_tree = a_cls = a_cm = a_con = a_idx = 0.0
        n_batches = n_idx = n_steps_ep = 0
        gn_sum = gn_max = 0.0

        prog_ep = float(epoch - 1) / float(max(1, epochs - 1))
        cat_w_now = catalog_weight * (
            catalog_final_ratio
            + (1.0 - catalog_final_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog_ep))
        )

        stop_now = False
        for step_idx, batch_cpu in enumerate(loader):
            batch = _move_batch(batch_cpu, dev)
            is_sync = ((step_idx + 1) % grad_accum == 0) or (
                step_idx + 1 == len(loader)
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
                        c_loss, c_comps = train_mod(
                            cb, step_mode="catalog", cat_ls=catalog_ls
                        )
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
                    loss, comps = train_mod(batch, step_mode="query")
                    scaled_loss = loss / float(grad_accum)
                scaled_loss.backward()

            a_loss += comps["loss"]
            a_leaf += comps["leaf"]
            a_tree += comps["tree"]
            a_cls += comps["category"]
            a_cm += comps["category_margin"]
            a_con += comps["contrastive"]
            n_batches += 1

            if is_sync:
                if objective == "rars" and getattr(model, "tree_head", None) is not None:
                    tree_ps = [
                        p for p in model.tree_head.parameters() if p.requires_grad
                    ]
                    tree_ids = {id(p) for p in tree_ps}
                    main_ps = [
                        p
                        for p in raw_mod.parameters()
                        if p.requires_grad and id(p) not in tree_ids
                    ]
                    gn = torch.nn.utils.clip_grad_norm_(main_ps, max_grad_norm)
                    if tree_ps:
                        torch.nn.utils.clip_grad_norm_(tree_ps, max_grad_norm)
                else:
                    req_ps = [p for p in raw_mod.parameters() if p.requires_grad]
                    gn = torch.nn.utils.clip_grad_norm_(req_ps, max_grad_norm)
                gn_val = float(gn.detach()) if torch.is_tensor(gn) else float(gn)
                if math.isfinite(gn_val):
                    gn_sum += gn_val
                    gn_max = max(gn_max, gn_val)
                    n_steps_ep += 1
                    optimizer.step()
                elif not spike_rollback:
                    raise FloatingPointError("Nonfinite gradient norm")
                scheduler.step()
                if lr_mult != 1.0:
                    for pg in optimizer.param_groups:
                        pg["lr"] *= lr_mult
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

        if rank == 0 and (
            stop_now or epoch <= 5 or epoch % 5 == 0 or epoch == epochs
        ):
            cur_lr = optimizer.param_groups[0]["lr"]
            gn_m = gn_sum / max(n_steps_ep, 1)
            print(
                f"[EP {epoch:03d}/{epochs:03d}] step={global_step} lr={cur_lr:.2e} "
                f"loss={ep_loss_avg:.4f} (leaf={a_leaf/max(n_batches,1):.4f} "
                f"tree={a_tree/max(n_batches,1):.4f} cls={a_cls/max(n_batches,1):.4f} "
                f"cm={a_cm/max(n_batches,1):.4f} con={a_con/max(n_batches,1):.4f} "
                f"idx={a_idx/max(n_idx,1):.4f} gn={gn_m:.2f}/{gn_max:.2f}) "
                f"ep_s={time.time()-ep_start:.1f}s",
                flush=True,
            )

        if spike_rollback and not stop_now:
            is_spike = (
                epoch > 10
                and healthy_snap is not None
                and (
                    (not math.isfinite(ep_loss_avg))
                    or (ep_loss_avg > best_ep_loss * 1.45)
                )
            )
            if is_spike:
                rollback_count += 1
                lr_mult *= 0.85
                raw_mod.load_state_dict({k: v.to(dev) for k, v in healthy_snap.items()})
                if ema is not None and healthy_ema is not None:
                    for k, v in healthy_ema.items():
                        ema.shadow[k].copy_(v.to(dev))
                if healthy_opt is not None:
                    opt_dev = {
                        "param_groups": healthy_opt["param_groups"],
                        "state": {
                            k: {
                                sk: (sv.to(dev) if torch.is_tensor(sv) else sv)
                                for sk, sv in v.items()
                            }
                            for k, v in healthy_opt["state"].items()
                        },
                    }
                    optimizer.load_state_dict(opt_dev)
                if rank == 0:
                    print(
                        f"  [SPIKE_ROLLBACK #{rollback_count}] ep={epoch} "
                        f"loss={ep_loss_avg:.4f} > 1.45*{best_ep_loss:.4f} -> lr_mult={lr_mult:.3f}",
                        flush=True,
                    )
            elif math.isfinite(ep_loss_avg) and (
                ep_loss_avg < best_ep_loss * 1.08 or healthy_snap is None
            ):
                if ep_loss_avg < best_ep_loss:
                    best_ep_loss = ep_loss_avg
                if epoch >= 10 and (epoch % 5 == 0 or healthy_snap is None):
                    healthy_snap = {
                        k: v.detach().cpu().clone()
                        for k, v in raw_mod.state_dict().items()
                    }
                    healthy_ema = (
                        {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
                        if ema is not None
                        else None
                    )
                    osd = optimizer.state_dict()
                    healthy_opt = {
                        "param_groups": [dict(pg) for pg in osd["param_groups"]],
                        "state": {
                            k: {
                                sk: (
                                    sv.detach().cpu().clone()
                                    if torch.is_tensor(sv)
                                    else sv
                                )
                                for sk, sv in v.items()
                            }
                            for k, v in osd["state"].items()
                        },
                    }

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
            final_dir = output / "final"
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
            objective=objective,
            optimizer_steps=global_step,
            epochs=epochs_done,
            seed=seed,
            world_size=world,
            pairs=len(dataset),
            queries=len(dataset.records),
            dataset=catalog.dataset,
            settings=settings,
            final_components=model.last_components,
            metrics={
                "train_loss": last_ep_loss,
                "train_runtime": round(time.time() - train_start, 2),
                "rollbacks": rollback_count,
            },
            index_sha256=sha256(index_path),
            data_sha256=model.config.rars_data_sha256,
            checkpoint_selection=checkpoint_selection,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(dev) if not cpu else 0,
            torch=torch.__version__,
        )
        write_json(output / "training.json", receipt)

    if world > 1:
        dist.barrier()
    return receipt
