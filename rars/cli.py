"""The three-stage RARS workflow."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch.distributed as dist

from rars.common import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["data", "tokenization", "gr"])
    parser.add_argument("--config", type=Path, default=Path("configs/rars.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--locales", nargs="+", choices=["us", "es", "jp"], default=["us", "es", "jp"]
    )
    parser.add_argument(
        "--hf-data-dir",
        type=Path,
        help="Directory containing joined ESCI train/test parquet shards",
    )
    parser.add_argument("--esci-s-json-zst", type=Path, help="ESCI-S category metadata")
    parser.add_argument(
        "--model-root",
        type=Path,
        help="Optional directory mirroring HF IDs, e.g. google-t5/t5-base",
    )
    parser.add_argument("--device", default="cuda:0", choices=["cpu", "cuda:0"])
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Defaults to the configured training seeds",
    )
    parser.add_argument(
        "--objective",
        choices=["rars", "rars_ar", "rars_arpp"],
        help="Training objective override (defaults to config gr.objective)",
    )
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        help="Optional checkpoint directory for initializing --objective rars_arpp",
    )
    parser.add_argument(
        "--scoring",
        choices=["all_levels", "ar_only", "both"],
        help="Retrieval scoring rule override (defaults to config retrieval.rules)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Positive value for a GR smoke run only",
    )
    parser.add_argument(
        "--limit-queries",
        type=int,
        default=0,
        help="Smoke-only training/evaluation query limit",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Explicit GR global batch override; recorded in each run",
    )
    parser.add_argument(
        "--evaluation-only",
        action="store_true",
        help="Evaluate existing final GR checkpoints",
    )
    args = parser.parse_args()
    config = read_json(args.config)
    args.work_dir = args.work_dir.resolve()
    if args.limit_queries and args.max_steps <= 0:
        parser.error("--limit-queries requires a positive --max-steps value")
    if args.max_steps == 0 or (args.batch_size is not None and args.batch_size <= 0):
        parser.error("Steps and batch size must be positive")

    def source(model_id):
        return str(args.model_root / model_id) if args.model_root else model_id

    def encoder_init_source(locale):
        enc_map = config.get("encoder_init_models") or {}
        model_id = enc_map.get(locale)
        return source(model_id) if model_id else None

    if args.stage == "data":
        if args.hf_data_dir is None or args.esci_s_json_zst is None:
            parser.error("data requires --hf-data-dir and --esci-s-json-zst")
        from rars.data.prepare import prepare

        prepare(
            argparse.Namespace(
                hf_data_dir=args.hf_data_dir,
                esci_s_json_zst=args.esci_s_json_zst,
                output_root=args.work_dir / "data",
                log_every=200000,
                check_statistics=True,
            )
        )
        return
    if args.stage == "tokenization":
        from rars.data.embeddings import prepare_embeddings
        from rars.tokenization.run import train_and_index

        for locale in args.locales:
            dataset = "esci_" + locale
            directory = args.work_dir / "data" / dataset
            model_name = source(config["embedding_models"][locale])
            output = args.work_dir / "tokenization" / dataset
            if output.exists() and any(output.iterdir()):
                raise FileExistsError(
                    f"Use a fresh work directory; tokenization exists: {output}"
                )
            embedding_path = prepare_embeddings(
                directory, model_name, args.device, config["embedding_batch_size"]
            )
            train_and_index(
                embedding_path,
                output,
                config["tokenization"],
                device=args.device,
                seed=config["tokenization"]["seed"],
            )
        return
    from rars.gr.arpp import train_arpp
    from rars.gr.retrieve import evaluate
    from rars.gr.train import train

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    settings = config["gr"].copy()
    if "rars_arpp" in settings and isinstance(settings["rars_arpp"], dict):
        settings["rars_arpp"] = dict(settings["rars_arpp"])
    if args.batch_size:
        settings["batch_size"] = args.batch_size
        if "rars_arpp" in settings:
            settings["rars_arpp"]["batch_size"] = args.batch_size
            settings["rars_arpp"]["gradient_accumulation"] = 1
    if args.objective:
        settings["objective"] = args.objective
    objective = str(settings.get("objective", "rars"))
    retrieval_cfg = dict(config["retrieval"])
    if args.scoring == "both":
        retrieval_cfg["rules"] = ["ar_only", "all_levels"]
    elif args.scoring is not None:
        retrieval_cfg["rules"] = [args.scoring]
    rules = list(retrieval_cfg.get("rules", ["all_levels"]))
    base_dir_name = "smoke-gr" if args.max_steps > 0 else "gr"
    out_dir_name = (
        ("smoke-gr-arpp" if args.max_steps > 0 else "gr-arpp")
        if objective == "rars_arpp"
        else base_dir_name
    )
    results = {}
    try:
        for locale in args.locales:
            dataset = "esci_" + locale
            directory = args.work_dir / "data" / dataset
            index = args.work_dir / "tokenization" / dataset / "index.json"
            runs = []
            for seed in args.seeds or config["seeds"]:
                output = args.work_dir / out_dir_name / dataset / f"seed-{seed}"
                if not args.evaluation_only:
                    if objective == "rars_arpp":
                        init_ckpt = args.init_ckpt
                        if init_ckpt is None:
                            base_out = (
                                args.work_dir / base_dir_name / dataset / f"seed-{seed}"
                            )
                            candidate_init = base_out / "final"
                            if not (candidate_init / "config.json").is_file():
                                base_settings = settings.copy()
                                base_settings["objective"] = "rars_ar"
                                train(
                                    directory,
                                    index,
                                    base_out,
                                    base_settings,
                                    source=source(config["backbones"][locale]),
                                    encoder_init_source=encoder_init_source(locale),
                                    seed=seed,
                                    device=args.device,
                                    max_steps=args.max_steps,
                                    limit_queries=args.limit_queries,
                                )
                            init_ckpt = candidate_init
                        train_arpp(
                            directory,
                            index,
                            output,
                            settings,
                            init_ckpt=init_ckpt,
                            seed=seed,
                            device=args.device,
                            max_steps=args.max_steps,
                            limit_queries=args.limit_queries,
                        )
                    else:
                        train(
                            directory,
                            index,
                            output,
                            settings,
                            source=source(config["backbones"][locale]),
                            encoder_init_source=encoder_init_source(locale),
                            seed=seed,
                            device=args.device,
                            max_steps=args.max_steps,
                            limit_queries=args.limit_queries,
                        )
                if rank == 0:
                    runs.append(
                        evaluate(
                            directory,
                            index,
                            output / "final",
                            output,
                            retrieval_cfg,
                            device=args.device,
                            limit_queries=args.limit_queries,
                        )
                    )
                if world > 1 and dist.is_initialized():
                    dist.barrier()
            if rank == 0:
                results[locale] = {
                    rule: {
                        metric: {
                            "mean": float(
                                np.mean([r["metrics"][rule][metric] for r in runs])
                            ),
                            "std": float(
                                np.std(
                                    [r["metrics"][rule][metric] for r in runs], ddof=1
                                )
                            )
                            if len(runs) > 1
                            else 0.0,
                        }
                        for metric in runs[0]["metrics"][rule]
                    }
                    for rule in rules
                }
        if rank == 0:
            write_json(
                args.work_dir
                / ("smoke_results.json" if args.max_steps > 0 else "results.json"),
                results,
            )
            print(results)
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
