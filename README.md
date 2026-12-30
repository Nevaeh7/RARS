# Learning Multiresolution Relevance for Hierarchical Generative Retrieval

This repository contains the source code accompanying the paper **"Learning Multiresolution Relevance for Hierarchical Generative Retrieval."**

RARS learns query-level relevance distributions over semantic identifier hierarchies. This repository supports ESCI-US, ESCI-ES, and ESCI-JP through three stages: data preparation, tokenization, and generative retrieval.

## Setup

Use Python 3.10 or later (Python 3.12 tested) and a CUDA-enabled PyTorch installation for training.

Stage 3 supports both single-GPU execution and multi-GPU DDP via `torchrun` (with a fixed global batch size of 512 across ranks). On a single GPU, set `CUDA_VISIBLE_DEVICES=0` before running the scripts.

```bash
cd /path/to/RARS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Data Preparation

[shuttie/esci-s](https://github.com/shuttie/esci-s) distributes the full ESCI-S product-category metadata as `esci.json.zst`. If the upstream S3 download link is unavailable, download `esci.json.zst` from our [Google Drive mirror](https://drive.google.com/file/d/1v5gqQkec-LhF89rj5Tg6ZNKqqm50gHY9/view?usp=drivesdk).

Save the file as `raw/esci.json.zst` without extracting it. Place the joined ESCI Parquet files in `raw/esci/data/` as shown below:

```text
raw/
├── esci/data/train-*.parquet
├── esci/data/test-*.parquet
└── esci.json.zst
```

Prepare the three locale-specific datasets:

```bash
bash scripts/1_prepare_data.sh \
  --hf-data-dir raw/esci/data \
  --esci-s-json-zst raw/esci.json.zst
```

The script performs category filtering, builds product mappings, and exports training and evaluation data to `artifacts/data/`.

## Tokenization

Generate product embeddings with BERT for US and multilingual BERT for ES/JP, train the RQ-VAE tokenizer, and export four-level semantic identifiers:

```bash
bash scripts/2_tokenization.sh
```

Tokenizer checkpoints and semantic identifiers are saved to `artifacts/tokenization/`.

## Generative Retrieval

Train RARS with T5-base for US and mT5-base for ES/JP, then evaluate the final checkpoints using all-level retrieval scoring:

```bash
bash scripts/3_gr.sh
```

The default run processes all three locales sequentially using the configured training seed (`2021` by default). Model checkpoints, retrieval rankings, and Recall/NDCG metrics are saved to `artifacts/gr/`. Aggregated results are written to `artifacts/results.json`.

To run a single locale and seed:

```bash
bash scripts/3_gr.sh --locales es --seeds 2021
```

To train the autoregressive-tree (`RARS-AR`) or competing-tree (`RARS-AR++`) variants, or run across multiple GPUs with DDP:

```bash
torchrun --standalone --nproc_per_node=4 -m rars.cli gr --locales es --seeds 2021
torchrun --standalone --nproc_per_node=4 -m rars.cli gr --locales es --seeds 2021 --objective rars_ar
torchrun --standalone --nproc_per_node=4 -m rars.cli gr --locales es --seeds 2021 --objective rars_arpp
```

To run the full multi-stage `RARS-AR++` training pipeline across all three locales (US, ES, and JP) with self-distillation grounding:

```bash
torchrun --standalone --nproc_per_node=4 -m rars.cli gr --locales us es jp --seeds 2021 --objective rars_arpp
```

All training and evaluation commands (`rars`, `rars_ar`, and `rars_arpp`) evaluate with all-level retrieval scoring (`all_levels`, with prefix compatibility and lexical features enabled) by default. When `--objective rars_arpp` is invoked without `--init-ckpt`, it automatically reuses the matching `artifacts/gr/esci_<locale>/seed-<seed>/final` checkpoint if present (or trains `RARS-AR` first) and writes the competing-tree checkpoint to `artifacts/gr-arpp/`. Pass `--init-ckpt /path/to/final` to initialize from a custom checkpoint.

To evaluate existing final checkpoints:

```bash
bash scripts/3_gr.sh --evaluation-only
```

Training and retrieval settings are defined in `configs/rars.json`. Use `--work-dir /path/to/run` consistently across all three stages to select a different output directory. Steps 2 and 3 also accept `--locales us`, `--locales es`, or `--locales jp`.

For offline execution, pass `--model-root /path/to/models` to steps 2 and 3. Arrange the pretrained models as follows:

```text
models/
├── google-bert/bert-base-uncased/
├── google-bert/bert-base-multilingual-cased/
├── google-t5/t5-base/
├── sentence-transformers/sentence-t5-base/
└── google/mt5-base/
```

## Quick Check

After data preparation and tokenization, run a short training and evaluation check:

```bash
bash scripts/3_gr.sh --locales us es jp --seeds 2021 \
  --max-steps 2 --limit-queries 4 --batch-size 2
```

## License

This project is released under the MIT License. The license text is provided in `LICENSE`.

ESCI, ESCI-S, pretrained models, and third-party libraries retain their respective licenses.

## Data and Acknowledgments

The ESCI preprocessing and latent-reasoning retriever build on CaLIR / ReGEN, and the semantic-identifier tokenization pipeline builds on RQ-VAE and TIGER. ESCI data come from Amazon ESCI, the tasksource ESCI export, and ESCI-S. Model implementations use Hugging Face Transformers.
