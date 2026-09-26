# Learning Multiresolution Relevance for Hierarchical Generative Retrieval

本仓库提供论文 **“Learning Multiresolution Relevance for Hierarchical Generative Retrieval”** 的配套源代码。

RARS 学习语义标识符层次结构上的查询级相关性分布。本仓库支持 ESCI-US、ESCI-ES 和 ESCI-JP，运行流程分为数据准备、语义标识符生成和生成式检索三个阶段。

## 环境配置

使用 Python 3.10 或更高版本（已在 Python 3.12 上测试），并安装支持 CUDA 的 PyTorch 进行训练。

训练流程采用单 GPU、单进程。在多 GPU 机器上，运行脚本前请设置 `CUDA_VISIBLE_DEVICES=0`。

```bash
cd /path/to/RARS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## 数据准备

准备已完成关联的 ESCI parquet 文件，以及完整的 ESCI-S 商品类别元数据，并按照以下结构放置本地输入文件：

```text
raw/
├── esci/data/train-*.parquet
├── esci/data/test-*.parquet
└── esci.json.zst
```

生成三个地区对应的数据集：

```bash
bash scripts/1_prepare_data.sh \
  --hf-data-dir raw/esci/data \
  --esci-s-json-zst raw/esci.json.zst
```

该脚本执行类别过滤、构建商品映射，并将训练和评测数据导出至 `artifacts/data/`。

## 语义标识符生成

使用 BERT 为 US 商品生成嵌入，使用多语言 BERT 为 ES/JP 商品生成嵌入，随后训练 RQ-VAE 分词器并导出四层语义标识符：

```bash
bash scripts/2_tokenization.sh
```

分词器检查点和语义标识符保存在 `artifacts/tokenization/`。

## 生成式检索

US 使用 T5-base，ES/JP 使用 mT5-base 训练 RARS，随后采用全层级检索评分评测最终检查点：

```bash
bash scripts/3_gr.sh
```

默认运行会依次处理三个地区和五个随机种子。模型检查点、检索排序结果以及 Recall/NDCG 指标保存在 `artifacts/gr/`，汇总结果写入 `artifacts/results.json`。

仅运行一个地区和一个随机种子：

```bash
bash scripts/3_gr.sh --locales us --seeds 2020
```

评测已有的最终检查点：

```bash
bash scripts/3_gr.sh --evaluation-only
```

训练和检索设置定义在 `configs/rars.json` 中。若需更改输出目录，请在三个阶段中一致使用 `--work-dir /path/to/run`。第 2、3 阶段也支持 `--locales us`、`--locales es` 或 `--locales jp`。

离线运行时，请在第 2、3 阶段传入 `--model-root /path/to/models`，并按照以下结构放置预训练模型：

```text
models/
├── google-bert/bert-base-uncased/
├── google-bert/bert-base-multilingual-cased/
├── google-t5/t5-base/
└── google/mt5-base/
```

## 快速检查

完成数据准备和语义标识符生成后，运行一次短程训练与评测检查：

```bash
bash scripts/3_gr.sh --locales us es jp --seeds 2020 \
  --max-steps 2 --limit-queries 4 --batch-size 2
```

## 许可证

本项目采用 MIT 许可证，许可证全文见 `LICENSE`。

潜在状态检索器沿用 CaLIR。ESCI、ESCI-S、预训练模型及第三方库均保留各自的许可证。
