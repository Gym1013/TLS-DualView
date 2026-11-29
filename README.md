# TLS-DualView: Protocol-Visible Byte and Record-Level Behavior Modeling for Versatile TLS Traffic Classification

This repository contains the code for the paper accepted by IEEE Symposium on Security and Privacy 2027.

Citation: 
```
@INPROCEEDINGS {,
author = { Gu, Yunming and Lin, Xiang and Li, Jianhua },
booktitle = { 2027 IEEE Symposium on Security and Privacy (SP) },
title = {{ TLS-DualView: Protocol-Visible Byte and Record-Level Behavior Modeling for Versatile TLS Traffic Classification }},
year = {2027},
volume = {},
ISSN = {2375-1207},
pages = {1667-1684},
keywords = {encrypted traffic analysis;tls},
doi = {10.1109/SP68766.2027.00088},
url = {https://doi.ieeecomputersociety.org/10.1109/SP68766.2027.00088},
publisher = {IEEE Computer Society},
address = {Los Alamitos, CA, USA},
month =May}
```

## Repository Structure

```text
.
|-- data_processing/      # pcap filtering, session splitting, feature extraction
|-- pre_training/         # pre-training
|-- post_training/        # supervised training and testing
|-- scripts/              # Bash scripts for running experiments
|-- vocabs/               # vocabularies
|-- data/                 # suggested location for datasets
|-- outputs/              # suggested location for generated results
|-- requirements.txt
`-- README.md
```

## Environment

Linux is recommended. We recommend creating the environment with
[Miniconda](https://docs.conda.io/en/latest/miniconda.html).

Create the Conda environment:

```bash
bash scripts/create_conda_env.sh
conda activate tls-dualview
```

Install external packet-processing tools:

```bash
sudo apt update
sudo apt install -y tshark tcpdump mono-runtime
```

When running Python modules directly, add the repository root to `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

Scripts under `scripts/` set `PYTHONPATH` automatically.

## Data Layout

For supervised experiments, the feature extractor expects TLS-only pcap files
that have already been split by five-tuple sessions. Example datasets such as
[CipherSpectrum](https://cgi.cse.unsw.edu.au/~cspectrum/).

For the data preprocessing pipeline, the input dataset should be organized as:

```text
<dataset>/
|-- class_a/<files>
`-- class_b/<files>
```

For feature extraction, the dataset should already be split into `train`, `val`,
and `test`:

```text
<dataset>/
|-- train/<class>/*.pcap
|-- val/<class>/*.pcap
`-- test/<class>/*.pcap
```

If the raw dataset has not been split into `train`/`val`/`test` and is only
organized by class directories, use the helper script first:

```text
data/raw/unsplit/<dataset>/
|-- class_a/<files>
`-- class_b/<files>
```

```bash
INPUT_ROOT=data/raw/unsplit/<dataset> \
OUTPUT_ROOT=data/raw/split/<dataset> \
bash scripts/data_processing/split_labeled_dataset.sh
```

If the dataset does not satisfy the above layout, a dataset-specific splitting
script may be required.

## Data Preprocessing

We recommend using the prepared scripts under `scripts/data_processing`. You can
also run the Python modules manually.

When the input pcaps are raw mixed traffic or contain multiple flows, use the
following pipeline. It will:

1. filter TCP traffic;
2. split pcaps by session;
3. keep TLS/DTLS sessions.

```bash
INPUT_ROOT=data/raw/unsplit/<dataset> \
OUTPUT_ROOT=outputs/repro/data_processing/tcp_only \
WORKERS=8 \
TOOL=auto \
bash scripts/data_processing/filter_tcp_pcaps.sh

INPUT_ROOT=outputs/repro/data_processing/tcp_only \
OUTPUT_ROOT=outputs/repro/data_processing/tuple_split \
WORKERS=8 \
TOOL=splitcap \
SPLITTER=./SplitCap.exe \
SPLITTER_RUNTIME=mono \
bash scripts/data_processing/split_pcaps_by_tuple.sh

INPUT_ROOT=outputs/repro/data_processing/tuple_split \
OUTPUT_ROOT=outputs/repro/data_processing/tls_only \
WORKERS=8 \
bash scripts/data_processing/filter_tls_pcaps.sh
```

`WORKERS` controls the number of parallel workers.

TCP filtering prefers `tcpdump`. Session splitting prefers
[SplitCap](https://www.netresec.com/?page=SplitCap). Both steps can fall back to
`tshark`, but `tshark` splitting can be very slow for large pcap files.

For Linux users running the official `SplitCap.exe`, install `mono-runtime` and
place `SplitCap.exe` under the repository root or `tools/bin/SplitCap.exe` for
auto-detection.

```bash
python -m data_processing.filter_tcp_pcaps --help
python -m data_processing.split_pcaps_by_tuple --help
python -m data_processing.filter_tls_pcaps --help
```

## Feature Extraction

Feature extraction converts session-level pcaps into `train`/`val`/`test` NPZ
files.

Run:

```bash
INPUT_ROOT=outputs/repro/data_processing/tls_only \
OUTPUT_DIR=data/processed/dataset_npz/<dataset> \
WORKERS=8 \
MAX_RECORDS=127 \
REMOVE_SNI_TS=0 \
bash scripts/data_processing/extract_record_features.sh
```

Common variables:

```text
MAX_RECORDS=127       # maximum number of TLS records kept per sample
REMOVE_SNI_TS=0       # set to 1 to enable shortcut masking
WORKERS=8
```

```bash
python -m data_processing.extract_record_features --help
```

## Post-Training

Post-training is the main supervised experiment stage. The following modes are
supported:

```text
main_gate    record + byte branches with gated fusion
record_only  record branch only
byte_only    byte branch only
```

Run training:

```bash
DATASET_DIR=data/processed/dataset_npz/<dataset> \
OUTPUT_DIR=outputs/post_training/<dataset> \
EXPERIMENT=main_gate \
bash scripts/post_training/train.sh
```

By default, `PRETRAINED` is empty, so the record encoder is randomly
initialized.

To load a pre-trained record encoder, pass a checkpoint path with `PRETRAINED`:

```bash
DATASET_DIR=data/processed/dataset_npz/<dataset> \
OUTPUT_DIR=outputs/post_training/<dataset> \
EXPERIMENT=main_gate \
PRETRAINED=outputs/pre_training/<dataset>/checkpoint_epoch_3.pt \
bash scripts/post_training/train.sh
```

Evaluate an existing experiment directory:

```bash
RESULT_DIR=outputs/post_training/<dataset> \
OUTPUT=outputs/post_training/<dataset>/test_eval_metrics.json \
bash scripts/post_training/test.sh
```

```bash
python -m post_training.run_experiment --help
```

## Pre-Training

Pre-training is not required for ordinary supervised reproduction. We provide
pre-trained parameters: [Huggingface](https://huggingface.co/ZeusLoveShy/TLS-DualView-RecordBERT).

First prepare rolling pre-training data:

```bash
INPUT=<pcap-file-or-directory> \
OUTPUT_DIR=data/processed/rolling_tls_records/<dataset> \
NPY_NAME=tls_record_dataset.npy \
bash scripts/data_processing/prepare_pretrain_rolling_dataset.sh
```

Then run Record View pre-training:

```bash
DATA=data/processed/rolling_tls_records/<dataset>/tls_record_dataset.npy \
OUTPUT=outputs/pre_training/<dataset> \
bash scripts/pre_training/tls_record_pretrain.sh
```
