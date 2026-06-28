# SELD-MoHA: Mixture of Heterogeneous Adapters for Sound Event Localization and Detection

This repository provides the official implementation of **SELD-MoHA**, a parameter-efficient adaptation method for sound event localization and detection (SELD). The method inserts a Mixture of Heterogeneous Adapters (MoHA) into an HTSAT-based SELD backbone and uses router-based expert fusion to adapt pretrained SELD models to target scenes with limited trainable parameters.

The code is released from the paper branch and keeps only the SELD-MoHA implementation and reproducible training/evaluation utilities. Later exploratory experiments are intentionally not included in this release branch.

## Highlights

- HTSAT-based SELD backbone with multi-ACCDOA output.
- MoHA adapter module with heterogeneous experts such as DCT, SE, MLP, Mona, and convolutional adapters.
- Parameter-efficient fine-tuning configs for STARSS23 and related SELD datasets.
- Training, inference, evaluation, preprocessing, and visualization utilities based on PyTorch Lightning and Hydra.

## Environment

The project was developed with Python 3.11. Install the dependencies with:

```bash
pip install -r requirements.txt
```

Training and evaluation expect CUDA-enabled PyTorch for GPU acceleration.

## Data Preparation

Datasets are not included in this repository. Put downloaded datasets under `datasets/` and run the corresponding preparation script after checking paths inside the script.

```bash
bash scripts/prepare_starss23.bash
# bash scripts/prepare_dcase2021.bash
# bash scripts/prepare_l3das22.bash
```

The default STARSS23 configs expect the processed data layout described in `configs/data/starss23/*.yaml`.

## Checkpoints

Checkpoints are not included in the repository. Place pretrained or fine-tuned checkpoints under `ckpts/`.

The default fine-tuning configs use:

```text
ckpts/mACCDOA-HTSAT-0.567.ckpt
```

You can override any checkpoint path from the command line:

```bash
python src/train.py experiment=starss23/finetune_maccdoa_MixAdapter model.kwargs.pretrained_path=/path/to/pretrained.ckpt
```

## Training

Train the SELD-MoHA model on STARSS23:

```bash
python src/train.py experiment=starss23/finetune_maccdoa_MixAdapter
```

Train common comparison settings:

```bash
python src/train.py experiment=starss23/finetune_maccdoa
python src/train.py experiment=starss23/finetune_maccdoa_adapterbit
python src/train.py experiment=starss23/finetune_maccdoa_dct_adapter
python src/train.py experiment=starss23/finetune_maccdoa_adapterSE
python src/train.py experiment=starss23/finetune_maccdoa_convAdapter
python src/train.py experiment=starss23/finetune_maccdoa_monaAdapter
```

The main MoHA configuration is:

```text
configs/experiment/starss23/finetune_maccdoa_MixAdapter.yaml
configs/adapt/mixture_existing_adapter.yaml
```

## Inference and Evaluation

Run inference with a trained checkpoint:

```bash
python src/infer.py experiment=starss23/finetune_maccdoa_MixAdapter ckpt_path=ckpts/seld_moha.ckpt model.kwargs.pretrained_path=null
```

The inference script runs Lightning validation or testing with a checkpoint. To evaluate saved prediction CSV files directly, use:

```bash
python src/evaluate.py --gt_csv_dir /path/to/metadata_csv --pred_csv_dir /path/to/prediction_csv --nb_classes 13
```

## Repository Structure

```text
configs/                 Hydra configs for data, model, training, adapters, and experiments
scripts/                 Dataset preparation and utility scripts
src/models/              SELD models and adapter modules
src/loss/                ACCDOA and multi-ACCDOA losses
src/data/                Dataset and datamodule implementations
src/visual/              Visualization utilities for adapter routing and activation analysis
```

## Citation

If you use this code, please cite the SELD-MOHA paper.

```bibtex
@inproceedings{seld_moha,
  title     = {SELD-MOHA: A Fine-Tuning Method with the Mixture of Heterogeneous Adapters for Sound Event Localization and Detection},
  author    = {Liang, Yun and Zhang, Peng and Zhong, Cankun and Lin, Yishen and Gu, Luoan and Chen, Yan},
  booktitle = {ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {14847--14851},
  year      = {2026},
  doi       = {10.1109/ICASSP55912.2026.11462164}
}
```

## Acknowledgements

This implementation is built on the PSELDNets codebase and uses components or ideas from HTS-AT, Swin Transformer, PaSST, PANNs, PyTorch Lightning, Hydra, and the lightning-hydra-template project. Copyright and reference notes in third-party source files are retained where applicable.
