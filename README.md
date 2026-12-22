# Fusion of CNN Features and No-Reference Quality Descriptors for Blind Image Quality Assessment

This repository contains the source code used in our paper:
"Correlation-Aware Training and Learned Fusion for No-Reference Image Quality Assessment".

It includes:
- `preprocess_datasets/`: scripts that prepare the datasets
- `single_model/`: Stage 1, the code of our previous paper, ["Comparing Blind Image Quality Metrics for Reliable Image Assessment"](https://ieeexplore.ieee.org/document/11050384), used here to retrain the EfficientNetV2-S and InceptionV3 backbones on KonIQ-10K with four losses (MSE+PLCC, Huber+PLCC, CCC, CCC+Rank)
- `ensemble_model/`: Stage 2, the fusion heads trained on top of the frozen CCC-trained backbones:
  - FeatCat (`variants/features`): the backbone features are concatenated and passed to an MLP;
  - FeatAttn-5 and FeatAttn-7 (`variants/features_attention`): a cross-attention module in which 5 or 7 no-reference (NR) quality descriptors act as queries.

<br>

## Dataset access and availability
Datasets are not redistributed in this repository. Download them from their official sources into `Datasets/Original/`, next to the repository. The preprocessing scripts then create the folders used by the configuration files:

```
<parent folder>/
├── BIQA-MetricFusion/
└── Datasets/
    ├── Original/    # downloaded datasets (input of the preprocessing scripts)
    ├── KonIQ-10K/   # train/  val/  test/  train_labels.csv  val_labels.csv  test_labels.csv
    ├── LIVEitW/     # images/  LIVEitW_labels.csv
    ├── SPAQ/        # resizeBilin=384x512/  SPAQ_labels.csv
    ├── LIVE2/       # images/  LIVE2_labels.csv
    ├── TID2013/     # images/  TID2013_labels.csv
    └── KADID-10K/   # images/  KADID-10K_labels.csv
```

Label files are CSV files with the columns `image_name` and `MOS` (1-to-5 scale, 5 = best quality).

<br>

## Dataset preprocessing
Install the preprocessing dependencies:

```bash
cd preprocess_datasets
pip install -r requirements.txt
```

| Script | Input (`Datasets/Original/`) | Output (`Datasets/`) |
|---|---|---|
| `data_splitting.py` | `KonIQ-10K/images/`, `KonIQ-10K/KonIQ-10K_labels.csv` | `KonIQ-10K/`: train/val/test sets of 7,705 / 1,008 / 1,360 images and their label files |
| `LIVEitW.py` | `LIVEitW/images/` | `LIVEitW/images/`: bicubic resize so that each side is at least 512 px |
| `SPAQ.py` | `SPAQ/images/` | `SPAQ/resizeBilin=384x512/`: bilinear resize to the smallest size covering 384×512, keeping the aspect ratio |
| `LIVE2.py` | `LIVE2_classes/<distortion>/` | `LIVE2/white_fill=384x512/<distortion>/`: white padding up to at least 384×512 |

<br>

## Environment setup
Use Python 3.11 and install the dependencies of the stage you want to run:

```bash
pip install -r single_model/requirements.txt     # Stage 1
pip install -r ensemble_model/requirements.txt   # Stage 2
```

<br>

## Pre-trained weights
The weights of the models trained in this work are available on Zenodo ([10.5281/zenodo.25528708](https://doi.org/10.5281/zenodo.25528708)):
- `single_model_data.zip`: the Stage 1 backbones;
- `ensemble_model_data.zip`: the Stage 2 fusion models and the frozen backbones they use.

Extract both archives in the repository root and move their content into place:

```bash
unzip single_model_data.zip
unzip ensemble_model_data.zip

mv single_model_data/* single_model/data/
mv ensemble_model_data/pretrained_cnn_data/* ensemble_model/pretrained_cnn_data/
mv ensemble_model_data/features ensemble_model/variants/features/data/
mv ensemble_model_data/features_attention5 ensemble_model/variants/features_attention/data/
mv ensemble_model_data/features_attention7 ensemble_model/variants/features_attention/data/
```

**Stage 1**: `single_model/data/<backbone>_KonIQ-10K_384x512_bsz16_<loss>/`, where `<backbone>` is `efficientnet_v2_s` or `inception_v3` and `<loss>` is `mse-plcc`, `huber-plcc`, `ccc` or `ccc-rank`. Each folder contains:
- `best_model1.weights.h5` and `config_model1.json`: phase 1 (backbone frozen, regression head trained);
- `best_model2.weights.h5` and `config_model2.json`: phase 2 (whole network fine-tuned), the final model.

**Stage 2**:
- `ensemble_model/pretrained_cnn_data/`: the frozen backbones (`model.weights.h5`, `model_config.json`), i.e. the final models of the Stage 1 `ccc` runs;
- `ensemble_model/variants/features/data/features/`: FeatCat;
- `ensemble_model/variants/features_attention/data/features_attention5/`: FeatAttn-5;
- `ensemble_model/variants/features_attention/data/features_attention7/`: FeatAttn-7.

Each fusion model folder contains `best_model.weights.h5` and `config_ensemble.json`.

<br>

## Stage 1: backbone retraining (`single_model`)
Run `main.py` from `single_model/`, since all paths in the configuration files are relative to this folder:

```bash
cd single_model
python main.py
```

Menu options: `1` train, `2` evaluate, `3` model summary, `4`–`7` plots (score distribution, predictions, errors).

Configuration files (`single_model/config`):
- `model_config.json`: the backbone (`net_name`), the input size and the regression head; `freeze_backbone` is `true` in phase 1 and `false` in phase 2.
- `train_config.json`: the training data, batch size, epochs, learning rate, loss (`mse_plcc`, `huber_plcc`, `ccc` or `ccc_rank`) and callbacks. In phase 2, `continue_train` points to the phase 1 checkpoint.
- `evaluate_config.json`: the checkpoint to evaluate (`weights_path`) and the test sets (`test_dirs`, `test_lbs`).

The default files are those of phase 2 of the InceptionV3 run trained with Huber+PLCC. To evaluate another model, change `net_name` and `weights_path`, for example to `data/efficientnet_v2_s_KonIQ-10K_384x512_bsz16_ccc/best_model2.weights.h5`. The default test sets also include FLIVE, which is not used in the paper; remove the datasets you do not have.

<br>

## Stage 2: fusion heads (`ensemble_model`)
FeatAttn needs the NR descriptors of the KonIQ-10K training and validation sets, computed once before training:

```bash
cd ensemble_model
python util/precompute_classical_metrics.py --metrics selected --num-workers 8
```

Run `main.py` from the folder of the fusion head; all paths in its configuration files are relative to this folder:

```bash
cd ensemble_model/variants/features_attention   # or variants/features
python main.py
```

Menu options: `1` train, `2` evaluate, `3` model summary.

Configuration files (`variants/<variant>/config`):
- `ensemble_model_config.json`: the frozen backbones (`pretrained_models`), the descriptors (`classical_algorithms`), and the MLP and attention settings.
- `ensemble_train_config.json`: the training data, batch size, epochs, learning rate, loss (`ccc`) and callbacks.
- `ensemble_evaluate_config.json`: the checkpoint to evaluate (`weights_path`) and the test sets (`data`).

The default files evaluate FeatCat (`variants/features`) and FeatAttn-7 (`variants/features_attention`). For FeatAttn-5, edit the files in `variants/features_attention/config`:
- `ensemble_model_config.json`: `"classical_algorithms": ["blur_effect", "noise", "contrast", "colorfulness", "gmlog_energy"]`
- `ensemble_evaluate_config.json`: `"weights_path": "data/features_attention5/best_model.weights.h5"`

`classical_algorithms` must list the same descriptors, in the same order, as the checkpoint's `config_ensemble.json`, because the weights are restored by layer order.
