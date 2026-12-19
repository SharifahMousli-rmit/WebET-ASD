# WebET-ASD: Code

Code for the WebGaze-ASD dataset: a webcam eye-tracking dataset of 132 children with autism spectrum disorder (ASD) and typically developing (TD) children watching short social videos at home.

The repository contains the scripts used to build the model-ready images, run the technical validation, train and evaluate the benchmark classifiers (including ConASD), and produce the figures of the paper.

## Repository structure

```
├── make_ml_images_v2.py         scanpath and AOI-sequence images (224 x 224)
├── aoi_percentage_analysis.py   technical validation: percentage of fixation time per region
├── paper_figures_v2.py          figures of the paper (time course, model inputs, fusion example)
└── conasd/
    ├── make_fusion_images.py    fusion images (scanpath | AOI sequence, 224 x 448)
    ├── cv_all.py                5-fold cross-validation for all models (main entry point)
    ├── run_all.py               runs all models on one split
    ├── prepare_splits.py        builds train / validation / test folders by child
    ├── ml_baselines.py          classical classifiers (DT, SVM, LR, AdaBoost)
    ├── main_ce.py               ResNet-50 with cross-entropy
    ├── main_supcon.py           ConASD stage 1: supervised contrastive learning
    ├── main_linear.py           ConASD stage 2: classifier (with encoder fine-tuning)
    ├── cv_summarize.py          child- and image-level AUC tables and paired tests
    ├── case_studies.py          model errors: case children, correct vs. misranked, per-clip AUC
    ├── networks/, losses.py, util.py
    └── evaluate.py, summarize.py, quality_check.py
```

## Requirements

Python 3.10 or later with PyTorch and torchvision (a GPU is recommended), and:

```
pip install numpy pandas scipy scikit-learn statsmodels matplotlib pillow
```

`paper_figures_v2.py` also needs `ffmpeg` and the stimulus video, which is not distributed.

## Data

Download the WebGaze-ASD dataset from the RMIT University research data repository (https://doi.org/10.25439/rmt.34741506) and pass its main folder (the one that contains `survey_data.csv` and `derived/`) as `--dataset_root`.

## Usage

**1. Model-ready images** (already included in the dataset; only needed to rebuild them)

```
python make_ml_images_v2.py path/to/WebGaze-ASD
python conasd/make_fusion_images.py --dataset_root path/to/WebGaze-ASD
```

**2. Technical validation**

```
python aoi_percentage_analysis.py path/to/WebGaze-ASD results_aoi
```

**3. Benchmark** (5 child-level folds x 3 draws of training images; settings used in the paper)

```
cd conasd
python cv_all.py --dataset_root path/to/WebGaze-ASD --reps aoi_sequence scanpath fusion \
       --sizes fewshot/10shot fewshot/20shot fewshot/50shot fewshot/100shot --draws 0 1 2 \
       --stem imagenet --pretrained --temp 0.1 --n_views 4 --supcon_lr 0.0001 \
       --epochs 50 --batch_size 8 --cv_root cv_results
```

Results are written to `cv_results/`: `cv_summary_child_level.csv` (main measure), `cv_summary_image_level.csv` and `cv_paired_conasd_vs_resnet.csv`. Use `--skip ml ce conasd` to leave out model types and `--num_workers 0` on Windows.

**4. Case studies**

```
python case_studies.py --dataset_root path/to/WebGaze-ASD --cv_root cv_results \
       --method ConASD --rep aoi_sequence --size 10shot --ages 5 6
```

## Evaluation protocol

- Every child is assigned to one of five folds (`derived/ml_metadata.csv`), balanced by group. All images of a child are in the same fold, so a model is never tested on a child it has seen during training.
- In each fold, one fold is the test set, about 10% of the remaining children of each group form the validation set (used to select the epoch), and the rest are used for training.
- A child's score is the mean predicted probability of ASD over the child's clips; the main measure is the child-level AUC, reported as mean and SD over runs.

## Citation

If you use this code or the dataset, please cite:

```
Mousli, Sharifah Hussein A; Taheri, Sona; He, Estrid; Laycock, Robin (2026). WebET-ASD: Webcam Eye-Tracking Dataset of Autistic and Typically Developing Children Watching Dynamic Social Scenes. RMIT University. Dataset. https://doi.org/10.25439/rmt.34741506.v1
```

## License

© Sharifah Mousli, Sona Taheri, Estrid He and Robin Laycock 2026, The dataset itself is released under CC BY-NC 4.0.
