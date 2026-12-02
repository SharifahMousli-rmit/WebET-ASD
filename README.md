# ConASD on WebGaze-ASD

Runs the ConASD model (supervised contrastive encoder + classifier) and the
baselines from the ConASD paper (DT, SVM, LR, AdaBoost, ResNet-50+CE) on the
WebGaze-ASD images.

## Input data

Three image types from `WebGaze-ASD/derived/`, each tested separately:

| Folder | Comparable to the ConASD paper |
|---|---|
| `scanpath` | Dataset 1 (Carette et al. scanpath images); colour = time in the clip |
| `aoi_sequence` | new: where the child looked over time |

## What changed from the original code

- **Fixed split.** The split is read from `derived/split_children.csv` in the
  dataset, the split used in the paper, so results can be compared across
  studies. Use `--split_file` for another file, or `--random_split --seed N`
  for a new split. Few-shot samples are drawn with `--seed` (default 42).
- **Split by child.** Each child has 10 images (one per clip). All images of a
  child are in only one of train (70%), validation (10%) or test (20%), so the
  model is never tested on a child it has seen. Few-shot sets (10 to 200 images
  per class) are sampled from the training children only.
- **Validation and test use a fixed resize**, not a random crop, so results do
  not change from run to run.
- **The best epoch on the validation set** is the one tested.
- **Adam optimizer** (lr 1e-3, weight decay 1e-4), as reported in the paper.
  `--optimizer sgd` gives the original SGD.
- **Encoder fine-tuning in stage 2** (`--finetune`), as described in the paper.
  Without it, the encoder is frozen as in `main_linear_old.py`.
- **Mean and std** are computed from the training images (`norm.json`); the
  empty blue channel of the scanpaths gets std 1 to avoid division by zero.
- **RandomResizedCrop scale (0.2, 1)** instead of (0.0, 1), which can produce
  empty crops.
- **Augmentation for AOI sequences** (`util.train_transform`): no horizontal flip
  (it would reverse time), no random crop (it could remove whole region rows) and
  no colour jitter (colour carries the meaning). A small shift in time and random
  masking of short time segments are used instead. Scanpaths and fixation maps
  keep the original ConASD augmentation.
- **GPU memory** (`--stem`): the original code keeps the full image size in the
  first layer (`--stem cifar`, default), which needs about 12 GB of GPU memory at
  224 x 224. On smaller GPUs use `--stem imagenet` (standard ResNet first layer,
  7x7 conv with stride 2 and max pooling), which needs much less memory.
- **Stable training on small sets** (ResNet + CE and the ConASD classifier):
  - the best epoch is picked by **validation AUC** (`--select auc`), not accuracy,
    because accuracy rewards a model that predicts one class for everyone;
  - **class weights** in the loss (`--no_class_weights` to switch off);
  - ConASD classifier only: the encoder is fine-tuned with a **10x smaller learning
    rate** than the classifier (`--encoder_lr_scale 0.1`), and **BatchNorm statistics
    are frozen** (`--train_bn` to update them), so batches of a few images do not
    overwrite the statistics learned by the SupCon encoder.
- **Decision threshold**: results are given at threshold 0.5 and at a threshold
  chosen on the **validation set** (best balanced accuracy, separately at image and
  child level); the test set is never used to choose it. `results.json` has
  `image_level`, `child_level`, `image_level_tuned`, `child_level_tuned`;
  `summarize.py` writes one table for each. Balanced accuracy is reported, since
  plain accuracy rewards predicting the larger class for everyone.
- **Runs on GPU or CPU**, no `plt.show()`; all figures are saved.
- **Results at two levels:** per image, and per child (mean probability over
  the child's 10 clips).

## How to run

```bash
pip install torch torchvision scikit-learn pandas matplotlib pillow

# 1. build the splits once (about 1 minute)
python prepare_splits.py --dataset_root path/to/WebGaze-ASD --out datasets

# 2. check that everything runs (2 epochs, small network)
python run_all.py --quick --reps scanpath --sizes fewshot/10shot

# 3. full experiment (GPU recommended: about 36 ResNet-50 trainings)
python run_all.py

#    or one setting at a time, e.g. scanpaths with 200 shots:
python main_supcon.py --data_root datasets/scanpath --train_set fewshot/200shot
python main_linear.py --data_root datasets/scanpath --train_set fewshot/200shot \
       --ckpt save/SupCon/SupCon_scanpath_200shot_resnet50_lr_0.001_bsz_16_temp_0.01_trial_0/last.pth --finetune
python main_ce.py     --data_root datasets/scanpath --train_set fewshot/200shot
python summarize.py
```

## Outputs

```
results/
├── ConASD/<image type>/<train size>/      results.json, test_predictions.csv,
├── ResNet_CE/<image type>/<train size>/   confusion_matrix.png, tsne_test.png,
│                                          training_curves.png
├── ML_baselines/<image type>.csv
├── summary_image_level.csv                one table, like Table 2 of the paper
└── summary_child_level.csv
```

Metrics: accuracy, precision, recall and F1 (macro and weighted), and AUC.
Class index: TD = 0, ASD = 1, so ASD is the positive class for precision, recall
and AUC (set in `util.EyeImageFolder`; ImageFolder alone would use alphabetical order).

## 5-fold cross-validation

`cv_all.py` repeats the whole experiment five times. The folds are the `fold`
column of `derived/ml_metadata.csv` (child level, stratified: about 11 ASD and
15 TD children per fold). In fold K the test set is fold K, about 10% of the
children of each group from the other folds are the validation set, and the
rest are the training set. Every child is a test child exactly once.

```
python cv_all.py --dataset_root path/to/WebGaze-ASD --reps scanpath aoi_sequence --sizes fewshot/10shot fewshot/100shot train_full --stem imagenet --epochs 50 --num_workers 0
python cv_all.py --folds 3 4 ...     # only some folds
python cv_summarize.py               # mean ± SD over folds
```

Folders: `datasets_cv/foldK`, `results_cv/foldK`, `save_cv/foldK`.
`results_cv/cv_summary_child_level.csv` gives the mean and SD over folds
(threshold 0.5) and `pooled_auc`, the AUC over all 132 test children together.

## Options for few-shot training (v6)

```
--pretrained     ResNet+CE and the ConASD encoder start from ImageNet weights
                 (torchvision; downloaded once, needs internet)
--temp 0.1       SupCon temperature (default 0.01 as in the ConASD paper; 0.1 is the usual value)
--n_views 4      augmented views per image in SupCon (default 2)
--probe          ConASD classifier on a frozen encoder (linear probe) instead of fine-tuning
```
With `--n_views 4` each batch holds twice as many images; if the GPU runs out of
memory use `--batch_size 8`. Use a new `--results_root` / `--save_root` for each
setting so that results are not overwritten.

## Fusion of scanpath and AOI sequence (v7)

`make_fusion_images.py` puts the scanpath (left) and the AOI sequence (right) of
the same child and clip side by side (224 x 448) in `derived/fusion/`. `fusion`
is then used like any other representation (early fusion: one image, one model).
In training each half keeps its own augmentation (the AOI half is never flipped
or cropped). Images are twice as wide, so GPU memory doubles: use `--batch_size 8`
if needed.

```
python make_fusion_images.py --dataset_root path/to/WebGaze-ASD
python run_all.py --dataset_root path/to/WebGaze-ASD --reps fusion --stem imagenet --epochs 50 --num_workers 0
```

## Repeated few-shot draws (v8)

`cv_all.py --draws 0 1 2` repeats each fold with three few-shot draws (same
children and split, other few-shot images); the full training set runs in draw 0
only. `cv_summarize.py` then reports mean ± SD over all runs and a paired
comparison of ConASD and ResNet-50+CE (`cv_paired_conasd_vs_resnet.csv`: mean
difference, runs won by ConASD, Wilcoxon signed-rank test). `ml_baselines.py`
now runs only the sizes given with `--sizes`.

## SupCon learning rate (v9)

`--supcon_lr` sets the learning rate of the SupCon stage (default 0.001, as in
ConASD). With `--pretrained`, 0.001 can destroy the ImageNet features on the full
training set (training loss stays at ln 2 and the model predicts one class);
0.0001 avoids this and is recommended for every training size.
