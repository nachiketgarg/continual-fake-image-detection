# Data preparation

ADCD reads every task from a folder with this layout:

```
<root>/<task_name>/train/**/0_real/*.png
<root>/<task_name>/train/**/1_fake/*.png
<root>/<task_name>/val/**/0_real/*.png
<root>/<task_name>/val/**/1_fake/*.png
<root>/<task_name>/test/**/{0_real,1_fake}/*.png   (optional; set data.test_split)
```

Intermediate folders (for example object categories) are allowed. The label comes from the nearest `0_real` or `1_fake` folder in the path.

## CDDB (main benchmark)

The Continual Deepfake Detection Benchmark (Li et al., WACV 2023) can be downloaded from the authors' repository: <https://github.com/Coral79/CDDB>. It already uses the layout above, so `data.root` can point straight at the extracted folder. The EASY stream used in `configs/cddb_easy.yaml` is:

`gaugan → biggan → cyclegan → imle → deepfake (FaceForensics++) → crn → wild (WildDeepfake)`

The HARD and LONG streams from the paper can be run by editing `data.tasks`.

## GenImage (diffusion tasks, Objective 2)

GenImage (Zhu et al., NeurIPS 2023 Datasets & Benchmarks) provides one sub-folder per generator, with `train|val` splits and `ai` / `nature` classes: <https://github.com/GenImage-Dataset/GenImage>. To use a generator as an ADCD task, rename (or symlink) its folders:

```
GenImage/<generator>/train/ai      ->  <root>/genimage_<name>/train/1_fake
GenImage/<generator>/train/nature  ->  <root>/genimage_<name>/train/0_real
GenImage/<generator>/val/ai        ->  <root>/genimage_<name>/val/1_fake
GenImage/<generator>/val/nature    ->  <root>/genimage_<name>/val/0_real
```

GenImage has no separate test split. When `test` is missing, `scripts/train.py` falls back to `val` for evaluation and prints a warning. In that case, carve a disjoint held-out subset out of `train` for importance estimation if you need strict separation. Each GenImage generator is very large, so `max_per_class` in the config caps the number of images used per class.

## Held-out generators (zero-shot test)

Generators that never appear in the training stream, such as further GenImage subsets, should be evaluated separately as a zero-shot generalisation test. They are not continual-learning tasks, and their scores should not be averaged into the AA, AF or BWT metrics.
