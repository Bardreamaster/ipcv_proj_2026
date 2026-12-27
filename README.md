# Image Processing and Computer Vision Project

Our team's solutions to the two assignments of the course "Image Processing and Computer Vision" at the University of Bologna (2026 spring semester). The notebooks in [`submission/`](submission/) are the versions we handed in.

| Assignment | Task | Notebook |
|---|---|---|
| 1 | Detect euro coins in photos, classify their denomination with classical computer vision (no learning), and count the total value | [`submission/assignment_module_one.ipynb`](submission/assignment_module_one.ipynb) |
| 2 | Classify 100 aircraft variants of FGVC-Aircraft: a CNN trained from scratch, then a fine-tuned ResNet-18 | [`submission/assignment_module_two.ipynb`](submission/assignment_module_two.ipynb) |

## Results

**Assignment 1 (coins).** Hough circle detection, colour-based material, size relative to the bimetallic coins, and SIFT matching against the reference coins, fused with a soft material constraint. On our hand-labelled ground truth (328 coins in 142 images, used only for evaluation): material correct for 92 % of coins, denomination for 64 %, total printed 135.16 € against a labelled total of 134.19 €.

**Assignment 2 (aircraft), test accuracy, mean of 2 seeds.** All choices were made on the validation split; the final models were retrained on `trainval` and evaluated once on `test`.

| Model | Test accuracy |
|---|---|
| Part 1: MobileNetV2-style CNN from scratch (2.2 M parameters) | 80.9 % |
| Part 2A: ResNet-18 (ImageNet), Part 1 hyper-parameters | 84.2 % |
| Part 2B: ResNet-18, tuned (AdamW, mixup, 150 epochs), 224 × 224 | 85.4 % |
| Part 2B: same recipe, 224 × 336 input | **87.6 %** |

## Repository layout

```
submission/   the two notebooks as submitted (code, outputs and discussion)
dev/          code used to build them: as2_core.py and build_as2.py (assignment 2),
              training queue scripts, the coin ground-truth labels and review page
assignment1/  assignment 1 task template provided by the course (*_origin.ipynb)
assignment2/  idem for assignment 2
```

## Running the notebooks

Python 3.13 and `uv`: run `uv sync` inside `assignment1/` or `assignment2/`, then open the notebook in `submission/` with that environment.

- Assignment 1 expects the course's coin dataset (not included in this repository) unzipped as `submission/coin_dataset/`.
- Assignment 2 downloads FGVC-Aircraft through `torchvision` into `submission/data/` and stores every training run in `submission/results/`. Training everything from scratch took about 6 hours on one RTX 5090.

## Team

- Weijie Fu
- Shengbo Kang
- [Jinqi Wei](https://github.com/Bardreamaster)
