"""Assemble submission/assignment_module_two.ipynb from as2_core.py plus explanations."""
import json
import sys

import nbformat

from nbtools import code, group_info, md, save, segments, HERE

ROOT = HERE.parent
orig = nbformat.read(str(ROOT / "assignment2" / "assignment_module_two.ipynb"), 4)
seg = segments("as2_core.py")
seg["setup"] = (seg["setup"]
                .replace("import numpy as np\n", "import numpy as np\nimport pandas as pd\n")
                .replace('Path(os.environ.get("AIRCRAFT_DATA_DIR", "data"))', 'Path("data")')
                .replace('Path(os.environ.get("AIRCRAFT_RESULTS_DIR", "results"))', 'Path("results")')
                .replace('int(os.environ.get("AIRCRAFT_WORKERS", min(8, os.cpu_count() or 2)))', 'min(8, os.cpu_count() or 2)'))
# discussion texts written after looking at the results (see dev/as2_discussion.json)
disc = json.loads((HERE / "as2_discussion.json").read_text()) if (HERE / "as2_discussion.json").exists() else {}
D = lambda key: md(disc.get(key, f"*TODO: discussion `{key}`*"))

# the student-info cell is filled in by hand in the submission notebook: keep it as it is
out = ROOT / "submission" / "assignment_module_two.ipynb"
info = nbformat.read(str(out), 4).cells[0] if out.exists() else group_info()
cells = [info] + list(orig.cells[:2])
cells.append(md("""
# Setup

All the code is in this notebook. Every training run stores its history and weights in `results/`; when the notebook is executed again the runs already present there are loaded instead of re-trained (delete the folder to train everything from scratch: the runs add up to about 18 hours on an RTX 5090, measured with 3–6 runs sharing the GPU, so the wall-clock time is much lower).
"""))
cells.append(code(seg["setup"]))
cells.append(md("""
## Data

* `torchvision.datasets.FGVCAircraft` with `annotation_level="variant"` downloads the data and provides the official splits: `train` (3,334 images), `val` (3,333), `trainval` (= train + val) and `test` (3,333), 100 classes, ~33 images per class per split.
* Every image has a 20-pixel copyright banner at the bottom: it is cropped away (figure below).
* Images are wide (≈ 1.5 : 1). Squashing them to a square would distort the shapes that distinguish the variants, so the short side is resized and a square is cropped (a non-square input is tested in Part 2B). To make data loading cheap the banner-free, resized images are written to disk once.
* Training augmentation: random-resized crop (25–100 % of the area), horizontal flip (an aircraft seen from the other side is the same variant), mild colour jitter (sky and lighting change). No vertical flip or large rotations: they do not occur in the data.
"""))
cells.append(code(seg["data"]))
cells.append(code("""
import matplotlib.pyplot as plt

train_set = Aircraft("train", 256, make_transform(224, augment=False))
splits = {s: len(Aircraft(s, 256, None)) for s in ("train", "val", "trainval", "test")}
print("images per split:", splits, "| classes:", len(train_set.classes))

rng = np.random.default_rng(0)
idx = rng.choice(len(train_set), 8, replace=False)
aug = make_transform(224, augment=True)
fig, axes = plt.subplots(2, 8, figsize=(18, 5))
for j, i in enumerate(idx):
    img = Image.open(train_set.files[i]).convert("RGB")
    axes[0, j].imshow(img); axes[0, j].set_title(train_set.classes[train_set.labels[i]], fontsize=9)
    x = aug(img).permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN
    axes[1, j].imshow(x.clip(0, 1))
for a in axes.ravel():
    a.axis("off")
axes[1, 0].set_title("augmented", fontsize=9, loc="left")
plt.tight_layout(); plt.show()
"""))
cells.append(md("""
**The copyright banner.** Left: original images with the 20-pixel banner marked in red. Right: the banner-free copy actually stored (short side 256 px); the dashed square is the 224 × 224 centre crop used for evaluation, which keeps only part of the width of these wide images.
"""))
cells.append(code("""
from matplotlib.patches import Rectangle

src_dir = DATA_DIR / "fgvc-aircraft-2013b" / "data" / "images"
fig, axes = plt.subplots(3, 2, figsize=(13, 10))
for row, i in enumerate(idx[:3]):
    orig_img = Image.open(src_dir / train_set.files[i].name).convert("RGB")
    w, h = orig_img.size
    axes[row, 0].imshow(orig_img)
    axes[row, 0].add_patch(Rectangle((0, h - BANNER_PX), w - 1, BANNER_PX - 1, fill=False, ec="red", lw=2.5))
    axes[row, 0].set_title(f"original {w} x {h}, banner = bottom {BANNER_PX} px (red)", fontsize=10)
    small = Image.open(train_set.files[i]).convert("RGB")
    sw, sh = small.size
    axes[row, 1].imshow(small)
    axes[row, 1].add_patch(Rectangle(((sw - 224) / 2, (sh - 224) / 2), 224, 224, fill=False, ec="yellow", lw=2, ls="--"))
    axes[row, 1].set_title(f"used: banner removed, resized to {sw} x {sh}; 224 x 224 centre crop = {224 / sw:.0%} of the width",
                           fontsize=10)
for a in axes.ravel():
    a.axis("off")
plt.tight_layout(); plt.show()
"""))

cells.append(md("""
## Training code and experimental protocol

One training function is used for every experiment, so that the comparisons are fair:

* AdamW (or SGD with Nesterov momentum 0.9, tried in Part 2B), linear warm-up then cosine decay of the learning rate (per iteration; Loshchilov & Hutter, 2017; He et al., 2019), mixed precision (bfloat16), cross-entropy with optional label smoothing, no weight decay on biases and BatchNorm parameters. Optional in Part 2B: a larger learning rate for the classifier head, mixup or CutMix on the training batches.
* **Three splits, three roles.** `train` is used to fit the weights, `val` to take **every** decision (learning rate, architecture components, fine-tuning hyper-parameters, input shape), and `test` only to report the result of the final recipes. The weights of the *last* epoch are always used: no "best epoch" is picked on the evaluation split, so the number of epochs is a fixed part of the recipe.
* **Final runs.** Once a recipe is chosen it is retrained, with exactly the same hyper-parameters and number of epochs, on `trainval` (= train + val, twice as much data) and evaluated **once** on `test`. This is the official protocol of FGVC-Aircraft (Maji et al., 2013: train on trainval, report on test) and it is legitimate because no new decision is taken in this step: the test number is still an unbiased estimate of the chosen recipe. The cost is that the recipe tuned for 3,334 images is applied unchanged to 6,667 (e.g. the epoch count is not re-tuned for the larger set). As a diagnostic, the test accuracy of the models trained on `train` only is also reported at the end ("scheme A"); it is not used for any choice.
* Each validation experiment is run with **2 seeds** and reported as mean ± std, because differences of 1–2 points between single runs can be noise.
"""))
cells.append(code(seg["train"]))
cells.append(code(seg["experiments"]))
cells.append(code("""
def load_runs(prefix):
    cfgs = [cfg for cfg in all_configs() if cfg.name.rsplit("_s", 1)[0] == prefix]
    return [train(cfg, verbose=False) for cfg in cfgs]


def summary(prefix):
    runs = load_runs(prefix)
    accs = [r["final_eval_acc"] for r in runs]
    return np.mean(accs), np.std(accs), runs


def plot_curves(groups, title, metrics=("eval_acc",), ylabel="accuracy (%)"):
    plt.figure(figsize=(8, 4))
    for i, (label, runs) in enumerate(groups.items()):
        for k, run in enumerate(runs):
            h = pd.DataFrame(run["history"])
            for m in metrics:
                plt.plot(h["epoch"], h[m], color=f"C{i}", ls="-" if m.startswith("eval") else "--",
                         alpha=0.9 if k == 0 else 0.4, label=f"{label} ({m.split('_')[0]})" if k == 0 else None)
    plt.xlabel("epoch"); plt.ylabel(ylabel); plt.title(title); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.show()
"""))

cells.append(orig.cells[2])
cells.append(md("""
## Part 1: network

The network is a small **MobileNetV2-style** CNN written with `nn.Conv2d`, `nn.BatchNorm2d`, `nn.ReLU6`, `nn.Linear` (no torchvision model). Its building block is the **inverted residual** with a linear bottleneck (Sandler et al., 2018):

1. a 1×1 convolution *expands* the channels by a factor *t* = 4,
2. a 3×3 **depthwise** convolution (one filter per channel) does the spatial filtering at ~1/9 of the cost of a dense 3×3 convolution,
3. a 1×1 *linear* projection (no ReLU, so that information in the low-dimensional bottleneck is not destroyed) goes back to a few channels,
4. a **residual connection** (He et al., 2016) adds the input when the shapes match.

With 2.2 M parameters it is a small network, which matters when training from scratch on only 3,334 training images (6,667 for the final run). Global average pooling and dropout 0.2 come before the 100-way classifier.

The components that the ablation study removes are exactly these design choices: expansion, residual connections, depthwise convolutions, plus the two regularisers of the training recipe (data augmentation and label smoothing).
"""))
cells.append(code(seg["model"]))
cells.append(code("""
rows = []
for label, kw in P1_ABLATIONS.items():
    m = AircraftNet(**kw.get("model_kwargs", {}))
    rows.append({"variant": label, "parameters (M)": count_params(m) / 1e6})
rows.append({"variant": "ResNet-18 (Part 2)", "parameters (M)": count_params(make_resnet18()) / 1e6})
pd.DataFrame(rows).round(2)
"""))
cells.append(md("""
### Part 1: learning rate

Training recipe: AdamW, batch 64, weight decay 0.05, 5 warm-up epochs + cosine schedule over 150 epochs, label smoothing 0.1, augmentation as above, 224 px input. The learning rate is the most important hyper-parameter of this recipe, so it was chosen first, on the validation split.
"""))
cells.append(code("""
sweep = {f"lr = {lr:g}": load_runs(f"dev_p1_lr{lr:g}")[:1] for lr in P1_LR_SWEEP}
display(pd.DataFrame({k: {"val accuracy (%)": v[0]["final_eval_acc"]} for k, v in sweep.items()}).T.round(2))
plot_curves(sweep, "Part 1: learning rate (train on train, evaluate on val)", metrics=("eval_acc", "train_acc"))
"""))
cells.append(D("p1_lr"))
cells.append(md("""
### Part 1: ablation study

Each variant removes one component of the full model and keeps everything else identical (same recipe, same number of epochs, 2 seeds). Accuracies are on the validation split.
"""))
cells.append(code("""
abl_rows, abl_runs = [], {}
for label in P1_ABLATIONS:
    mean, std, runs = summary("dev_" + p1_tag(label))
    abl_runs[label] = runs
    abl_rows.append({"variant": label, "val acc mean (%)": mean, "std": std,
                     "final train acc (%)": np.mean([r["history"][-1]["train_acc"] for r in runs]),
                     "parameters (M)": runs[0]["params"] / 1e6})
abl = pd.DataFrame(abl_rows).set_index("variant")
abl["Δ vs full"] = abl["val acc mean (%)"] - abl.loc["full model", "val acc mean (%)"]
display(abl.round(2))

plt.figure(figsize=(8, 3.5))
plt.barh(abl.index[::-1], abl["val acc mean (%)"][::-1], xerr=abl["std"][::-1], color=["C0"] * (len(abl) - 1) + ["C2"])
plt.xlabel("validation accuracy (%)"); plt.title("Ablation study (mean ± std over 2 seeds)"); plt.show()
plot_curves({k: v for k, v in abl_runs.items()}, "Ablations: validation accuracy")
plot_curves({k: abl_runs[k] for k in ("full model", "no data augmentation", "standard instead of depthwise conv")},
            "Train (dashed) vs validation (solid) loss", metrics=("eval_loss", "train_loss"), ylabel="loss")
"""))
cells.append(D("p1_ablation"))
cells.append(md("""
### Part 1: test accuracy

The full model is retrained with the same recipe on `trainval` (2 seeds) and evaluated once on `test`.
"""))
cells.append(code("""
def final_results(tag):
    runs = [train(cfg, verbose=False) for cfg in final_configs() if cfg.name.startswith(f"final_{tag}_")]
    accs = [r["final_eval_acc"] for r in runs]
    return np.mean(accs), np.std(accs), runs

p1_test = final_results("p1")
print(f"Part 1, test accuracy: {p1_test[0]:.2f} ± {p1_test[1]:.2f} %  (seeds: {[round(r['final_eval_acc'], 2) for r in p1_test[2]]})")
"""))

cells.append(orig.cells[3])
cells.append(md("""
ResNet-18 (He et al., 2016) from `torchvision.models` with `ResNet18_Weights.IMAGENET1K_V1`; the 1000-way ImageNet classifier is replaced by a new `nn.Linear(512, 100)`. All layers are fine-tuned.

### Part 2A: the Part 1 recipe

Exactly the hyper-parameters of the best Part 1 model: AdamW, lr 4e-3 for all layers, weight decay 0.05, 150 epochs with 5 warm-up epochs, label smoothing 0.1, same augmentation, 224 px.
"""))
cells.append(code("""
def plot_stage(groups, title):
    \"\"\"Accuracy (left) and loss (right) of several runs: solid = validation, dashed = training.\"\"\"
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    for i, (label, runs) in enumerate(groups.items()):
        for k, run in enumerate(runs):
            h = pd.DataFrame(run["history"])
            for ax, m in zip(axes, ("acc", "loss")):
                kw = {"color": f"C{i}", "alpha": 0.9 if k == 0 else 0.35}
                ax.plot(h["epoch"], h[f"eval_{m}"], ls="-", label=label if k == 0 else None, **kw)
                ax.plot(h["epoch"], h[f"train_{m}"], ls="--", **kw)
    axes[0].set_ylabel("accuracy (%)"); axes[1].set_ylabel("loss")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    axes[1].set_ylim(0, 5)
    axes[0].legend(fontsize=8)
    fig.suptitle(title + "  (solid: val, dashed: train; faint: 2nd seed)")
    plt.tight_layout(); plt.show()


p2a_mean, p2a_std, p2a_runs = summary("dev_" + p2_tag(P2A_RECIPE))
print(f"2A validation accuracy: {p2a_mean:.2f} ± {p2a_std:.2f} %")
plot_curves({"Part 1 full model": abl_runs["full model"], "2A ResNet-18, Part 1 recipe": p2a_runs},
            "Part 1 vs 2A: train (dashed) and validation (solid) accuracy", metrics=("eval_acc", "train_acc"))
plot_curves({"2A ResNet-18, Part 1 recipe": p2a_runs},
            "2A: train (dashed) and validation (solid) loss", metrics=("eval_loss", "train_loss"), ylabel="loss")
"""))
cells.append(D("p2a"))
cells.append(md("""
### Part 2B: tuning the training hyper-parameters

The input stays **224 × 224** (the input shape is pre-processing, not a training hyper-parameter, and is studied separately below). The search is **greedy, one group of hyper-parameters at a time**: each stage tries a few values on top of the best recipe found so far (2A at the start), and the candidate with the best mean validation accuracy over 2 seeds becomes the new best recipe. The current best is always one of the candidates ("keep"), so a change is adopted only if it helps. If a value at the edge of a grid wins, the grid is extended once in that direction. The stages follow the usual order of importance of the hyper-parameters (the learning rate first: Smith, 2017):

* **S1: optimizer and learning rate.** AdamW with lr ∈ {1e-3, 2e-3, 4e-3 (= 2A)}, weight decay 0.05, and SGD with Nesterov momentum 0.9 and weight decay 1e-4 with lr ∈ {0.003, 0.01, 0.03}. AdamW was chosen in Part 1 for training from scratch, but SGD with momentum is the standard optimizer for fine-tuning ImageNet models (Kornblith et al., 2019, use it for all their fine-tuning experiments, FGVC-Aircraft included) and adaptive methods can generalise worse than SGD (Wilson et al., 2017). Li et al. (2020) show that the best fine-tuning learning rate depends on how far the target domain is from ImageNet, so it has to be searched rather than taken from a default. (In AdamW the weight decay is decoupled from the gradient step, Loshchilov & Hutter, 2019, so its value is not comparable with the SGD one.)
* **S2: learning rate of the new head.** The classifier starts from random weights while the backbone is pretrained: lower layers compute general features, the higher ones are more task-specific (Yosinski et al., 2014), which motivates *discriminative* learning rates (Howard & Ruder, 2018). Head lr = backbone lr vs 10 × backbone lr.
* **S3: weight decay**: × 1/3, × 1, × 3 the current value.
* **S4: length of the schedule**: 50, 100 or 150 epochs (warm-up scaled proportionally, at least 2 epochs). A pretrained network fits the training set quickly (see 2A), so a shorter cosine schedule may be enough.
* **S5: stronger regularisation**: none vs mixup (α = 0.2; Zhang et al., 2018) vs CutMix (α = 1, every batch; Yun et al., 2019). The network reaches ~100 % training accuracy, so mixing images and labels could reduce over-fitting. For mixed training batches the reported training accuracy counts a prediction as correct if it is the label with the larger weight. Label smoothing 0.1 is kept throughout (it is part of the recipe; Müller et al., 2019).
"""))
cells.append(code("""
hp_rows, p2b_hp, _ = p2b_search()
cols = ["stage", "candidate", "run", "val acc mean (%)", "std", "final train acc (%)", "chosen"]
hp = pd.DataFrame([{k: r[k] for k in cols} for r in hp_rows])
display(hp.round(2).style.apply(lambda r: ["font-weight: bold" if r["chosen"] else ""] * len(r), axis=1)
        .format(precision=2).hide(axis="index"))
print("selected 2B hyper-parameters:", {k: v for k, v in p2b_hp.items() if k != "model"})
for stage in P2B_STAGES:
    plot_stage({r["candidate"]: r["runs"] for r in hp_rows if r["stage"] == stage}, stage)
"""))
cells.append(code("""
p2b_hp_runs = [r for r in hp_rows if r["chosen"]][-1]["runs"]
plot_stage({"2A (Part 1 recipe)": p2a_runs, "2B selected hyper-parameters": p2b_hp_runs}, "2A vs selected 2B recipe")
"""))
cells.append(D("p2b"))

cells.append(md("""
### Part 2B: input shape (pre-processing)

With the selected hyper-parameters fixed, the shape of the input image is compared on `val`. This is a choice of pre-processing, not of the training hyper-parameters, so it is kept apart from the search above.

A batch is a single tensor, so all images in it must have the same size; a square is only the convention inherited from ImageNet training, and ResNet-18 is fully convolutional up to the global average pooling, so it accepts any input size with the same pretrained weights. The FGVC-Aircraft images are about 1.5 : 1: the stored copy has short side 256 = 224 × 8/7 (the ImageNet convention) and width ≈ 384, so the 224 × 224 centre crop keeps only 224 / 384 ≈ 58 % of the width (see the figure in the Data section) and can cut off the nose or the tail, which help to tell variants apart.

* **(a) 224 × 224 square centre crop** (used so far).
* **(b) 224 × 336, aspect-preserving**: evaluation resizes the whole banner-free image to 224 × 336; training uses `RandomResizedCrop((224, 336), scale=(0.25, 1), ratio=(1.2, 1.8))` with the same flip and colour jitter. 1.5 × the pixels of (a).

**Not re-run: larger inputs.** Fine-grained recognition on FGVC-Aircraft is commonly done at 448 px (Lin et al., 2015; Cui et al., 2018), to put more pixels on the small details that separate variants. A preliminary run with the 2A hyper-parameters and 448 × 448 inputs reached 80.5 ± 0.5 % on `val` (2A at 224 px: 70.2 %), the largest single improvement we found. With the new hyper-parameters, 448 × 448 and 448 × 672 inputs (4 × and 6 × the pixels and training time of (a)) were **not run for lack of time**, so that number is only a reference and is not used below.
"""))
cells.append(code("""
in_rows, p2b_in, _ = p2b_inputs()
inp = pd.DataFrame([{"input": r["candidate"], "run": r["run"], "val acc mean (%)": r["val acc mean (%)"], "std": r["std"],
                     "final train acc (%)": r["final train acc (%)"],
                     "pixels (x 224²)": r["recipe"]["res"] * (r["recipe"]["width"] or r["recipe"]["res"]) / 224 ** 2,
                     "chosen": r["chosen"]} for r in in_rows])
display(inp.round(2))
b5, _ = dev_runs({**P2A_RECIPE, "res": 448})  # preliminary run (cached as "dev_p2_b5")
print("reference, preliminary run (2A hyper-parameters, 448 x 448): val "
      f"{np.mean([r['final_eval_acc'] for r in b5]):.2f} ± {np.std([r['final_eval_acc'] for r in b5]):.2f} %")
plot_stage({r["candidate"]: r["runs"] for r in in_rows}, "Input shape, with the selected 2B hyper-parameters")
"""))
cells.append(D("p2b_input"))

cells.append(md("""
## Test results

The selected recipes are retrained on `trainval` (2 seeds each) and evaluated once on `test` (**scheme B**, the official protocol, see *Training code and experimental protocol*). For comparison, the **scheme A** columns give the test accuracy of the *validation* models, i.e. the same recipes trained on `train` only: the same weights as in the validation column, evaluated on the other split. These numbers are only a diagnostic of the splits. None of them was used for any choice: all choices were made on `val`.
"""))
cells.append(code("""
names = {"p1": "Part 1: custom CNN from scratch", "p2a": "Part 2A: ResNet-18, Part 1 recipe",
         "p2b_" + p2_tag(p2b_hp)[3:]: "Part 2B: tuned hyper-parameters, 224 x 224",
         "p2b_" + p2_tag(p2b_in)[3:]: f"Part 2B: tuned hyper-parameters + input {next(r['candidate'] for r in in_rows if r['chosen'])}"}
rows = []
for tag, (recipe, dev_name) in final_recipes().items():
    val = [train(dev_config(dev_name[4:], recipe, s), verbose=False)["final_eval_acc"] for s in SEEDS]
    test_a = [test_of_dev(f"{dev_name}_s{s}") for s in SEEDS]
    test_b = [train(final_config(tag, recipe, s), verbose=False)["final_eval_acc"] for s in SEEDS]
    rows.append({"model": names[tag], "val (train only)": np.mean(val), "± val": np.std(val),
                 "test, scheme A (train only)": np.mean(test_a), "± A": np.std(test_a),
                 "test, scheme B (trainval)": np.mean(test_b), "± B": np.std(test_b),
                 "B seeds": [round(a, 2) for a in test_b]})
final = pd.DataFrame(rows).set_index("model")
final.round(2)
"""))
cells.append(D("schemeA"))
cells.append(code("""
# Some test predictions of the final Part 2B model (seed 0): green = correct, red = wrong
best_cfg = final_configs()[-1]
model = build_model(best_cfg).to(DEVICE)
model.load_state_dict(torch.load(RESULTS_DIR / f"{best_cfg.name}.pt", map_location=DEVICE))
model.eval()
test_set = Aircraft("test", short_side_for(best_cfg.res), make_transform(best_cfg.res, False, best_cfg.width))
rng = np.random.default_rng(1)
idx = rng.choice(len(test_set), 12, replace=False)
x = torch.stack([test_set[i][0] for i in idx]).to(DEVICE)
with torch.no_grad(), torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
    pred = model(x).argmax(1).cpu().numpy()
fig, axes = plt.subplots(2, 6, figsize=(18, 6))
for a, i, p in zip(axes.ravel(), idx, pred):
    a.imshow(Image.open(test_set.files[i]).convert("RGB")); a.axis("off")
    true = test_set.classes[test_set.labels[i]]
    a.set_title(f"true {true}\\npred {test_set.classes[p]}", fontsize=9, color="green" if p == test_set.labels[i] else "red")
plt.tight_layout(); plt.show()
"""))
cells.append(D("conclusion"))
cells.append(md("""
## References

* M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
* K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
* S. Maji, E. Rahtu, J. Kannala, M. Blaschko, A. Vedaldi. *Fine-Grained Visual Classification of Aircraft.* arXiv:1306.5151, 2013 (the dataset).
* A. C. Wilson, R. Roelofs, M. Stern, N. Srebro, B. Recht. *The Marginal Value of Adaptive Gradient Methods in Machine Learning.* NeurIPS 2017.
* S. Kornblith, J. Shlens, Q. V. Le. *Do Better ImageNet Models Transfer Better?* CVPR 2019.
* H. Li, P. Chaudhari, H. Yang, M. Lam, A. Ravichandran, R. Bhotika, S. Soatto. *Rethinking the Hyperparameters for Fine-tuning.* ICLR 2020.
* L. N. Smith. *Cyclical Learning Rates for Training Neural Networks.* WACV 2017.
* J. Yosinski, J. Clune, Y. Bengio, H. Lipson. *How Transferable Are Features in Deep Neural Networks?* NeurIPS 2014.
* J. Howard, S. Ruder. *Universal Language Model Fine-tuning for Text Classification.* ACL 2018.
* I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019.
* I. Loshchilov, F. Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR 2017.
* T. He, Z. Zhang, H. Zhang, Z. Zhang, J. Xie, M. Li. *Bag of Tricks for Image Classification with Convolutional Neural Networks.* CVPR 2019.
* H. Zhang, M. Cisse, Y. N. Dauphin, D. Lopez-Paz. *mixup: Beyond Empirical Risk Minimization.* ICLR 2018.
* S. Yun, D. Han, S. J. Oh, S. Chun, J. Choe, Y. Yoo. *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features.* ICCV 2019.
* R. Müller, S. Kornblith, G. Hinton. *When Does Label Smoothing Help?* NeurIPS 2019.
* T.-Y. Lin, A. RoyChowdhury, S. Maji. *Bilinear CNN Models for Fine-grained Visual Recognition.* ICCV 2015.
* Y. Cui, Y. Song, C. Sun, A. Howard, S. Belongie. *Large Scale Fine-Grained Categorization and Domain-Specific Transfer Learning.* CVPR 2018.
"""))

save(cells, out)
print("wrote", out)
