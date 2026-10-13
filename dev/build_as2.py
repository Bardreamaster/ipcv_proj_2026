"""Assemble submission/assignment_module_two.ipynb from as2_core.py plus explanations."""
import json
import sys

import nbformat

from nbtools import code, group_info, md, save, segments, HERE

ROOT = HERE.parent
orig = nbformat.read(str(ROOT / "assignment2" / "assignment_module_two.ipynb"), 4)
seg = segments("as2_core.py")
seg["setup"] = (seg["setup"]
                .replace('Path(os.environ.get("AIRCRAFT_DATA_DIR", "data"))', 'Path("data")')
                .replace('Path(os.environ.get("AIRCRAFT_RESULTS_DIR", "results"))', 'Path("results")')
                .replace('int(os.environ.get("AIRCRAFT_WORKERS", min(8, os.cpu_count() or 2)))', 'min(8, os.cpu_count() or 2)'))
# discussion texts written after looking at the results (see dev/as2_discussion.json)
disc = json.loads((HERE / "as2_discussion.json").read_text()) if (HERE / "as2_discussion.json").exists() else {}
D = lambda key: md(disc.get(key, f"*TODO: discussion `{key}`*"))

cells = [group_info()] + list(orig.cells[:2])
cells.append(md("""
# Setup

All the code is in this notebook. Every training run stores its history and weights in `results/`; when the notebook is executed again the runs already present there are loaded instead of re-trained (delete the folder to train everything from scratch: about 2 GPU-hours on an RTX 5090, mostly spent in the 2 × 15 runs of the validation experiments).
"""))
cells.append(code(seg["setup"]))
cells.append(md("""
## Data

* `torchvision.datasets.FGVCAircraft` with `annotation_level="variant"` downloads the data and provides the official splits: `train` (3,334 images), `val` (3,333), `trainval` (= train + val) and `test` (3,333), 100 classes, ~33 images per class per split.
* Every image has a ~20-pixel copyright banner at the bottom: it is cropped away.
* Images are wide (≈ 1.5 : 1). Squashing them to a square would distort the shapes that distinguish the variants, so the short side is resized and a square is cropped. To make data loading cheap the banner-free, resized images are written to disk once.
* Training augmentation: random-resized crop (25–100 % of the area), horizontal flip (an aircraft seen from the other side is the same variant), mild colour jitter (sky and lighting change). No vertical flip or large rotations: they do not occur in the data.
"""))
cells.append(code(seg["data"]))
cells.append(code("""
train_set = Aircraft("train", 256, make_transform(224, augment=False))
splits = {s: len(Aircraft(s, 256, None)) for s in ("train", "val", "trainval", "test")}
print("images per split:", splits, "| classes:", len(train_set.classes))

import matplotlib.pyplot as plt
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
## Training code and experimental protocol

One training function is used for every experiment, so that the comparisons are fair:

* AdamW, linear warm-up then cosine decay of the learning rate (per iteration), mixed precision (bfloat16), cross-entropy with optional label smoothing, no weight decay on biases and BatchNorm parameters. An optional larger learning rate for the classifier head is used in Part 2B.
* **Model selection never looks at the test set.** All decisions (learning rate, architecture components, fine-tuning hyper-parameters) are taken by training on `train` and measuring on `val`. The weights of the *last* epoch are always used: no "best epoch" is picked on the evaluation split. Only the final chosen recipes are retrained on `trainval` (twice as much data) and evaluated **once** on `test`.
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
## Part 1 — network

The network is a small **MobileNetV2-style** CNN written with `nn.Conv2d`, `nn.BatchNorm2d`, `nn.ReLU6`, `nn.Linear` (no torchvision model). Its building block is the **inverted residual**:

1. a 1×1 convolution *expands* the channels by a factor *t* = 4,
2. a 3×3 **depthwise** convolution (one filter per channel) does the spatial filtering at ~1/9 of the cost of a dense 3×3 convolution,
3. a 1×1 *linear* projection (no ReLU, so that information in the low-dimensional bottleneck is not destroyed) goes back to a few channels,
4. a **residual connection** adds the input when the shapes match.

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
### Part 1 — learning rate

Training recipe: AdamW, batch 64, weight decay 0.05, 5 warm-up epochs + cosine schedule over 150 epochs, label smoothing 0.1, augmentation as above, 224 px input. The learning rate is the most important hyper-parameter of this recipe, so it was chosen first, on the validation split.
"""))
cells.append(code("""
sweep = {f"lr = {lr:g}": load_runs(f"dev_p1_lr{lr:g}")[:1] for lr in P1_LR_SWEEP}
display(pd.DataFrame({k: {"val accuracy (%)": v[0]["final_eval_acc"]} for k, v in sweep.items()}).T.round(2))
plot_curves(sweep, "Part 1: learning rate (train on train, evaluate on val)", metrics=("eval_acc", "train_acc"))
"""))
cells.append(D("p1_lr"))
cells.append(md("""
### Part 1 — ablation study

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
### Part 1 — test accuracy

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
ResNet-18 from `torchvision.models` with `ResNet18_Weights.IMAGENET1K_V1`; the 1000-way ImageNet classifier is replaced by a new `nn.Linear(512, 100)`. All layers are fine-tuned.

### Part 2A — the Part 1 recipe

Exactly the hyper-parameters of the best Part 1 model: AdamW, lr 4e-3 for all layers, weight decay 0.05, 150 epochs with 5 warm-up epochs, label smoothing 0.1, same augmentation, 224 px.
"""))
cells.append(code("""
p2_rows, p2_runs = [], {}
for label in P2B_STEPS:
    mean, std, runs = summary("dev_p2_" + slug(label.split(":")[0]))
    p2_runs[label] = runs
    p2_rows.append({"step": label, "val acc mean (%)": mean, "std": std,
                    "final train acc (%)": np.mean([r["history"][-1]["train_acc"] for r in runs]),
                    "minutes / run": np.mean([r["minutes"] for r in runs])})
p2 = pd.DataFrame(p2_rows).set_index("step")
plot_curves({"Part 1 full model": abl_runs["full model"], "2A ResNet-18, Part 1 recipe": p2_runs["2A (Part 1 recipe)"]},
            "Part 1 vs 2A: train (dashed) and validation (solid) accuracy", metrics=("eval_acc", "train_acc"))
plot_curves({"2A ResNet-18, Part 1 recipe": p2_runs["2A (Part 1 recipe)"]},
            "2A: train (dashed) and validation (solid) loss", metrics=("eval_loss", "train_loss"), ylabel="loss")
"""))
cells.append(D("p2a"))
cells.append(md("""
### Part 2B — tuning the fine-tuning recipe

Changes are tried **one at a time** on top of the best recipe found so far, and a change is kept only if it improves the mean validation accuracy, so the effect of every change can be read in the table:

* **B1 — discriminative learning rates.** The usual advice for fine-tuning: the pretrained layers already compute good features and need only small corrections, while the new classifier starts from random weights, so the backbone gets a small learning rate (1e-4) and the head 10× more (1e-3). (Howard & Ruder, *Universal Language Model Fine-tuning*, ACL 2018; the PyTorch *transfer learning tutorial*; Kornblith et al., *Do Better ImageNet Models Transfer Better?*, CVPR 2019, who also report that fine-grained datasets such as FGVC-Aircraft need the most adaptation of the pretrained features.)
* **B2 — shorter schedule** (on top of B1): a pretrained network fits the training set within a few epochs (see the curves), so 30 epochs with 2 warm-up epochs instead of 150.
* **B3, B4, B5 — higher input resolution, 448 px**, tested on top of B1, B2 and 2A. Variants differ by small details (number of windows, engine shape, wing-tips); fine-grained recognition work on FGVC-Aircraft standardly uses 448 px inputs (Lin et al., *Bilinear CNN Models for Fine-grained Visual Recognition*, ICCV 2015; Cui et al., *Large Scale Fine-Grained Categorization and Domain-Specific Transfer Learning*, CVPR 2018). ResNet-18 is fully convolutional up to the global pooling, so the pretrained weights work at any resolution.

The step with the best validation accuracy is selected; steps within 0.5 points of the best are treated as equivalent and the cheapest one (epochs × pixels) is preferred.
"""))
cells.append(code("""
display(p2.round(2))
plot_curves(p2_runs, "Part 2: validation accuracy of each step")
plot_curves({k: p2_runs[k] for k in list(P2B_STEPS)[1:]}, "2B: train (dashed) vs validation (solid) loss",
            metrics=("eval_loss", "train_loss"), ylabel="loss")
print("selected 2B recipe:", best_p2b_step())
"""))
cells.append(D("p2b"))

cells.append(md("""
## Test results

The selected recipes are retrained on `trainval` (2 seeds each) and evaluated once on `test`.
"""))
cells.append(code("""
p2a_test, p2b_test = final_results("p2a"), final_results("p2b")
final = pd.DataFrame([
    {"model": "Part 1: custom CNN from scratch", "test acc mean (%)": p1_test[0], "std": p1_test[1]},
    {"model": "Part 2A: ResNet-18, Part 1 recipe", "test acc mean (%)": p2a_test[0], "std": p2a_test[1]},
    {"model": f"Part 2B: ResNet-18, {best_p2b_step()}", "test acc mean (%)": p2b_test[0], "std": p2b_test[1]},
]).set_index("model")
final.round(2)
"""))
cells.append(code("""
# Some test predictions of the final Part 2B model (seed 0): green = correct, red = wrong
best_cfg = [cfg for cfg in final_configs() if cfg.name.startswith("final_p2b_")][0]
model = build_model(best_cfg).to(DEVICE)
model.load_state_dict(torch.load(RESULTS_DIR / f"{best_cfg.name}.pt", map_location=DEVICE))
model.eval()
test_set = Aircraft("test", short_side_for(best_cfg.res), make_transform(best_cfg.res, augment=False))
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

out = ROOT / "submission" / "assignment_module_two.ipynb"
save(cells, out)
print("wrote", out)
