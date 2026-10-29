# %% [setup]
# Imports, paths and global settings shared by every experiment.
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import FGVCAircraft
from torchvision.models import ResNet18_Weights, resnet18

DATA_DIR = Path(os.environ.get("AIRCRAFT_DATA_DIR", "data"))
RESULTS_DIR = Path(os.environ.get("AIRCRAFT_RESULTS_DIR", "results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = int(os.environ.get("AIRCRAFT_WORKERS", min(8, os.cpu_count() or 2)))
NUM_CLASSES = 100
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
torch.backends.cudnn.benchmark = True
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# %% [data]
# Every FGVC-Aircraft image has a ~20 px copyright banner at the bottom: it carries
# no information about the aircraft, so it is cropped away before anything else.
# Decoding the ~1000x700 JPEGs is the bottleneck of training, so a banner-cropped copy
# of the dataset with the short side resized to what the network needs is written to
# disk once and re-used by every experiment.
from concurrent.futures import ProcessPoolExecutor

from PIL import Image
from torch.utils.data import Dataset

BANNER_PX = 20


def _resize_one(args):
    src, dst, short_side = args
    img = Image.open(src).convert("RGB")
    w, h = img.size
    img = img.crop((0, 0, w, h - BANNER_PX))
    scale = short_side / min(img.size)
    img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.BICUBIC)
    img.save(dst, quality=95)


def resized_copy(short_side: int) -> Path:
    out = DATA_DIR / f"aircraft_short{short_side}"
    src_dir = DATA_DIR / "fgvc-aircraft-2013b" / "data" / "images"
    jobs = [(p, out / p.name, short_side) for p in sorted(src_dir.glob("*.jpg")) if not (out / p.name).exists()]
    if jobs:
        out.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor() as pool:
            list(pool.map(_resize_one, jobs, chunksize=64))
    return out


class Aircraft(Dataset):
    """FGVC-Aircraft (variant level) read from the resized copy."""

    def __init__(self, split: str, short_side: int, transform):
        # torchvision's class downloads the data and parses the official split files
        base = FGVCAircraft(root=str(DATA_DIR), split=split, annotation_level="variant", download=True)
        folder = resized_copy(short_side)
        self.files = [folder / Path(f).name for f in base._image_files]
        self.labels = list(base._labels)
        self.classes = base.classes
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.transform(Image.open(self.files[i]).convert("RGB")), self.labels[i]


def make_transform(res: int, augment: bool, width: int | None = None):
    """Training-time (augment=True) or evaluation-time preprocessing.

    Square input (width=None), res x res: at evaluation the stored images already have
    short side res*8/7 and a centre crop keeps the aspect ratio (a plain Resize((res, res))
    would squash the wide aircraft images).
    Non-square input, res x width (e.g. 224 x 336, the 1.5 : 1 shape of the images): at
    evaluation the whole banner-free image is resized to res x width, at training time the
    random crops have the same wide shape.
    Training: random-resized crops cover scale/translation changes, horizontal flips
    are label-preserving for aircraft side views, and a mild colour jitter covers the
    different sky/lighting conditions. No vertical flip: upside-down aircraft do not occur.
    """
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    size, ratio = (res, (3 / 4, 4 / 3)) if width is None else ((res, width), (1.2, 1.8))
    if not augment:
        return T.Compose([T.CenterCrop(res) if width is None else T.Resize(size), *norm])
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.25, 1.0), ratio=ratio),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        *norm,
    ])


def short_side_for(res: int) -> int:
    return round(res * 8 / 7)


def make_loader(split: str, res: int, augment: bool, batch_size: int, shuffle: bool, width: int | None = None):
    ds = Aircraft(split, short_side_for(res), make_transform(res, augment, width))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=NUM_WORKERS,
                      pin_memory=True, drop_last=shuffle, persistent_workers=True)


# %% [model]
# Part 1 network: a small MobileNetV2-style CNN assembled from basic torch.nn layers.
def conv_bn_act(cin, cout, k=3, stride=1, groups=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


class InvertedResidual(nn.Module):
    """1x1 expansion -> 3x3 depthwise conv -> 1x1 linear projection (+ skip connection).

    expand:    channel expansion factor of the hidden layer (1 = no expansion).
    depthwise: if False the 3x3 conv is a standard (dense) conv instead of depthwise.
    residual:  add the identity shortcut when input and output shapes match.
    """

    def __init__(self, cin, cout, stride, expand=4, depthwise=True, residual=True):
        super().__init__()
        hidden = cin * expand
        layers = [conv_bn_act(cin, hidden, k=1)] if expand != 1 else []
        layers += [
            conv_bn_act(hidden, hidden, k=3, stride=stride, groups=hidden if depthwise else 1),
            conv_bn_act(hidden, cout, k=1, act=False),  # linear bottleneck: no ReLU here
        ]
        self.block = nn.Sequential(*layers)
        self.use_skip = residual and stride == 1 and cin == cout

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_skip else out


class AircraftNet(nn.Module):
    # (output channels, number of blocks, stride of the first block) for each stage
    STAGES = ((24, 2, 2), (40, 3, 2), (80, 4, 2), (128, 3, 1), (192, 3, 2), (320, 1, 1))

    def __init__(self, num_classes=NUM_CLASSES, expand=4, depthwise=True, residual=True, dropout=0.2):
        super().__init__()
        layers = [conv_bn_act(3, 32, stride=2), InvertedResidual(32, 16, 1, expand=1, depthwise=depthwise, residual=residual)]
        cin = 16
        for cout, n, stride in self.STAGES:
            for i in range(n):
                layers.append(InvertedResidual(cin, cout, stride if i == 0 else 1, expand, depthwise, residual))
                cin = cout
        layers.append(conv_bn_act(cin, 1024, k=1))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(1024, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.features(x))


def make_resnet18(num_classes=NUM_CLASSES):
    """torchvision ResNet-18 with ImageNet-1K V1 weights and a new 100-way classifier."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# %% [train]
@dataclass
class Config:
    name: str
    model: str = "custom"                 # "custom" or "resnet18"
    model_kwargs: dict = field(default_factory=dict)
    train_split: str = "train"            # "train" (model selection) or "trainval" (final run)
    eval_split: str = "val"               # "val" (model selection) or "test" (final run)
    epochs: int = 100
    batch_size: int = 64
    optimizer: str = "adamw"              # "adamw" or "sgd" (momentum 0.9, Nesterov)
    lr: float = 2e-3                      # learning rate of the backbone
    head_lr: float | None = None          # learning rate of the classifier (None = same as lr)
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    mixup: float = 0.0                    # alpha of mixup (0 = off)
    cutmix: float = 0.0                   # alpha of CutMix (0 = off), applied to every batch
    res: int = 224                        # input height
    width: int | None = None              # input width (None = square res x res)
    augment: bool = True
    seed: int = 0


def build_model(cfg):
    return AircraftNet(**cfg.model_kwargs) if cfg.model == "custom" else make_resnet18()


def param_groups(model, cfg):
    """Separate learning rate for the classifier head; no weight decay on BN/bias."""
    head_names = ("head.", "fc.")
    groups = {}
    for name, p in model.named_parameters():
        is_head = name.startswith(head_names)
        decay = p.ndim > 1
        key = (is_head, decay)
        groups.setdefault(key, []).append(p)
    out = []
    for (is_head, decay), params in groups.items():
        lr = cfg.head_lr if (is_head and cfg.head_lr is not None) else cfg.lr
        out.append({"params": params, "lr": lr, "weight_decay": cfg.weight_decay if decay else 0.0})
    return out


def mix_batch(x, y, mixup=0.0, cutmix=0.0):
    """mixup (Zhang et al., 2018) or CutMix (Yun et al., 2019) of a training batch.

    Every image is mixed with another image of the batch, with weight lam ~ Beta(alpha, alpha)
    on its own label. mixup blends the two images; CutMix pastes a box of the other image
    covering a fraction 1 - lam of the area (lam is then recomputed from the clipped box).
    Returns the mixed images, the second label of every image and lam.
    """
    perm = torch.randperm(x.size(0), device=x.device)
    if cutmix > 0:
        lam = np.random.beta(cutmix, cutmix)
        H, W = x.shape[2:]
        h, w = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y0, y1, x0, x1 = max(cy - h // 2, 0), min(cy + h // 2, H), max(cx - w // 2, 0), min(cx + w // 2, W)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    else:
        lam = np.random.beta(mixup, mixup)
        x = lam * x + (1 - lam) * x[perm]
    return x, y[perm], lam


def run_epoch(model, loader, criterion, optimizer=None, scheduler=None, mixup=0.0, cutmix=0.0):
    """One pass over `loader`; trains if an optimizer is given. Returns (loss, top-1 %).

    With mixup/CutMix (training batches only) the loss is the lam-weighted loss of the two
    labels and the accuracy counts a prediction as correct if it is the dominant label.
    """
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(DEVICE, non_blocking=True)
            y2, lam = y, 1.0
            if train and (mixup > 0 or cutmix > 0):
                x, y2, lam = mix_batch(x, y, mixup, cutmix)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                logits = model(x)
                loss = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y2) if lam < 1 else criterion(logits, y)
            y = y if lam >= 0.5 else y2
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    return total_loss / n, 100.0 * correct / n


def train(cfg: Config, verbose: bool = True):
    """Train `cfg` and return its per-epoch history.

    The weights of the LAST epoch are the result: no checkpoint is picked by looking
    at the evaluation split, so a test-set number reported from a run on `trainval`
    is a clean, unbiased estimate. Results are cached in RESULTS_DIR so that the
    notebook can be re-run without re-training.
    """
    hist_path = RESULTS_DIR / f"{cfg.name}.json"
    if hist_path.exists():
        return json.loads(hist_path.read_text())
    seed_everything(cfg.seed)
    train_loader = make_loader(cfg.train_split, cfg.res, cfg.augment, cfg.batch_size, shuffle=True, width=cfg.width)
    eval_loader = make_loader(cfg.eval_split, cfg.res, False, 128, shuffle=False, width=cfg.width)
    model = build_model(cfg).to(DEVICE).to(memory_format=torch.channels_last)
    if cfg.optimizer == "sgd":
        optimizer = torch.optim.SGD(param_groups(model, cfg), momentum=0.9, nesterov=True)
    else:
        optimizer = torch.optim.AdamW(param_groups(model, cfg))
    steps_per_epoch = len(train_loader)
    warmup, total = cfg.warmup_epochs * steps_per_epoch, cfg.epochs * steps_per_epoch

    def lr_factor(step):  # linear warm-up followed by cosine decay to zero
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    history = []
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, scheduler, cfg.mixup, cfg.cutmix)
        ev_loss, ev_acc = run_epoch(model, eval_loader, eval_criterion)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "eval_loss": ev_loss, "eval_acc": ev_acc})
        if verbose and (epoch % 10 == 0 or epoch == cfg.epochs):
            print(f"{cfg.name} ep {epoch:3d} train {tr_acc:5.1f}% {cfg.eval_split} {ev_acc:5.2f}% "
                  f"({time.time() - start:.0f}s)")
    result = {"config": asdict(cfg), "params": count_params(model), "history": history,
              "final_eval_acc": history[-1]["eval_acc"], "minutes": (time.time() - start) / 60}
    hist_path.write_text(json.dumps(result))
    torch.save(model.state_dict(), RESULTS_DIR / f"{cfg.name}.pt")
    return result


# %% [experiments]
# All experiments of the notebook. "dev" runs train on `train` and are evaluated on
# `val`: every design decision is taken on these. "final" runs retrain the chosen
# recipe on `trainval` and are evaluated once on `test`.
SEEDS = (0, 1)

P1_RECIPE = {"model": "custom", "epochs": 150, "batch_size": 64, "lr": 4e-3, "weight_decay": 0.05,
             "warmup_epochs": 5, "label_smoothing": 0.1, "res": 224, "augment": True}

P1_LR_SWEEP = (1e-3, 2e-3, 4e-3, 8e-3)

P1_ABLATIONS = {
    "full model": {},
    "no expansion (t=1)": {"model_kwargs": {"expand": 1}},
    "no residual connections": {"model_kwargs": {"residual": False}},
    "standard instead of depthwise conv": {"model_kwargs": {"depthwise": False}},
    "no data augmentation": {"augment": False},
    "no label smoothing": {"label_smoothing": 0.0},
}

# Part 2A: exactly the Part 1 training hyperparameters, only the network changes.
P2A_RECIPE = dict(P1_RECIPE, model="resnet18")

# Part 2B, hyper-parameters: greedy search at a fixed 224 x 224 input. Each stage tries a few
# values of ONE group of hyper-parameters on top of the best recipe found so far (2A at the
# start); the candidate with the best mean validation accuracy over the 2 seeds becomes the new
# best recipe (the "keep" candidate is the current best, so a change is kept only if it helps).
# A candidate is a function of the current best recipe that returns the changed fields.
# `edges`: if the best candidate of a grid (`groups`, by default all the candidates of the
# stage) is at its edge, that grid is extended once in that direction before the stage winner
# is picked. In S1 the AdamW and the SGD learning rates are two separate grids.
# `cost`: in S4 the number of epochs is a pure compute cost, so candidates within COST_TOLERANCE
# points of the best (about the seed-to-seed spread) are treated as equivalent and the cheapest wins.
COST_TOLERANCE = 0.5
def _epochs(e):
    return lambda r: {"epochs": e, "warmup_epochs": max(2, round(5 * e / 150))}  # warm-up scaled with the schedule


P2B_STAGES = {
    "S1 optimizer + learning rate": {
        "candidates": {
            "AdamW lr 1e-3": lambda r: {"lr": 1e-3},
            "AdamW lr 2e-3": lambda r: {"lr": 2e-3},
            "AdamW lr 4e-3 (= 2A, keep)": lambda r: {},
            "SGD lr 0.003": lambda r: {"optimizer": "sgd", "lr": 0.003, "weight_decay": 1e-4},
            "SGD lr 0.01": lambda r: {"optimizer": "sgd", "lr": 0.01, "weight_decay": 1e-4},
            "SGD lr 0.03": lambda r: {"optimizer": "sgd", "lr": 0.03, "weight_decay": 1e-4},
        },
        "edges": {
            "AdamW lr 1e-3": ("AdamW lr 5e-4", lambda r: {"lr": 5e-4}),
            "AdamW lr 4e-3 (= 2A, keep)": ("AdamW lr 8e-3", lambda r: {"lr": 8e-3}),
            "SGD lr 0.003": ("SGD lr 0.001", lambda r: {"optimizer": "sgd", "lr": 0.001, "weight_decay": 1e-4}),
            "SGD lr 0.03": ("SGD lr 0.1", lambda r: {"optimizer": "sgd", "lr": 0.1, "weight_decay": 1e-4}),
        },
        "groups": [["AdamW lr 1e-3", "AdamW lr 2e-3", "AdamW lr 4e-3 (= 2A, keep)"],
                ["SGD lr 0.003", "SGD lr 0.01", "SGD lr 0.03"]]},
    "S2 head / backbone learning-rate ratio": {
        "candidates": {
            "head lr = backbone lr (keep)": lambda r: {},
            "head lr = 10 x backbone lr": lambda r: {"head_lr": 10 * r["lr"]},
        }},
    "S3 weight decay": {
        "candidates": {
            "wd x 1/3": lambda r: {"weight_decay": r["weight_decay"] / 3},
            "wd x 1 (keep)": lambda r: {},
            "wd x 3": lambda r: {"weight_decay": r["weight_decay"] * 3},
        },
        "edges": {
            "wd x 1/3": ("wd x 1/10", lambda r: {"weight_decay": r["weight_decay"] / 10}),
            "wd x 3": ("wd x 10", lambda r: {"weight_decay": r["weight_decay"] * 10}),
        }},
    "S4 epochs": {
        "candidates": {
            "50 epochs": _epochs(50),
            "100 epochs": _epochs(100),
            "150 epochs (keep)": _epochs(150),
        },
        "edges": {"50 epochs": ("30 epochs", _epochs(30)), "150 epochs (keep)": ("300 epochs", _epochs(300))},
        "cost": lambda r: r["epochs"]},
    "S5 regularisation": {
        "candidates": {
            "none (keep)": lambda r: {},
            "mixup alpha 0.2": lambda r: {"mixup": 0.2},
            "CutMix alpha 1.0": lambda r: {"cutmix": 1.0},
        }},
}

# Part 2B, input shape (pre-processing, not a training hyper-parameter): compared on val with
# the final 2B hyper-parameters. Larger inputs (448 x 448, 448 x 672) were not re-run with these
# hyper-parameters for lack of time.
P2B_INPUTS = {
    "224 x 224 square centre crop": {"res": 224, "width": None},
    "224 x 336 aspect-preserving": {"res": 224, "width": 336},
}

# runs of the first version of the notebook, re-used when the same recipe comes up again
_KNOWN_P2 = {"p2_2a__part_1_recipe": P2A_RECIPE, "p2_b1": dict(P2A_RECIPE, lr=1e-4, head_lr=1e-3),
             "p2_b5": dict(P2A_RECIPE, res=448)}
_TAG_KEYS = {"optimizer": "", "lr": "lr", "head_lr": "hlr", "weight_decay": "wd", "epochs": "ep",
             "warmup_epochs": "wu", "mixup": "mixup", "cutmix": "cutmix", "res": "res", "width": "w"}
_DEFAULTS = {"optimizer": "adamw", "head_lr": None, "mixup": 0.0, "cutmix": 0.0, "width": None}


def p2_tag(recipe):
    """Readable run name of a Part 2 recipe: the fields that differ from 2A."""
    norm = lambda r: {k: v for k, v in {**_DEFAULTS, **r}.items() if k in _TAG_KEYS or k in P2A_RECIPE}
    for tag, known in _KNOWN_P2.items():
        if norm(known) == norm(recipe):
            return tag
    base, rec = norm(P2A_RECIPE), norm(recipe)
    parts = [f"{_TAG_KEYS[k]}{v:g}" if isinstance(v, (int, float)) else f"{_TAG_KEYS[k]}{v}"
             for k, v in rec.items() if k in _TAG_KEYS and v != base[k]]
    return "p2_" + "_".join(parts)


def slug(text):
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


def dev_config(tag, recipe, seed):
    return Config(name=f"dev_{tag}_s{seed}", train_split="train", eval_split="val", seed=seed, **recipe)


def final_config(tag, recipe, seed):
    return Config(name=f"final_{tag}_s{seed}", train_split="trainval", eval_split="test", seed=seed, **recipe)


def is_done(cfg):
    return (RESULTS_DIR / f"{cfg.name}.json").exists()


def p1_tag(label):
    # the full model with seed 0 is the same run as the learning-rate sweep entry
    return f"p1_lr{P1_RECIPE['lr']:g}" if label == "full model" else "p1_" + slug(label)


def all_configs():
    """Every Part 1 and 2A validation run of the notebook, in the order they are needed."""
    cfgs = [dev_config(f"p1_lr{lr:g}", dict(P1_RECIPE, lr=lr), 0) for lr in P1_LR_SWEEP]
    for label, kw in P1_ABLATIONS.items():
        cfgs += [dev_config(p1_tag(label), dict(P1_RECIPE, **kw), s) for s in SEEDS]
    cfgs += [dev_config(p2_tag(P2A_RECIPE), P2A_RECIPE, s) for s in SEEDS]
    return list({cfg.name: cfg for cfg in cfgs}.values())


def dev_runs(recipe, train_missing=True):
    """The 2 seeds of a Part 2 validation run (None if missing and train_missing=False)."""
    cfgs = [dev_config(p2_tag(recipe), recipe, s) for s in SEEDS]
    if not train_missing and not all(map(is_done, cfgs)):
        return None, [c for c in cfgs if not is_done(c)]
    return [train(c, verbose=False) for c in cfgs], []


def _row(stage, label, recipe, runs):
    accs = [r["final_eval_acc"] for r in runs]
    return {"stage": stage, "candidate": label, "run": p2_tag(recipe), "val acc mean (%)": np.mean(accs),
            "std": np.std(accs), "seeds": accs,
            "final train acc (%)": np.mean([r["history"][-1]["train_acc"] for r in runs]),
            "recipe": recipe, "runs": runs}


def _pick(stage, candidates, best, train_missing):
    """Evaluate the candidates of one stage on top of `best`; returns (rows, pending)."""
    rows, pending = [], []
    for label, change in candidates.items():
        recipe = dict(best, **change(best))
        runs, todo = dev_runs(recipe, train_missing)
        pending += todo
        if runs is not None:
            rows.append(_row(stage, label, recipe, runs))
    return rows, pending


def p2b_search(train_missing=True):
    """Run the greedy hyper-parameter search of Part 2B.

    Returns (rows of every candidate with a 'chosen' flag, best recipe, pending configs).
    With train_missing=False it stops at the first stage that still has runs to do and
    returns them as `pending` (used to train each stage in parallel worker processes).
    """
    best, all_rows = P2A_RECIPE, []
    for stage, spec in P2B_STAGES.items():
        rows, pending = _pick(stage, spec["candidates"], best, train_missing)
        if pending:
            return all_rows, best, pending
        extensions = {}
        for group in spec.get("groups", [list(spec["candidates"])]):
            top = max((r for r in rows if r["candidate"] in group), key=lambda r: r["val acc mean (%)"])
            if top["candidate"] in spec.get("edges", {}):
                label, change = spec["edges"][top["candidate"]]
                extensions[label] = change
        if extensions:
            extra, pending = _pick(stage, extensions, best, train_missing)
            if pending:
                return all_rows, best, pending
            rows += extra
        winner = max(rows, key=lambda r: r["val acc mean (%)"])
        if "cost" in spec:
            tied = [r for r in rows if r["val acc mean (%)"] >= winner["val acc mean (%)"] - COST_TOLERANCE]
            winner = min(tied, key=lambda r: spec["cost"](r["recipe"]))
        for r in rows:
            r["chosen"] = r is winner
        all_rows += rows
        best = winner["recipe"]
    return all_rows, best, []


def p2b_inputs(train_missing=True):
    """Input-shape comparison with the final 2B hyper-parameters; returns (rows, best recipe, pending)."""
    rows, best, pending = p2b_search(train_missing)
    if pending:
        return [], None, pending
    variants = {label: (lambda r, v=v: v) for label, v in P2B_INPUTS.items()}
    rows, pending = _pick("input shape", variants, best, train_missing)
    if pending:
        return [], None, pending
    winner = max(rows, key=lambda r: r["val acc mean (%)"])
    for r in rows:
        r["chosen"] = r is winner
    return rows, winner["recipe"], []


def final_recipes():
    """The recipes retrained on train+val and evaluated once on test (and their dev run names)."""
    _, p2b_hp, _ = p2b_search()
    _, p2b_in, _ = p2b_inputs()
    return {"p1": (P1_RECIPE, "dev_" + p1_tag("full model")), "p2a": (P2A_RECIPE, "dev_" + p2_tag(P2A_RECIPE)),
            "p2b_" + p2_tag(p2b_hp)[3:]: (p2b_hp, "dev_" + p2_tag(p2b_hp)),
            "p2b_" + p2_tag(p2b_in)[3:]: (p2b_in, "dev_" + p2_tag(p2b_in))}


def final_configs():
    """Retrain the selected recipes on train+val and evaluate once on test."""
    return [final_config(tag, recipe, s) for tag, (recipe, _) in final_recipes().items() for s in SEEDS]


def test_of_dev(dev_name):
    """Test accuracy of a model trained on `train` only (scheme A diagnostic, cached).

    Not used for any decision: it only shows how val and test accuracy compare for the same weights.
    """
    path = RESULTS_DIR / f"{dev_name}_test.json"
    if path.exists():
        return json.loads(path.read_text())["test_acc"]
    cfg = Config(**json.loads((RESULTS_DIR / f"{dev_name}.json").read_text())["config"])
    model = build_model(cfg).to(DEVICE).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(RESULTS_DIR / f"{dev_name}.pt", map_location=DEVICE))
    loader = make_loader("test", cfg.res, False, 128, shuffle=False, width=cfg.width)
    loss, acc = run_epoch(model, loader, nn.CrossEntropyLoss())
    path.write_text(json.dumps({"test_acc": acc, "test_loss": loss}))
    return acc
