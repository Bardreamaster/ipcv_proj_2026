# %% [setup]
# Imports, paths and global settings shared by every experiment.
import json
import math
import os
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import FGVCAircraft
from torchvision.models import resnet18, ResNet18_Weights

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


def make_transform(res: int, augment: bool):
    """Training-time (augment=True) or evaluation-time preprocessing.

    Evaluation: the stored images already have short side res*8/7; a centre crop keeps
    the aspect ratio (a plain Resize((res, res)) would squash the wide aircraft images).
    Training: random-resized crops cover scale/translation changes, horizontal flips
    are label-preserving for aircraft side views, and a mild colour jitter covers the
    different sky/lighting conditions. No vertical flip: upside-down aircraft do not occur.
    """
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not augment:
        return T.Compose([T.CenterCrop(res), *norm])
    return T.Compose([
        T.RandomResizedCrop(res, scale=(0.25, 1.0), ratio=(3 / 4, 4 / 3)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        *norm,
    ])


def short_side_for(res: int) -> int:
    return int(round(res * 8 / 7))


def make_loader(split: str, res: int, augment: bool, batch_size: int, shuffle: bool):
    ds = Aircraft(split, short_side_for(res), make_transform(res, augment))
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
    STAGES = [(24, 2, 2), (40, 3, 2), (80, 4, 2), (128, 3, 1), (192, 3, 2), (320, 1, 1)]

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
    lr: float = 2e-3                      # learning rate of the backbone
    head_lr: float | None = None          # learning rate of the classifier (None = same as lr)
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    res: int = 224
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


def run_epoch(model, loader, criterion, optimizer=None, scheduler=None):
    """One pass over `loader`; trains if an optimizer is given. Returns (loss, top-1 %)."""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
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
    train_loader = make_loader(cfg.train_split, cfg.res, cfg.augment, cfg.batch_size, shuffle=True)
    eval_loader = make_loader(cfg.eval_split, cfg.res, False, 128, shuffle=False)
    model = build_model(cfg).to(DEVICE).to(memory_format=torch.channels_last)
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
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, scheduler)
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

P1_RECIPE = dict(model="custom", epochs=150, batch_size=64, lr=4e-3, weight_decay=0.05,
                 warmup_epochs=5, label_smoothing=0.1, res=224, augment=True)

P1_LR_SWEEP = (1e-3, 2e-3, 4e-3, 8e-3)

P1_ABLATIONS = {
    "full model": {},
    "no expansion (t=1)": dict(model_kwargs=dict(expand=1)),
    "no residual connections": dict(model_kwargs=dict(residual=False)),
    "standard instead of depthwise conv": dict(model_kwargs=dict(depthwise=False)),
    "no data augmentation": dict(augment=False),
    "no label smoothing": dict(label_smoothing=0.0),
}

# Part 2A: exactly the Part 1 training hyperparameters, only the network changes.
P2A_RECIPE = dict(P1_RECIPE, model="resnet18")

# Part 2B: one change at a time on top of the best recipe so far; a change is kept only
# if it improves the validation accuracy. B1 turned out worse than 2A, so B2 (tried on top
# of B1) was not kept either and the resolution change was finally tested on top of 2A (B5)
# as well as on top of B1/B2 (B3/B4).
_B1 = dict(P2A_RECIPE, lr=1e-4, head_lr=1e-3)
_B2 = dict(_B1, epochs=30, warmup_epochs=2)
P2B_STEPS = {
    "2A (Part 1 recipe)": P2A_RECIPE,
    "B1: lr 1e-4 backbone / 1e-3 head": _B1,
    "B2: B1 + 30 epochs, 2 warm-up": _B2,
    "B3: B1 + 448 px input": dict(_B1, res=448),
    "B4: B2 + 448 px input": dict(_B2, res=448),
    "B5: 2A + 448 px input": dict(P2A_RECIPE, res=448),
}


def slug(text):
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


def dev_config(tag, recipe, seed):
    return Config(name=f"dev_{tag}_s{seed}", train_split="train", eval_split="val", seed=seed, **recipe)


def final_config(tag, recipe, seed):
    return Config(name=f"final_{tag}_s{seed}", train_split="trainval", eval_split="test", seed=seed, **recipe)


def p1_tag(label):
    # the full model with seed 0 is the same run as the learning-rate sweep entry
    return f"p1_lr{P1_RECIPE['lr']:g}" if label == "full model" else "p1_" + slug(label)


def all_configs():
    """Every run of the notebook, in the order they are needed."""
    cfgs = [dev_config(f"p1_lr{lr:g}", dict(P1_RECIPE, lr=lr), 0) for lr in P1_LR_SWEEP]
    for label, kw in P1_ABLATIONS.items():
        cfgs += [dev_config(p1_tag(label), dict(P1_RECIPE, **kw), s) for s in SEEDS]
    for label, recipe in P2B_STEPS.items():
        cfgs += [dev_config("p2_" + slug(label.split(":")[0]), recipe, s) for s in SEEDS]
    return list({cfg.name: cfg for cfg in cfgs}.values())


def dev_results(tag):
    """Final validation accuracy of each seed of a dev experiment (training it if needed)."""
    return [train(cfg)["final_eval_acc"] for cfg in all_configs() if cfg.name.rsplit("_s", 1)[0] == f"dev_{tag}"]


def best_p2b_step(tolerance=0.5):
    """The 2B step with the best mean validation accuracy.

    Steps within `tolerance` points of the best are considered equivalent (the seed-to-seed
    spread is of this order) and the cheapest of them (epochs x pixels) is preferred.
    """
    scores, cost = {}, {}
    for label in P2B_STEPS:
        tag = "p2_" + slug(label.split(":")[0])
        scores[label] = np.mean(dev_results(tag))
        recipe = P2B_STEPS[label]
        cost[label] = recipe["epochs"] * recipe["res"] ** 2  # proportional to the training compute
    best = max(scores.values())
    return min((label for label in scores if scores[label] >= best - tolerance), key=cost.get)


def final_configs():
    """Retrain the selected recipes on train+val and evaluate once on test."""
    chosen = {"p1": P1_RECIPE, "p2a": P2A_RECIPE, "p2b": P2B_STEPS[best_p2b_step()]}
    return [final_config(tag, recipe, s) for tag, recipe in chosen.items() for s in SEEDS]
