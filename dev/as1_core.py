# %% [setup]
import glob
import os
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("COIN_DATA_DIR", "coin_dataset")
DENOMS = ["1cent", "2cent", "5cent", "10cent", "20cent", "50cent", "1euro", "2euro"]
VALUE = {"1cent": 0.01, "2cent": 0.02, "5cent": 0.05, "10cent": 0.10, "20cent": 0.20,
         "50cent": 0.50, "1euro": 1.00, "2euro": 2.00}
# Official diameters in millimetres (European Central Bank specification).
DIAMETER_MM = {"1cent": 16.25, "2cent": 18.75, "5cent": 21.25, "10cent": 19.75, "20cent": 22.25,
               "50cent": 24.25, "1euro": 23.25, "2euro": 25.75}
# Each denomination belongs to exactly one material group.
GROUP = {"1cent": "copper", "2cent": "copper", "5cent": "copper", "10cent": "gold",
         "20cent": "gold", "50cent": "gold", "1euro": "bimetal_1", "2euro": "bimetal_2"}


def natural_key(path):
    return int(re.findall(r"\d+", os.path.basename(path))[0])


def load_target(path):
    """Target images are stored with the red and blue channels swapped (see analysis)."""
    return cv2.imread(path)[:, :, ::-1].copy()


def load_reference(path):
    return cv2.imread(path)


def show(images, titles=None, cols=4, size=4):
    rows = int(np.ceil(len(images) / cols))
    plt.figure(figsize=(cols * size, rows * size * 0.8))
    for i, im in enumerate(images):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(im[:, :, ::-1] if im.ndim == 3 else im, cmap="gray")
        plt.axis("off")
        if titles:
            plt.title(titles[i], fontsize=9)
    plt.tight_layout()
    plt.show()


# %% [detect]
def to_lab(img):
    """CIE Lab with a* and b* centred on 0 (OpenCV stores them with a +128 offset)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 1:] -= 128
    return lab


def radial_masks(shape, x, y, r):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    d = np.hypot(xx - x, yy - y) / r
    return d


def preprocess(img):
    """Grey-level image with the impulsive sensor noise removed.

    The 5x5 median filter removes salt-and-pepper-like outliers while keeping the
    coin border a sharp step edge; the Gaussian then smooths the residual noise so
    that gradient directions (used by the Hough voting) are stable.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    return cv2.GaussianBlur(gray, (0, 0), 1.5)


def radial_edge_profile(gray, x, y, radii, n_angles=180):
    """Median radial gradient magnitude along circles of the given radii around (x, y)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    th = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    prof = []
    for r in radii:
        px = np.clip((x + r * np.cos(th)).astype(int), 0, gray.shape[1] - 1)
        py = np.clip((y + r * np.sin(th)).astype(int), 0, gray.shape[0] - 1)
        prof.append(np.median(np.abs(gx[py, px] * np.cos(th) + gy[py, px] * np.sin(th))))
    return np.array(prof)


def detect_coins(img, min_r=20, max_r=150, min_contrast=20):
    """Return an array of circles (x, y, r): Hough candidates -> verification -> NMS -> radius refinement."""
    gray = preprocess(img)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=min_r,
                               param1=40, param2=0.6, minRadius=min_r, maxRadius=max_r)
    if circles is None:
        return np.zeros((0, 3))
    circles = circles[0]

    # 1) Verification. Background texture or the gap between neighbouring coins can
    #    also produce a circle. Such a "ghost" circle encloses background pixels, so the
    #    colour distance (Delta E in Lab) between its core and the median background
    #    colour is small. Pale coins on a light background (e.g. 1 euro on white paper)
    #    also have low Delta E, but a real coin produces several concentric Hough
    #    responses (outer rim, bimetallic core boundary, relief), whereas a ghost
    #    circle is an isolated response. A candidate is kept if it passes either test.
    lab = to_lab(cv2.GaussianBlur(img, (0, 0), 1.0))
    bg = np.median(lab.reshape(-1, 3), axis=0)
    contrast = np.array([np.linalg.norm(np.median(lab[radial_masks(lab.shape, x, y, r) < 0.5], axis=0) - bg)
                         for x, y, r in circles])
    centres = circles[:, :2]
    dist = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    concentric = (dist < 0.15 * circles[:, 2][:, None]).sum(axis=1) - 1
    circles = circles[(contrast > min_contrast) | (concentric >= 2)]

    # 2) Non-maximum suppression of nested circles: the inner core of a bimetallic coin
    #    and the coin outline produce concentric circles. Visit circles from the largest
    #    and drop any circle whose centre lies inside an accepted one (two touching coins
    #    have centre distance ~ r1 + r2 and are therefore both kept).
    kept = []
    for c in sorted(circles, key=lambda c: -c[2]):
        if all(np.hypot(c[0] - k[0], c[1] - k[1]) > 0.6 * k[2] for k in kept):
            kept.append(c)
    kept = np.array(kept).reshape(-1, 3)

    # 3) Radius refinement: Hough radii are quantised and the largest circle of a nested
    #    group may be a shadow halo. The coin rim is the outermost radius where the
    #    radial gradient is strong (>= 60% of the strongest response around the circle).
    gray_f = gray.astype(np.float32)
    for k in kept:
        radii = np.arange(int(0.6 * k[2]), int(1.2 * k[2]) + 1)
        prof = radial_edge_profile(gray_f, k[0], k[1], radii)
        k[2] = radii[np.nonzero(prof >= 0.6 * prof.max())[0][-1]]

    # 4) Size sanity check: the smallest coin (1 cent, 16.25 mm) is 0.63x the largest
    #    (2 euro, 25.75 mm), so a circle smaller than 0.55x the largest one is not a coin.
    if len(kept):
        kept = kept[kept[:, 2] >= 0.55 * kept[:, 2].max()]
    return kept


def draw(img, circles, labels=None):
    out = img.copy()
    for i, (x, y, r) in enumerate(circles):
        cv2.circle(out, (int(x), int(y)), int(r), (0, 255, 0), 3)
        text = labels[i] if labels is not None else str(i + 1)
        cv2.putText(out, text, (int(x - r * 0.6), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    return out


# %% [features]
def to_lab_float(img):
    """Lab of a float image in [0, 1]: no 8-bit quantisation of a* and b*."""
    return cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2LAB)


def region_masks(shape, circles):
    """Per-coin masks of the core, the outer ring and the whole face, plus a background mask."""
    background = np.ones(shape[:2], bool)
    coins = []
    for x, y, r in circles:
        d = radial_masks(shape, x, y, r)
        coins.append({"core": d < 0.5, "ring": (d > 0.72) & (d < 0.9), "face": d < 0.85})
        background &= d > 1.15
    return coins, background


def white_balance(img, circles, bg_limit=8.0, bg_min_l=40.0, bimetal_limit=8.0):
    """Remove the colour cast of the light source (von Kries diagonal model).

    Each channel is multiplied so that a reference surface that we know is grey
    becomes grey. Two references are available:
      1. the background, when it is (almost) achromatic (|a*, b*| < bg_limit) and
         bright enough (L* > bg_min_l) for its colour to be measured reliably;
      2. otherwise the silver (cupronickel) part of a bimetallic coin, recognised by a
         strong yellow-difference between its core and its ring. Such a difference
         survives any colour cast because it is a difference.
    If neither is available the image is left unchanged.
    Returns the balanced float image and the name of the reference used.
    """
    f = img.astype(np.float32) / 255.0
    coins, background = region_masks(img.shape, circles)
    lab = to_lab_float(cv2.GaussianBlur(f, (0, 0), 1.0))
    ref = None
    bg_l, bg_a, bg_b = np.median(lab[background], axis=0)
    if np.hypot(bg_a, bg_b) < bg_limit and bg_l > bg_min_l:
        ref, source = background, "background"
    else:
        for m in coins:
            db = np.median(lab[m["core"], 2]) - np.median(lab[m["ring"], 2])
            if abs(db) > bimetal_limit:
                ref, source = (m["core"] if db < 0 else m["ring"]), "bimetallic coin"
                break
    if ref is None:
        return f, "none"
    gains = f[ref].mean(axis=0)
    return np.clip(f * gains.mean() / gains, 0, 1), source


def describe_image(img, circles):
    """Colour descriptors of every coin after white balancing."""
    balanced, source = white_balance(img, circles)
    lab = to_lab_float(cv2.GaussianBlur(balanced, (0, 0), 1.0))
    coins, _ = region_masks(img.shape, circles)
    feats = []
    for (x, y, r), m in zip(circles, coins):
        med = {k: np.median(lab[v], axis=0) for k, v in m.items()}
        a, b = med["face"][1], med["face"][2]
        feats.append({
            "r": float(r),
            "hue": float(np.degrees(np.arctan2(b, a))),
            "chroma": float(np.hypot(a, b)),
            "delta_b": float(med["core"][2] - med["ring"][2]),
        })
    return feats, source


# %% [classify]
def otsu_threshold(values, bins=64):
    """Otsu's method on a 1-D sample: the split that maximises the between-class variance."""
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    best, best_t = -1, centres[0]
    for i in range(1, bins):
        w0, w1 = hist[:i].sum(), hist[i:].sum()
        if w0 == 0 or w1 == 0:
            continue
        m0 = (hist[:i] * centres[:i]).sum() / w0
        m1 = (hist[i:] * centres[i:]).sum() / w1
        between = w0 * w1 * (m0 - m1) ** 2
        if between > best:
            best, best_t = between, edges[i]
    return best_t


def material_group(feat, hue_threshold, bimetal_db=6.0, bimetal_chroma=20.0):
    """Material group of one coin from its colour descriptors.

    Bimetallic: the yellowness of the core and of the ring differ by more than
    bimetal_db, and the coin is on average weakly coloured (one of its two parts is
    silver). The sign of the difference says which part is yellow.
    """
    if feat["chroma"] < bimetal_chroma:
        if feat["delta_b"] < -bimetal_db:
            return "bimetal_1"   # silver core, yellow ring
        if feat["delta_b"] > bimetal_db:
            return "bimetal_2"   # yellow core, silver ring
    return "copper" if feat["hue"] < hue_threshold else "gold"


def assign_denominations(radii, groups, s_prior, sigma_s, sigma_r=0.04):
    """Jointly estimate the image scale s (pixels per mm) and the denomination of every coin.

    For every s on a log-spaced grid each coin takes the denomination of its material
    group whose official diameter best explains its measured diameter; the cost is
        sum_i (log(2 r_i / (s D_i)) / sigma_r)^2 + ((log s - log s_prior) / sigma_s)^2.
    The first term asks every coin to have the right size, the second encodes the
    prior knowledge of the usual camera height.
    """
    candidates = [[d for d in DENOMS if GROUP[d] == g] for g in groups]
    best = (np.inf, None, None)
    for log_s in np.linspace(np.log(s_prior) - 3 * sigma_s, np.log(s_prior) + 3 * sigma_s, 301):
        cost = ((log_s - np.log(s_prior)) / sigma_s) ** 2
        labels = []
        for r, cands in zip(radii, candidates):
            errs = [((np.log(2 * r / DIAMETER_MM[d]) - log_s) / sigma_r) ** 2 for d in cands]
            k = int(np.argmin(errs))
            cost += errs[k]
            labels.append(cands[k])
        if cost < best[0]:
            best = (cost, np.exp(log_s), labels)
    return best[2], best[1]
