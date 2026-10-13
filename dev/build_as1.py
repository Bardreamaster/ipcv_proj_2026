"""Assemble submission/assignment_module_one.ipynb from as1_core.py plus explanations."""
from pathlib import Path

import nbformat

from nbtools import code, group_info, md, save, segments, HERE

ROOT = HERE.parent
orig = nbformat.read(str(ROOT / "assignment_module_one.ipynb"), 4)
seg = segments("as1_core.py")
seg["setup"] = seg["setup"].replace('os.environ.get("COIN_DATA_DIR", "coin_dataset")', '"coin_dataset"')
hand_labels = (HERE / "labels" / "hand_labels.txt").read_text()

cells = [group_info()]
cells += [orig.cells[0], orig.cells[1], orig.cells[2]]
cells.append(code("""
# Colab: copy and unzip the dataset from Drive. Locally the folder is expected next to the notebook.
import os
if not os.path.isdir("coin_dataset"):
    from google.colab import drive
    drive.mount('/content/drive')
    !cp -r /content/drive/MyDrive/AssignmentsIPCV/coin_dataset.zip ./
    !unzip -q coin_dataset.zip
"""))
cells.append(orig.cells[4])

cells.append(md("""
# Solution

**Overview.** The pipeline has three stages, each one solved with classical tools:

1. **Detection** — denoising (median + Gaussian), Hough circle transform, verification of the candidates, non-maximum suppression of nested circles and radius refinement on the radial gradient.
2. **Material** — colour in CIE Lab after a von Kries white balance: bimetallic coins (1 €, 2 €) are recognised by the colour difference between core and ring; single-metal coins are split into *copper* (1, 2, 5 cent) and *Nordic gold* (10, 20, 50 cent) by a hue threshold chosen with Otsu's method.
3. **Denomination** — inside its material group a coin is identified by its size. Since the camera height is unknown, the image scale (pixels per mm) and the denominations are estimated jointly (MAP estimate with a prior on the scale learnt from the bimetallic coins, whose size is known once their colour has identified them).

The official coin diameters (ECB specification) are the only external knowledge used. No label of the target set is used by the pipeline; a set of hand labels is used **only at the end, to measure** how well the pipeline works.
"""))
cells.append(code(seg["setup"]))

cells.append(md("""
## 1. Looking at the data

Before designing anything we look at the images. The reference coins have their usual colours (copper, yellow), but in the target images copper coins look **blue** and the yellow coins look **cyan**. Swapping the red and blue channels gives natural colours (right column below): the target images were stored with the channel order reversed (RGB data written as BGR). Every colour cue would be inverted without this fix, so `load_target` swaps the channels back.

Other observations that drive the design:
* strong impulsive (salt-and-pepper-like) noise in every target image;
* different backgrounds (grey paper, painted wood, red paper, blue cloth, stone) and different colour casts;
* the camera height changes from image to image, so the pixel size of a coin is not directly its physical size;
* touching / overlapping coins and a few tilted views (e.g. `image_85`, the example of the assignment).
"""))
cells.append(code("""
REFS = {os.path.basename(p)[:-4]: load_reference(p) for p in glob.glob(f"{DATA_DIR}/reference_set/*.jpg")}
TARGETS = sorted(glob.glob(f"{DATA_DIR}/target_set/*.jpg"), key=natural_key)
print(f"{len(REFS)} reference images, {len(TARGETS)} target images, size {REFS['1euro'].shape}")
show([REFS[d] for d in DENOMS], DENOMS, cols=8, size=2.2)

examples = [f"{DATA_DIR}/target_set/image_{i}.jpg" for i in (96, 24, 40, 85)]
pairs, titles = [], []
for p in examples:
    raw = cv2.imread(p)
    pairs += [raw, load_target(p)]
    titles += [os.path.basename(p) + " as stored", "red/blue swapped"]
show(pairs, titles, cols=4, size=3.6)
"""))

cells.append(md("""
## 2. Detection

Seen from above a coin is a circle, so detection is circle finding with the **Hough transform**:

* **Denoising.** A 5×5 median filter removes the impulsive noise and, unlike linear filters, keeps the coin border a sharp step edge. A Gaussian (σ = 1.5) then smooths what is left so that gradient directions are stable.
* **Hough transform** (`HOUGH_GRADIENT_ALT`): each Canny edge point votes along its gradient direction, so votes pile up at circle centres without a 3-D (x, y, r) accumulator. `param2 = 0.6` is the minimum fraction of the circumference that must be supported by edges.
* **Verification.** Background texture or the gap between three touching coins can also look like a circle. Such a ghost circle contains background, so its colour is close to the background colour (small ΔE in Lab). Pale coins on light paper are also close to the background in colour, but a real coin produces *several concentric* Hough responses (rim, bimetallic core, relief) while a ghost circle is isolated. A candidate is kept if it passes either test.
* **Non-maximum suppression** of nested circles (the core of a bimetallic coin is itself a circle): circles are visited from the largest and a circle whose centre lies inside an accepted circle is dropped. Two touching coins have centre distance ≈ r₁ + r₂ and are both kept.
* **Radius refinement.** Hough radii are coarse and the largest circle of a nested group can be a shadow halo, but size is what identifies the denomination. Around each centre we compute the median radial gradient on circles of increasing radius and take the outermost radius with a strong response (≥ 60 % of the maximum).
* **Size check.** The smallest coin (1 cent, 16.25 mm) is 0.63× the largest (2 €, 25.75 mm): a circle smaller than 0.55× the largest circle of the image cannot be a coin.
"""))
cells.append(code(seg["detect"]))
cells.append(code("""
# The intermediate steps on one image
img = load_target(f"{DATA_DIR}/target_set/image_40.jpg")
gray = preprocess(img)
edges = cv2.Canny(gray, 20, 40)
show([cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), gray, edges, draw(img, detect_coins(img))],
     ["grey level", "median + Gaussian", "Canny edges (as used by Hough)", "detected coins"], cols=4, size=3.5)

# A few harder cases: overlapping coins, textured backgrounds, pale coins, tilted view
hard = [31, 11, 79, 115, 89, 85, 132, 55]
show([draw(load_target(f"{DATA_DIR}/target_set/image_{i}.jpg"),
           detect_coins(load_target(f"{DATA_DIR}/target_set/image_{i}.jpg"))) for i in hard],
     [f"image_{i}" for i in hard], cols=4, size=3.5)
"""))

cells.append(md("""
## 3. Material from colour

The eight denominations are made of three materials, and colour identifies the material:

| group | denominations (diameter in mm) | appearance |
|---|---|---|
| copper-plated steel | 1 c (16.25), 2 c (18.75), 5 c (21.25) | red-orange |
| Nordic gold | 10 c (19.75), 20 c (22.25), 50 c (24.25) | yellow |
| bimetallic | 1 € (23.25): silver core, yellow ring · 2 € (25.75): yellow core, silver ring | two colours |

Colour alone cannot tell 1 c from 5 c and size alone cannot tell 5 c (21.25 mm) from 10 c (19.75 mm): the two cues are complementary.

* **Colour space.** CIE Lab separates lightness L\\* from chroma (a\\*: green→red, b\\*: blue→yellow), so shading and exposure mostly affect L\\* only. Medians over the coin regions are robust to noise and to the relief.
* **White balance** (von Kries diagonal model). The colour of the light changes from photo to photo. Each channel is scaled so that a surface known to be grey becomes grey: the background when it is bright and almost achromatic (the usual grey paper), otherwise the silver part of a bimetallic coin. Images with neither (coloured background, no bimetallic coin) are left unchanged.
* **Bimetallic coins** have a core and a ring of different colour, measured as Δb = b\\*(core, r < 0.5R) − b\\*(ring, 0.72R < r < 0.9R). The sign tells which part is yellow: Δb < −6 → 1 €, Δb > +6 → 2 €. As half of such a coin is silver, its average chroma is also low (< 20), which rejects single-metal coins with a strong reflection on one side.
* **Copper vs gold** is a threshold on the hue angle h = atan2(b\\*, a\\*): copper is redder (smaller angle). The threshold is chosen automatically with **Otsu's method** on the hues of all single-metal coins, i.e. without labels. The reference images are not used for this threshold because they are lit differently (the reference copper coins have hue 36–47°, the reference gold coins 60–62°, both clearly lower than in the target set).
"""))
cells.append(code(seg["features"]))
cells.append(code(seg["classify"].split("def assign_denominations")[0]))
cells.append(code("""
# Detect and describe every coin of the target set
records = []
for path in TARGETS:
    img = load_target(path)
    circles = detect_coins(img)
    feats, wb_source = describe_image(img, circles)
    for (x, y, r), f in zip(circles, feats):
        records.append({"image": os.path.basename(path), "x": x, "y": y, "wb": wb_source, **f})
print(f"{len(records)} coins detected in {len(TARGETS)} images")
print("white-balance reference:", {s: sum(r['wb'] == s for r in records) for s in ('background', 'bimetallic coin', 'none')})

delta_b = np.array([r["delta_b"] for r in records])
chroma = np.array([r["chroma"] for r in records])
hue = np.array([r["hue"] for r in records])
single_metal = ~((chroma < 20) & (np.abs(delta_b) > 6))
HUE_T = otsu_threshold(hue[single_metal & (hue > 0) & (hue < 150)])
print(f"Otsu copper/gold hue threshold: {HUE_T:.1f} deg")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].scatter(delta_b, chroma, s=10)
ax[0].axvline(-6, ls="--", c="k"); ax[0].axvline(6, ls="--", c="k"); ax[0].axhline(20, ls=":", c="k")
ax[0].set_xlabel("Δb = b*(core) - b*(ring)"); ax[0].set_ylabel("chroma of the face")
ax[0].set_title("Bimetallic test: 1 € on the left, 2 € on the right")
ax[1].hist(hue[single_metal], bins=np.arange(20, 120, 2))
ax[1].axvline(HUE_T, c="r", label=f"Otsu threshold {HUE_T:.1f}°")
ax[1].set_xlabel("hue angle (deg)"); ax[1].set_title("Single-metal coins: copper (left mode) vs Nordic gold")
ax[1].legend(); plt.show()
"""))

cells.append(md("""
## 4. Denomination from size

Inside a material group the denomination is given by the diameter, but pixels are not millimetres: the scale *s* (pixels per mm) depends on the camera height. For each image we estimate *s* and the denominations **jointly**:

$$\\hat s, \\hat d = \\arg\\min_{s,\\; d_i \\in G_i} \\sum_i \\left(\\frac{\\log \\frac{2 r_i}{s\\,D(d_i)}}{\\sigma_r}\\right)^2 + \\left(\\frac{\\log s - \\log s_0}{\\sigma_s}\\right)^2$$

where $G_i$ is the material group of coin *i* and $D(d)$ the official diameter. The first term asks every coin to have the right size (σ_r = 4 % is the accuracy of the measured radius); the second term is a prior saying that the camera height does not change too much. Log-sizes are used because scale is multiplicative.

* With a bimetallic coin in the image the scale is fixed by it (its denomination is already known from colour, so it acts as a ruler).
* With several coins of one group, their size *ratios* decide.
* With a single coin only the prior helps: this is the weakest case.

The prior parameters $s_0$, $σ_s$ are measured on the target set itself, without labels, from the coins recognised as bimetallic.
"""))
cells.append(code("def assign_denominations" + seg["classify"].split("def assign_denominations")[1]))
cells.append(code("""
groups = [material_group(r, HUE_T) for r in records]
scale_samples = np.log([2 * r["r"] / DIAMETER_MM["1euro" if g == "bimetal_1" else "2euro"]
                        for r, g in zip(records, groups) if g.startswith("bimetal")])
S0, SIGMA_S = float(np.exp(np.median(scale_samples))), float(np.std(scale_samples))
print(f"scale prior from {len(scale_samples)} bimetallic coins: s0 = {S0:.2f} px/mm, sigma = {SIGMA_S:.3f} (log units)")
plt.figure(figsize=(6, 3)); plt.hist(np.exp(scale_samples), bins=20)
plt.xlabel("pixels per mm"); plt.title("Image scale measured on bimetallic coins"); plt.show()
"""))

cells.append(md("""
## 5. Full pipeline and results
"""))
cells.append(code("""
def process_image(path):
    img = load_target(path)
    circles = detect_coins(img)
    feats, _ = describe_image(img, circles)
    groups = [material_group(f, HUE_T) for f in feats]
    denoms, scale = assign_denominations([f["r"] for f in feats], groups, S0, SIGMA_S)
    return img, circles, denoms


results = {}
total = 0.0
for path in TARGETS:
    img, circles, denoms = process_image(path)
    name = os.path.basename(path)
    results[name] = (circles, denoms)
    amount = sum(VALUE[d] for d in denoms)
    total += amount
    print(f"{name} - {len(denoms)} coin(s) found:")
    for i, d in enumerate(denoms, 1):
        print(f"  Coin {i} {{value: {VALUE[d]:.3f}}}")
    print(f"  Partial Amount {{value: {amount:.3f}}}")
print(f"Total Amount: {total:.3f} €")
"""))
cells.append(code("""
def show_result(i):
    name = f"image_{i}.jpg"
    circles, denoms = results[name]
    labels = [d.replace("cent", "c").replace("euro", "E") for d in denoms]
    return draw(load_target(f"{DATA_DIR}/target_set/{name}"), circles, labels)

show([show_result(i) for i in (85, 27, 96, 40, 52, 118, 79, 138)],
     ["image_85 (assignment example)", "image_27", "image_96", "image_40", "image_52", "image_118", "image_79", "image_138"],
     cols=4, size=3.8)
"""))

cells.append(md("""
## 6. How good is it?

The target set has no labels, so to measure the pipeline we labelled the coins by eye (material for every coin; the denomination only when the number is readable, 211 of 328 coins). **These labels are used only in this section, for evaluation; no parameter of the pipeline was fitted on them.** They are not perfect either: some coins are dark or blurred, and a few labels are marked uncertain (`?`).

The table is: image → coins as `x,y,label`, label = C / G / E1 / E2 (copper, gold, 1 €, 2 €) followed by the value in cents when readable.
"""))
cells.append(code('HAND_LABELS_TXT = """\n' + hand_labels + '"""'))
cells.append(code("""
SHORT = {"1cent": "C1", "2cent": "C2", "5cent": "C5", "10cent": "G10", "20cent": "G20", "50cent": "G50",
         "1euro": "E1", "2euro": "E2"}
gt = {}
for line in HAND_LABELS_TXT.strip().splitlines():
    img_id, coins = line.split(":")
    gt[f"image_{img_id}.jpg"] = [(int(x), int(y), lab) for x, y, lab in (c.split(",") for c in coins.split())]

n_gt = sum(len(v) for v in gt.values())
matched, missed, false_pos = [], 0, 0
for name, (circles, denoms) in results.items():
    used = set()
    for (x, y, r), d in zip(circles, denoms):
        dist = [np.hypot(x - gx, y - gy) if k not in used else np.inf for k, (gx, gy, _) in enumerate(gt[name])]
        k = int(np.argmin(dist)) if dist else -1
        if k >= 0 and dist[k] < 0.5 * r:
            used.add(k)
            matched.append((gt[name][k][2].rstrip("?"), SHORT[d]))
        else:
            false_pos += 1
    missed += len(gt[name]) - len(used)

images_ok = sum(len(results[n][0]) == len(gt[n]) for n in gt)
group_of = lambda lab: lab[:2] if lab.startswith("E") else lab[0]
group_ok = sum(group_of(t) == group_of(p) for t, p in matched)
readable = [(t, p) for t, p in matched if t in SHORT.values()]
denom_ok = sum(t == p for t, p in readable)
print(f"Detection: {len(matched)}/{n_gt} coins found, {missed} missed, {false_pos} false positives; "
      f"coin count exact in {images_ok}/{len(gt)} images")
print(f"Material group correct: {group_ok}/{len(matched)} ({100 * group_ok / len(matched):.1f} %)")
print(f"Denomination correct (coins with readable value): {denom_ok}/{len(readable)} ({100 * denom_ok / len(readable):.1f} %)")

order = ["C1", "C2", "C5", "G10", "G20", "G50", "E1", "E2"]
conf = pd.DataFrame(0, index=order, columns=order)
for t, p in readable:
    conf.loc[t, p] += 1
conf.index.name, conf.columns.name = "true", "predicted"
conf
"""))
cells.append(code("""
# How far is Otsu's threshold from the best threshold one could pick with the labels?
gt_group = []
for name, (circles, denoms) in results.items():
    for (x, y, r) in circles:
        dist = [np.hypot(x - gx, y - gy) for gx, gy, _ in gt[name]]
        k = int(np.argmin(dist)) if dist else -1
        gt_group.append(group_of(gt[name][k][2].rstrip("?")) if k >= 0 and dist[k] < 0.5 * r else None)
code_of = {"copper": "C", "gold": "G", "bimetal_1": "E1", "bimetal_2": "E2"}
ts = np.arange(50, 80, 1.0)
acc = [np.mean([code_of[material_group(f, t)] == g for f, g in zip(records, gt_group) if g]) for t in ts]
plt.figure(figsize=(6, 3)); plt.plot(ts, 100 * np.array(acc)); plt.axvline(HUE_T, c="r", label="Otsu")
plt.xlabel("hue threshold (deg)"); plt.ylabel("material accuracy (%)"); plt.legend(); plt.show()
"""))

cells.append(md("""
## 7. Discussion

**What works.** Detection is reliable (only a pale 1 € coin missed in `image_120` and a ghost circle between three touching coins in `image_138`). The material group, which carries most of the money, is right for about 93 % of the coins. Bimetallic coins are almost always found, and they also give the image scale. On `image_96`, which contains one coin of each denomination, the sizes come out in the official order.

**What does not.**
* **10 / 20 / 50 cent and 1 / 2 / 5 cent inside a group.** Neighbouring denominations differ by only 8–15 % in diameter, about as much as the camera height varies between photos (σ_s ≈ 17 %). When an image has no bimetallic coin and only one coin of a group, the denomination is essentially decided by the prior. A cue independent of size would be needed: the 20 cent has a notched ("Spanish flower") edge and the numbers 1/2/5/10/20/50 could be matched with templates or SIFT against the reference set. We tried the notched-edge idea (7th harmonic of the rim profile) but the measured rim is too noisy at this resolution.
* **Tilted views** (`image_85`): coins are ellipses, the fitted circles are too large for some coins, and the core/ring regions are misplaced. We tried fitting ellipses to the rim points: the size consistency inside images did not improve clearly (mean spread of log-scale 0.039 → 0.037, median 0.023 → 0.032), so the simpler circle model was kept.
* **Colour** around the copper/gold threshold depends on illumination and on oxidation (old copper coins become dark brown, old gold coins olive). A coin with hue near the threshold (e.g. the 50 cent of `image_96`, hue 67°) can fall on the wrong side.
* **Optimistic evaluation.** The design was developed by looking at the target images (there is no separate validation set), so the accuracies above are likely somewhat optimistic.
"""))

out = ROOT / "submission" / "assignment_module_one.ipynb"
out.parent.mkdir(exist_ok=True)
save(cells, out, orig)
print("wrote", out)
