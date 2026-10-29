"""Build the ground-truth review page dev/label_review/index.html.

For every target image the page shows the image (red/blue swapped, coins numbered from
the positions in labels/hand_labels.txt), the first hand labels, the second annotation
(labels/csv_annotation.csv, per-image composition aligned to the numbered coins) and a
column to enter the reviewed label of every coin. The page exports
coin_labels_reviewed.csv (image;coin;x;y;value_cent;hand_label;csv_value;note).

usage: python dev/build_label_review.py   (from the repository root)
"""
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

HERE = Path(__file__).parent
TARGETS = HERE.parent / "submission" / "coin_dataset" / "target_set"
OUT = HERE / "label_review"


def group(v):
    return "C" if v < 10 else ("G" if v < 100 else ("E1" if v == 100 else "E2"))


def hand_value(label):
    label = label.rstrip("?")
    return {"E1": 100, "E2": 200}.get(label, int(label[1:]) if label[1:].isdigit() else None)


def hand_group(label):
    label = label.rstrip("?")
    return label[:2] if label.startswith("E") else label[0]


def align(hand, values):
    """Assign the per-image values of the second annotation to the numbered coins:
    same value first, then same material group, then whatever is left."""
    left, out = list(values), [None] * len(hand)
    for k, lab in enumerate(hand):
        v = hand_value(lab)
        if v in left:
            out[k] = v
            left.remove(v)
    for k, lab in enumerate(hand):
        if out[k] is None:
            same = [v for v in left if group(v) == hand_group(lab)]
            if same:
                out[k] = same[0]
                left.remove(same[0])
    for k in range(len(out)):
        if out[k] is None and left:
            out[k] = left.pop(0)
    return out


def status(hand, values):
    hv = Counter(v for v in map(hand_value, hand) if v is not None)
    cv = Counter(values)
    if len(values) != len(hand):
        return "count"
    if Counter(map(group, values)) != Counter(map(hand_group, hand)):
        return "material"
    if any(hv[k] > cv[k] for k in hv):
        return "value"
    if any(hand_value(l) is None or "?" in l for l in hand):
        return "partial"
    return "agree"


def render(i, coins):
    """Viewing copy of a target image: natural colours, light denoising, coin numbers."""
    im = cv2.imread(str(TARGETS / f"image_{i}.jpg"))[:, :, ::-1].copy()
    im = cv2.medianBlur(im, 3)
    for k, (x, y, _) in enumerate(coins, 1):
        cv2.putText(im, str(k), (x - 12, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
        cv2.putText(im, str(k), (x - 12, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    cv2.imwrite(str(OUT / "img" / f"image_{i}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])


hand = {}
for line in (HERE / "labels" / "hand_labels.txt").read_text().splitlines():
    i, coins = line.split(":")
    hand[int(i)] = [(int(x), int(y), lab) for x, y, lab in (c.split(",") for c in coins.split())]

second = {}
with open(HERE / "labels" / "csv_annotation.csv") as f:
    for row in list(csv.reader(f, delimiter=";"))[1:]:
        if row[0] != "image_All":
            second[int(row[0].split("_")[1])] = [int(v) for v in row[2].replace(" ", "").split(",") if v]

(OUT / "img").mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda i: render(i, hand[i]), sorted(hand)))

data = []
for i in sorted(hand):
    labels = [lab for _, _, lab in hand[i]]
    data.append({"id": i, "hand": labels, "csv": ",".join(map(str, second[i])),
                 "status": status(labels, second[i]), "csv_coin": align(labels, second[i]),
                 "hand_coin": [hand_value(l) for l in labels], "xy": [[x, y] for x, y, _ in hand[i]]})
page = (OUT / "template.html").read_text().replace("__DATA__", json.dumps(data))
(OUT / "index.html").write_text(page)
print("wrote", OUT / "index.html", Counter(d["status"] for d in data))
