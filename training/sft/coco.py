"""Build Tencent detection conversations from COCO instance annotations."""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import warnings

from wevisone_vl.prompts import build_prompt


@dataclass(frozen=True)
class CocoDetectionOptions:
    images: Path
    query_mode: str = "multi"
    phrase_sampling: str = "subset"
    negative_queries_per_image: int = 0

    def __post_init__(self):
        if self.query_mode not in {"single", "multi"}:
            raise ValueError("COCO query_mode must be single or multi")
        if self.phrase_sampling not in {"all", "subset"}:
            raise ValueError("COCO phrase_sampling must be all or subset")
        if type(self.negative_queries_per_image) is not int or self.negative_queries_per_image < 0:
            raise ValueError("COCO negative_queries_per_image must be a non-negative integer")


def _box_tokens(bbox, width, height):
    x, y, w, h = map(float, bbox)
    if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError(f"invalid bbox {bbox!r}")
    x1, y1 = max(0, x) / width, max(0, y) / height
    x2, y2 = min(width, x + w) / width, min(height, y + h) / height
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"bbox {bbox!r} falls outside the image")
    left, top, right, bottom = (int(value * 1000) for value in (x1, y1, x2, y2))
    right, bottom = max(right, left + 1), max(bottom, top + 1)
    return x1, f"<{left}><{top}><{right}><{bottom}>"


class CocoDetectionSource:
    def __init__(self, path: Path, options: CocoDetectionOptions, seed: int):
        self.options = options
        self.seed = seed
        doc = json.loads(path.read_text(encoding="utf-8"))
        images = {image["id"]: image for image in doc["images"]}
        categories = {category["id"]: category["name"].strip() for category in doc["categories"]}
        if len(images) != len(doc["images"]) or len(categories) != len(doc["categories"]):
            raise ValueError(f"{path}: duplicate COCO image or category IDs")
        if len(set(categories.values())) != len(categories) or any(
            not name or re.search(r"[<>\r\n]", name) for name in categories.values()
        ):
            raise ValueError(f"{path}: category names must be unique, nonempty, and free of markup")

        annotations = defaultdict(list)
        crowds = defaultdict(set)
        for annotation in doc["annotations"]:
            image_id, category_id = annotation["image_id"], annotation["category_id"]
            if image_id not in images or category_id not in categories:
                raise ValueError(f"{path}: annotation references an unknown image or category")
            if annotation.get("iscrowd", 0):
                crowds[image_id].add(category_id)
            else:
                annotations[image_id].append(annotation)

        rng = random.Random(seed)
        self.rows = []
        for image_id, image in images.items():
            width, height = image["width"], image["height"]
            if width <= 0 or height <= 0:
                raise ValueError(f"{path}: invalid dimensions for image {image_id}")
            by_category = defaultdict(list)
            for annotation in annotations[image_id]:
                category_id = annotation["category_id"]
                if category_id not in crowds[image_id]:
                    try:
                        box = _box_tokens(annotation["bbox"], width, height)
                    except ValueError as exc:
                        warnings.warn(
                            f"skipping annotation {annotation.get('id')} "
                            f"for image {annotation.get('image_id')}: {exc}",
                            stacklevel=2,
                        )
                        continue
                    by_category[category_id].append(box)

            queries = [
                (name, ",".join(box for _, box in sorted(by_category[category_id], key=lambda b: b[0])))
                for category_id, name in categories.items()
                if category_id in by_category
            ]
            absent = [name for category_id, name in categories.items()
                      if category_id not in by_category and category_id not in crowds[image_id]]
            queries.extend(
                (name, "none")
                for name in rng.sample(absent, min(options.negative_queries_per_image, len(absent)))
            )
            image_path = str(options.images / image["file_name"])
            if options.query_mode == "single":
                self.rows.extend((image_path, (width, height), (query,)) for query in queries)
            elif queries:
                self.rows.append((image_path, (width, height), tuple(queries)))

    def __len__(self):
        return len(self.rows)

    def read(self, index: int, epoch: int) -> dict:
        image_path, image_size, queries = self.rows[index]
        if self.options.query_mode == "multi":
            rng = random.Random(self.seed + epoch * 1000003 + index * 1000033)
            queries = list(queries)
            rng.shuffle(queries)
            if self.options.phrase_sampling == "subset":
                queries = queries[:rng.randint(1, len(queries))]
        prompt = build_prompt("detection", [name for name, _ in queries])
        answer = ", ".join(f"<ref>{name}</ref><box>{boxes}</box>" for name, boxes in queries)
        return {
            "images": [image_path],
            "coco_image_size": image_size,
            "messages": [
                {"role": "user", "content": f"<image>\n{prompt}"},
                {"role": "assistant", "content": answer},
            ],
        }
