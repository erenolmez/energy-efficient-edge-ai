"""Cluster routers v2: groupings that do NOT come from any bank model (co-advisor follow-up).

1. Semantic (hand-made) class groups, independent of every classifier:
     semantic3  living / objects / scenes
     semantic7  animals / plants / people / vehicles / household objects / food / outdoor scenes
     superclass20  the official CIFAR-100 coarse labels
2. Visual similarity (image level): feature vectors from encoders that never saw a CIFAR label, clustered with
   k-means on development images only (see cluster_v2_feats.py for the features):
     vis-hand   colour / texture statistics (no network)
     vis-r18in  frozen ImageNet ResNet18 (torchvision IMAGENET1K_V1, no CIFAR fine-tuning), 512-d pooled features
3. Per-model strong classes (Design B) lives in cluster_v2_oracle.py.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

SEMANTIC7 = {
    "animals": """aquarium_fish bear beaver bee beetle butterfly camel caterpillar cattle chimpanzee cockroach crab
        crocodile dinosaur dolphin elephant flatfish fox hamster kangaroo leopard lion lizard lobster mouse otter
        porcupine possum rabbit raccoon ray seal shark shrew skunk snail snake spider squirrel tiger trout turtle whale
        wolf worm""",
    "plants": "maple_tree oak_tree palm_tree pine_tree willow_tree orchid poppy rose sunflower tulip",
    "people": "baby boy girl man woman",
    "vehicles": "bicycle bus motorcycle pickup_truck train lawn_mower rocket streetcar tank tractor",
    "household": "bed chair couch table wardrobe clock keyboard lamp telephone television bottle bowl can cup plate",
    "food": "apple mushroom orange pear sweet_pepper",
    "scenes": "cloud forest mountain plain sea bridge castle house road skyscraper",
}
SEMANTIC3 = {"living": ("animals", "plants", "people", "food"), "objects": ("vehicles", "household"),
             "scenes": ("scenes",)}


def fine_names(cifar_dir: Path):
    meta = pickle.load(open(Path(cifar_dir) / "meta", "rb"), encoding="latin1")
    return list(meta["fine_label_names"])


def semantic_groups(names):
    """-> dict name -> class->group array (100,)."""
    idx = {n: i for i, n in enumerate(names)}
    g7 = np.full(100, -1)
    keys7 = list(SEMANTIC7)
    for k, (grp, words) in enumerate(SEMANTIC7.items()):
        for w in words.split():
            assert g7[idx[w]] == -1, f"{w} in two groups"
            g7[idx[w]] = k
    assert (g7 >= 0).all(), [names[i] for i in np.flatnonzero(g7 < 0)]
    g3 = np.full(100, -1)
    for k, (grp, members) in enumerate(SEMANTIC3.items()):
        for m in members:
            g3[g7 == keys7.index(m)] = k
    assert (g3 >= 0).all()
    return {"semantic3": g3, "semantic7": g7}


if __name__ == "__main__":
    import sys
    names = fine_names(Path(sys.argv[1]))
    for k, g in semantic_groups(names).items():
        print(k, np.bincount(g))
