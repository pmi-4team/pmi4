#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations
import os, argparse, random
from typing import Optional
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from itertools import cycle

from sklearn.neighbors import NearestNeighbors
from qdrant_client import QdrantClient

from pathlib import Path
import sys

# 프로젝트 루트(PMI 폴더)를 sys.path에 강제로 추가
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from core.config import settings

# 프로젝트 루트(PMI 폴더)를 sys.path에 강제로 추가
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# =========================================
# 0. Qdrant 클라이언트 (settings 기반)
# =========================================
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    timeout=120.0,
)

DEF_COLL = getattr(settings, "QDRANT_COLLECTION", None) or "user_profiles"


# =========================================
# 1. 한글 폰트 보정
# =========================================
def _ensure_korean_font():
    candidates = [
        "Malgun Gothic", "AppleGothic",
        "NanumGothic", "NanumBarunGothic",
        "Noto Sans CJK KR", "Noto Serif CJK KR", "Noto Sans KR"
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for name in candidates:
        if name in available:
            chosen = name
            break
    if not chosen:
        paths = [
            r"C:\Windows\Fonts\malgun.ttf",
            "/System/Library/Fonts/AppleGothic.ttf",
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        ]
        for p in paths:
            if os.path.exists(p):
                fm.fontManager.addfont(p)
                chosen = fm.FontProperties(fname=p).get_name()
                break
    if chosen:
        plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False


# =========================================
# 2. 차원축소 (UMAP or t-SNE)
# =========================================
try:
    import umap
    HAVE_UMAP = True
except Exception:
    HAVE_UMAP = False


# =========================================
# 3. 인자 파싱
# =========================================
def parse_args():
    ap = argparse.ArgumentParser("Qdrant 임베딩 시각화 (UMAP, kNN-graph, 유사도 히스토그램)")
    # url / key 는 settings에서 이미 읽었으니 받을 필요 없음
    ap.add_argument("--collection", default=DEF_COLL)
    ap.add_argument("--vector-name", default=None, help="named vector면 필드명 지정")
    # 기본은 gender 기준으로 색 나눔
    ap.add_argument("--label-key", default="gender")
    ap.add_argument("--max-per-class", type=int, default=300)
    ap.add_argument("--max-total", type=int, default=5000)
    ap.add_argument("--neighbors", type=int, default=20)
    ap.add_argument("--outdir", default="viz_out")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


# =========================================
# 4. Qdrant에서 벡터 + 라벨 긁어오기
# =========================================
def _scroll_all(collection: str, vector_name: Optional[str], label_key: str):
    X, y, ids = [], [], []
    off = None

    while True:
        pts, off = client.scroll(
            collection_name=collection,
            with_payload=True,
            with_vectors=True,
            limit=512,
            offset=off,
        )
        for p in pts:
            vec = p.vector
            # named vector 컬렉션이면 dict
            if isinstance(vec, dict):
                if vector_name is None:
                    raise ValueError(
                        f"다중 벡터 컬렉션입니다. --vector-name 지정 필요. 예시: {list(vec.keys())[:4]}"
                    )
                vec = vec.get(vector_name)
            if vec is None:
                continue

            lab = (p.payload or {}).get(label_key)
            X.append(vec)
            y.append(lab)
            ids.append(p.id)

        if off is None:
            break

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=object), ids


def _l2norm(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _balanced_sample(
    X: np.ndarray,
    y: np.ndarray,
    ids: list,
    max_per_class: int,
    max_total: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    idxs = []
    counts = Counter(y.tolist())
    for lab in counts.keys():
        cls_idx = np.where(y == lab)[0]
        take = min(max_per_class, len(cls_idx))
        if take > 0:
            choose = rng.choice(cls_idx, size=take, replace=False)
            idxs.extend(choose.tolist())

    if len(idxs) > max_total:
        idxs = rng.choice(np.array(idxs), size=max_total, replace=False).tolist()

    idxs = np.array(sorted(idxs))
    return X[idxs], y[idxs], [ids[i] for i in idxs]


# =========================================
# 5. 스타일 유틸
# =========================================
def _color_wheel(n: int):
    cols = []
    for name in ["tab20", "tab20b", "tab20c"]:
        try:
            cols += list(plt.get_cmap(name).colors)
        except Exception:
            pass
    if len(cols) < n:
        import colorsys
        extra = n - len(cols)
        cols += [
            colorsys.hsv_to_rgb(h / (extra + 1), 0.7, 0.95)
            for h in range(extra + 1)
        ]
    return cols[:n]


def _label_styles(labels):
    uniq = sorted(set(labels.tolist()), key=lambda z: (str(z)))
    colors = _color_wheel(len(uniq))
    markers = cycle(['o', '^', 's', 'D', 'P', 'X', 'v', '<', '>', 'H', '*', '8', 'p'])
    styles = {lab: (colors[i], next(markers)) for i, lab in enumerate(uniq)}
    return styles, uniq


# =========================================
# 6. 메인 로직
# =========================================
def main():
    _ensure_korean_font()
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Qdrant에서 벡터 + 라벨 로드
    X, y, ids = _scroll_all(args.collection, args.vector_name, args.label_key)
    print(f"[load] N={len(X)}, dim={X.shape[1]}, labels(non-null)={(y!=None).sum()}")

    Xn = _l2norm(X)
    Xs, ys, ids_s = _balanced_sample(
        Xn, y, ids, args.max_per_class, args.max_total, args.seed
    )
    print(f"[sample] N_vis={len(Xs)} (per_class≤{args.max_per_class}, total≤{args.max_total})")

    # ---- 2D 임베딩 ----
    if HAVE_UMAP:
        reducer = umap.UMAP(
            metric="cosine",
            n_neighbors=25,
            min_dist=0.1,
            random_state=args.seed,
        )
        emb2d = reducer.fit_transform(Xs)
    else:
        from sklearn.manifold import TSNE
        reducer = TSNE(
            n_components=2,
            metric="cosine",
            random_state=args.seed,
            perplexity=min(30, max(5, len(Xs) // 50)),
        )
        emb2d = reducer.fit_transform(Xs)

    styles, uniq = _label_styles(ys)

    # ---- (A) 2D 산점도 ----
    plt.figure(figsize=(10, 8))
    for lab in uniq:
        m = (ys == lab)
        c, mk = styles[lab]
        plt.scatter(
            emb2d[m, 0],
            emb2d[m, 1],
            s=14,
            c=[c],
            marker=mk,
            alpha=0.9,
            label=str(lab),
        )
    plt.title(
        f"2D embedding ({'UMAP' if HAVE_UMAP else 't-SNE'}, metric=cosine)  N={len(Xs)}"
    )

    # 범례: 상위 15개만
    max_legend = 15
    handles, labels = plt.gca().get_legend_handles_labels()
    if len(handles) > max_legend:
        handles, labels = handles[:max_legend], labels[:max_legend]
    plt.legend(
        handles,
        labels,
        title=f"{args.label_key} (top {len(handles)})",
        loc="best",
        fontsize=8,
        frameon=True,
    )

    out1 = os.path.join(args.outdir, "embed_2d.png")
    plt.savefig(out1, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"[save] {out1}")

    # ---- (B) kNN 미니 그래프 ----
    k = min(args.neighbors, max(2, len(Xs) - 1))
    nbrs = NearestNeighbors(n_neighbors=k, metric="cosine").fit(Xs)
    dists, idxs = nbrs.kneighbors(Xs)
    rng = np.random.default_rng(args.seed)
    draw_idx = rng.choice(
        np.arange(len(Xs)),
        size=min(2000, len(Xs)),
        replace=False,
    )

    plt.figure(figsize=(10, 8))
    for lab in uniq:
        m = (ys == lab)
        c, mk = styles[lab]
        plt.scatter(emb2d[m, 0], emb2d[m, 1], s=8, c=[c], marker=mk, alpha=0.85)
    for i in draw_idx:
        for j in idxs[i][1:3]:
            plt.plot(
                [emb2d[i, 0], emb2d[j, 0]],
                [emb2d[i, 1], emb2d[j, 1]],
                linewidth=0.3,
                alpha=0.12,
                color="k",
            )
    plt.title(f"kNN mini-graph (k={k}, 2 edges/node)   N={len(Xs)}")
    out2 = os.path.join(args.outdir, "knn_graph.png")
    plt.savefig(out2, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"[save] {out2}")

    # ---- (C) 이웃 평균 유사도 히스토그램 ----
    mean_sim = 1.0 - dists[:, 1:].mean(axis=1)  # cosine sim ≈ 1 - dist
    plt.figure(figsize=(8, 4.5))
    plt.hist(mean_sim, bins=40)
    plt.xlabel(f"mean cosine to top-{k-1} neighbors")
    plt.ylabel("count")
    plt.title("Neighborhood similarity distribution")
    out3 = os.path.join(args.outdir, "neighbor_mean_similarity_hist.png")
    plt.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[save] {out3}")

    print("\nDone. 이미지로 분포/응집/경계 느낌을 확인하세요.")
    print(f"- 2D 산점도:         {out1}")
    print(f"- kNN 그래프 미니맵: {out2}")
    print(f"- 유사도 히스토그램: {out3}")


if __name__ == "__main__":
    import sys

    # 인자 없이 실행하면:
    #   - collection = settings.QDRANT_COLLECTION
    #   - label-key  = gender
    if len(sys.argv) == 1:
        sys.argv.extend([
            "--collection", DEF_COLL,
            "--label-key", "gender",
        ])

    main()
