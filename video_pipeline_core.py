"""Public, data-free implementation of the video-layer decision rules.

Inputs are detector boxes, shot IDs, track embeddings and human-reviewed labels.
Model inference and copyrighted video/annotation assets are intentionally external.
Boxes use (x, y, width, height); sampled timestamps are integer seconds (1 fps).
This module documents the algorithm; it is not a claim that the released CSVs
contain enough intermediate data to rerun every stage of the 100-film study.
"""

from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from sklearn.cluster import AgglomerativeClustering


FACE, NONHUMAN = "det_10g", "rtdetr_l"
FACE_SCORE, NONHUMAN_SCORE = 0.6, 0.5
MERGE_IOU, TRACK_IOU = 0.3, 0.3
FACE_DISTANCE, NONHUMAN_DISTANCE = 0.8, 0.6
MIN_MAIN_SECONDS, REVIEW_TARGET, MAX_REVIEW = 3, 0.85, 60
# Selected by held-out-label validation in the local analysis.
INHERIT = {FACE: (30, 0.90, 0.0), NONHUMAN: (15, 0.70, 0.0)}


@dataclass(frozen=True)
class Detection:
    second: int
    box: tuple[float, float, float, float]
    score: float
    source: str


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0.0, min(ay + ah, by + bh) - max(ay, by)
    )
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def merge_detections(face_boxes, nonhuman_boxes):
    """Keep det_10g boxes and RT-DETR-L boxes without a face overlap >= .3."""
    faces = [d for d in face_boxes if d.score >= FACE_SCORE]
    others = [d for d in nonhuman_boxes if d.score >= NONHUMAN_SCORE]
    by_second = defaultdict(list)
    for d in faces:
        by_second[d.second].append(d)
    return faces + [
        d for d in others
        if all(iou(d.box, f.box) < MERGE_IOU for f in by_second[d.second])
    ]


def link_tracks(detections, shot_by_second):
    """Greedy maximum-IoU association, separately per detector line and shot.

    Every input box enters exactly one track. A missed frame or shot change
    ends an active track. Output tracks are lists of Detection objects.
    """
    tracks = []
    for source in (FACE, NONHUMAN):
        active = []
        by_second = defaultdict(list)
        for d in detections:
            if d.source == source:
                by_second[d.second].append(d)
        last_shot = None
        for second in sorted(shot_by_second):
            shot = shot_by_second[second]
            if shot != last_shot:
                tracks.extend(active)
                active = []
            last_shot = shot
            boxes = by_second[second]
            candidates = sorted(
                ((iou(track[-1].box, d.box), ti, j)
                 for ti, track in enumerate(active) for j, d in enumerate(boxes)),
                reverse=True,
            )
            used_tracks, used_boxes = set(), set()
            for overlap, ti, j in candidates:
                if overlap < TRACK_IOU:
                    break
                if ti not in used_tracks and j not in used_boxes:
                    active[ti].append(boxes[j])
                    used_tracks.add(ti)
                    used_boxes.add(j)
            tracks.extend(t for ti, t in enumerate(active) if ti not in used_tracks)
            active = [t for ti, t in enumerate(active) if ti in used_tracks]
            active.extend([[d] for j, d in enumerate(boxes) if j not in used_boxes])
        tracks.extend(active)
    assert sum(map(len, tracks)) == sum(d.source in (FACE, NONHUMAN) for d in detections)
    return tracks


def l2(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Embedding must be finite and nonzero")
    return vector / norm


def _split_same_frame(labels, track_seconds):
    """Original greedy split: two face tracks visible in one second cannot merge."""
    labels = labels.copy()
    next_id = int(labels.max()) + 1
    for cid in sorted(set(labels.tolist())):
        members = [i for i, label in enumerate(labels) if label == cid]
        slots = []
        for i in sorted(members, key=lambda j: -len(track_seconds[j])):
            for slot in slots:
                if all(not (track_seconds[i] & track_seconds[j]) for j in slot):
                    slot.append(i)
                    break
            else:
                slots.append([i])
        for slot in slots[1:]:
            for i in slot:
                labels[i] = next_id
            next_id += 1
    return labels


def cluster_tracks(vectors, track_seconds, source, threshold=None):
    """Average-linkage cosine clustering; return track-index groups and seconds.

    Face vectors are ArcFace means over at most five spaced face crops, L2
    normalized. Non-human vectors are DINOv2 CLS from the highest-score head
    crop expanded by 25%, L2 normalized. Those model calls precede this function.
    Cluster screen seconds are the union of their member tracks' sampled seconds.
    """
    if len(vectors) != len(track_seconds):
        raise ValueError("One vector and seconds set required per track")
    if len(vectors) == 0:
        return []
    x = np.stack([l2(v) for v in vectors])
    cutoff = threshold if threshold is not None else (
        FACE_DISTANCE if source == FACE else NONHUMAN_DISTANCE
    )
    labels = (np.zeros(1, dtype=int) if len(x) == 1 else
              AgglomerativeClustering(n_clusters=None, metric="cosine",
                                      linkage="average", distance_threshold=cutoff)
              .fit_predict(x))
    if source == FACE:
        labels = _split_same_frame(labels, track_seconds)
    groups = defaultdict(list)
    for i, cid in enumerate(labels):
        groups[int(cid)].append(i)
    result = []
    for cid, members in groups.items():
        seconds = set().union(*(track_seconds[i] for i in members))
        result.append({"cluster_id": cid, "source": source, "tracks": members,
                       "seconds": seconds, "screen_seconds": len(seconds),
                       "centroid": l2(x[members].mean(axis=0))})
    return sorted(result, key=lambda c: (-c["screen_seconds"], c["cluster_id"]))


def conflict_rate(clusters, track_labels):
    """Fraction of cluster screen seconds in clusters with >1 reviewed label."""
    total = sum(c["screen_seconds"] for c in clusters)
    conflicted = sum(
        c["screen_seconds"] for c in clusters
        if len({track_labels[i] for i in c["tracks"] if i in track_labels}) > 1
    )
    return conflicted / total if total else 0.0


def largest_acceptable_threshold(candidates, max_conflict=0.05):
    """Candidates are (threshold, conflict_rate) pairs from manually labeled pilots."""
    valid = [t for t, rate in candidates if rate <= max_conflict]
    if not valid:
        raise ValueError("No threshold meets the conflict limit")
    return max(valid)


def select_for_review(clusters):
    """Per line, take largest main clusters to 85% of main seconds; cap at 60/film."""
    selected = []
    for source in (FACE, NONHUMAN):
        main = sorted((c for c in clusters if c["source"] == source
                       and c["screen_seconds"] >= MIN_MAIN_SECONDS),
                      key=lambda c: -c["screen_seconds"])
        target = REVIEW_TARGET * sum(c["screen_seconds"] for c in main)
        covered = 0
        for c in main:
            selected.append(c)
            covered += c["screen_seconds"]
            if covered >= target:
                break
    return sorted(selected, key=lambda c: -c["screen_seconds"])[:MAX_REVIEW]


def _nearest_label(vector, donors, field, threshold, margin):
    eligible = [(1 - float(np.dot(vector, d["centroid"])), d["label"][field])
                for d in donors if d["label"].get(field) not in (None, "", "无法判断")]
    if not eligible:
        return None
    eligible.sort(key=lambda item: item[0])
    distance, label = eligible[0]
    opposing = next((dist for dist, value in eligible if value != label), float("inf"))
    return label if distance <= threshold and distance + margin <= opposing else None


def inherit_labels(clusters, reviewed):
    """Nearest eligible reviewed centroids; race is deliberately never inherited.

    `reviewed` maps cluster_id to labels with `class` = human/nonhuman/excluded,
    optional `gender` and `type`. Clusters and donors are processed within each
    detector line. Excluded reviewed clusters are not donors or recipients.
    """
    result = {cid: dict(label) for cid, label in reviewed.items()}
    for source in (FACE, NONHUMAN):
        line = sorted((c for c in clusters if c["source"] == source),
                      key=lambda c: -c["screen_seconds"])
        k, threshold, margin = INHERIT[source]
        donors = [dict(c, label=reviewed[c["cluster_id"]]) for c in line
                  if c["cluster_id"] in reviewed and
                  reviewed[c["cluster_id"]].get("class") in ("human", "nonhuman")][:k]
        for c in line:
            cid = c["cluster_id"]
            if cid in reviewed:
                continue
            vector = l2(c["centroid"])
            label = {field: _nearest_label(vector, donors, field, threshold, margin)
                     for field in ("class", "gender", "type")}
            label["race"] = None
            result[cid] = label
    return result


def aggregate_seconds(clusters, labels, nonhuman_adjudication=None):
    """Sum classified cluster seconds; manual second adjudication is required.

    `nonhuman_adjudication`: cluster_id -> real_world_existing, fantastical, or
    excluded. The second pass is a human decision, not inferred from raw type.
    Unknown and unassigned labels do not enter category denominators.
    """
    adjudication = nonhuman_adjudication or {}
    totals = defaultdict(float)
    for c in clusters:
        cid, sec = c["cluster_id"], c["screen_seconds"]
        label = labels.get(cid, {})
        category = label.get("class")
        if category == "human":
            totals["human"] += sec
            for field in ("gender", "race"):
                value = label.get(field)
                if value not in (None, "", "无法判断"):
                    totals[f"{field}:{value}"] += sec
        elif category == "nonhuman":
            decision = adjudication.get(cid)
            if decision in ("real_world_existing", "fantastical"):
                totals["nonhuman"] += sec
                totals[decision] += sec
            elif decision == "excluded":
                totals["excluded"] += sec
            else:
                totals["pending_adjudication"] += sec
        elif category != "excluded":
            totals["unassigned"] += sec
    return dict(totals)
