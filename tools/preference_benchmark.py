"""Prepare blinded preference studies and replay three offline ranking policies."""
import argparse
import csv
import json
import math
import platform
import random
import statistics
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from photo_cull.paths import SOURCE_ROOT
from shutil import copyfile

from tools import benchmark
from photo_cull import photo_preferences as pref

SCHEMA = 1
PAIR_FIELDS = ("group", "left", "right", "choice", "reason")
GROUP_FIELDS = ("group", "decision", "accepted", "critical", "reason")
TIMING_FIELDS = ("block", "group", "seconds", "switches", "zooms", "confirmed")
MODES = ("baseline", "mean", "bradley_terry")
C_MIN_MARGIN = .02
REGULARIZATION = .10
PROTECTED = ("grade", "action", "category", "technical_category", "stars", "burst_group_best",
             "burst_group_id", "burst_group_rank", "burst_group_kind")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"{path.name} 的表头与模板不一致")
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name} 第 {line} 行列数错误")
            yield {key: value.strip() for key, value in row.items()}


def validated_sessions(manifest):
    sessions = manifest["sessions"]
    seen_ids, seen_files, digest_splits = set(), set(), {}
    for session in sessions:
        name, split, files = (session[key] for key in ("session", "split", "files"))
        if not isinstance(name, str) or not name or name in seen_ids or split not in ("calibration", "test"):
            raise ValueError("场次需有唯一名称并标为 calibration 或 test")
        if session["profile"] not in ("general", "portrait", "event", "bird", "wildlife"):
            raise ValueError("拍摄类型无效")
        paths = {Path(file).resolve(strict=True) for file in files}
        if len(paths) != len(files) or seen_files & paths:
            raise ValueError("同一照片路径出现在多个场次或重复出现")
        digests = benchmark.dataset_fingerprint(files)
        if not files or digests != session["input_sha256"]:
            raise ValueError(f"输入文件或指纹已变更：{name}")
        for digest in digests.values():
            if digest_splits.setdefault(digest, split) != split:
                raise ValueError("校准和测试场次包含同内容照片")
        seen_ids.add(name)
        seen_files.update(paths)
    if not sessions:
        raise ValueError("清单为空")
    return sessions


def capture(sessions, cache_dir):
    from photo_cull import app

    options = {"blur_sensitivity": "normal", "duplicate_sensitivity": "normal", "detect_closed_eyes": True}
    model_status = app.analyzer.model_status()
    models = {name: benchmark.file_digest(Path(item["path"])) for name, item in model_status.items()
              if Path(item["path"]).is_file()}
    metadata = {"feature_version": app._PREFERENCE_VERSION, "models_sha256": models,
                "analysis_options": options, "strictness": "normal", "python": platform.python_version(),
                "platform": platform.platform(), "wildlife_threads": app.analyzer.wildlife_focus.threads}
    results, execution = {}, []
    for ordinal, session in enumerate(sessions, 1):
        app._ANALYSIS_CACHE_DB = cache_dir / f"{ordinal}.sqlite"
        try:
            cold, rows = benchmark.capture_run(app, session, "normal", options)
            results[session["session"]] = rows
            execution.append({"session": f"s{ordinal:03d}", "input": len(session["files"]),
                              "analyzed": len(rows), "errors": len(cold["errors"])})
        finally:
            if app._analysis_cache_conn:
                app._analysis_cache_conn.close()
            app._analysis_cache_conn = None
    return results, execution, metadata


def assemble(sessions, results, seed, manual_groups=None):
    rng = random.Random(seed)
    private, pairs, groups, source_files = [], [], [], {}
    used_manual = set()
    if manual_groups is not None and not isinstance(manual_groups, dict):
        raise ValueError("人工分组需为场次名到照片组的 JSON 对象")
    for ordinal, session in enumerate(sessions, 1):
        name, profile, split = (session[key] for key in ("session", "profile", "split"))
        rows = results[name]
        by_file = {row["file"]: row for row in rows}
        detected = list(pref._groups(rows).values())
        definitions = manual_groups.get(name) if manual_groups is not None else None
        if definitions is not None and (not isinstance(definitions, list) or not definitions):
            raise ValueError(f"人工场次需包含至少一个照片组：{name}")
        if definitions is None:
            frames = [[row["file"] for row in group] for group in detected]
            source = "detected"
        else:
            frames, source = definitions, "manual"
            used_manual.add(name)
        seen = set()
        entries = []
        for members in frames:
            if (not isinstance(members, list) or len(members) < 2 or len(set(members)) != len(members)
                    or not set(members).issubset(session["files"]) or seen.intersection(members)):
                raise ValueError(f"盲标组含重复或场次外文件：{name}")
            seen.update(members)
            entries.append(list(members))
        rng.shuffle(entries)
        for members in entries:
            group_id = f"g{len(private) + 1:05d}"
            rng.shuffle(members)
            ids = [f"p{index:02d}" for index in range(1, len(members) + 1)]
            row_map = dict(zip(ids, (by_file.get(file) for file in members)))
            source_files[group_id] = dict(zip(ids, members))
            groups.append({"group": group_id})
            item = {"id": group_id, "session": f"s{ordinal:03d}", "split": split, "profile": profile,
                    "kind": session.get("kind", "field"), "group_source": source, "rows": {}}
            tech = next((group for group in detected if {row["file"] for row in group} == set(members)), [])
            item["exact_burst"] = bool(tech)
            for photo, row in row_map.items():
                item["rows"][photo] = None if row is None else {
                    **{key: row.get(key) for key in (*PROTECTED, "face_count", "person_count", "animal_count")},
                    "file": f"{group_id}/{photo}", "subject_focus": {
                        key: (row.get("subject_focus") or {}).get(key)
                        for key in ("source", "status", "evidence", "detail_ratio")
                    },
                    "ai_detail": {key: (row.get("ai_detail") or {}).get(key)
                                  for key in (*pref.FEATURES, "weights_used")},
                }
            if split == "calibration" and item["exact_burst"]:
                choices = list(combinations(ids, 2))
                rng.shuffle(choices)
                for left, right in choices[:6]:
                    if rng.getrandbits(1):
                        left, right = right, left
                    pairs.append({"group": group_id, "left": left, "right": right})
            private.append(item)
    if manual_groups is not None and set(manual_groups) != used_manual:
        raise ValueError("人工分组包含清单以外的场次")
    return private, groups, pairs, source_files


def prepare(manifest_path, output, seed, manual_path=None):
    import cv2
    from photo_cull.photo_previews import _read_image

    if output.exists():
        raise FileExistsError(output)
    sessions = validated_sessions(read_json(manifest_path))
    manual = read_json(manual_path) if manual_path is not None else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".preference-study-", dir=output.parent) as directory:
        root = Path(directory)
        results, execution, metadata = capture(sessions, root)
        rows, groups, pairs, files = assemble(sessions, results, seed, manual)
        study = root / "study"
        blind = study / "blind"
        (blind / "photos").mkdir(parents=True)
        preview_failures = []
        fingerprints = {file: digest for session in sessions for file, digest in session["input_sha256"].items()}
        for group, photos in files.items():
            folder = blind / "photos" / group
            folder.mkdir()
            for photo, file in photos.items():
                image = _read_image(file)
                if image is None:
                    preview_failures.append(f"{group}/{photo}")
                    continue
                height, width = image.shape[:2]
                if max(height, width) > 1600:
                    scale = 1600 / max(height, width)
                    image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                                       interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 91])
                if not ok:
                    preview_failures.append(f"{group}/{photo}")
                    continue
                (folder / f"{photo}.jpg").write_bytes(encoded.tobytes())
        write_csv(blind / "groups.csv", GROUP_FIELDS, groups)
        write_csv(blind / "pairs.csv", PAIR_FIELDS, pairs)
        (blind / "说明.md").write_text(
            "# 盲标\n\n按组查看 photos 里的匿名 JPEG。组表 decision 填 judged、tie 或 skip。"
            "judged 和 tie 的 accepted 填可接受的首选，多个编号用空格分隔，critical 可填关键帧。"
            "成对表 choice 填 left、right、tie 或 skip。没有判定可留空。缺图可填 skip。\n",
            encoding="utf-8")
        study_data = {"schema": SCHEMA, "seed": seed, **metadata,
                      "manifest_sha256": benchmark.file_digest(manifest_path),
                      "groups": rows, "execution": execution, "preview_failures": preview_failures,
                      "source_digests": {group: {photo: fingerprints[file] for photo, file in photos.items()}
                                         for group, photos in files.items()},
                      "source_sha256": {name: benchmark.file_digest(SOURCE_ROOT / name)
                                         for name in ("tools/preference_benchmark.py", "photo_cull/photo_preferences.py", "tools/benchmark.py")}}
        validated_sessions({"sessions": sessions})
        write_json(study / "study.json", study_data)
        copyfile(blind / "pairs.csv", study / "pair-template.csv")
        study.rename(output)


def read_group_labels(path, groups, unavailable=()):
    labels, seen = {}, set()
    for row in read_csv(path, GROUP_FIELDS):
        group = row["group"]
        if group in seen or group not in groups:
            raise ValueError(f"重复或未知盲标组：{group}")
        seen.add(group)
        decision = row["decision"]
        accepted, critical = (set(row[key].split()) for key in ("accepted", "critical"))
        photos = set(groups[group]["rows"]) - {photo for photo in groups[group]["rows"]
                                               if f"{group}/{photo}" in unavailable}
        if (decision not in ("", "judged", "tie", "skip") or not accepted.union(critical) <= photos
                or ((decision in ("judged", "tie")) != bool(accepted))
                or (decision == "tie" and len(accepted) < 2) or (critical and not accepted)):
            raise ValueError(f"盲标选项或照片编号无效：{group}")
        if accepted:
            labels[group] = (accepted, critical)
    return labels


def read_pairs(path, template, groups, unavailable=()):
    allowed = {(row["group"], row["left"], row["right"]) for row in read_csv(template, PAIR_FIELDS)}
    seen, choices = set(), defaultdict(list)
    for row in read_csv(path, PAIR_FIELDS):
        group, left, right, value = (row[key] for key in ("group", "left", "right", "choice"))
        identity = group, left, right
        if (identity not in allowed or identity in seen or group not in groups
                or groups[group]["split"] != "calibration" or value not in ("", "left", "right", "tie", "skip")
                or (value in ("left", "right", "tie") and
                    any(f"{group}/{photo}" in unavailable for photo in (left, right)))):
            raise ValueError(f"校准配对未列在固定模板中、重复或取值无效：{group}/{left}/{right}")
        seen.add(identity)
        if value:
            choices[group].append((left, right, value))
    return choices


def annotation_agreement(study_dir, output, first_groups, second_groups, first_pairs, second_pairs):
    if output.exists():
        raise FileExistsError(output)
    source = study_dir / "study.json"
    study = read_json(source)
    groups = {row["id"]: row for row in study["groups"]}
    unavailable = set(study.get("preview_failures", ()))
    sets = [read_group_labels(path, groups, unavailable) for path in (first_groups, second_groups)]
    comparisons = [{(group, left, right): choice for group, samples in read_pairs(
        path, study_dir / "pair-template.csv", groups, unavailable).items()
        for left, right, choice in samples} for path in (first_pairs, second_pairs)]
    left, right = comparisons
    assigned = sum(1 for _ in read_csv(study_dir / "pair-template.csv", PAIR_FIELDS))
    labels = ("left", "right", "tie")
    matrix = {a: {b: 0 for b in labels} for a in labels}
    for key in left.keys() & right.keys():
        if left[key] in labels and right[key] in labels:
            matrix[left[key]][right[key]] += 1
    count = sum(sum(row.values()) for row in matrix.values())
    observed = sum(matrix[label][label] for label in labels) / count if count else None
    expected = (sum(sum(matrix[a].values()) * sum(matrix[b][a] for b in labels)
                    for a in labels) / count**2 if count else None)
    kappa = (observed - expected) / (1 - expected) if expected is not None and expected < 1 else None
    shared_groups = sorted(sets[0].keys() & sets[1].keys())
    jaccard = []
    conflicts = []
    for group in shared_groups:
        (a, ka), (b, kb) = (annotator[group] for annotator in sets)
        jaccard.append(len(a & b) / len(a | b))
        if ka != kb:
            conflicts.append({"group": group, "first": sorted(ka), "second": sorted(kb)})
    skips = [sum(choice == "skip" for choice in responses.values()) for responses in comparisons]
    report = {"study_sha256": benchmark.file_digest(source),
              "label_sha256": [benchmark.file_digest(path)
                               for path in (first_groups, second_groups, first_pairs, second_pairs)],
              "assigned_pairs": assigned, "paired_answers": count,
              "first_skips": skips[0], "second_skips": skips[1],
              "first_skip_rate": skips[0] / assigned if assigned else None,
              "second_skip_rate": skips[1] / assigned if assigned else None,
              "first_missing": assigned - len(left), "second_missing": assigned - len(right),
              "matrix": matrix, "raw_agreement": observed, "cohen_kappa": kappa,
              "shared_groups": len(shared_groups),
              "mean_accepted_jaccard": statistics.mean(jaccard) if jaccard else None,
              "critical_conflicts": conflicts}
    write_json(output, report)


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1 + exp)


def dot(a, b):
    return pref.shared_dot(a, b)


def fit_ranker(groups, regularization=REGULARIZATION):
    """Group-balanced logistic loss with L2; deterministic gradient descent."""
    weights = [0.] * len(pref.FEATURES)
    if not groups:
        return weights
    examples = [(values, target, 1 / (len(groups) * len(pairs)))
                for pairs in groups for values, target in pairs]
    for _ in range(1500):
        gradient = [regularization * weight for weight in weights]
        for values, target, weight in examples:
            error = (sigmoid(dot(weights, values)) - target) * weight
            for index, value in enumerate(values):
                if value is not None:
                    gradient[index] += error * value
        weights = [weight - step for weight, step in zip(weights, gradient)]
        if max(map(abs, gradient)) < 1e-8:
            break
    return weights


def training(groups, choices, unavailable):
    means, training_pairs = defaultdict(list), defaultdict(list)
    for group_id, labels in choices.items():
        group = groups[group_id]
        rows = group["rows"]
        pairs = []
        for left, right, choice in labels:
            if (choice == "skip" or not rows[left] or not rows[right]
                    or any(f"{group_id}/{photo}" in unavailable for photo in (left, right))
                    or not pref.comparable(rows[left], rows[right])):
                continue
            delta = pref._delta(pref._features(rows[left]), pref._features(rows[right]))
            target = {"left": 1., "right": 0., "tie": .5}[choice]
            pairs.append((delta, target))
        if not pairs:
            continue
        profile = group["profile"]
        training_pairs[profile].append(pairs)
        signal = pref.summarize_signals([
            [None if value is None else value * (2 * target - 1) for value in delta]
            for delta, target in pairs])
        if signal is not None:
            means[profile].append(signal)
    return means, training_pairs


def predict(group, signals, pairs, weights, unavailable=()):
    rows = group["rows"]
    baseline = next((photo for photo, row in rows.items() if group["exact_burst"] and row
                     and row["burst_group_best"]), None)
    baseline_reason = "technical_first" if baseline else "no_exact_burst"
    if baseline in unavailable:
        baseline, baseline_reason = None, "baseline_preview_unavailable"
    rankings = {"baseline": {"choice": baseline, "reason": baseline_reason}}
    candidates = {}
    means = pref.mean_weights(signals)
    for photo, row in rows.items():
        if photo in unavailable:
            candidates[photo] = {"eligible": False, "reason": "preview_unavailable"}
        elif row is None:
            candidates[photo] = {"eligible": False, "reason": "analysis_failed"}
        elif photo == baseline:
            candidates[photo] = {"eligible": pref._eligible(row), "reason": "technical_first"}
        elif baseline is None or not pref.comparable(row, rows[baseline]):
            candidates[photo] = {"eligible": False, "reason": "incomparable"}
        else:
            delta = pref._delta(pref._features(row), pref._features(rows[baseline]))
            margin, agreement, votes = pref.mean_evidence(signals, means, delta)
            candidates[photo] = {"eligible": True, "mean_margin": margin, "mean_agreement": agreement,
                                 "mean_votes": votes, "missing_features": pref.missing_features(delta),
                                 "bt_margin": sigmoid(dot(weights, delta)) - .5}
    comparable = [photo for photo in candidates if photo != baseline and candidates[photo]["eligible"]]
    directional_count = sum(any(target != .5 and any(delta) for delta, target in group_pairs)
                            for group_pairs in pairs)
    for mode, count in (("mean", len(signals)), ("bradley_terry", directional_count)):
        choice, reason = baseline, "below_margin"
        if baseline is None:
            reason = baseline_reason
        elif not comparable:
            reason = "no_comparable_candidate"
        elif count < pref.MIN_GROUPS:
            reason = "insufficient_calibration_groups"
        else:
            if mode == "mean":
                candidates_above = [photo for photo in comparable
                                    if candidates[photo]["mean_margin"] >= pref.MIN_MARGIN
                                    and candidates[photo]["mean_votes"] >= pref.MIN_GROUPS
                                    and 3 * candidates[photo]["mean_agreement"] >= 2 * candidates[photo]["mean_votes"]]
                score = "mean_margin"
            else:
                score = "bt_margin"
                candidates_above = [photo for photo in comparable if candidates[photo][score] >= C_MIN_MARGIN]
            if candidates_above:
                choice = max(candidates_above, key=lambda photo: (candidates[photo][score],
                             -rows[photo]["burst_group_rank"], photo))
                reason = "recommended"
        rankings[mode] = {"choice": choice, "reason": reason}
    return rankings, candidates


def interval_by_session(pairs, statistic=statistics.mean, seed=726, resamples=2000):
    grouped = defaultdict(list)
    for session, value in pairs:
        grouped[session].append(value)
    if len(grouped) < 3:
        return None
    blocks = list(grouped.values())
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        groups = rng.choices(blocks, k=len(blocks))
        draws.append(statistic([value for group in groups for value in group]))
    ordered = sorted(draws)
    return [ordered[int(.025 * (resamples - 1))], ordered[int(.975 * (resamples - 1))]]


def summarize(records, labels):
    judged = [row for row in records if row["group"] in labels]
    out = {}
    for mode in MODES:
        changes = hits = changed_hits = regressions = critical_losses = 0
        critical_groups = critical_hits = both_missed = 0
        deltas = []
        for row in judged:
            accepted, critical = labels[row["group"]]
            baseline = row["ranking"]["baseline"]["choice"]
            choice = row["ranking"][mode]["choice"]
            hit, base_hit = choice in accepted, baseline in accepted
            changed = row["ranking"][mode]["reason"] == "recommended"
            hits += hit
            changes += changed
            changed_hits += changed and hit
            regressions += base_hit and not hit
            critical_losses += baseline in critical and choice not in critical
            critical_groups += bool(critical)
            critical_hits += choice in critical
            both_missed += bool(critical) and baseline not in critical and choice not in critical
            deltas.append((row["session"], int(hit) - int(base_hit)))
        out[mode] = {"groups": len(records), "judged": len(judged), "hits": hits,
                     "recommendations": sum(row["ranking"][mode]["reason"] == "recommended" for row in records),
                     "judged_recommendations": changes, "recommendation_hits": changed_hits,
                     "regressions": regressions, "critical_losses": critical_losses,
                     "critical_groups": critical_groups, "critical_hits": critical_hits, "critical_both_missed": both_missed,
                     "delta_interval": interval_by_session(deltas) if mode != "baseline" else None}
    return out


def score(study_dir, output, group_labels=None, pair_labels=None):
    if output.exists():
        raise FileExistsError(output)
    source = study_dir / "study.json"
    study = read_json(source)
    if study.get("schema") != SCHEMA:
        raise ValueError("盲测清单版本不匹配")
    groups = {row["id"]: row for row in study["groups"]}
    if len(groups) != len(study["groups"]):
        raise ValueError("固定盲测包含重复组")
    unavailable = set(study.get("preview_failures", ()))
    group_path = group_labels or study_dir / "blind" / "groups.csv"
    pair_path = pair_labels or study_dir / "blind" / "pairs.csv"
    labels = read_group_labels(group_path, groups, unavailable)
    choices = read_pairs(pair_path, study_dir / "pair-template.csv", groups, unavailable)
    signals, pairs = training(groups, choices, unavailable)
    signals = defaultdict(list, {profile: vectors[-pref.MAX_GROUPS:] for profile, vectors in signals.items()})
    weights = {profile: fit_ranker(rows) for profile, rows in pairs.items()}
    records = []
    for group_id, group in groups.items():
        if group["split"] != "test":
            continue
        profile = group["profile"]
        missing = {photo for photo in group["rows"] if f"{group_id}/{photo}" in unavailable}
        ranking, candidates = predict(group, signals[profile], pairs[profile],
                                      weights.get(profile, [0.] * len(pref.FEATURES)), missing)
        records.append({"group": group_id, "session": group["session"], "profile": profile,
                        "kind": group["kind"], "group_source": group["group_source"],
                        "ranking": ranking, "candidates": candidates, "exact_burst": group["exact_burst"],
                        "group_size": len(group["rows"]),
                        "has_comparable_candidate": any(item["eligible"] and photo != ranking["baseline"]["choice"]
                                                        for photo, item in candidates.items())})
    breakdown = {}
    for key in ("profile", "session", "kind", "group_source"):
        breakdown[key] = {value: summarize([row for row in records if row[key] == value], labels)
                          for value in sorted({row[key] for row in records})}
    result = {"study_sha256": benchmark.file_digest(source), "pair_labels_sha256": benchmark.file_digest(pair_path),
              "group_labels_sha256": benchmark.file_digest(group_path), "feature_version": study["feature_version"],
              "regularization": REGULARIZATION, "bt_min_margin": C_MIN_MARGIN,
              "source_sha256": {name: benchmark.file_digest(SOURCE_ROOT / name)
                                 for name in ("tools/preference_benchmark.py", "photo_cull/photo_preferences.py")},
              "training_groups": {profile: {"mean": len(signals[profile]), "bradley_terry": len(pairs[profile])}
                                  for profile in sorted(set(signals) | set(pairs))},
              "weights": weights, "metrics": summarize(records, labels), "breakdown": breakdown,
              "calibration_sessions": sorted({group["session"] for group in groups.values()
                                               if group["split"] == "calibration"}),
              "execution": study.get("execution", []), "preview_failures": len(unavailable),
              "records": records}
    write_json(output, result)
    return result


def trial(study_dir, scores_path, output, candidate, seed):
    study_path = study_dir / "study.json"
    scored = read_json(scores_path)
    if scored["study_sha256"] != benchmark.file_digest(study_path):
        raise ValueError("回放结果与固定盲测不匹配")
    if output.exists():
        raise FileExistsError(output)
    buckets = defaultdict(list)
    unavailable = Counter()
    for entry in scored["records"]:
        baseline = entry["ranking"]["baseline"]
        if baseline["choice"] is None:
            unavailable[baseline["reason"]] += 1
            continue
        changed = entry["ranking"][candidate]["reason"] == "recommended"
        buckets[(entry["session"], entry["profile"], changed)].append(entry)
    rng = random.Random(seed)
    plan = []
    for (_, _, changed), entries in buckets.items():
        rng.shuffle(entries)
        entries.sort(key=lambda row: row.get("group_size", 0))
        modes = ["baseline", candidate]
        rng.shuffle(modes)
        for left, right in zip(entries[::2], entries[1::2]):
            block = f"b{len(plan) // 2 + 1:04d}"
            for entry, mode in zip((left, right), modes):
                plan.append({"block": block, "group": entry["group"], "session": entry["session"],
                             "profile": entry["profile"], "mode": mode, "recommendation_group": changed,
                             "first": entry["ranking"][mode]["choice"]})
            modes.reverse()
    output.mkdir(parents=True)
    write_json(output / "allocation.json", {"study_sha256": scored["study_sha256"],
               "scores_sha256": benchmark.file_digest(scores_path), "candidate": candidate, "seed": seed,
               "eligible": sum(map(len, buckets.values())), "unavailable": sum(unavailable.values()),
               "unavailable_reasons": dict(unavailable),
               "recommendation_groups": sum(len(entries) for (_, _, changed), entries in buckets.items() if changed),
               "plan": plan})
    write_csv(output / "review-order.csv", ("block", "group", "first"),
              [{key: row[key] for key in ("block", "group", "first")} for row in plan])
    write_csv(output / "timing.csv", TIMING_FIELDS,
              [{key: row[key] for key in ("block", "group")} for row in plan])


def timing(allocation_path, measurements_path, output):
    if output.exists():
        raise FileExistsError(output)
    allocation = read_json(allocation_path)
    candidate = allocation["candidate"]
    plan = {(row["block"], row["group"]): row for row in allocation["plan"]}
    measurements, seen = defaultdict(dict), set()
    participation = Counter()
    for row in read_csv(measurements_path, TIMING_FIELDS):
        key = row["block"], row["group"]
        if key not in plan or key in seen:
            raise ValueError("计时记录含未知或重复试验组")
        seen.add(key)
        if row["confirmed"] in ("", "skip"):
            participation["skipped" if row["confirmed"] == "skip" else "blank"] += 1
            continue
        if row["confirmed"] != "yes":
            raise ValueError("confirmed 必须填 yes、skip 或留空")
        seconds, switches, zooms = float(row["seconds"]), int(row["switches"]), int(row["zooms"])
        if not math.isfinite(seconds) or seconds <= 0 or min(switches, zooms) < 0:
            raise ValueError("复核秒数和操作次数无效")
        entry = plan[key]
        measurements[key[0]][entry["mode"]] = (seconds, switches, zooms, entry["session"])
    blocks = {key: block for key, block in measurements.items() if set(block) == {"baseline", candidate}}
    recommendation_blocks = {row["block"] for row in plan.values() if row.get("recommendation_group", True)}

    def summarize_blocks(blocks):
        blocks = list(blocks)
        medians = {mode: dict(zip(("seconds", "switches", "zooms"),
                                    (statistics.median(row[mode][index] for row in blocks) for index in range(3))))
                   for mode in ("baseline", candidate)} if blocks else {}

        def median_reduction(times):
            return 1 - statistics.median(test for _, test in times) / statistics.median(base for base, _ in times)

        times = [(row["baseline"][3], (row["baseline"][0], row[candidate][0])) for row in blocks]
        operations = [(row["baseline"][3], sum(row[candidate][1:3]) - sum(row["baseline"][1:3])) for row in blocks]
        return {"complete_blocks": len(blocks), "medians": medians,
                "median_time_reduction": median_reduction([value for _, value in times]) if blocks else None,
                "mean_operation_delta": statistics.mean(value for _, value in operations) if blocks else None,
                "operation_delta_interval": interval_by_session(operations),
                "median_time_reduction_interval": interval_by_session(times, median_reduction)}

    result = {"study_sha256": allocation["study_sha256"], "scores_sha256": allocation["scores_sha256"],
              "allocation_sha256": benchmark.file_digest(allocation_path),
              "timing_sha256": benchmark.file_digest(measurements_path), "candidate": candidate,
              "eligible": allocation["eligible"], "assigned_groups": len(plan),
              "unavailable_groups": allocation.get("unavailable", 0),
              "unavailable_reasons": allocation.get("unavailable_reasons", {}),
              "unassigned_groups": allocation["eligible"] - len(plan),
              "skipped_groups": participation["skipped"],
              "unrecorded_groups": len(plan) - len(seen) + participation["blank"],
              **summarize_blocks(blocks.values()),
              "recommendation_stratum": {
                  "eligible": allocation.get("recommendation_groups", 2 * len(recommendation_blocks)),
                  "assigned_groups": 2 * len(recommendation_blocks),
                  **summarize_blocks(row for block, row in blocks.items() if block in recommendation_blocks)}}
    write_json(output, result)


def fmt_fraction(numerator, denominator):
    return f"{numerator}/{denominator} ({numerator/denominator:.1%})" if denominator else "N/A"


def report(scores, output, timing_path=None):
    data = read_json(scores)
    if output.exists():
        raise FileExistsError(output)
    rows = ["# 个性化离线盲测", "", "全部有盲标的组纳入 Top-1，弃权使用原推荐。"
            "覆盖率以所有测试组为分母。无完全匹配连拍的组计入召回缺口。", ""]
    records = data["records"]
    rows.extend([f"校准场次 {len(data['calibration_sessions'])}，测试含连拍场次 {len({row['session'] for row in records})}，"
                 f"审核组 {len(records)}，预览失败 {data['preview_failures']}。", "",
                 f"检测结果与盲标组成员完全相同 {sum(row['exact_burst'] for row in records)} 组，"
                 f"包含技术可比备选 {sum(row['has_comparable_candidate'] for row in records)} 组。",
                 ""])
    if data["execution"]:
        rows.append(f"分析输入 {sum(row['input'] for row in data['execution'])} 张，"
                    f"成功 {sum(row['analyzed'] for row in data['execution'])} 张。")
        rows.append("")
    scopes = [("全部组", data["metrics"])]
    for dimension, values in data["breakdown"].items():
        scopes.extend((f"{dimension} · {value}", group) for value, group in values.items())
    for title, metrics in scopes:
        rows.extend([f"## {title}", "", "| 策略 | 首选命中 | 覆盖 | 推荐命中 | 可接受首选退化 | 关键帧退化 | 关键帧首看 | 两策略都漏 | 首选差 95% 区间 |",
                     "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for mode, m in metrics.items():
            bounds = m["delta_interval"]
            interval = "N/A" if bounds is None else f"{bounds[0]:+.1%} 至 {bounds[1]:+.1%}"
            rows.append(f"| {mode} | {fmt_fraction(m['hits'], m['judged'])} | "
                        f"{fmt_fraction(m['recommendations'], m['groups'])} | "
                        f"{fmt_fraction(m['recommendation_hits'], m['judged_recommendations'])} | "
                        f"{m['regressions'] if m['judged'] else 'N/A'} | "
                        f"{m['critical_losses'] if m.get('critical_groups') else 'N/A'} | "
                        f"{fmt_fraction(m.get('critical_hits', 0), m.get('critical_groups', 0))} | "
                        f"{m.get('critical_both_missed', 0) if m.get('critical_groups') else 'N/A'} | {interval} |")
        rows.append("")
    if timing_path:
        t = read_json(timing_path)
        if t["scores_sha256"] != benchmark.file_digest(scores):
            raise ValueError("计时结果和离线评分文件不匹配")
        reduction = t["median_time_reduction"]
        bounds = t["median_time_reduction_interval"]
        rows.extend(["## 复核计时", "", f"完整比较块 {t['complete_blocks']}，分配 {t['assigned_groups']} 组。"
                     f"跳过 {t.get('skipped_groups', 0)}，未记录 {t.get('unrecorded_groups', 0)}，"
                     f"没有配对分配 {t.get('unassigned_groups', 0)}，"
                     f"缺少可用技术首选 {t.get('unavailable_groups', 0)}。"])
        if stratum := t.get("recommendation_stratum"):
            ops = stratum["mean_operation_delta"]
            effect = f"{ops:+.2f} 次" if ops is not None else "N/A"
            time_change = stratum["median_time_reduction"]
            time_effect = f"{time_change:+.1%}" if time_change is not None else "N/A"
            rows.append(f"会改变首看的推荐组有 {stratum['complete_blocks']} 个完整比较块，"
                        f"每组平均操作差 {effect}，用时中位数降幅 {time_effect}。")
        if reduction is None:
            rows.extend(["", "计时样本不足。", ""])
        else:
            interval = "N/A" if bounds is None else f"{bounds[0]:+.1%} 至 {bounds[1]:+.1%}"
            ops = t.get("mean_operation_delta")
            if ops is not None:
                interval_ops = t.get("operation_delta_interval")
                limits = "N/A" if interval_ops is None else f"{interval_ops[0]:+.2f} 至 {interval_ops[1]:+.2f}"
                rows.extend(["", f"主指标为主动翻片与放大次数之和。每组平均差 {ops:+.2f} 次，95% 区间 {limits}。"])
            rows.extend(["", f"用时中位数降幅 **{reduction:.1%}**，95% 场次重抽样区间 {interval}。", "",
                         "| 策略 | 秒数中位数 | 切换次数中位数 | 放大次数中位数 |", "| --- | --- | --- | --- |"])
            for mode, m in t["medians"].items():
                rows.append(f"| {mode} | {m['seconds']:g} | {m['switches']:g} | {m['zooms']:g} |")
            rows.append("")
    rows.extend(["以场次为重抽样单位。少于 3 个有标签的场次时，区间显示 N/A。", "",
                 "真实范围扩张需要人工标签、计时和关键帧门槛全部验收。"])
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prepare_cli = commands.add_parser("prepare")
    prepare_cli.add_argument("manifest", type=Path)
    prepare_cli.add_argument("output", type=Path)
    prepare_cli.add_argument("--seed", type=int, default=726)
    prepare_cli.add_argument("--manual-groups", type=Path)
    score_cli = commands.add_parser("score")
    score_cli.add_argument("study", type=Path)
    score_cli.add_argument("output", type=Path)
    score_cli.add_argument("--group-labels", type=Path)
    score_cli.add_argument("--pair-labels", type=Path)
    trial_cli = commands.add_parser("trial")
    trial_cli.add_argument("study", type=Path)
    trial_cli.add_argument("scores", type=Path)
    trial_cli.add_argument("output", type=Path)
    trial_cli.add_argument("--candidate", choices=MODES[1:], default="bradley_terry")
    trial_cli.add_argument("--seed", type=int, default=726)
    timing_cli = commands.add_parser("timing")
    timing_cli.add_argument("allocation", type=Path)
    timing_cli.add_argument("measurements", type=Path)
    timing_cli.add_argument("output", type=Path)
    agreement_cli = commands.add_parser("agreement")
    for argument in ("study", "output", "first_groups", "second_groups", "first_pairs", "second_pairs"):
        agreement_cli.add_argument(argument, type=Path)
    report_cli = commands.add_parser("report")
    report_cli.add_argument("scores", type=Path)
    report_cli.add_argument("output", type=Path)
    report_cli.add_argument("--timing", type=Path)
    args = cli.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.manifest, args.output, args.seed, args.manual_groups)
        elif args.command == "score":
            score(args.study, args.output, args.group_labels, args.pair_labels)
        elif args.command == "trial":
            trial(args.study, args.scores, args.output, args.candidate, args.seed)
        elif args.command == "timing":
            timing(args.allocation, args.measurements, args.output)
        elif args.command == "agreement":
            annotation_agreement(args.study, args.output, args.first_groups, args.second_groups,
                                 args.first_pairs, args.second_pairs)
        else:
            report(args.scores, args.output, args.timing)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
