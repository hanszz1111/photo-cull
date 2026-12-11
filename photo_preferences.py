"""Keep local review choices and learn a conservative, per-profile burst preference."""
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from time import time
from uuid import uuid4

MIN_GROUPS = 5
MAX_GROUPS = 200
MIN_MARGIN = 0.015
FEATURE_VERSION = "pair-v3"
FEATURE_NOISE_FLOOR = 0.03
FEATURE_NORMALIZATION_FLOOR = 0.15
FEATURE_WEIGHTS = {"nima_score": None, "composition_score_sub": "composition",
                   "brightness_score": "brightness", "color_score": "color", "contrast_score": "contrast"}
FEATURES = tuple(FEATURE_WEIGHTS)


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def photo_key(row):
    return _digest([row["file"], row.get("size"), row.get("phash")])


def group_key(rows):
    return _digest(sorted(photo_key(row) for row in rows))


def _eligible(row):
    category = row.get("technical_category") or row.get("category")
    focus = row.get("subject_focus") or {}
    return (row.get("grade") in ("A", "B", "C") and category == "selected"
            and focus.get("status") in ("sharp", "unknown"))


def comparable(a, b):
    if not (_eligible(a) and _eligible(b)):
        return False
    if (a.get("ai_detail") or {}).get("scoring_version") != (b.get("ai_detail") or {}).get("scoring_version"):
        return False
    left, right = (row["subject_focus"] for row in (a, b))
    if (left.get("source"), left.get("status"), left.get("evidence")) != (
        right.get("source"), right.get("status"), right.get("evidence")
    ):
        return False
    if left["status"] == "unknown":
        return not any(row.get("face_count") or row.get("person_count") or row.get("animal_count")
                       or (row["subject_focus"].get("source") not in (None, "none")) for row in (a, b))
    ratios = left.get("detail_ratio"), right.get("detail_ratio")
    if not all(type(value) in (int, float) and math.isfinite(value) for value in ratios):
        return False
    return abs(ratios[0] - ratios[1]) <= (0.1 if left.get("evidence") == "eye" else 0.2)


def _features(row):
    detail = row.get("ai_detail") or {}
    weights = detail.get("weights_used") or {}
    values = []
    for key, dimension in FEATURE_WEIGHTS.items():
        value = detail.get(key)
        maximum = 100 if dimension is None else weights.get(dimension)
        values.append(max(0., min(1., value / maximum))
                      if type(value) in (int, float) and math.isfinite(value)
                      and type(maximum) in (int, float) and math.isfinite(maximum) and maximum > 0 else None)
    return values


def _delta(a, b):
    return [None if left is None or right is None else left - right for left, right in zip(a, b)]


def missing_features(values):
    return [name for name, value in zip(FEATURES, values) if value is None]


def shared_dot(weights, values):
    available = [(weight, value) for weight, value in zip(weights, values)
                 if weight is not None and value is not None]
    return sum(weight * value for weight, value in available)


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("burst_group_kind") == "burst" and row.get("burst_group_id"):
            groups[row["burst_group_id"]].append(row)
    return groups


@contextmanager
def _database(directory, *, preview=False):
    path = Path(directory) / "review_preferences.sqlite3"
    if not preview:
        path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(":memory:" if preview else path)) as conn, conn:
        if preview and path.is_file():
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as saved:
                saved.backup(conn)
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS settings (enabled INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS choices (
                profile TEXT NOT NULL, photo TEXT NOT NULL, action TEXT NOT NULL,
                PRIMARY KEY(profile, photo));
            CREATE TABLE IF NOT EXISTS favorites (
                profile TEXT NOT NULL, burst TEXT NOT NULL, photo TEXT NOT NULL,
                PRIMARY KEY(profile, burst));
            CREATE TABLE IF NOT EXISTS samples (
                profile TEXT NOT NULL, burst TEXT NOT NULL,
                signal TEXT NOT NULL, updated REAL NOT NULL,
                PRIMARY KEY(profile, burst));
            CREATE TABLE IF NOT EXISTS training_samples (
                profile TEXT NOT NULL, burst TEXT NOT NULL, version TEXT NOT NULL,
                members TEXT NOT NULL, signal TEXT NOT NULL, updated REAL NOT NULL,
                PRIMARY KEY(profile, burst));
            CREATE TABLE IF NOT EXISTS pair_choices (
                profile TEXT NOT NULL, burst TEXT NOT NULL, version TEXT NOT NULL,
                first TEXT NOT NULL, second TEXT NOT NULL, result TEXT NOT NULL,
                revision TEXT NOT NULL,
                PRIMARY KEY(profile, burst, version, first, second));
            CREATE TABLE IF NOT EXISTS blind_feedback (
                profile TEXT NOT NULL, burst TEXT NOT NULL, version TEXT NOT NULL,
                shown_a TEXT NOT NULL, shown_b TEXT NOT NULL, result TEXT NOT NULL,
                revision TEXT PRIMARY KEY, recorded_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS training_by_profile
                ON training_samples(profile, version, updated DESC);
        """)
        yield conn


def _enabled(conn):
    row = conn.execute("SELECT enabled FROM settings LIMIT 1").fetchone()
    return bool(row[0]) if row else True


def _status(conn, version):
    return {
        "enabled": _enabled(conn), "minimum_groups": MIN_GROUPS,
        "decisions": conn.execute("SELECT count(*) FROM choices").fetchone()[0],
        "favorites": conn.execute("SELECT count(*) FROM favorites").fetchone()[0],
        "blind_feedback": conn.execute("SELECT count(*) FROM blind_feedback").fetchone()[0],
        "pairs": conn.execute("SELECT count(*) FROM pair_choices WHERE version=?", (version,)).fetchone()[0],
        "groups": dict(conn.execute(
            "SELECT profile, count(*) FROM training_samples WHERE version=? GROUP BY profile", (version,))),
    }


def settings(directory, *, enabled=None, reset=False, version=FEATURE_VERSION):
    with _database(directory) as conn:
        if enabled is not None or reset:
            conn.execute("BEGIN IMMEDIATE")
        if enabled is not None:
            conn.execute("DELETE FROM settings")
            conn.execute("INSERT INTO settings VALUES (?)", (enabled,))
        if reset:
            for table in ("choices", "favorites", "samples", "training_samples", "pair_choices", "blind_feedback"):
                conn.execute(f"DELETE FROM {table}")
        return _status(conn, version)


def record_choice(directory, profile, row, members, kind, value, *, version=FEATURE_VERSION,
                  source_version=FEATURE_VERSION):
    """Write the latest choice. Null reverses an earlier choice, including its training signal."""
    with _database(directory) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if not _enabled(conn):
            return _status(conn, version)
        photo = photo_key(row)
        burst = group_key(members) if members else None
        if kind == "decision":
            if value is None:
                conn.execute("DELETE FROM choices WHERE profile=? AND photo=?", (profile, photo))
            else:
                conn.execute("INSERT OR REPLACE INTO choices VALUES (?,?,?)", (profile, photo, value))
        elif value is not None:
            conn.execute("INSERT OR REPLACE INTO favorites VALUES (?,?,?)", (profile, burst, photo))
        else:
            conn.execute("DELETE FROM favorites WHERE profile=? AND burst=?", (profile, burst))
        if source_version == version:
            _refresh_group(conn, profile, row, members, version)
        return _status(conn, version)


def record_pair(directory, profile, left, right, members, value, *, version=FEATURE_VERSION, undo=None, blind=False):
    """Set one explicit comparison. Undo uses the revision returned by the write."""
    with _database(directory) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if not _enabled(conn):
            return {"status": _status(conn, version), "recorded": False}
        left_key = photo_key(left)
        right_key = photo_key(right)
        first, second = sorted((left_key, right_key))
        identity = (profile, group_key(members), version, first, second)
        where = "profile=? AND burst=? AND version=? AND first=? AND second=?"
        old = conn.execute(f"SELECT result, revision FROM pair_choices WHERE {where}", identity).fetchone()
        if value == "skip" and blind and undo is None:
            conn.execute("INSERT INTO blind_feedback VALUES (?,?,?,?,?,?,?,?)",
                         (profile, identity[1], version, left_key, right_key, value, uuid4().hex, time()))
            return {"status": _status(conn, version), "recorded": True}
        if undo is not None:
            if old is None or old[1] != undo["revision"]:
                return {"status": _status(conn, version), "recorded": False}
            conn.execute("DELETE FROM blind_feedback WHERE revision=?", (undo["revision"],))
            previous = undo["previous"]
            if previous is None:
                conn.execute(f"DELETE FROM pair_choices WHERE {where}", identity)
            else:
                conn.execute(f"UPDATE pair_choices SET result=?, revision=? WHERE {where}",
                             (previous["result"], previous["revision"], *identity))
            feedback = {}
        else:
            result = "tie" if value == "tie" else (
                "first" if (value == "left") == (left_key == first) else "second")
            revision = uuid4().hex
            conn.execute("INSERT OR REPLACE INTO pair_choices VALUES (?,?,?,?,?,?,?)",
                         (*identity, result, revision))
            if blind:
                conn.execute("INSERT INTO blind_feedback VALUES (?,?,?,?,?,?,?,?)",
                             (profile, identity[1], version, left_key, right_key, value, revision, time()))
            feedback = {"revision": revision, "previous": dict(zip(("result", "revision"), old)) if old else None}
        _refresh_group(conn, profile, left, members, version)
        return {"status": _status(conn, version), "recorded": True, "undo": feedback}


def _refresh_group(conn, profile, row, members, version, *, updated_at=None):
    burst = group_key(members) if members else None
    # Match overlapping groups after regrouping, even if the photo is now a singleton.
    keys = {photo_key(peer) for peer in members} if members else {photo_key(row)}
    previous = conn.execute(
        "SELECT burst, members FROM training_samples WHERE profile=? AND version=?",
        (profile, version)).fetchall()
    conn.executemany("DELETE FROM training_samples WHERE profile=? AND burst=?", (
        (profile, key) for key, saved in previous
        if (key != burst or row.get("burst_group_kind") != "burst")
        and keys.intersection(json.loads(saved))
    ))
    if burst and row.get("burst_group_kind") == "burst":
        _update_sample(conn, profile, burst, members, version, updated_at=updated_at)
        conn.execute("""DELETE FROM training_samples WHERE profile=? AND version=? AND burst IN
                     (SELECT burst FROM training_samples WHERE profile=? AND version=?
                      ORDER BY updated DESC, burst LIMIT -1 OFFSET ?)""",
                     (profile, version, profile, version, MAX_GROUPS))


def _update_sample(conn, profile, burst, rows, version, *, updated_at=None):
    keys = {photo_key(row): row for row in rows}
    key_args = tuple(keys)
    marks = ",".join("?" for _ in keys)
    actions = dict(conn.execute(f"SELECT photo, action FROM choices WHERE profile=? AND photo IN ({marks})",
                                (profile, *key_args)))
    favorite = conn.execute("SELECT photo FROM favorites WHERE profile=? AND burst=?", (profile, burst)).fetchone()
    favorite = favorite[0] if favorite else None
    # A favorite in a long burst establishes no ordering of the unseen alternatives.
    pairs = [(keys[a], keys[b]) for a, av in actions.items() if av == "keep"
             for b, bv in actions.items() if bv == "discard"]
    if len(keys) == 2 and favorite in keys and actions.get(favorite) not in ("discard", "technical_discard"):
        other = next(key for key in keys if key != favorite)
        if actions.get(other) != "technical_discard":
            pairs = [(keys[favorite], keys[other])]
    explicit = conn.execute("""SELECT first, second, result FROM pair_choices
                               WHERE profile=? AND burst=? AND version=?""", (profile, burst, version)).fetchall()
    features = {row["file"]: _features(row) for row in rows}
    signals = []
    if explicit:
        pairs = []
        for first, second, result in explicit:
            if first not in keys or second not in keys:
                continue
            left, right = keys[first], keys[second]
            if (not comparable(left, right)
                    or "technical_discard" in (actions.get(first), actions.get(second))):
                continue
            if result == "tie":
                delta = _delta(features[left["file"]], features[right["file"]])
                signals.append([None if value is None else 0. for value in delta])
            else:
                pairs.append((left, right) if result == "first" else (right, left))
    signals.extend(_delta(features[a["file"]], features[b["file"]]) for a, b in pairs if comparable(a, b))
    signal = summarize_signals(signals)
    if signal is None:
        conn.execute("DELETE FROM training_samples WHERE profile=? AND burst=?", (profile, burst))
    else:
        conn.execute("""INSERT INTO training_samples VALUES (?,?,?,?,?,?)
                     ON CONFLICT(profile, burst) DO UPDATE SET version=excluded.version,
                        members=excluded.members, signal=excluded.signal,
                        updated=CASE WHEN ? AND training_samples.version=excluded.version
                            THEN MAX(training_samples.updated, excluded.updated) ELSE excluded.updated END
                     WHERE training_samples.version != excluded.version OR training_samples.signal != excluded.signal""",
                     (profile, burst, version, json.dumps(sorted(keys)), json.dumps(signal),
                      time() if updated_at is None else updated_at, updated_at is not None))


def summarize_signals(signals):
    if not signals:
        return None
    mean = mean_weights(signals)
    magnitude = math.sqrt(sum(value * value for value in mean if value is not None))
    if magnitude < FEATURE_NOISE_FLOOR:
        return None
    return [None if value is None else value / max(FEATURE_NORMALIZATION_FLOOR, magnitude) for value in mean]


def mean_weights(signals):
    means = []
    for column in zip(*signals):
        observed = [value for value in column if value is not None]
        means.append(sum(observed) / len(observed) if observed else None)
    return means if signals else [None] * len(FEATURES)


def mean_evidence(signals, weights, delta):
    observed = sum(abs(weight) for weight, value in zip(weights, delta)
                   if weight is not None and value is not None)
    margin = shared_dot(weights, delta) / observed if observed else 0.
    votes = [shared_dot(signal, delta) for signal in signals if any(
        weight is not None and abs(weight) > 1e-9 and value is not None
        for weight, value in zip(signal, delta))]
    return margin, sum(vote > 1e-9 for vote in votes), len(votes)


def recommendations(directory, profile, rows, *, version=FEATURE_VERSION, diagnostics=None):
    groups = _groups(rows)
    with _database(directory) as conn:
        if not _enabled(conn):
            return {}
        history = conn.execute(
            "SELECT members, signal FROM training_samples WHERE profile=? AND version=? "
            "ORDER BY updated DESC, burst LIMIT ?", (profile, version, MAX_GROUPS)).fetchall()
    if len(history) < MIN_GROUPS:
        if diagnostics is not None:
            diagnostics.update({group: "insufficient_samples" for group in groups})
        return {}
    history = [(set(json.loads(keys)), json.loads(signal)) for keys, signal in history]
    output = {}
    for group, members in groups.items():
        member_keys = {photo_key(row) for row in members}
        signals = [signal for keys, signal in history if member_keys.isdisjoint(keys)]
        if len(signals) < MIN_GROUPS:
            if diagnostics is not None:
                diagnostics[group] = "overlap"
            continue
        baseline = next((row for row in members if row.get("burst_group_best")), None)
        if baseline is None or not _eligible(baseline):
            if diagnostics is not None:
                diagnostics[group] = "incomparable"
            continue
        weights = mean_weights(signals)
        base = _features(baseline)
        scored = []
        comparable_count = 0
        any_margin = False
        has_evidence = False
        missing = set()
        for row in members:
            if row is baseline or not comparable(row, baseline):
                continue
            comparable_count += 1
            delta = _delta(_features(row), base)
            margin, agreement, votes = mean_evidence(signals, weights, delta)
            if votes < MIN_GROUPS:
                missing.update(missing_features(delta))
                continue
            has_evidence = True
            any_margin |= margin >= MIN_MARGIN
            if margin >= MIN_MARGIN and agreement * 3 >= votes * 2:
                scored.append((margin, -row.get("burst_group_rank", 0), row["file"]))
        if scored:
            output[baseline["file"]] = max(scored)[2]
        elif diagnostics is not None:
            diagnostics[group] = ("incomparable" if not comparable_count else
                                  "missing_features" if missing and not has_evidence else
                                  "conflicting_signals" if any_margin else "small_margin")
    return output
