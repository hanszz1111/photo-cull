"""Back up local preference labels and restore them against identical photo bytes."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from itertools import chain
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
from time import time
from uuid import uuid4

from photo_cull import photo_preferences as pref

SCHEMA = 1
PROFILES = ("general", "portrait", "event", "bird", "wildlife")
DIGEST = re.compile(r"[a-f0-9]{64}")
ACTIONS = ("keep", "discard", "technical_discard")
OUTCOMES = ("first", "second", "tie")
MAX_BACKUP_BYTES = 32 * 1024 * 1024


def projects(directory):
    """Read saved analysis results. Never serialize their paths into an archive."""
    for path in sorted(Path(directory).glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            continue
        profile = data.get("profile", "general")
        if profile in PROFILES:
            rows = [row for row in data["results"] if isinstance(row, dict)
                    and isinstance(row.get("file"), str) and type(row.get("size")) is int]
            version = data.get("preference_version")
            yield profile, version if isinstance(version, str) else None, rows


def content_digest(row, cache):
    file = Path(row["file"])
    try:
        before = file.stat()
        if not file.is_file() or before.st_size != row["size"]:
            return None
        signature = (str(file.resolve()), before.st_size, before.st_mtime_ns, before.st_ino)
        if signature not in cache:
            with file.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            after = file.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                after.st_size, after.st_mtime_ns, after.st_ino
            ):
                return None
            cache[signature] = digest
        return cache[signature]
    except OSError:
        return None


def export(directory, destination):
    if destination.exists():
        raise FileExistsError(destination)
    with pref._database(directory, preview=True) as db:
        db.execute("BEGIN")
        actions = db.execute("SELECT profile, photo, action FROM choices ORDER BY profile, photo").fetchall()
        favorites = db.execute("SELECT profile, burst, photo FROM favorites ORDER BY profile, burst").fetchall()
        pairs = db.execute("""SELECT profile, burst, version, first, second, result FROM pair_choices
                            ORDER BY profile, version, burst, first, second""").fetchall()
        samples = {(profile, burst, version): updated for profile, burst, version, updated in db.execute(
            "SELECT profile, burst, version, updated FROM training_samples")}
    wanted = {(profile, key) for profile, key, _ in actions}
    wanted_groups = {(row[0], row[1]) for row in chain(favorites, pairs, samples)}
    rows_by_key, group_rows, cache = {}, defaultdict(dict), {}
    for profile, version, rows in projects(directory):
        for row in rows:
            key = profile, pref.photo_key(row)
            if key in wanted and key not in rows_by_key:
                if digest := content_digest(row, cache):
                    rows_by_key[key] = digest
        for members in pref._groups(rows).values():
            key = profile, pref.group_key(members)
            if version is None or key not in wanted_groups or version in group_rows[key]:
                continue
            photo_map = {pref.photo_key(row): content_digest(row, cache) for row in members}
            if None not in photo_map.values() and len(set(photo_map.values())) == len(members):
                group_rows[key][version] = photo_map

    counts = Counter()
    archived_actions, archived_groups = {}, {}

    for profile, key, action in actions:
        digest = rows_by_key.get((profile, key))
        if digest is None:
            counts["unmapped_decisions"] += 1
        else:
            archived_actions.setdefault((profile, digest), set()).add(action)

    def target(profile, version, photos):
        key = profile, version, tuple(sorted(photos.values()))
        return archived_groups.setdefault(key, {"favorites": set(), "pairs": defaultdict(set), "updated_at": None})

    for (profile, key, version), updated in samples.items():
        photos = group_rows[profile, key].get(version)
        if photos is None:
            continue
        group = target(profile, version, photos)
        group["updated_at"] = max(group["updated_at"] or 0, updated)

    for profile, key, photo in favorites:
        mapping = next(iter(group_rows[profile, key].items()), None)
        if mapping is None or photo not in mapping[1]:
            counts["unmapped_favorites"] += 1
            continue
        version, photos = mapping
        target(profile, version, photos)["favorites"].add(photos[photo])

    for profile, key, version, first, second, result in pairs:
        photos = group_rows[profile, key].get(version)
        if photos is None or first not in photos or second not in photos:
            counts["unmapped_pairs"] += 1
            continue
        a, b = sorted((photos[first], photos[second]))
        winner = None if result == "tie" else photos[first] if result == "first" else photos[second]
        target(profile, version, photos)["pairs"][a, b].add(winner)

    decisions, groups = [], []
    for (profile, digest), values in sorted(archived_actions.items()):
        if len(values) == 1:
            decisions.append({"profile": profile, "photo": digest, "action": next(iter(values))})
        else:
            counts["ambiguous_decisions"] += 1
    for (profile, version, members), data in sorted(archived_groups.items()):
        favorite = data["favorites"]
        if len(favorite) > 1:
            counts["ambiguous_favorites"] += 1
        comparisons = []
        for (a, b), winners in sorted(data["pairs"].items()):
            if len(winners) == 1:
                comparisons.append({"first": a, "second": b, "winner": next(iter(winners))})
            else:
                counts["ambiguous_pairs"] += 1
        one_favorite = next(iter(favorite)) if len(favorite) == 1 else None
        if one_favorite or comparisons or data["updated_at"] is not None:
            groups.append({"profile": profile, "version": version, "members": list(members),
                           "favorite": one_favorite, "pairs": comparisons, "updated_at": data["updated_at"]})
    backup = {"schema": SCHEMA, "created_at": int(time()), "decisions": decisions, "groups": groups,
              "export_issues": dict(counts)}
    if len(json.dumps(backup, ensure_ascii=False).encode()) > MAX_BACKUP_BYTES:
        raise ValueError("偏好备份超过大小上限")
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(backup, stream, ensure_ascii=False)
    return {"decisions": len(decisions), "groups": len(groups), **counts}


def _hash(value):
    return isinstance(value, str) and bool(DIGEST.fullmatch(value))


def load_backup(path):
    with path.open("rb") as stream:
        payload = stream.read(MAX_BACKUP_BYTES + 1)
    if len(payload) > MAX_BACKUP_BYTES:
        raise ValueError("偏好备份超过大小上限")
    data = json.loads(payload)
    if (not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != SCHEMA
            or not isinstance(data.get("decisions"), list) or not isinstance(data.get("groups"), list)):
        raise ValueError("不支持的偏好备份格式")
    seen = set()
    for row in data["decisions"]:
        if (not isinstance(row, dict) or row.get("profile") not in PROFILES
                or not _hash(row.get("photo")) or row.get("action") not in ACTIONS):
            raise ValueError("偏好决定无效")
        key = row["profile"], row["photo"]
        if key in seen:
            raise ValueError("偏好决定重复")
        seen.add(key)
    seen.clear()
    for row in data["groups"]:
        if not isinstance(row, dict):
            raise ValueError("偏好组无效")
        profile, version, members, favorite, pairs = (
            row.get(key) for key in ("profile", "version", "members", "favorite", "pairs"))
        updated = row.get("updated_at")
        if (profile not in PROFILES or not isinstance(version, str) or not 1 <= len(version) <= 256
                or not isinstance(members, list) or len(members) < 2 or not all(map(_hash, members))
                or len(set(members)) != len(members) or (favorite is not None and favorite not in members)
                or not isinstance(pairs, list) or (updated is not None and (
                    type(updated) not in (float, int) or not 0 <= updated <= 253402300799 or not isfinite(updated)))):
            raise ValueError("偏好组或成员无效")
        key = profile, version, tuple(sorted(members))
        if key in seen:
            raise ValueError("偏好组重复")
        seen.add(key)
        identities = set()
        for pair in pairs:
            if not isinstance(pair, dict) or "winner" not in pair:
                raise ValueError("配对无效")
            a, b, winner = (pair.get(key) for key in ("first", "second", "winner"))
            if a not in members or b not in members or not a < b or winner not in (a, b, None) or (a, b) in identities:
                raise ValueError("配对无效或重复")
            identities.add((a, b))
    return data


def destination_index(directory, needed):
    photos, groups, cache = defaultdict(dict), defaultdict(dict), {}
    for profile, version, rows in projects(directory):
        by_key = {}
        for row in rows:
            digest = content_digest(row, cache)
            by_key[pref.photo_key(row)] = digest
            if (profile, digest) in needed:
                photos[profile, digest][pref.photo_key(row)] = row
        for members in pref._groups(rows).values():
            digests = [by_key[pref.photo_key(row)] for row in members]
            if None in digests or len(set(digests)) != len(digests) or not all(
                (profile, digest) in needed for digest in digests
            ):
                continue
            groups[profile, tuple(sorted(digests))].setdefault(
                (version, pref.group_key(members)), dict(zip(digests, members)))
    return photos, groups


def _merge(db, table, keys, values, counts):
    # Table and column names are fixed by internal callers.
    condition = " AND ".join(f"{name}=?" for name in keys)
    current = db.execute(f"SELECT {','.join(values)} FROM {table} WHERE {condition}",
                         tuple(keys.values())).fetchone()
    proposed = tuple(values.values())
    if current is not None:
        counts["unchanged" if current == proposed else "conflicts"] += 1
        return False
    record = {**keys, **values}
    if table == "pair_choices":
        record["revision"] = uuid4().hex
    db.execute(f"INSERT INTO {table} ({','.join(record)}) VALUES ({','.join('?' for _ in record)})",
               tuple(record.values()))
    counts["new"] += 1
    return True


def _restore_rows(db, profile, version, mapping, group, counts):
    members = list(mapping.values())
    burst = pref.group_key(members)
    changes = False
    favorite = group["favorite"]
    if favorite:
        changes |= _merge(db, "favorites", {"profile": profile, "burst": burst},
                          {"photo": pref.photo_key(mapping[favorite])}, counts)
    for pair in group["pairs"]:
        a, b = sorted(pref.photo_key(mapping[key]) for key in (pair["first"], pair["second"]))
        winner = pair["winner"]
        result = "tie" if winner is None else "first" if pref.photo_key(mapping[winner]) == a else "second"
        changes |= _merge(db, "pair_choices", {"profile": profile, "burst": burst, "version": version,
                                              "first": a, "second": b}, {"result": result}, counts)
    return changes


def restore(directory, source, version, *, apply=False):
    data = load_backup(source)
    needed = {(row["profile"], row["photo"]) for row in data["decisions"]}
    needed.update((row["profile"], digest) for row in data["groups"] for digest in row["members"])
    photos, groups = destination_index(directory, needed)
    occurrences = Counter((row["profile"], digest) for row in data["groups"]
                          if row["version"] == version for digest in row["members"])
    counts = Counter({name: 0 for name in ("new", "unchanged", "conflicts", "unmapped", "ambiguous",
                                          "incompatible", "overlapping_groups", "rebuilt_groups")})
    with pref._database(directory, preview=not apply) as db:
        db.execute("BEGIN IMMEDIATE")
        active_groups = defaultdict(set)
        for profile, burst, members in db.execute(
                "SELECT profile, burst, members FROM training_samples WHERE version=?", (version,)):
            for key in json.loads(members):
                active_groups[profile, key].add(burst)
        changed = set()
        for row in data["decisions"]:
            profile, digest = row["profile"], row["photo"]
            matches = photos[profile, digest]
            if len(matches) != 1:
                counts["ambiguous" if matches else "unmapped"] += 1
                continue
            key = next(iter(matches))
            if _merge(db, "choices", {"profile": profile, "photo": key}, {"action": row["action"]}, counts):
                changed.add((profile, key))
        touched_groups = {}
        for group in data["groups"]:
            profile, members = group["profile"], group["members"]
            entries = groups[profile, tuple(sorted(members))]
            compatible = [(burst, mapping) for (candidate, burst), mapping in entries.items()
                          if candidate == group["version"] == version]
            size = len(group["pairs"]) + bool(group["favorite"])
            if len(compatible) != 1 or any(len(photos[profile, digest]) != 1 for digest in members):
                cause = "ambiguous" if len(compatible) > 1 or any(
                    len(photos[profile, digest]) > 1 for digest in members
                ) else "incompatible" if entries and not compatible else "unmapped"
                counts[cause] += size or 1
                continue
            burst, mapping = compatible[0]
            keys = {(profile, pref.photo_key(row)) for row in mapping.values()}
            if (any(occurrences[profile, digest] > 1 for digest in members)
                    or any(active_groups[key] - {burst} for key in keys)):
                counts["overlapping_groups"] += 1
                continue
            if _restore_rows(db, profile, version, mapping, group, counts) or changed.intersection(keys):
                touched_groups[profile, burst] = (group.get("updated_at") or 0, list(mapping.values()))
        for (profile, _), (updated, members) in sorted(touched_groups.items(), key=lambda row: (row[1][0], row[0])):
            pref._refresh_group(db, profile, members[0], members, version, updated_at=updated)
        counts["rebuilt_groups"] = len(touched_groups)
        if not apply:
            db.rollback()
    return {"applied": apply, **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects", type=Path, help="Photo Cull project store")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "restore"):
        command = sub.add_parser(name)
        command.add_argument("file", type=Path)
        if name == "restore":
            command.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "export" and args.projects is not None:
            result = export(args.projects, args.file)
        else:
            from photo_cull import app
            directory = args.projects or app._PROJECT_DIR
            result = export(directory, args.file) if args.command == "export" else restore(
                directory, args.file, app._PREFERENCE_VERSION, apply=args.apply)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
