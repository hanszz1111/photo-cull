"""统计明确人工决定；浏览记录不是标签，修改样本不是随机测试集。"""
import json
import sys
from collections import Counter
from pathlib import Path


def collect_decisions(project_dir):
    """同一照片重复保存只取最新明确决定；同名文件歧义时跳过。"""
    decisions = {}
    for path in sorted(Path(project_dir).glob("*.json")):
        try:
            project = json.loads(path.read_text(encoding="utf-8"))
            rows = project.get("results", [])
            overrides = project.get("manual_overrides") or {}
            if not isinstance(rows, list) or not isinstance(overrides, dict):
                continue
            names = Counter(r.get("filename") for r in rows if isinstance(r, dict))
            stamp = (str(project.get("saved_at", "")), path.name)
            for row in rows:
                if not isinstance(row, dict):
                    continue
                file, name = row.get("file"), row.get("filename")
                if not file:
                    continue
                human = overrides.get(file)
                if human is None and names[name] == 1:
                    human = overrides.get(name)
                if not isinstance(human, dict):
                    continue
                if human.get("reason") == "同组相似":
                    continue
                action, ai = human.get("action"), row.get("action")
                if action not in ("keep", "discard") or ai not in ("keep", "discard"):
                    continue
                key = str(file).replace("\\", "/")
                if key not in decisions or stamp > decisions[key][0]:
                    decisions[key] = (stamp, ai, action, row.get("technical_category", row.get("category", "unknown")))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return list(decisions.values())


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "projects"
    decisions = collect_decisions(folder)
    counts = Counter((ai, human) for _, ai, human, _ in decisions)
    corrections = Counter(cat for _, ai, human, cat in decisions if ai != human)
    print(f"明确人工决定（去重后）: {len(decisions)}")
    print("浏览但未确认的照片不计入；自动同组标记不计入。")
    print("这些是主动操作样本，存在选择偏差，不能代表整体准确率或召回率。")
    for ai, human in (("keep", "keep"), ("keep", "discard"), ("discard", "keep"), ("discard", "discard")):
        print(f"  {ai:7s} → {human:7s}: {counts[ai, human]}")
    if not decisions:
        print("暂无可评估数据（N/A），并非准确率为 0%。")
    print("需要复核的类别：")
    for category, count in corrections.most_common():
        print(f"  {category}: {count}")


if __name__ == "__main__":
    main()
