"""B24 addendum 05: manifest of the B21 MEN/PED volume caches before they are deleted (read-only; stdlib only).

  python3 baselines/b24_cache_manifest.py OUT.json

For each of MEN_train, MEN_val, PED_train, PED_val: size, file count, case count, SHA-256 of the sorted case-ID list and
of the cache's own case list (<set>_shard0of1.json, kept), and the source folder in data/external (kept). Also recomputes
B21's MAE case-list SHA-256 exactly as experiments/train_b21_mae.py does (gli_train + the four sets, cache *.npy stems)
and compares it with every case_list_sha256 recorded under results/ and checkpoints/.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE, EXTERNAL = ROOT / "data/cache", ROOT / "data/external"
DELETE = ("MEN_train", "MEN_val", "PED_train", "PED_val")
B21_SETS = ("gli_train",) + DELETE


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def ids(set_name: str) -> list[str]:
    return sorted(p.stem for p in (CACHE / set_name).glob("*.npy") if not p.stem.endswith("_seg"))


def main():
    out = {"cache_root": str(CACHE), "sets": {}}
    for name in DELETE:
        folder = CACHE / name
        files = [p for p in folder.iterdir() if p.is_file()]
        cases = ids(name)
        shard = CACHE / f"{name}_shard0of1.json"
        listed = sorted(r["scan_id"] for r in json.loads(shard.read_text()) if r["status"] == "written")
        source = sorted(p.name for p in (EXTERNAL / name).iterdir() if p.is_dir())
        out["sets"][name] = {
            "folder": str(folder), "bytes": sum(p.stat().st_size for p in files),
            "gib": round(sum(p.stat().st_size for p in files) / 2**30, 2), "files": len(files), "cases": len(cases),
            "case_ids_sha256": sha("\n".join(cases)),
            "shard_json": shard.name, "shard_json_sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
            "shard_json_cases_equal_cache": listed == cases,
            "source_folder": str(EXTERNAL / name), "source_cases": len(source), "source_cases_equal_cache": source == cases,
        }
    flat = [f"{s}/{i}" for s in B21_SETS for i in ids(s)]
    recomputed = sha("\n".join(flat))
    recorded = set()
    pattern = re.compile(r'"case_list_sha256"\s*:\s*"([0-9a-f]{64})"')
    for base in (ROOT / "results", ROOT / "checkpoints"):
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".jsonl", ".md", ".txt") and path.stat().st_size < 50 * 2**20:
                for match in pattern.findall(path.read_text(errors="ignore")):
                    recorded.add((match, str(path.relative_to(ROOT))))
    out["b21_mae_case_list"] = {
        "sets": list(B21_SETS), "cases_total": len(flat), "recomputed_sha256": recomputed,
        "recorded": [{"sha256": s, "file": f} for s, f in sorted(recorded)],
        "recomputed_matches_all_recorded": bool(recorded) and all(s == recomputed for s, _ in recorded),
    }
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("gib", "files", "cases", "case_ids_sha256", "shard_json_cases_equal_cache",
                                            "source_cases_equal_cache")} for k, v in out["sets"].items()}, indent=1))
    print(json.dumps({k: v for k, v in out["b21_mae_case_list"].items()}, indent=1))


if __name__ == "__main__":
    main()
