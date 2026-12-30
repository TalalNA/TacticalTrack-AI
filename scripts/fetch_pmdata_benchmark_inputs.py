"""Fetch original PMData inputs needed for personal daily-fatigue benchmarks.

Uses previously verified OSF folder metadata. Downloads only sensor files,
checks repository hashes, and never touches serving models or athlete stores.
"""

import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/public/fatigue-discovery/pmdata"
FILES = {
    "distance.json",
    "resting_heart_rate.json",
    "sedentary_minutes.json",
    "very_active_minutes.json",
}


def read(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "TacticalTrack public research dataset builder"},
            )
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.5)


def process(subject):
    folder = next(
        f for f in subject["folder_metadata"] if f["attributes"]["name"] == "fitbit"
    )
    url = folder["relationships"]["files"]["links"]["related"]["href"]
    url += "?page%5Bsize%5D=100"
    entries = []
    while url:
        page = json.loads(read(url))
        entries.extend(page["data"])
        url = page.get("links", {}).get("next")
    downloaded = []
    for entry in entries:
        attributes = entry["attributes"]
        name = attributes["name"]
        if name not in FILES:
            continue
        path = BASE / subject["subject"] / "fitbit" / name
        raw = path.read_bytes() if path.exists() else read(entry["links"]["download"])
        if len(raw) != attributes["size"]:
            raise ValueError(f"Size mismatch: {path}")
        hashes = attributes.get("extra", {}).get("hashes", {})
        checked = []
        for algorithm in ["sha256", "md5"]:
            if hashes.get(algorithm):
                if hashlib.new(algorithm, raw).hexdigest() != hashes[algorithm]:
                    raise ValueError(f"{algorithm} mismatch: {path}")
                checked.append(algorithm)
        if not checked:
            raise ValueError(f"No published checksum: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(raw)
            temporary.replace(path)
        downloaded.append(
            {
                "path": str(path.relative_to(ROOT)),
                "url": entry["links"]["download"],
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "source_checksums_verified": checked,
            }
        )
    missing = sorted(FILES - {Path(f["path"]).name for f in downloaded})
    print(
        f"Verified PMData inputs: {subject['subject']}; unavailable: {missing}",
        flush=True,
    )
    return {
        "subject": subject["subject"],
        "files": downloaded,
        "unavailable_files": missing,
    }


def main():
    metadata = json.loads((BASE / "download-manifest.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        subjects = list(pool.map(process, metadata))
    records = [row for subject in subjects for row in subject["files"]]
    destination = BASE / "benchmark-input-downloads.json"
    destination.write_text(
        json.dumps({"subjects": subjects, "files": records}, indent=2) + "\n"
    )
    print(f"Verified {len(records)} files; {sum(r['bytes'] for r in records):,} bytes")


if __name__ == "__main__":
    main()
