"""Replace repeated preprocessing ID arrays by verified references to exact audit IDs."""

import hashlib
import json

from benchmark_shared_personal import OUT


def compact():
    manifest = []
    for path in sorted((OUT / "checkpoints").rglob("*.json")):
        raw = path.read_bytes()
        payload = json.loads(raw)
        if payload.get("preprocessing_id_compaction"):
            continue
        references = {}
        for key in [
            "inner_donor_ids",
            "outer_donor_ids",
            "inner_personal_ids",
            "outer_personal_ids",
        ]:
            values = payload["audit"][key]
            h = hashlib.sha256("\n".join(values).encode()).hexdigest()
            references[h] = (key, values)
        count = 0

        def visit(value):
            nonlocal count
            if isinstance(value, dict):
                if (
                    "preprocessing" in value
                    and isinstance(value["preprocessing"], dict)
                    and "train_ids" in value["preprocessing"]
                ):
                    p = value["preprocessing"]
                    ids = p.pop("train_ids")
                    h = hashlib.sha256("\n".join(ids).encode()).hexdigest()
                    if h not in references or references[h][1] != ids:
                        raise ValueError("Unexpected preprocessing history IDs")
                    p.update(
                        train_ids_ref="audit." + references[h][0],
                        train_ids_sha256=h,
                        training_rows=len(ids),
                    )
                    count += 1
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(payload["results"])
        payload["preprocessing_id_compaction"] = dict(
            replaced_arrays=count,
            note="Every preprocessing ID array exactly matched a retained audit ID list; referenced by field and SHA256. No prediction, metric, model selection or numerical transform changed.",
        )
        rewritten = json.dumps(payload, indent=2, allow_nan=False).encode()
        tmp = path.with_suffix(".compact.tmp")
        tmp.write_bytes(rewritten)
        tmp.replace(path)
        manifest.append(
            dict(
                path=str(path.relative_to(OUT)),
                original_sha256=hashlib.sha256(raw).hexdigest(),
                compacted_sha256=hashlib.sha256(rewritten).hexdigest(),
                original_bytes=len(raw),
                compacted_bytes=len(rewritten),
                replaced_arrays=count,
            )
        )
    old = []
    if (OUT / "compaction.json").exists():
        old = json.loads((OUT / "compaction.json").read_text())
    (OUT / "compaction.json").write_text(json.dumps(old + manifest, indent=2))
    print(
        "Compacted",
        len(manifest),
        "checkpoints without changing training IDs or predictions.",
    )


if __name__ == "__main__":
    compact()
