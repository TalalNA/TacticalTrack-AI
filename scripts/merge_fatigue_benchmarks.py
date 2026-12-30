"""Combine unchanged original results with new methods, preserving fit provenance."""

import hashlib
import json
from pathlib import Path

from benchmark_fatigue_extended import DEFAULT_OUT
from benchmark_fatigue_suite import DEFAULT_DATA
from fatigue_dataset import read_package


def merge(original, additional, output, dataset=DEFAULT_DATA):
    original, additional, output = map(Path, (original, additional, output))
    data, schema = read_package(dataset)
    for track, spec in schema["tracks"].items():
        old = json.loads((original / f"provenance-{track}.json").read_text())
        new = json.loads((additional / f"provenance-{track}.json").read_text())
        correction_root = output / "bayesian-correction"
        correction = json.loads(
            (correction_root / f"provenance-{track}.json").read_text()
        )
        if old["families"].keys() & new["families"].keys():
            raise ValueError("Duplicate method keys")
        merged = dict(
            families={**old["families"], **new["families"]},
            versions={"original": old["versions"], "additional": new["versions"]},
            tracks=list(schema["tracks"]),
            evaluation_origins={
                "original": str(original / f"provenance-{track}.json"),
                "additional": str(additional / f"provenance-{track}.json"),
            },
            origin_fingerprints=[old["fingerprint"], new["fingerprint"]],
            kind="composition_of_retained_original_and_new_fits_not_a_fresh_test_set",
        )
        merged["bayesian_correction_origin"] = str(
            correction_root / f"provenance-{track}.json"
        )
        merged["bayesian_correction_fingerprint"] = correction["fingerprint"]
        fingerprint = hashlib.sha256(
            json.dumps(merged, sort_keys=True).encode() + Path(__file__).read_bytes()
        ).hexdigest()
        merged["fingerprint"] = fingerprint
        for profile in spec["feature_profiles"]:
            eligible = data.loc[data.track_id.eq(track) & data.benchmark_eligible]
            for person in eligible.participant_id.unique():
                name = f"{person.replace('/', '_')}.json"
                rel = Path("checkpoints") / track / profile / name
                a = json.loads((original / rel).read_text())
                b = json.loads((additional / rel).read_text())
                if (
                    a["fingerprint"] != old["fingerprint"]
                    or b["fingerprint"] != new["fingerprint"]
                ):
                    raise ValueError("Stale source fit")
                for key in ("track", "profile", "participant"):
                    if a[key] != b[key]:
                        raise ValueError("Misaligned person/profile")
                # Both evaluations must use exactly the same outer test and inner validation rows.
                ref = next(iter(a["results"].values()))
                for r in [*a["results"].values(), *b["results"].values()]:
                    if (
                        r["test_ids"] != ref["test_ids"]
                        or r["validation_ids"] != ref["validation_ids"]
                    ):
                        raise ValueError("Changed held-out rows")
                corrected = json.loads((correction_root / rel).read_text())
                if corrected["fingerprint"] != correction["fingerprint"]:
                    raise ValueError("Stale Bayesian correction")
                r = corrected["results"]["bayesian_ridge"]
                if (
                    r["test_ids"] != ref["test_ids"]
                    or r["validation_ids"] != ref["validation_ids"]
                ):
                    raise ValueError("Correction changed held-out rows")
                a["results"]["bayesian_ridge"] = r
                for r in a["results"].values():
                    r["evaluation_origin"] = "retained_original"
                a["results"]["bayesian_ridge"]["evaluation_origin"] = (
                    "corrected_bayesian_intercept"
                )
                for r in b["results"].values():
                    r["evaluation_origin"] = "new_additional_method"
                dest = output / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(
                    json.dumps(
                        dict(
                            fingerprint=fingerprint,
                            track=track,
                            profile=profile,
                            participant=person,
                            results={**a["results"], **b["results"]},
                            source_fingerprints=[
                                a["fingerprint"],
                                b["fingerprint"],
                                corrected["fingerprint"],
                            ],
                            seconds=a["seconds"] + b["seconds"],
                        ),
                        indent=2,
                        allow_nan=False,
                    )
                )
        (output / f"provenance-{track}.json").write_text(json.dumps(merged, indent=2))
    (output / "comparison-origins.json").write_text(
        json.dumps(
            {
                "original": str(original),
                "additional": str(additional),
                "dataset": str(dataset),
                "notes": "The same existing outer test is consumed. Original 44-method predictions are retained, not refitted or called fresh validation. BayesianRidge is corrected and refitted because its disabled intercept previously omitted the weighted target mean. 28 additional methods are evaluated on the exact same people, input profiles and chronological splits. Composite fingerprints identify a checked merge; original fingerprints remain preserved.",
            },
            indent=2,
        )
    )
    print(
        "Merged 44 retained, 1 corrected and 28 additional methods with exact split alignment."
    )


if __name__ == "__main__":
    merge(
        Path("reports/fatigue-suite-v2-model-comparison"),
        DEFAULT_OUT / "additional-runs",
        DEFAULT_OUT,
    )
