"""Convert the published deduplicated DAPO English subset to native verl parquet."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

TRAIN_SOURCE = {
    "repo_id": "open-r1/DAPO-Math-17k-Processed",
    "revision": "31dd309567e3da778038cc87d868b6097a3ccf68",
    "filename": "en/train-00000-of-00001.parquet",
}
VAL_SOURCE = {
    "repo_id": "BytedTsinghua-SIA/AIME-2024",
    "revision": "aa49075e24ad594b79fdf0bdcefa735c2181be67",
    "filename": "data/aime-2024.parquet",
}


def convert_rows(rows, *, use_source_prompt):
    """Keep the original DAPO chat instructions and matching raw answer together."""
    converted, seen = [], {}
    for row in rows:
        # Open-R1's `prompt`/`solution` are TRL-reformatted strings. The source pair
        # preserves DAPO's `Answer:` instruction and native math_dapo reward format.
        prompt = row["source_prompt"] if use_source_prompt else row["prompt"]
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("Expected a nonempty chat-message list")
        if any(not isinstance(message.get("content"), str) or not message.get("role") for message in prompt):
            raise ValueError("Invalid chat message")
        answer = row["reward_model"]["ground_truth"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Expected a nonempty ground-truth answer")
        key = json.dumps(prompt, sort_keys=True, ensure_ascii=False)
        if key in seen:
            if seen[key] != answer:
                raise ValueError("The same prompt has conflicting ground-truth answers")
            continue
        seen[key] = answer
        converted.append(
            {
                "data_source": "math_dapo",
                "prompt": prompt,
                "ability": "MATH",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {"index": str(row.get("extra_info", {}).get("index", len(converted)))},
            }
        )
    if not converted:
        raise ValueError("Dataset is empty")
    return converted


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    filenames = ("train.parquet", "aime2024.parquet", "manifest.json")
    if any((output / name).exists() for name in filenames):
        raise FileExistsError(
            f"Prepared files already exist in {output}; reuse them or choose another output directory"
        )
    metadata = {"train_source": TRAIN_SOURCE, "validation_source": VAL_SOURCE, "files": {}}
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output) as temporary:
        for source, filename, original_prompt in (
            (TRAIN_SOURCE, filenames[0], True),
            (VAL_SOURCE, filenames[1], False),
        ):
            downloaded = hf_hub_download(repo_type="dataset", cache_dir=args.cache_dir, **source)
            rows = pq.read_table(downloaded).to_pylist()
            converted = convert_rows(rows, use_source_prompt=original_prompt)
            destination = Path(temporary) / filename
            pq.write_table(pa.Table.from_pylist(converted), destination)
            metadata["files"][filename] = {
                "source_rows": len(rows),
                "rows": len(converted),
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            }
        Path(temporary, "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for name in filenames:
            Path(temporary, name).replace(output / name)
    print(json.dumps({"output_dir": str(output), **metadata}, indent=2))


if __name__ == "__main__":
    main()
