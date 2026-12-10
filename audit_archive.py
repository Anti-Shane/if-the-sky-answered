"""Count archived MeerKAT detector hits with one sequential compressed-file pass."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import ijson


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    blocks = Counter()
    observations = set()
    beams = set()
    source_rows = 0
    with gzip.open(args.archive, "rb") as stream:
        for record in ijson.items(stream, "item"):
            block = observation_block(record["filename"])
            blocks[block] += 1
            observations.add((block, record["tstart"]))
            beams.add(record["beam"])
            source_rows += record["sourceName"] == "Atlas"
    result = dict(hits=sum(blocks.values()), blocks=dict(sorted(blocks.items())),
                  block_start_pairs=len(observations), distinct_beam_ids=len(beams),
                  atlas_source_rows=source_rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: value for key, value in result.items() if key != "blocks"})
    print("Block sizes:", min(blocks.values()), max(blocks.values()))


def observation_block(filename):
    return filename.split("/seticore_search/", 1)[0].rsplit("/", 1)[1]


if __name__ == "__main__":
    main()
