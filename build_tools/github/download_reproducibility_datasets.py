"""Download the datasets of every paper of the reproduction to a directory.

The jobs that run the experiments restore them from the cache, instead of each
downloading them from OpenML.

Run it from the root of the repository with the directory to download the
datasets to.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("reproducibility", "workflow").resolve()))

from experiments import PAPERS, load_dataset


def main(data_home):
    for paper in PAPERS.values():
        tag = paper["datasets"]["tag"]
        for name in paper["datasets"]["names"]:
            print(f"Downloading {name} ({tag})")
            load_dataset(tag, name, data_home)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
