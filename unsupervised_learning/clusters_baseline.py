"""Apply the exact same K-means/PCA/stability evaluator to raw distance vectors."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from unsupervised_learning.clusters import main

if __name__ == "__main__":
    main(baseline=True)
