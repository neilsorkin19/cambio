"""Export the checkpoint 100 call network for cambio_cuda_study.cu."""

import argparse
from pathlib import Path

import numpy as np

from cambio_az_network import PolicyValue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = PolicyValue.load(args.checkpoint)
    arrays = (model.w1, model.b1, model.w2, model.b2, model.wp[:, 2], model.bp[2:3])
    weights = np.concatenate([array.ravel() for array in arrays]).astype("<f4")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(weights.tobytes())


if __name__ == "__main__":
    main()
