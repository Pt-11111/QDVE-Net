"""Inspect the single released observation and optionally exercise the model on CPU."""
import argparse
import json

import numpy as np

from inputs import ROOT, COLUMNS, config, encode_environment, load_views


def load_example():
    folder = ROOT / "dataset" / "example"
    record = json.loads((folder / "observation.json").read_text(encoding="utf-8"))
    paths = [folder / record["images"][v]["file"] for v in ("upper", "lower")]
    pixels, views = load_views(*paths)
    raw = np.array([[record["environment"][c] for c in COLUMNS]], dtype=np.float32)
    environment, available = encode_environment(raw, config("r0_scaler"))
    return record, pixels[None], environment, views[None], available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", action="store_true", help="Test tensor shapes with random weights")
    args = parser.parse_args()
    record, images, x, views, available = load_example()
    print(record["shelter"], record["decision_time"], "| Reference label:", record["stage_name"])
    print("Image batch:", images.shape, "| View flags:", views.tolist())
    print("Completed hour:", record["hour_end"], "| Environmental evidence:", bool(available[0]))
    print("Environmental input:", x.shape, "= 142 values + 142 indicators + 280 quality entries")
    if args.forward:
        import torch
        from qdve_net import QDVENet
        torch.manual_seed(17)
        torch.set_num_threads(2)
        model = QDVENet().eval()
        with torch.no_grad():
            result = model(*(torch.from_numpy(v) for v in (images, x, views)))
        assert result["available"].item() and result["logits"].shape == (1, 9)
        assert torch.isfinite(result["logits"]).all()
        print("Joint output: (1, 9). Random initialization, structure check only.")


if __name__ == "__main__":
    main()
