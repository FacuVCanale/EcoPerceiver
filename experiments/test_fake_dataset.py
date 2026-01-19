import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from ecoperceiver.components import EcoPerceiverConfig
from ecoperceiver.dataset import EcoPerceiverDataset, EcoPerceiverLoaderConfig
from ecoperceiver.model import EcoPerceiver


def ensure_resnet_weights(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    model = resnet18(weights=None)
    torch.save(model.state_dict(), path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test fake CarbonSense dataset.")
    parser.add_argument("--data_dir", default="data/fake_carbonsense", type=str)
    parser.add_argument("--context_length", default=8, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    weights_path = data_dir / "resnet18_weights.pth"
    ensure_resnet_weights(weights_path)

    dataset_config = EcoPerceiverLoaderConfig(
        targets=("NEE",),
        context_length=args.context_length,
        use_modis=False,
        use_phenocam=False,
    )
    dataset = EcoPerceiverDataset(data_dir, dataset_config)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=dataset.collate_fn,
    )

    model_config = EcoPerceiverConfig(
        context_length=args.context_length,
        targets=("NEE",),
        pretrained_path=str(weights_path),
    )
    model = EcoPerceiver(model_config)
    model.eval()

    batch = next(iter(loader))
    with torch.no_grad():
        out = model(batch)
    print("Forward pass OK")
    print(f"Predictions shape: {out.predictions.shape}")


if __name__ == "__main__":
    main()
