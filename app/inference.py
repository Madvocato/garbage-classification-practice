from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image


def freeze_all_parameters(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def build_model(model_name: str, num_classes: int) -> nn.Module:
    """Создает архитектуру, совместимую с checkpoint из обучающих ноутбуков."""
    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        freeze_all_parameters(model)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "densenet121":
        model = models.densenet121(weights=None)
        freeze_all_parameters(model)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    elif model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        freeze_all_parameters(model)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        freeze_all_parameters(model)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    elif model_name == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        freeze_all_parameters(model)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(f"Неизвестная архитектура: {model_name}")

    return model


def get_transform(img_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def read_checkpoint_metadata(checkpoint_path: str | Path) -> Dict:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    classes = checkpoint.get("classes", [])
    return {
        "path": str(checkpoint_path),
        "name": checkpoint_path.name,
        "model_name": checkpoint.get("model_name", "unknown"),
        "training_mode": checkpoint.get("training_mode", "unknown"),
        "classes": classes,
        "num_classes": len(classes),
        "img_size": int(checkpoint.get("img_size", 224)),
    }


def load_checkpoint_model(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> Tuple[nn.Module, Dict]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint не найден: {checkpoint_path}")

    device = torch.device(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model_name = checkpoint.get("model_name", "convnext_tiny")
    classes = checkpoint.get("classes", [])
    img_size = int(checkpoint.get("img_size", 224))

    if not classes:
        raise ValueError(f"В checkpoint нет списка classes: {checkpoint_path}")

    model = build_model(model_name=model_name, num_classes=len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    metadata = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_name": checkpoint_path.name,
        "model_name": model_name,
        "training_mode": checkpoint.get("training_mode", "unknown"),
        "classes": classes,
        "class_ru": checkpoint.get("class_ru", {}),
        "class_to_idx": checkpoint.get("class_to_idx", {}),
        "map_10_to_6": checkpoint.get("map_10_to_6", {}),
        "img_size": img_size,
        "best_epoch": checkpoint.get("best_epoch"),
        "best_metrics": checkpoint.get("best_metrics", {}),
    }

    return model, metadata


@torch.no_grad()
def predict_image(
    model: nn.Module,
    image: Image.Image,
    classes: List[str],
    img_size: int = 224,
    device: str | torch.device = "cpu",
    top_k: int = 3,
) -> Dict:
    device = torch.device(device)
    transform = get_transform(img_size)

    image_rgb = image.convert("RGB")
    tensor = transform(image_rgb).unsqueeze(0).to(device)

    outputs = model(tensor)
    probabilities = torch.softmax(outputs, dim=1).squeeze(0).cpu()

    top_probs, top_indices = torch.topk(probabilities, k=min(top_k, len(classes)))

    top_predictions = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        top_predictions.append(
            {
                "class_name": classes[idx],
                "probability": float(prob),
            }
        )

    best = top_predictions[0]

    return {
        "predicted_class": best["class_name"],
        "confidence": best["probability"],
        "top_predictions": top_predictions,
        "all_probabilities": {
            class_name: float(probabilities[i].item())
            for i, class_name in enumerate(classes)
        },
    }
