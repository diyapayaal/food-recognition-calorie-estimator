"""
Utility functions for Food Recognition and Calorie Estimation project.
Includes model loading, device management, and common operations.
"""

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from typing import Tuple, Optional

import config


def get_device() -> torch.device:
    """
    Get the available device (CUDA if available, else CPU).
    
    Returns:
        torch.device: CUDA or CPU device
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")
    return device


def create_model(num_classes: int = config.NUM_CLASSES) -> nn.Module:
    """
    Create ResNet18 model with custom output layer.
    
    Args:
        num_classes (int): Number of output classes. Default: 11
        
    Returns:
        nn.Module: ResNet18 model with custom FC layer
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


def load_model(
    model_path: str,
    num_classes: int = config.NUM_CLASSES,
    device: torch.device = None
) -> nn.Module:
    """
    Load trained model from checkpoint.
    
    Args:
        model_path (str): Path to model checkpoint
        num_classes (int): Number of classes. Default: 11
        device (torch.device): Device to load model on. Default: auto-detect
        
    Returns:
        nn.Module: Loaded model in eval mode
        
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    if device is None:
        device = get_device()
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    model = create_model(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from {model_path}")
    return model


def get_transforms(
    train: bool = False,
    image_size: int = config.INPUT_SIZE,
    rotation_degrees: int = config.AUGMENTATION_CONFIG["rotation_degrees"]
) -> transforms.Compose:
    """
    Get data transformation pipeline.
    
    Args:
        train (bool): If True, apply augmentation. Default: False
        image_size (int): Target image size. Default: 224
        rotation_degrees (int): Rotation degree range. Default: 10
        
    Returns:
        transforms.Compose: Transformation pipeline
    """
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(rotation_degrees),
            transforms.ToTensor()
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])


def predict_single_image(
    image_path: str,
    model: nn.Module,
    classes: list,
    device: torch.device,
    image_size: int = config.INPUT_SIZE
) -> Tuple[str, float]:
    """
    Predict food class for a single image.
    
    Args:
        image_path (str): Path to image file
        model (nn.Module): Trained model
        classes (list): List of class names
        device (torch.device): Device to run inference on
        image_size (int): Input image size. Default: 224
        
    Returns:
        Tuple[str, float]: (predicted_class, confidence_score)
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image cannot be opened
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
    
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise ValueError(f"Cannot open image: {e}")
    
    transform = get_transforms(train=False, image_size=image_size)
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, pred_idx = torch.max(probabilities, dim=1)
    
    predicted_class = classes[pred_idx.item()]
    confidence_score = confidence.item()
    
    return predicted_class, confidence_score


def save_model(model: nn.Module, save_path: str) -> None:
    """
    Save model checkpoint.
    
    Args:
        model (nn.Module): Model to save
        save_path (str): Path to save checkpoint
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


def check_dataset(dataset_root: str = config.DATASET_ROOT) -> dict:
    """
    Check dataset structure and count images.
    
    Args:
        dataset_root (str): Root directory of dataset
        
    Returns:
        dict: Dataset statistics
    """
    stats = {
        "train_count": 0,
        "test_count": 0,
        "classes": [],
        "status": "OK"
    }
    
    train_dir = os.path.join(dataset_root, "train")
    test_dir = os.path.join(dataset_root, "test")
    
    if not os.path.exists(train_dir):
        stats["status"] = f"Missing: {train_dir}"
        return stats
    
    if not os.path.exists(test_dir):
        stats["status"] = f"Missing: {test_dir}"
        return stats
    
    # Count train images
    for class_name in os.listdir(train_dir):
        class_path = os.path.join(train_dir, class_name)
        if os.path.isdir(class_path):
            stats["classes"].append(class_name)
            stats["train_count"] += len(os.listdir(class_path))
    
    # Count test images
    for class_name in os.listdir(test_dir):
        class_path = os.path.join(test_dir, class_name)
        if os.path.isdir(class_path):
            stats["test_count"] += len(os.listdir(class_path))
    
    return stats
