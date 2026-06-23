"""
Training script for Food Recognition and Calorie Estimation model.
Uses ResNet18 with transfer learning on the Food11 dataset.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Tuple

import config
import utils


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: Neural network model
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimization algorithm
        device: Device to train on (CPU/GPU)
        
    Returns:
        float: Average loss for the epoch
    """
    model.train()
    running_loss = 0.0
    
    for images, labels in tqdm(train_loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    return avg_loss


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> float:
    """
    Evaluate model on test dataset.
    
    Args:
        model: Neural network model
        test_loader: DataLoader for test data
        device: Device to evaluate on (CPU/GPU)
        
    Returns:
        float: Accuracy percentage (0-100)
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy


def main() -> None:
    """
    Main training pipeline.
    Loads data, creates model, trains, evaluates, and saves checkpoint.
    """
    # Setup
    device = utils.get_device()
    
    # Check dataset
    print("\n" + "="*50)
    print("Checking Dataset...")
    print("="*50)
    dataset_stats = utils.check_dataset()
    print(f"Dataset Status: {dataset_stats['status']}")
    print(f"Classes found: {len(dataset_stats['classes'])}")
    print(f"Training images: {dataset_stats['train_count']}")
    print(f"Test images: {dataset_stats['test_count']}")
    
    # Load datasets
    print("\n" + "="*50)
    print("Loading Datasets...")
    print("="*50)
    train_transform = utils.get_transforms(train=True)
    test_transform = utils.get_transforms(train=False)
    
    train_dataset = datasets.ImageFolder(
        config.TRAIN_DIR,
        transform=train_transform
    )
    test_dataset = datasets.ImageFolder(
        config.TEST_DIR,
        transform=test_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS
    )
    
    print(f"Classes: {train_dataset.classes}")
    
    # Create model
    print("\n" + "="*50)
    print("Creating Model...")
    print("="*50)
    model = utils.create_model(num_classes=len(train_dataset.classes))
    model = model.to(device)
    print(f"Model: {config.MODEL_NAME}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    # Training loop
    print("\n" + "="*50)
    print("Starting Training...")
    print("="*50)
    best_accuracy = 0
    
    for epoch in range(config.NUM_EPOCHS):
        avg_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"\nEpoch [{epoch+1}/{config.NUM_EPOCHS}] Loss: {avg_loss:.4f}")
        
        # Evaluate every epoch
        accuracy = evaluate(model, test_loader, device)
        print(f"Test Accuracy: {accuracy:.2f}%")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            utils.save_model(model, config.MODEL_PATH)
    
    # Final results
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    print(f"Best Test Accuracy: {best_accuracy:.2f}%")
    print(f"Model saved to: {config.MODEL_PATH}")


if __name__ == "__main__":
    main()