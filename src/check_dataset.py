"""
Utility script to validate dataset structure and count images.
Checks the Food11 dataset for completeness and integrity.
"""

import os
from collections import defaultdict

import config


def check_dataset() -> None:
    """Check dataset structure and print detailed statistics."""
    print("="*60)
    print("Dataset Validation")
    print("="*60)
    
    # Check directories exist
    if not os.path.exists(config.DATASET_ROOT):
        print(f"❌ Dataset root not found: {config.DATASET_ROOT}")
        return
    
    print(f"✓ Dataset root found: {config.DATASET_ROOT}")
    
    # Check train directory
    if not os.path.exists(config.TRAIN_DIR):
        print(f"❌ Training directory not found: {config.TRAIN_DIR}")
        return
    
    print(f"✓ Training directory found: {config.TRAIN_DIR}")
    
    # Check test directory
    if not os.path.exists(config.TEST_DIR):
        print(f"❌ Test directory not found: {config.TEST_DIR}")
        return
    
    print(f"✓ Test directory found: {config.TEST_DIR}")
    
    # Count images by class
    print("\n" + "-"*60)
    print("Dataset Statistics:")
    print("-"*60)
    
    train_counts = defaultdict(int)
    test_counts = defaultdict(int)
    
    # Count training images
    for class_name in os.listdir(config.TRAIN_DIR):
        class_path = os.path.join(config.TRAIN_DIR, class_name)
        if os.path.isdir(class_path):
            count = len([f for f in os.listdir(class_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            train_counts[class_name] = count
    
    # Count test images
    for class_name in os.listdir(config.TEST_DIR):
        class_path = os.path.join(config.TEST_DIR, class_name)
        if os.path.isdir(class_path):
            count = len([f for f in os.listdir(class_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            test_counts[class_name] = count
    
    # Print counts
    print(f"\nTotal Classes: {len(train_counts)}")
    print(f"Expected Classes: {config.NUM_CLASSES}")
    
    total_train = sum(train_counts.values())
    total_test = sum(test_counts.values())
    
    print(f"\nTraining Images: {total_train}")
    print(f"Test Images: {total_test}")
    print(f"Total Images: {total_train + total_test}")
    
    # Detailed breakdown
    print("\n" + "-"*60)
    print("Images per Class:")
    print("-"*60)
    print(f"{'Class':<20} {'Train':<10} {'Test':<10}")
    print("-"*60)
    
    for class_name in sorted(config.FOOD_CLASSES):
        train = train_counts.get(class_name, 0)
        test = test_counts.get(class_name, 0)
        print(f"{class_name:<20} {train:<10} {test:<10}")
    
    print("="*60)
    
    # Warnings
    if len(train_counts) != config.NUM_CLASSES:
        print(f"⚠️ Warning: Expected {config.NUM_CLASSES} classes, found {len(train_counts)}")
    
    if total_train == 0:
        print("❌ Error: No training images found!")
    
    if total_test == 0:
        print("⚠️ Warning: No test images found!")


if __name__ == "__main__":
    check_dataset()
