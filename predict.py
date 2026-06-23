"""
Inference script for Food Recognition and Calorie Estimation.
Loads a trained model and predicts food type and calorie content from images.
"""

import os
from typing import Tuple, Optional

import config
import utils


def predict_from_user_input() -> None:
    """
    Interactive prediction function.
    Prompts user for image path and displays prediction with calories.
    """
    # Load model
    print("Loading model...")
    device = utils.get_device()
    model = utils.load_model(config.MODEL_PATH, device=device)
    
    # Interactive prediction loop
    while True:
        image_path = input("\nEnter image path (or 'exit' to quit): ").strip()
        
        if image_path.lower() == 'exit':
            print("Exiting...")
            break
        
        if not os.path.exists(image_path):
            print(f"Error: Image not found at {image_path}")
            continue
        
        try:
            # Predict
            food, confidence = utils.predict_single_image(
                image_path,
                model,
                config.FOOD_CLASSES,
                device
            )
            
            # Get calories
            calories = config.CALORIE_MAP.get(food, "N/A")
            
            # Display results
            print("\n" + "="*50)
            print("Prediction Results:")
            print("="*50)
            print(f"Predicted Food: {food.replace('_', ' ').title()}")
            print(f"Confidence: {confidence*100:.2f}%")
            print(f"Estimated Calories: {calories} kcal")
            print("="*50)
            
        except Exception as e:
            print(f"Error during prediction: {e}")


def predict_batch(image_paths: list) -> list:
    """
    Batch prediction on multiple images.
    
    Args:
        image_paths (list): List of image file paths
        
    Returns:
        list: List of tuples (food, confidence, calories) for each image
    """
    device = utils.get_device()
    model = utils.load_model(config.MODEL_PATH, device=device)
    
    results = []
    for image_path in image_paths:
        try:
            food, confidence = utils.predict_single_image(
                image_path,
                model,
                config.FOOD_CLASSES,
                device
            )
            calories = config.CALORIE_MAP.get(food, "N/A")
            results.append({
                "image": image_path,
                "food": food,
                "confidence": confidence,
                "calories": calories
            })
        except Exception as e:
            results.append({
                "image": image_path,
                "error": str(e)
            })
    
    return results


if __name__ == "__main__":
    print("="*50)
    print("Food Recognition and Calorie Estimation")
    print("="*50)
    
    # Run interactive prediction
    predict_from_user_input()