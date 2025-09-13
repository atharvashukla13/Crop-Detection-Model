#!/usr/bin/env python3
"""
Simple example of how to use the crop prediction system
"""

from crop_prediction import CropPredictor

def main():
    """Example usage of the crop prediction system"""
    
    print("Crop Prediction System - Example Usage")
    print("=" * 50)
    
    # Initialize the predictor (it will auto-detect the trained model)
    predictor = CropPredictor()
    
    # Example 1: Single prediction
    print("\nExample 1: Single Prediction")
    print("-" * 30)
    
    # Input values for rice cultivation
    result = predictor.predict_single(
        N=90,           # Nitrogen content
        P=42,           # Phosphorus content
        K=43,           # Potassium content
        temperature=20.88,  # Temperature in Celsius
        humidity=82.0,      # Humidity percentage
        ph=6.5,             # pH value
        rainfall=202.9      # Rainfall in mm
    )
    
    print(f"Predicted Crop: {result['predicted_crop']}")
    print(f"Confidence: {result['confidence']:.2%}")
    
    # Example 2: Batch prediction
    print("\nExample 2: Batch Prediction")
    print("-" * 30)
    
    # Multiple input sets
    batch_data = [
        {'N': 85, 'P': 58, 'K': 41, 'temperature': 21.77, 'humidity': 80.3, 'ph': 7.0, 'rainfall': 226.7},
        {'N': 60, 'P': 55, 'K': 44, 'temperature': 23.0, 'humidity': 82.3, 'ph': 7.8, 'rainfall': 264.0},
        {'N': 50, 'P': 30, 'K': 25, 'temperature': 25.0, 'humidity': 70.0, 'ph': 6.8, 'rainfall': 150.0}
    ]
    
    batch_results = predictor.predict_batch(batch_data)
    
    for i, result in enumerate(batch_results, 1):
        print(f"Input {i}: {result['predicted_crop']} (Confidence: {result['confidence']:.2%})")
    
    # Example 3: Interactive prediction
    print("\nExample 3: Interactive Prediction")
    print("-" * 30)
    print("You can also use the interactive mode:")
    print("python crop_prediction.py")
    print("Then enter 'p' to make predictions interactively")

if __name__ == "__main__":
    main()
