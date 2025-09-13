#!/usr/bin/env python3
"""
Test script for the crop prediction model
"""

from crop_prediction import CropPredictor
import pandas as pd

def test_crop_prediction():
    """Test the crop prediction model with sample inputs"""
    
    print("Testing Crop Prediction Model")
    print("=" * 50)
    
    try:
        # Initialize predictor
        predictor = CropPredictor()
        
        # Test cases with different soil and weather conditions
        test_cases = [
            {
                'name': 'Rice-growing conditions',
                'N': 90, 'P': 42, 'K': 43, 'temperature': 20.88, 
                'humidity': 82.0, 'ph': 6.5, 'rainfall': 202.9
            },
            {
                'name': 'Cotton-growing conditions',
                'N': 85, 'P': 58, 'K': 41, 'temperature': 21.77, 
                'humidity': 80.3, 'ph': 7.0, 'rainfall': 226.7
            },
            {
                'name': 'Maize-growing conditions',
                'N': 60, 'P': 55, 'K': 44, 'temperature': 23.0, 
                'humidity': 82.3, 'ph': 7.8, 'rainfall': 264.0
            },
            {
                'name': 'Coffee-growing conditions',
                'N': 74, 'P': 35, 'K': 40, 'temperature': 26.5, 
                'humidity': 80.2, 'ph': 7.0, 'rainfall': 242.9
            },
            {
                'name': 'Custom test case',
                'N': 50, 'P': 30, 'K': 25, 'temperature': 25.0, 
                'humidity': 70.0, 'ph': 6.8, 'rainfall': 150.0
            }
        ]
        
        print("Testing individual predictions:")
        print("-" * 50)
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\nTest Case {i}: {test_case['name']}")
            print(f"Input: N={test_case['N']}, P={test_case['P']}, K={test_case['K']}, "
                  f"Temp={test_case['temperature']}°C, Humidity={test_case['humidity']}%, "
                  f"pH={test_case['ph']}, Rainfall={test_case['rainfall']}mm")
            
            result = predictor.predict_single(
                test_case['N'], test_case['P'], test_case['K'],
                test_case['temperature'], test_case['humidity'],
                test_case['ph'], test_case['rainfall']
            )
            
            print(f"Predicted Crop: {result['predicted_crop']}")
            print(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
            
            # Show top 3 predictions
            sorted_probs = sorted(result['all_probabilities'].items(), 
                                key=lambda x: x[1], reverse=True)[:3]
            print("Top 3 predictions:")
            for j, (crop, prob) in enumerate(sorted_probs, 1):
                print(f"  {j}. {crop}: {prob:.4f} ({prob*100:.2f}%)")
        
        # Test batch prediction
        print("\n" + "=" * 50)
        print("Testing batch predictions:")
        print("-" * 50)
        
        batch_data = []
        for test_case in test_cases[:3]:  # Test first 3 cases
            batch_data.append({
                'N': test_case['N'],
                'P': test_case['P'],
                'K': test_case['K'],
                'temperature': test_case['temperature'],
                'humidity': test_case['humidity'],
                'ph': test_case['ph'],
                'rainfall': test_case['rainfall']
            })
        
        batch_results = predictor.predict_batch(batch_data)
        
        for i, (test_case, result) in enumerate(zip(test_cases[:3], batch_results), 1):
            print(f"\nBatch Test {i}: {test_case['name']}")
            print(f"Predicted Crop: {result['predicted_crop']}")
            print(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        
        # Show feature importance
        print("\n" + "=" * 50)
        print("Feature Importance:")
        print("-" * 50)
        importance = predictor.get_feature_importance()
        if importance is not None:
            print(importance.to_string(index=False))
        
        print("\n" + "=" * 50)
        print("All tests completed successfully!")
        print("=" * 50)
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_crop_prediction()
