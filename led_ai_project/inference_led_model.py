import torch
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from datetime import datetime

from data_preprocessor import LEDDataPreprocessor
from led_profile_model import LEDProfileGenerator

class LEDInferenceEngine:
    """LED 모델 추론 엔진"""
    
    def __init__(self, model_path='checkpoints/latest_model.pth', encoders_path='encoders.pkl'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 모델 로드
        print("Loading model...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 설정 로드
        self.model_config = checkpoint.get('model_config', {'condition_dim': 6})
        
        # 모델 초기화 및 가중치 로드
        self.generator = LEDProfileGenerator(self.model_config['condition_dim'])
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.generator.to(self.device)
        self.generator.eval()
        
        # 전처리기 로드
        print("Loading preprocessors...")
        self.preprocessor = LEDDataPreprocessor()
        if os.path.exists(encoders_path):
            self.preprocessor.load_encoders(encoders_path)
        else:
            print(f"Warning: Encoders file {encoders_path} not found!")
        
        print(f"Model loaded successfully on {self.device}")
    
    def predict_single(self, led_size, led_color, optical_distance, optical_combo, lens):
        """단일 LED 조건에 대한 예측"""
        
        # 입력 데이터 준비
        input_data = pd.DataFrame({
            'LED 크기': [led_size],
            'LED 색': [led_color],
            '광학거리': [optical_distance],
            '광학조합': [optical_combo],
            'Lens 유무': [lens]
        })
        
        # 전처리
        features = self.preprocessor.preprocess_input_data(input_data, fit=False)
        features_tensor = torch.FloatTensor(features).to(self.device)
        
        # 추론
        with torch.no_grad():
            predicted_images = self.generator(features_tensor)  # (1, 3, 980, 980)
        
        # CPU로 이동 및 numpy 변환
        predicted_images = predicted_images.cpu().numpy()[0]  # (3, 980, 980)
        
        # X, Y, Z 분리
        x_profile = predicted_images[0]  # (980, 980)
        y_profile = predicted_images[1]  # (980, 980)
        z_profile = predicted_images[2]  # (980, 980)
        
        return {
            'X': x_profile,
            'Y': y_profile, 
            'Z': z_profile,
            'input_conditions': input_data.iloc[0].to_dict()
        }
    
    def predict_batch(self, input_csv_path):
        """배치 예측"""
        input_df = pd.read_csv(input_csv_path)
        
        # 전처리
        features = self.preprocessor.preprocess_input_data(input_df, fit=False)
        features_tensor = torch.FloatTensor(features).to(self.device)
        
        # 추론
        with torch.no_grad():
            predicted_images = self.generator(features_tensor)  # (N, 3, 980, 980)
        
        # CPU로 이동 및 numpy 변환
        predicted_images = predicted_images.cpu().numpy()
        
        results = []
        for i, row in input_df.iterrows():
            result = {
                'X': predicted_images[i, 0],  # (980, 980)
                'Y': predicted_images[i, 1],  # (980, 980)
                'Z': predicted_images[i, 2],  # (980, 980)
                'input_conditions': row.to_dict()
            }
            results.append(result)
        
        return results
    
    def save_output_images(self, prediction_result, output_dir='output_images', sample_id=1):
        """예측 결과를 텍스트 파일로 저장"""
        os.makedirs(output_dir, exist_ok=True)
        
        x_profile = prediction_result['X']
        y_profile = prediction_result['Y']  
        z_profile = prediction_result['Z']
        
        # X, Y, Z 각각 저장
        for profile_name, profile_data in [('X', x_profile), ('Y', y_profile), ('Z', z_profile)]:
            filename = f"{profile_name}_{sample_id:02d}.txt"
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w') as f:
                # 컬럼 인덱스 헤더 작성
                header = "  " + " ".join([str(i) for i in range(980)])
                f.write(header + "\n")
                
                # 각 행 데이터 작성
                for row_idx in range(980):
                    row_data = []
                    for col_idx in range(980):
                        value = profile_data[row_idx, col_idx]
                        if value < 1e-6:  # 매우 작은 값은 "under"로 표시
                            row_data.append("under")
                        else:
                            row_data.append(f"{value:.2f}")
                    
                    line = f"{row_idx} " + " ".join(row_data)
                    f.write(line + "\n")
            
            print(f"Saved: {filepath}")
    
    def visualize_results(self, prediction_result, save_path=None, show_plot=True):
        """결과 시각화"""
        x_profile = prediction_result['X']
        y_profile = prediction_result['Y']
        z_profile = prediction_result['Z']
        conditions = prediction_result['input_conditions']
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 원본 이미지들
        profiles = [x_profile, y_profile, z_profile]
        titles = ['X Profile', 'Y Profile', 'Z Profile']
        
        for i, (profile, title) in enumerate(zip(profiles, titles)):
            # 원본
            im1 = axes[0, i].imshow(profile, cmap='viridis', aspect='equal')
            axes[0, i].set_title(f'{title}\n(Original)')
            axes[0, i].axis('off')
            plt.colorbar(im1, ax=axes[0, i], fraction=0.046, pad=0.04)
            
            # 중앙부 확대
            center = 490
            crop_size = 100
            cropped = profile[center-crop_size:center+crop_size, center-crop_size:center+crop_size]
            im2 = axes[1, i].imshow(cropped, cmap='viridis', aspect='equal')
            axes[1, i].set_title(f'{title}\n(Center Crop)')
            axes[1, i].axis('off')
            plt.colorbar(im2, ax=axes[1, i], fraction=0.046, pad=0.04)
        
        # 조건 정보 텍스트
        condition_text = "\n".join([f"{k}: {v}" for k, v in conditions.items()])
        fig.suptitle(f'LED Light Profile Prediction\n\n{condition_text}', fontsize=12, y=0.95)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()

def create_sample_input():
    """샘플 입력 CSV 생성"""
    sample_data = pd.DataFrame({
        'LED 크기': ['400x220um', '400x220um', '400x220um'],
        'LED 색': ['Blue', 'Blue', 'Blue'],
        '광학거리': [3, 7, 14],
        '광학조합': ['DP2.2T/QD/DBEF', 'DP2.2T/QD/DBEF', 'DP2.5T/QD/DBEF'],
        'Lens 유무': ['X', 'X', 'X']
    })
    sample_data.to_csv('sample_input.csv', index=False)
    print("Sample input CSV created: sample_input.csv")
    return 'sample_input.csv'

# 메인 실행 스크립트
if __name__ == "__main__":
    print("=== LED Profile Model Inference ===")
    
    try:
        # 추론 엔진 초기화
        engine = LEDInferenceEngine()
        
        print("\n1. Single prediction example:")
        # 단일 예측 예제
        result = engine.predict_single(
            led_size='400x220um',
            led_color='Blue', 
            optical_distance=7,
            optical_combo='DP2.2T/QD/DBEF',
            lens='X'
        )
        
        print("Prediction completed!")
        print(f"Output shapes - X: {result['X'].shape}, Y: {result['Y'].shape}, Z: {result['Z'].shape}")
        
        # 결과 저장
        engine.save_output_images(result, 'output_images', sample_id=1)
        engine.visualize_results(result, 'prediction_result.png', show_plot=False)
        
        print("\n2. Batch prediction example:")
        # 배치 예측 예제
        sample_csv = create_sample_input()
        batch_results = engine.predict_batch(sample_csv)
        
        print(f"Batch prediction completed for {len(batch_results)} samples!")
        
        # 배치 결과 저장
        for i, result in enumerate(batch_results):
            engine.save_output_images(result, 'output_images', sample_id=i+1)
            engine.visualize_results(result, f'batch_result_{i+1}.png', show_plot=False)
        
        print("\nInference completed successfully!")
        print("Check the 'output_images/' directory for text files")
        print("Check current directory for visualization images")
        
    except Exception as e:
        print(f"Inference error: {e}")
        print("Please make sure the model is trained and checkpoint files exist.")