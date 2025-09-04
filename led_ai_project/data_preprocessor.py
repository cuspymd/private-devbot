import numpy as np
import pandas as pd
import os
import re
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle

class LEDDataPreprocessor:
    def __init__(self):
        self.led_size_encoder = LabelEncoder()
        self.led_color_encoder = LabelEncoder()
        self.optical_combo_encoder = LabelEncoder()
        self.lens_encoder = LabelEncoder()
        self.optical_distance_scaler = StandardScaler()
        self.is_fitted = False
    
    def parse_optical_combo(self, optical_combo):
        """광학조합에서 숫자 값을 추출 (예: DP2.2T -> 2.2)"""
        match = re.search(r'DP(\d+\.?\d*)T', optical_combo)
        if match:
            return float(match.group(1))
        return 0.0
    
    def preprocess_input_data(self, df, fit=True):
        """입력 데이터 전처리"""
        processed_data = df.copy()
        
        # 광학조합에서 숫자 추출
        processed_data['optical_combo_numeric'] = processed_data['광학조합'].apply(self.parse_optical_combo)
        
        if fit:
            # 인코더 학습
            self.led_size_encoder.fit(processed_data['LED 크기'])
            self.led_color_encoder.fit(processed_data['LED 색'])
            self.optical_combo_encoder.fit(processed_data['광학조합'])
            self.lens_encoder.fit(processed_data['Lens 유무'])
            self.optical_distance_scaler.fit(processed_data[['광학거리']])
            self.is_fitted = True
        
        # 인코딩
        encoded_data = {
            'led_size': self.led_size_encoder.transform(processed_data['LED 크기']),
            'led_color': self.led_color_encoder.transform(processed_data['LED 색']),
            'optical_distance': self.optical_distance_scaler.transform(processed_data[['광학거리']]).flatten(),
            'optical_combo': self.optical_combo_encoder.transform(processed_data['광학조합']),
            'optical_combo_numeric': processed_data['optical_combo_numeric'].values,
            'lens': self.lens_encoder.transform(processed_data['Lens 유무'])
        }
        
        # 최종 특성 벡터 생성 (6차원)
        features = np.column_stack([
            encoded_data['led_size'],
            encoded_data['led_color'], 
            encoded_data['optical_distance'],
            encoded_data['optical_combo'],
            encoded_data['optical_combo_numeric'],
            encoded_data['lens']
        ])
        
        return features
    
    def load_output_image(self, filepath):
        """출력 이미지 텍스트 파일 로드"""
        data = []
        with open(filepath, 'r') as f:
            lines = f.readlines()
            
        # 첫 번째 줄은 컬럼 인덱스, 건너뛰기
        for line in lines[1:]:
            parts = line.strip().split()
            row_idx = int(parts[0])  # 첫 번째는 row 인덱스
            row_data = []
            
            for val in parts[1:]:  # 나머지는 데이터
                if val == 'under':
                    row_data.append(0.0)
                else:
                    row_data.append(float(val))
            data.append(row_data)
        
        return np.array(data, dtype=np.float32)
    
    def load_xyz_images(self, data_dir, sample_id):
        """X, Y, Z 이미지 로드"""
        x_path = os.path.join(data_dir, f'X_{sample_id:02d}.txt')
        y_path = os.path.join(data_dir, f'Y_{sample_id:02d}.txt')
        z_path = os.path.join(data_dir, f'Z_{sample_id:02d}.txt')
        
        x_img = self.load_output_image(x_path)
        y_img = self.load_output_image(y_path)
        z_img = self.load_output_image(z_path)
        
        # (3, 980, 980) 형태로 스택
        xyz_stack = np.stack([x_img, y_img, z_img], axis=0)
        return xyz_stack
    
    def save_encoders(self, save_path='encoders.pkl'):
        """인코더 저장"""
        encoders = {
            'led_size_encoder': self.led_size_encoder,
            'led_color_encoder': self.led_color_encoder,
            'optical_combo_encoder': self.optical_combo_encoder,
            'lens_encoder': self.lens_encoder,
            'optical_distance_scaler': self.optical_distance_scaler,
            'is_fitted': self.is_fitted
        }
        with open(save_path, 'wb') as f:
            pickle.dump(encoders, f)
    
    def load_encoders(self, load_path='encoders.pkl'):
        """인코더 로드"""
        with open(load_path, 'rb') as f:
            encoders = pickle.load(f)
        
        self.led_size_encoder = encoders['led_size_encoder']
        self.led_color_encoder = encoders['led_color_encoder']
        self.optical_combo_encoder = encoders['optical_combo_encoder']
        self.lens_encoder = encoders['lens_encoder']
        self.optical_distance_scaler = encoders['optical_distance_scaler']
        self.is_fitted = encoders['is_fitted']

# 사용 예제
if __name__ == "__main__":
    # 예제 데이터
    sample_data = pd.DataFrame({
        'LED 크기': ['400x220um', '400x220um', '400x220um'],
        'LED 색': ['Blue', 'Blue', 'Blue'],
        '광학거리': [3, 7, 14],
        '광학조합': ['DP2.2T/QD/DBEF', 'DP2.2T/QD/DBEF', 'DP2.5T/QD/DBEF'],
        'Lens 유무': ['X', 'X', 'X']
    })
    
    preprocessor = LEDDataPreprocessor()
    features = preprocessor.preprocess_input_data(sample_data, fit=True)
    print("입력 특성 차원:", features.shape)
    print("전처리된 특성:\n", features)