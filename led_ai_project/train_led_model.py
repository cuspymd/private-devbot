import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime
import json

from data_preprocessor import LEDDataPreprocessor
from led_profile_model import LEDProfileGenerator, LEDProfileDiscriminator

class LEDDataset(Dataset):
    """LED 데이터셋 클래스"""
    def __init__(self, input_data_path, output_data_dir, preprocessor=None):
        self.input_df = pd.read_csv(input_data_path)
        self.output_data_dir = output_data_dir
        self.preprocessor = preprocessor or LEDDataPreprocessor()
        
        # 전처리
        self.features = self.preprocessor.preprocess_input_data(self.input_df, fit=True)
        self.preprocessor.save_encoders('encoders.pkl')
        
    def __len__(self):
        return len(self.input_df)
    
    def __getitem__(self, idx):
        # 입력 특성
        features = torch.FloatTensor(self.features[idx])
        
        # 출력 이미지 로드
        sample_id = idx + 1  # 1부터 시작한다고 가정
        xyz_images = self.preprocessor.load_xyz_images(self.output_data_dir, sample_id)
        xyz_tensor = torch.FloatTensor(xyz_images)
        
        # 정규화 (0-1 범위)
        xyz_tensor = xyz_tensor / xyz_tensor.max() if xyz_tensor.max() > 0 else xyz_tensor
        
        return features, xyz_tensor

class LEDTrainer:
    """LED 모델 학습 클래스"""
    def __init__(self, model_config=None, training_config=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # 모델 설정
        self.model_config = model_config or {
            'condition_dim': 6,
            'embed_dim': 256
        }
        
        # 학습 설정
        self.training_config = training_config or {
            'batch_size': 4,
            'learning_rate': 0.0001,
            'num_epochs': 100,
            'use_adversarial': False,  # 단순한 MSE 손실만 사용
            'save_interval': 10,
            'validation_split': 0.2
        }
        
        # 모델 초기화
        self.generator = LEDProfileGenerator(self.model_config['condition_dim']).to(self.device)
        
        if self.training_config['use_adversarial']:
            self.discriminator = LEDProfileDiscriminator(self.model_config['condition_dim']).to(self.device)
            self.d_optimizer = optim.Adam(self.discriminator.parameters(), lr=self.training_config['learning_rate'])
        else:
            self.discriminator = None
            
        # 옵티마이저
        self.g_optimizer = optim.Adam(self.generator.parameters(), lr=self.training_config['learning_rate'])
        
        # 손실 함수
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        
        # 학습 기록
        self.train_losses = []
        self.val_losses = []
        
    def prepare_data(self, input_data_path, output_data_dir):
        """데이터 준비"""
        dataset = LEDDataset(input_data_path, output_data_dir)
        
        # Train/Validation 분할
        val_size = int(len(dataset) * self.training_config['validation_split'])
        train_size = len(dataset) - val_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        # DataLoader 생성
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=self.training_config['batch_size'],
            shuffle=True,
            num_workers=2
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.training_config['batch_size'],
            shuffle=False,
            num_workers=2
        )
        
        print(f"Training samples: {train_size}")
        print(f"Validation samples: {val_size}")
        
    def train_epoch(self):
        """한 에폭 학습"""
        self.generator.train()
        if self.discriminator:
            self.discriminator.train()
            
        total_g_loss = 0.0
        total_d_loss = 0.0
        
        for batch_idx, (conditions, real_images) in enumerate(tqdm(self.train_loader, desc="Training")):
            conditions = conditions.to(self.device)
            real_images = real_images.to(self.device)
            batch_size = conditions.size(0)
            
            # Generator 학습
            self.g_optimizer.zero_grad()
            
            generated_images = self.generator(conditions)
            
            # MSE 손실 (주 손실)
            mse_loss = self.mse_loss(generated_images, real_images)
            g_loss = mse_loss
            
            # Adversarial 손실 (선택적)
            if self.discriminator:
                fake_pred = self.discriminator(generated_images, conditions)
                real_labels = torch.ones_like(fake_pred).to(self.device)
                adv_loss = self.bce_loss(fake_pred, real_labels)
                g_loss = mse_loss + 0.1 * adv_loss  # 가중치 적용
                
                # Discriminator 학습
                self.d_optimizer.zero_grad()
                
                # Real 이미지
                real_pred = self.discriminator(real_images, conditions)
                real_loss = self.bce_loss(real_pred, real_labels)
                
                # Fake 이미지
                fake_labels = torch.zeros_like(fake_pred).to(self.device)
                fake_loss = self.bce_loss(fake_pred.detach(), fake_labels)
                
                d_loss = (real_loss + fake_loss) / 2
                d_loss.backward()
                self.d_optimizer.step()
                
                total_d_loss += d_loss.item()
            
            g_loss.backward()
            self.g_optimizer.step()
            
            total_g_loss += g_loss.item()
            
        avg_g_loss = total_g_loss / len(self.train_loader)
        avg_d_loss = total_d_loss / len(self.train_loader) if self.discriminator else 0.0
        
        return avg_g_loss, avg_d_loss
    
    def validate(self):
        """검증"""
        self.generator.eval()
        total_val_loss = 0.0
        
        with torch.no_grad():
            for conditions, real_images in tqdm(self.val_loader, desc="Validating"):
                conditions = conditions.to(self.device)
                real_images = real_images.to(self.device)
                
                generated_images = self.generator(conditions)
                val_loss = self.mse_loss(generated_images, real_images)
                total_val_loss += val_loss.item()
        
        avg_val_loss = total_val_loss / len(self.val_loader)
        return avg_val_loss
    
    def save_checkpoint(self, epoch, save_dir='checkpoints'):
        """체크포인트 저장"""
        os.makedirs(save_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': self.generator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'model_config': self.model_config,
            'training_config': self.training_config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        if self.discriminator:
            checkpoint['discriminator_state_dict'] = self.discriminator.state_dict()
            checkpoint['d_optimizer_state_dict'] = self.d_optimizer.state_dict()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(save_dir, f'led_model_epoch_{epoch}_{timestamp}.pth')
        torch.save(checkpoint, save_path)
        
        # 최신 모델도 별도 저장
        latest_path = os.path.join(save_dir, 'latest_model.pth')
        torch.save(checkpoint, latest_path)
        
        print(f"Checkpoint saved: {save_path}")
    
    def plot_losses(self, save_path='training_curves.png'):
        """학습 곡선 시각화"""
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training/Validation Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Training curves saved: {save_path}")
    
    def train(self, input_data_path, output_data_dir):
        """전체 학습 프로세스"""
        print("=== LED Profile Model Training ===")
        
        # 데이터 준비
        print("Preparing data...")
        self.prepare_data(input_data_path, output_data_dir)
        
        # 학습 시작
        print("Starting training...")
        best_val_loss = float('inf')
        
        for epoch in range(1, self.training_config['num_epochs'] + 1):
            print(f"\nEpoch {epoch}/{self.training_config['num_epochs']}")
            
            # 학습
            train_g_loss, train_d_loss = self.train_epoch()
            
            # 검증
            val_loss = self.validate()
            
            # 기록
            self.train_losses.append(train_g_loss)
            self.val_losses.append(val_loss)
            
            # 로그 출력
            print(f"Train G Loss: {train_g_loss:.6f}")
            if self.discriminator:
                print(f"Train D Loss: {train_d_loss:.6f}")
            print(f"Val Loss: {val_loss:.6f}")
            
            # 최고 성능 모델 저장
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, 'checkpoints')
                print(f"New best model saved! Val Loss: {val_loss:.6f}")
            
            # 정기 체크포인트 저장
            if epoch % self.training_config['save_interval'] == 0:
                self.save_checkpoint(epoch, 'checkpoints')
        
        # 최종 결과 저장
        self.save_checkpoint(self.training_config['num_epochs'], 'checkpoints')
        self.plot_losses()
        
        print("Training completed!")
        print(f"Best validation loss: {best_val_loss:.6f}")

# 실행 스크립트
if __name__ == "__main__":
    # 설정
    model_config = {
        'condition_dim': 6,
        'embed_dim': 256
    }
    
    training_config = {
        'batch_size': 2,  # 개인 PC용 작은 배치 크기
        'learning_rate': 0.0001,
        'num_epochs': 50,  # 테스트용 적은 에폭
        'use_adversarial': False,  # 단순한 MSE 손실만
        'save_interval': 10,
        'validation_split': 0.2
    }
    
    # 트레이너 생성
    trainer = LEDTrainer(model_config, training_config)
    
    # 데이터 경로 (실제 경로로 수정 필요)
    input_data_path = 'led_input_data.csv'
    output_data_dir = 'led_output_images/'
    
    # 학습 시작
    try:
        trainer.train(input_data_path, output_data_dir)
    except Exception as e:
        print(f"Training error: {e}")
        print("Please check data paths and formats.")