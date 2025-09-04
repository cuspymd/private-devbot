import torch
import torch.nn as nn
import torch.nn.functional as F

class ConditionEmbedding(nn.Module):
    """LED 조건을 임베딩하는 모듈"""
    def __init__(self, input_dim=6, embed_dim=256):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(), 
            nn.Linear(256, embed_dim)
        )
        
    def forward(self, x):
        return self.embedding(x)

class DownBlock(nn.Module):
    """U-Net 인코더 블록"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool2d(2)
        
    def forward(self, x):
        skip = self.conv(x)
        x = self.pool(skip)
        return x, skip

class UpBlock(nn.Module):
    """U-Net 디코더 블록"""
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels//2, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels//2 + skip_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x, skip):
        x = self.up(x)
        # skip connection과 크기 맞추기
        if x.size() != skip.size():
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x

class LEDProfileGenerator(nn.Module):
    """LED 광프로파일 생성 모델"""
    def __init__(self, condition_dim=6, embed_dim=256):
        super().__init__()
        
        # 조건 임베딩
        self.condition_embed = ConditionEmbedding(condition_dim, embed_dim)
        
        # 초기 특성맵 생성 (embed_dim -> 64x64 특성맵)
        self.initial_conv = nn.Sequential(
            nn.Linear(embed_dim, 64*64*64),
            nn.ReLU()
        )
        
        # U-Net 인코더
        self.enc1 = DownBlock(64, 128)    # 64x64 -> 32x32
        self.enc2 = DownBlock(128, 256)   # 32x32 -> 16x16  
        self.enc3 = DownBlock(256, 512)   # 16x16 -> 8x8
        self.enc4 = DownBlock(512, 1024)  # 8x8 -> 4x4
        
        # 병목 레이어
        self.bottleneck = nn.Sequential(
            nn.Conv2d(1024, 2048, 3, padding=1),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True),
            nn.Conv2d(2048, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )
        
        # U-Net 디코더
        self.dec4 = UpBlock(1024, 512, 512)   # 4x4 -> 8x8
        self.dec3 = UpBlock(512, 256, 256)    # 8x8 -> 16x16
        self.dec2 = UpBlock(256, 128, 128)    # 16x16 -> 32x32
        self.dec1 = UpBlock(128, 64, 64)      # 32x32 -> 64x64
        
        # 최종 출력 레이어들 (64x64 -> 980x980)
        self.final_upscale = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 64x64 -> 128x128
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),  # 128x128 -> 256x256
            nn.ReLU(),
            nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),   # 256x256 -> 512x512
            nn.ReLU(),
            nn.ConvTranspose2d(8, 4, 4, stride=2, padding=3),    # 512x512 -> 980x980 (패딩 조정)
            nn.ReLU()
        )
        
        # X, Y, Z 각각의 최종 레이어
        self.output_x = nn.Conv2d(4, 1, 1)
        self.output_y = nn.Conv2d(4, 1, 1)  
        self.output_z = nn.Conv2d(4, 1, 1)
        
    def forward(self, conditions):
        batch_size = conditions.size(0)
        
        # 조건 임베딩
        embed = self.condition_embed(conditions)  # (B, embed_dim)
        
        # 초기 특성맵 생성
        x = self.initial_conv(embed)  # (B, 64*64*64)
        x = x.view(batch_size, 64, 64, 64)  # (B, 64, 64, 64)
        
        # U-Net 인코더
        x, skip1 = self.enc1(x)  # (B, 128, 32, 32)
        x, skip2 = self.enc2(x)  # (B, 256, 16, 16)
        x, skip3 = self.enc3(x)  # (B, 512, 8, 8)
        x, skip4 = self.enc4(x)  # (B, 1024, 4, 4)
        
        # 병목
        x = self.bottleneck(x)  # (B, 1024, 4, 4)
        
        # U-Net 디코더
        x = self.dec4(x, skip4)  # (B, 512, 8, 8)
        x = self.dec3(x, skip3)  # (B, 256, 16, 16)
        x = self.dec2(x, skip2)  # (B, 128, 32, 32)
        x = self.dec1(x, skip1)  # (B, 64, 64, 64)
        
        # 최종 업스케일링
        x = self.final_upscale(x)  # (B, 4, 980, 980)
        
        # X, Y, Z 출력 생성
        output_x = torch.sigmoid(self.output_x(x))  # (B, 1, 980, 980)
        output_y = torch.sigmoid(self.output_y(x))  # (B, 1, 980, 980)
        output_z = torch.sigmoid(self.output_z(x))  # (B, 1, 980, 980)
        
        # 3채널로 합치기
        output = torch.cat([output_x, output_y, output_z], dim=1)  # (B, 3, 980, 980)
        
        return output

class LEDProfileDiscriminator(nn.Module):
    """조건부 판별기 (선택적)"""
    def __init__(self, condition_dim=6):
        super().__init__()
        
        # 이미지 인코더
        self.img_conv = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),  # 980x980 -> 490x490
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 490x490 -> 245x245
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  # 245x245 -> 122x122
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(16)  # -> 16x16
        )
        
        # 조건 임베딩
        self.condition_embed = nn.Sequential(
            nn.Linear(condition_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256)
        )
        
        # 분류기
        self.classifier = nn.Sequential(
            nn.Linear(256*16*16 + 256, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )
        
    def forward(self, images, conditions):
        # 이미지 특성 추출
        img_features = self.img_conv(images)  # (B, 256, 16, 16)
        img_features = img_features.view(img_features.size(0), -1)  # (B, 256*16*16)
        
        # 조건 임베딩
        cond_features = self.condition_embed(conditions)  # (B, 256)
        
        # 특성 결합
        combined = torch.cat([img_features, cond_features], dim=1)
        
        # 분류
        output = self.classifier(combined)
        return output

# 모델 생성 함수
def create_model(condition_dim=6):
    """모델 인스턴스 생성"""
    generator = LEDProfileGenerator(condition_dim)
    discriminator = LEDProfileDiscriminator(condition_dim)  # 선택적
    return generator, discriminator

# 모델 정보 출력
if __name__ == "__main__":
    # 모델 생성 및 테스트
    generator, discriminator = create_model()
    
    # 임의 입력으로 테스트
    batch_size = 2
    condition_dim = 6
    
    conditions = torch.randn(batch_size, condition_dim)
    
    # Generator 테스트
    with torch.no_grad():
        generated_images = generator(conditions)
        print(f"Generated images shape: {generated_images.shape}")
        
    # Discriminator 테스트  
    with torch.no_grad():
        disc_output = discriminator(generated_images, conditions)
        print(f"Discriminator output shape: {disc_output.shape}")
        
    # 모델 파라미터 수 출력
    total_params_gen = sum(p.numel() for p in generator.parameters())
    total_params_disc = sum(p.numel() for p in discriminator.parameters())
    
    print(f"Generator parameters: {total_params_gen:,}")
    print(f"Discriminator parameters: {total_params_disc:,}")
    print(f"Total parameters: {total_params_gen + total_params_disc:,}")