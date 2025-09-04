# TV 패널 LED 광프로파일 AI 모델 개발 가이드
## HW 엔지니어를 위한 완전한 단계별 가이드

### 목차
1. [개발 환경 구축](#1-개발-환경-구축)
2. [데이터 준비](#2-데이터-준비)
3. [모델 학습](#3-모델-학습)
4. [모델 추론 사용법](#4-모델-추론-사용법)
5. [문제 해결](#5-문제-해결)

---

## 1. 개발 환경 구축

### 1.1 Python 설치 (Windows 기준)

1. **Python 다운로드**
   - https://www.python.org/downloads/ 에서 Python 3.8 이상 다운로드
   - 설치 시 "Add Python to PATH" 체크 필수

2. **설치 확인**
   - 명령 프롬프트(cmd) 열기
   ```cmd
   python --version
   pip --version
   ```

### 1.2 필수 패키지 설치

**프로젝트 폴더로 이동 후 명령 프롬프트에서 실행**:
```cmd
cd led_ai_project
pip install -r requirements.txt
```

**GPU 버전 PyTorch 수동 설치 (필요한 경우)**:
```cmd
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**GPU 확인**:
```python
python -c "import torch; print('GPU 사용 가능:', torch.cuda.is_available())"
```

### 1.3 프로젝트 폴더 구조 생성

다음과 같은 폴더 구조를 만드세요:
```
led_ai_project/
├── data_preprocessor.py
├── led_profile_model.py
├── train_led_model.py
├── inference_led_model.py
├── led_input_data.csv          # 입력 데이터 (직접 생성)
├── led_output_images/          # 출력 이미지 폴더 (직접 생성)
│   ├── X_01.txt
│   ├── Y_01.txt
│   ├── Z_01.txt
│   └── ...
├── checkpoints/                # 학습된 모델 저장 폴더 (자동 생성)
└── output_images/              # 예측 결과 저장 폴더 (자동 생성)
```

---

## 2. 데이터 준비

### 2.1 입력 데이터 준비

**led_input_data.csv** 파일을 만드세요:

```csv
LED 크기,LED 색,광학거리,광학조합,Lens 유무
400x220um,Blue,3,DP2.2T/QD/DBEF,X
400x220um,Blue,7,DP2.2T/QD/DBEF,X
400x220um,Blue,14,DP2.5T/QD/DBEF,X
400x220um,Red,3,DP2.2T/QD/DBEF,X
400x220um,Red,7,DP2.2T/QD/DBEF,X
```

**주의사항**:
- CSV 파일은 Excel에서 만든 후 "CSV UTF-8" 형식으로 저장
- 광학조합의 숫자 부분(2.2, 2.5 등)은 정확히 유지

### 2.2 출력 이미지 데이터 준비

**led_output_images/** 폴더에 다음 형식으로 파일들을 저장:

- `X_01.txt`, `Y_01.txt`, `Z_01.txt` (첫 번째 샘플)
- `X_02.txt`, `Y_02.txt`, `Z_02.txt` (두 번째 샘플)
- ...

**텍스트 파일 형식 예제 (X_01.txt)**:
```
  0 1 2 3 4 ... 978 979
0 7.66 under under 1.23 ... 1.22 under
1 under under under 2.45 ... 7.70 under
2 under under under under ... under under
...
978 under under under under ... under under
979 under under under under ... under under
```

**데이터 준비 팁**:
- 각 행의 첫 번째 숫자는 행 인덱스
- 첫 번째 줄은 컬럼 인덱스
- 매우 작은 값(거의 0)은 "under"로 표시
- 각 값들은 공백(space)으로 구분

---

## 3. 모델 학습

### 3.1 학습 시작

**명령 프롬프트에서 프로젝트 폴더로 이동 후**:
```cmd
cd led_ai_project
python train_led_model.py
```

### 3.2 학습 과정 모니터링

**학습 중 표시되는 정보**:
```
=== LED Profile Model Training ===
Using device: cuda
Preparing data...
Training samples: 16
Validation samples: 4
Starting training...

Epoch 1/50
Training: 100%|████████| 4/4 [00:12<00:00,  3.12s/it]
Validating: 100%|████████| 1/1 [00:01<00:00,  1.23s/it]
Train G Loss: 0.234567
Val Loss: 0.198765
New best model saved! Val Loss: 0.198765
```

**정상 학습 여부 확인**:
- Loss 값이 점진적으로 감소해야 함
- GPU를 사용 중이라면 "Using device: cuda" 표시
- 매 10 에폭마다 체크포인트 저장

### 3.3 학습 설정 수정

**train_led_model.py** 파일의 하단 부분에서 설정 변경 가능:

```python
# 학습 설정 수정
training_config = {
    'batch_size': 2,        # GPU 메모리 부족시 1로 변경
    'learning_rate': 0.0001,
    'num_epochs': 100,      # 더 많은 학습이 필요하면 증가
    'use_adversarial': False,
    'save_interval': 10,
    'validation_split': 0.2
}
```

---

## 4. 모델 추론 사용법

### 4.1 단일 예측

**명령 프롬프트에서**:
```cmd
python inference_led_model.py
```

### 4.2 사용자 지정 예측

**inference_led_model.py** 파일을 수정하여 원하는 조건 입력:

```python
# 원하는 LED 조건 입력
result = engine.predict_single(
    led_size='400x220um',
    led_color='Blue', 
    optical_distance=10,               # 원하는 값
    optical_combo='DP2.3T/QD/DBEF',    # 원하는 조합
    lens='O'                           # O 또는 X
)
```

### 4.3 결과 확인

**추론 후 생성되는 파일들**:
- `output_images/X_01.txt` - X 프로파일 결과
- `output_images/Y_01.txt` - Y 프로파일 결과  
- `output_images/Z_01.txt` - Z 프로파일 결과
- `prediction_result.png` - 시각화 이미지

---

## 5. 문제 해결

### 5.1 일반적인 오류들

**Q: "CUDA out of memory" 오류**
```
A: train_led_model.py에서 batch_size를 1로 변경
   training_config = {'batch_size': 1, ...}
```

**Q: "encoders.pkl not found" 오류**
```
A: 학습을 먼저 완료해야 함. train_led_model.py 실행
```

**Q: "No module named 'torch'" 오류**
```
A: pip install torch 재실행 또는 파이썬 환경 확인
```

### 5.2 데이터 문제 해결

**Q: 학습 데이터가 부족한 경우**
```
A: 최소 20-30개 샘플 권장. 부족하면 data augmentation 고려
```

**Q: 텍스트 파일 파싱 오류**
```
A: 
1. 파일 인코딩을 UTF-8로 저장
2. 첫 줄이 컬럼 헤더인지 확인
3. 공백으로만 구분되어 있는지 확인
```

### 5.3 성능 최적화

**학습 속도가 느린 경우**:
1. GPU 드라이버 최신 버전 설치
2. CUDA 버전 확인 및 PyTorch 재설치
3. 배치 크기 조정

**예측 정확도가 낮은 경우**:
1. 더 많은 학습 데이터 수집
2. 에폭 수 증가 (num_epochs = 200)
3. 다양한 LED 조건의 데이터 추가

---

## 6. 실제 사용 워크플로우

### 6.1 일상적인 사용 과정

1. **새로운 LED 조건 입력**
   ```python
   # inference_led_model.py 수정
   result = engine.predict_single(
       led_size='새로운크기',
       led_color='새로운색상', 
       optical_distance=새로운거리,
       optical_combo='새로운조합',
       lens='새로운설정'
   )
   ```

2. **추론 실행**
   ```cmd
   python inference_led_model.py
   ```

3. **결과 활용**
   - `output_images/` 폴더의 텍스트 파일들을 기존 시뮬레이션 도구에 입력
   - 시각화 이미지로 빠른 확인

### 6.2 모델 업데이트

**새로운 실험 데이터가 생겼을 때**:

1. CSV 파일에 새로운 행 추가
2. 해당하는 X, Y, Z 텍스트 파일 추가
3. 재학습 실행: `python train_led_model.py`

---

## 7. 추가 도구 및 팁

### 7.1 학습 과정 시각화

학습이 끝나면 `training_curves.png` 파일이 생성됩니다. 이 그래프로 학습 상태를 확인할 수 있습니다.

### 7.2 배치 처리

여러 LED 조건을 한 번에 처리하려면:
```python
# CSV 파일로 여러 조건 준비
batch_results = engine.predict_batch('multiple_conditions.csv')
```

### 7.3 모델 성능 모니터링

```python
# 예측 품질 확인 코드
print(f"예측 이미지 최대값: {result['X'].max():.4f}")
print(f"예측 이미지 평균값: {result['X'].mean():.4f}")
```

---

**이 가이드를 따라하면 Python 경험이 없는 HW 엔지니어도 AI 모델을 성공적으로 학습시키고 활용할 수 있습니다!**