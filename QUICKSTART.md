# FL-BAGAN 빠른 시작 가이드

## 🚀 5분 안에 시작하기

### 설치

```bash
pip install torch numpy scikit-learn scipy matplotlib seaborn
```

### 기본 예제

```python
import torch
from fl_bagan_framework import FLBAGANFramework

# 1. 데이터 준비 (불균형 데이터)
data = torch.randn(1000, 28)
labels = torch.cat([
    torch.zeros(900, dtype=torch.long),   # 클래스 0: 900개
    torch.ones(100, dtype=torch.long)     # 클래스 1: 100개
])

# 2. 프레임워크 초기화
framework = FLBAGANFramework(
    data=data,
    labels=labels,
    num_clients=5,
    device='cuda'  # 또는 'cpu'
)

# 3. 학습 실행
framework.run_fl_bagan_rounds(
    num_rounds=3,
    ae_epochs=20,
    gan_epochs=10
)

print("✓ 학습 완료!")
```

---

## 📊 생성된 데이터 평가

```python
from fl_bagan_evaluator import GeneratedDataEvaluator, DataVisualizer

# 클라이언트에서 생성된 데이터 추출
client = framework.server.clients[0]
real_data = client.data  # 원본 데이터
# 생성된 데이터는 적대학습 후 생성됨

# 평가
evaluator = GeneratedDataEvaluator(real_data, generated_data)
report = evaluator.get_summary_report()

print("평가 지표:")
for metric, value in report.items():
    print(f"  {metric}: {value:.4f}")

# 시각화
visualizer = DataVisualizer()
visualizer.plot_distribution_comparison(real_data, generated_data)
visualizer.plot_pca(real_data, generated_data)
visualizer.plot_tsne(real_data, generated_data)
```

---

## 🔧 주요 하이퍼파라미터

| 파라미터 | 설명 | 권장값 | 범위 |
|---------|------|-------|------|
| `num_clients` | 로컬 클라이언트 개수 | 5 | 3-10 |
| `latent_dim` | 잠재 공간 차원 | 32 | 16-64 |
| `num_rounds` | 라운드 수 | 3 | 1-10 |
| `ae_epochs` | 오토인코더 에포크 | 20 | 10-50 |
| `gan_epochs` | GAN 에포크 (라운드당) | 10 | 5-30 |
| `target_multiplier` | 생성 데이터량 | 1.0 | 0.5-2.0 |

---

## 💡 사용 시나리오별 설정

### 시나리오 1: 빠른 테스트
```python
framework.run_fl_bagan_rounds(
    num_rounds=1,
    ae_epochs=5,
    gan_epochs=5,
    target_multiplier=0.5
)
```

### 시나리오 2: 표준 학습
```python
framework.run_fl_bagan_rounds(
    num_rounds=3,
    ae_epochs=20,
    gan_epochs=10,
    target_multiplier=1.0
)
```

### 시나리오 3: 고품질 생성
```python
framework.run_fl_bagan_rounds(
    num_rounds=5,
    ae_epochs=50,
    gan_epochs=30,
    target_multiplier=0.8
)
```

---

## 📈 결과 확인

### 생성된 데이터 확인
```python
for client in framework.server.clients:
    print(f"Client {client.client_id}:")
    print(f"  전체 데이터: {client.data.shape}")
    print(f"  레이블 분포: {client.labels.unique()}")
```

### 성능 지표
```python
from fl_bagan_evaluator import GeneratedDataEvaluator, PerformanceTracker

# 각 라운드 성능 추적
tracker = PerformanceTracker()

for round_num in range(1, 4):
    # ... 라운드 학습 ...
    evaluator = GeneratedDataEvaluator(real_data, generated_data)
    
    tracker.record_round(
        round_num=round_num,
        inception=evaluator.compute_inception_score(),
        fid=evaluator.compute_fid_score(),
        coverage=evaluator.compute_coverage_score()
    )

tracker.plot_training_history()
```

---

## 🎓 실제 데이터셋 예제

### MNIST 불균형 버전
```python
from torchvision import datasets, transforms
import torch

# MNIST 로드
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

trainset = datasets.MNIST(root='./data', train=True, 
                         download=True, transform=transform)

# 클래스 0과 1만 선택 및 불균형 생성
mask = (trainset.targets == 0) | (trainset.targets == 1)
data = trainset.data[mask].float() / 255.0
labels = trainset.targets[mask]

# 불균형: 0은 모두, 1은 100개만
data_0 = data[labels == 0]
data_1 = data[labels == 1][:100]

data = torch.cat([data_0, data_1], dim=0)
labels = torch.cat([
    torch.zeros(len(data_0), dtype=torch.long),
    torch.ones(len(data_1), dtype=torch.long)
], dim=0)

# Flatten
data = data.view(data.size(0), -1)

# FL-BAGAN 실행
framework = FLBAGANFramework(
    data=data,
    labels=labels,
    num_clients=5,
    latent_dim=32,
    device='cuda'
)

framework.run_fl_bagan_rounds(num_rounds=5)
```

---

## 🐛 일반적인 문제 해결

### Q1: CUDA out of memory 에러
```python
# 배치 크기 감소
framework.server.clients[0].adversarial_training(
    epochs=10, 
    batch_size=16  # 32에서 감소
)

# 또는 클라이언트 수 감소
framework = FLBAGANFramework(
    data=data, labels=labels,
    num_clients=3  # 5에서 감소
)
```

### Q2: Generator 손실이 증가함
```python
# 학습률 조정 (코드 수정 필요)
# fl_bagan_framework.py에서 adversarial_training 메소드 내:
optimizer_g = optim.Adam(self.generator.parameters(), 
                        lr=0.0005)  # 0.0002에서 증가
```

### Q3: 생성된 데이터가 이상함
```python
# 더 많은 사전학습
framework.pretrain_autoencoders(epochs=50)

# 더 많은 라운드
framework.run_fl_bagan_rounds(num_rounds=10)
```

---

## 📚 다음 단계

1. **고급 커스터마이징**: [FL_BAGAN_GUIDE.md](FL_BAGAN_GUIDE.md) 참고
2. **평가 및 분석**: [fl_bagan_evaluator.py](fl_bagan_evaluator.py) 활용
3. **자신의 데이터**: 실제 불균형 데이터셋으로 테스트

---

## 📞 자주 묻는 질문

**Q: 몇 개 클라이언트를 설정해야 하나요?**
A: 일반적으로 3-10개가 좋습니다. 더 많을수록 분산이 높아집니다.

**Q: 생성 데이터량은 어떻게 조정하나요?**
A: `target_multiplier` 파라미터를 사용합니다:
- 1.0: 소수 클래스를 다수 클래스 수준으로
- 0.5: 절반만 생성
- 2.0: 2배 생성

**Q: 얼마나 많은 라운드가 필요한가요?**
A: 보통 3-5라운드면 충분합니다. 더 많으면 과생성 위험이 있습니다.

**Q: 생성된 데이터의 품질을 어떻게 확인하나요?**
A: 평가 도구를 사용합니다:
```python
evaluator = GeneratedDataEvaluator(real_data, generated_data)
print(f"FID Score: {evaluator.compute_fid_score()}")
print(f"Coverage: {evaluator.compute_coverage_score()}")
```

---

## 🎯 체크리스트

- [ ] PyTorch 설치
- [ ] 불균형 데이터 준비
- [ ] 프레임워크 초기화
- [ ] 학습 실행
- [ ] 결과 평가
- [ ] 생성된 데이터 확인

---

## 📞 피드백

문제나 개선 사항이 있으면 알려주세요! 🚀
