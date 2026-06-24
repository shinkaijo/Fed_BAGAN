# FL-BAGAN 프레임워크 - 상세 가이드

## 📋 프레임워크 개요

연합학습(Federated Learning)에 BAGAN(Balanced Generative Adversarial Networks)을 결합하여 
분산된 클라이언트에서 클래스 불균형 문제를 해결하는 프레임워크입니다.

### 전체 파이프라인

```
Step 1: 데이터 분배
  ↓
Step 2: 오토인코더 사전학습
  ↓
Step 3: 오토인코더 가중치로 GAN 초기화
  ↓
Step 4-10 (반복):
  ├─ 4: 적대학습
  ├─ 5: 소수 클래스 데이터 생성
  ├─ 6-7: 모델 평균화 및 배포
  └─ (Step 4로 돌아가기)
```


## 🔧 기본 사용법

### 1. 기본 실행

```python
import torch
from fl_bagan_framework import FLBAGANFramework

# 데이터 준비 (torch.Tensor 형태)
data = torch.randn(1000, 28)  # 1000개 샘플, 28개 특성
labels = torch.cat([
    torch.zeros(900, dtype=torch.long),  # 클래스 0: 900개 (다수)
    torch.ones(100, dtype=torch.long)    # 클래스 1: 100개 (소수)
])

# 프레임워크 초기화
framework = FLBAGANFramework(
    data=data,
    labels=labels,
    num_clients=5,        # 로컬 클라이언트 개수
    latent_dim=32,        # 잠재 공간 차원
    device='cuda'         # GPU 사용
)

# 학습 실행
framework.run_fl_bagan_rounds(
    num_rounds=3,              # 3라운드 실행
    ae_epochs=20,              # 오토인코더 사전학습 에포크
    gan_epochs=10,             # 각 라운드 GAN 학습 에포크
    target_multiplier=1.0      # 생성 데이터량 (다수 클래스의 배수)
)
```

### 2. GPU 사용

```python
import torch

# GPU 자동 감지
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

framework = FLBAGANFramework(
    data=data,
    labels=labels,
    num_clients=5,
    device=device
)
```


## 📊 각 구성 요소 상세 설명

### AutoEncoder (오토인코더)

**역할**: 데이터의 효율적인 표현 학습

```python
from fl_bagan_framework import AutoEncoder

# 오토인코더 생성
ae = AutoEncoder(input_dim=28, latent_dim=32)

# 순전파
latent = ae.encode(data)           # 인코딩
reconstruction = ae.decode(latent)  # 디코딩
```

**수정 방법**:
```python
class CustomAutoEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        
        # 더 깊은 네트워크
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
            nn.Sigmoid()
        )
```

---

### Generator (생성기)

**역할**: 소수 클래스 데이터 생성

**특징**:
- 잠재 공간에서 실제 데이터 공간으로 변환
- BatchNorm으로 학습 안정화
- 오토인코더 가중치로 초기화

```python
from fl_bagan_framework import Generator

# 생성기 생성
generator = Generator(latent_dim=32, output_dim=28)

# 데이터 생성
z = torch.randn(100, 32)  # 100개 샘플, 32차원 잠재 벡터
fake_data = generator(z)   # (100, 28)
```

---

### Discriminator (판별기)

**역할**: 실제 vs 생성 데이터 판별

**특징**:
- LeakyReLU로 Gradient 흐름 개선
- Dropout으로 과적합 방지
- Sigmoid로 확률 출력

```python
from fl_bagan_framework import Discriminator

# 판별기 생성
discriminator = Discriminator(input_dim=28)

# 판별
real_score = discriminator(real_data)   # 0~1 확률
fake_score = discriminator(fake_data)   # 0~1 확률
```

---

### LocalClient (로컬 클라이언트)

**역할**: 각 클라이언트에서 로컬 학습 수행

```python
from fl_bagan_framework import LocalClient

# 클라이언트 생성
client = LocalClient(
    client_id=0,
    data=local_data,
    labels=local_labels,
    latent_dim=32,
    device='cuda'
)

# Step 2: 오토인코더 사전학습
ae = client.pretrain_autoencoder(epochs=20, batch_size=32)

# Step 3: GAN 초기화 (오토인코더 가중치 활용)
client.initialize_gan(init_with_ae=True)

# Step 4: 적대학습
client.adversarial_training(epochs=10, batch_size=32)

# Step 5: 소수 클래스 데이터 생성
generated_data, generated_labels = client.generate_minority_class_data(
    minority_class=1,
    target_count=200
)

# 생성된 데이터를 클라이언트에 추가
client.data = torch.cat([client.data, generated_data], dim=0)
client.labels = torch.cat([client.labels, generated_labels], dim=0)

# 모델 가중치 추출
weights = client.get_model_weights()

# 모델 가중치 설정
client.set_model_weights(weights)
```

---

### FederatedServer (연합 서버)

**역할**: 모델 평균화 및 배포

```python
from fl_bagan_framework import FederatedServer

# 서버 생성
server = FederatedServer(num_clients=5, device='cuda')

# 클라이언트 등록
for client in clients:
    server.register_client(client)

# Step 6: 모델 집계 (평균화)
aggregated_weights = server.aggregate_models()

# Step 7: 모델 배포
server.distribute_models(aggregated_weights)
```

---

## 🎯 커스터마이징 가이드

### 1. 네트워크 아키텍처 변경

#### 더 깊은 GAN

```python
class DeepGenerator(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            
            nn.Linear(512, output_dim),
            nn.Sigmoid()
        )
    
    def forward(self, z):
        return self.main(z)
```

### 2. 손실 함수 변경

#### Wasserstein GAN Loss 사용

```python
def train_with_wasserstein_loss(client, epochs):
    """WGAN 손실 함수로 적대학습"""
    optimizer_g = optim.Adam(client.generator.parameters(), lr=0.0002)
    optimizer_d = optim.Adam(client.discriminator.parameters(), lr=0.0002)
    
    for epoch in range(epochs):
        for batch_data, in dataloader:
            batch_data = batch_data.to(device)
            batch_size = batch_data.size(0)
            
            # Discriminator
            optimizer_d.zero_grad()
            d_real = client.discriminator(batch_data)
            z = torch.randn(batch_size, client.latent_dim).to(device)
            fake = client.generator(z)
            d_fake = client.discriminator(fake.detach())
            
            # Wasserstein loss: minimize E[D(real)] - E[D(fake)]
            d_loss = -d_real.mean() + d_fake.mean()
            d_loss.backward()
            optimizer_d.step()
            
            # Gradient penalty
            for p in client.discriminator.parameters():
                p.data.clamp_(-0.01, 0.01)
            
            # Generator
            optimizer_g.zero_grad()
            d_fake = client.discriminator(fake)
            g_loss = -d_fake.mean()
            g_loss.backward()
            optimizer_g.step()
```

### 3. 생성 데이터 품질 향상

#### 조건부 GAN (CGAN)

```python
class ConditionalGenerator(nn.Module):
    def __init__(self, latent_dim, num_classes, output_dim):
        super().__init__()
        self.num_classes = num_classes
        
        self.label_emb = nn.Embedding(num_classes, 32)
        
        self.main = nn.Sequential(
            nn.Linear(latent_dim + 32, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.Sigmoid()
        )
    
    def forward(self, z, label):
        label_emb = self.label_emb(label)
        x = torch.cat([z, label_emb], dim=1)
        return self.main(x)
```

### 4. 하이퍼파라미터 조정

```python
# 보수적인 학습 (느리지만 안정적)
framework.run_fl_bagan_rounds(
    num_rounds=5,
    ae_epochs=30,           # 더 오래 사전학습
    gan_epochs=20,          # 더 많은 적대학습
    target_multiplier=0.8   # 덜 생성
)

# 공격적인 학습 (빠르지만 불안정할 수 있음)
framework.run_fl_bagan_rounds(
    num_rounds=2,
    ae_epochs=10,
    gan_epochs=5,
    target_multiplier=2.0
)
```

### 5. 불균형 비율 조정

```python
# 생성할 데이터량 조정
def round_generate_minority_custom(framework, round_num, generation_ratio):
    """
    생성 비율 커스터마이징
    
    generation_ratio:
      - 1.0: 소수 클래스를 다수 클래스 수준으로 생성
      - 0.5: 소수 클래스를 절반 수준으로 생성
      - 2.0: 소수 클래스를 2배로 생성 (과생성)
    """
    target_count = int(
        len(framework.server.clients[0].class_indices[framework.majority_class]) 
        * generation_ratio / framework.num_clients
    )
    
    for client in framework.server.clients:
        generated_data, generated_labels = client.generate_minority_class_data(
            framework.minority_class, target_count
        )
        client.data = torch.cat([client.data, generated_data], dim=0)
        client.labels = torch.cat([client.labels, generated_labels], dim=0)
```


## 📈 성능 모니터링

### 손실 함수 추적

```python
class MonitoredLocalClient(LocalClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = {
            'd_loss': [],
            'g_loss': [],
            'ae_loss': []
        }
    
    def adversarial_training(self, epochs=20, batch_size=32):
        if self.generator is None or self.discriminator is None:
            self.initialize_gan()
        
        optimizer_g = optim.Adam(self.generator.parameters(), lr=0.0002)
        optimizer_d = optim.Adam(self.discriminator.parameters(), lr=0.0002)
        criterion = nn.BCELoss()
        
        dataset = TensorDataset(self.data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        for epoch in range(epochs):
            g_loss_total = 0
            d_loss_total = 0
            
            for batch_data, in dataloader:
                batch_data = batch_data.to(self.device)
                batch_size_actual = batch_data.size(0)
                
                real_labels = torch.ones(batch_size_actual, 1).to(self.device)
                fake_labels = torch.zeros(batch_size_actual, 1).to(self.device)
                
                # Discriminator
                optimizer_d.zero_grad()
                d_real = self.discriminator(batch_data)
                d_loss_real = criterion(d_real, real_labels)
                
                z = torch.randn(batch_size_actual, self.latent_dim).to(self.device)
                fake_data = self.generator(z)
                d_fake = self.discriminator(fake_data.detach())
                d_loss_fake = criterion(d_fake, fake_labels)
                
                d_loss = d_loss_real + d_loss_fake
                d_loss.backward()
                optimizer_d.step()
                d_loss_total += d_loss.item()
                
                # Generator
                optimizer_g.zero_grad()
                z = torch.randn(batch_size_actual, self.latent_dim).to(self.device)
                fake_data = self.generator(z)
                d_fake = self.discriminator(fake_data)
                g_loss = criterion(d_fake, real_labels)
                g_loss.backward()
                optimizer_g.step()
                g_loss_total += g_loss.item()
            
            avg_d_loss = d_loss_total / len(dataloader)
            avg_g_loss = g_loss_total / len(dataloader)
            self.history['d_loss'].append(avg_d_loss)
            self.history['g_loss'].append(avg_g_loss)
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}, D: {avg_d_loss:.4f}, G: {avg_g_loss:.4f}")
```

### 생성된 데이터 품질 평가

```python
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def visualize_generated_data(real_data, generated_data, minority_class):
    """TSNE로 생성된 데이터 시각화"""
    all_data = torch.cat([real_data, generated_data], dim=0).cpu().numpy()
    labels = np.concatenate([
        np.zeros(len(real_data)),
        np.ones(len(generated_data))
    ])
    
    tsne = TSNE(n_components=2, random_state=42)
    embedding = tsne.fit_transform(all_data)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(embedding[labels==0, 0], embedding[labels==0, 1], 
                label='Real Data', alpha=0.5)
    plt.scatter(embedding[labels==1, 0], embedding[labels==1, 1], 
                label='Generated Data', alpha=0.5)
    plt.legend()
    plt.title(f'Class {minority_class} - Real vs Generated')
    plt.show()

def calculate_fid_score(real_data, generated_data):
    """FID (Fréchet Inception Distance) 계산"""
    from scipy.spatial import distance
    
    mu_real = real_data.mean(dim=0)
    mu_gen = generated_data.mean(dim=0)
    
    sigma_real = torch.cov(real_data.T)
    sigma_gen = torch.cov(generated_data.T)
    
    diff = mu_real - mu_gen
    fid = (diff ** 2).sum() + torch.trace(
        sigma_real + sigma_gen - 2 * torch.sqrt(torch.mm(
            torch.sqrt(sigma_real), torch.sqrt(sigma_gen)
        ))
    )
    
    return fid.item()
```


## 🐛 문제 해결

### 1. Generator 손실이 수렴하지 않음

**원인**: Generator가 Discriminator를 속이지 못함

**해결책**:
```python
# 학습률 조정
optimizer_g = optim.Adam(generator.parameters(), lr=0.0005)  # 높이기

# 또는 Spectral Normalization 사용
from torch.nn.utils.spectral_norm import spectral_norm

class ImprovedDiscriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.main = nn.Sequential(
            spectral_norm(nn.Linear(input_dim, 512)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(512, 256)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(256, 1)),
            nn.Sigmoid()
        )
```

### 2. 메모리 부족

**원인**: 대용량 데이터/큰 배치 크기

**해결책**:
```python
# 배치 크기 감소
framework.run_fl_bagan_rounds(
    num_rounds=3,
    ae_epochs=20,
    gan_epochs=10,
    batch_size=16  # 32에서 16으로 감소
)

# 또는 클라이언트 수 감소
framework = FLBAGANFramework(
    data=data,
    labels=labels,
    num_clients=3,  # 5에서 3으로 감소
    device='cuda'
)
```

### 3. 생성된 데이터의 품질 저하

**원인**: 충분하지 않은 학습

**해결책**:
```python
# 더 많은 라운드와 에포크
framework.run_fl_bagan_rounds(
    num_rounds=10,        # 라운드 증가
    ae_epochs=50,         # 에포크 증가
    gan_epochs=30,
    target_multiplier=0.5  # 과생성 방지
)
```


## 📚 실제 사용 예제

### CIFAR-10 불균형 데이터

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# CIFAR-10 로드
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = datasets.CIFAR10(root='./data', train=True, 
                           download=True, transform=transform)

# 클래스 0과 1만 선택
mask = (trainset.targets == 0) | (trainset.targets == 1)
data = torch.from_numpy(trainset.data[mask]).float() / 255.0
labels = torch.from_numpy(np.array(trainset.targets)[mask]).long()

# 불균형 생성: 클래스 0: 3000, 클래스 1: 200
class_0_mask = labels == 0
class_1_mask = labels == 1
data_0 = data[class_0_mask][:3000]
data_1 = data[class_1_mask][:200]

data = torch.cat([data_0, data_1], dim=0)
labels = torch.cat([
    torch.zeros(3000, dtype=torch.long),
    torch.ones(200, dtype=torch.long)
], dim=0)

# Flatten
data = data.view(data.size(0), -1)

# FL-BAGAN 실행
framework = FLBAGANFramework(
    data=data,
    labels=labels,
    num_clients=5,
    latent_dim=64,
    device='cuda'
)

framework.run_fl_bagan_rounds(
    num_rounds=5,
    ae_epochs=30,
    gan_epochs=20
)
```


## 📞 자주 묻는 질문

**Q: num_clients를 어떻게 정해야 하나요?**
A: 데이터의 분산 정도에 따라 결정합니다. 일반적으로 3-10 사이가 좋습니다.

**Q: latent_dim을 얼마로 설정해야 하나요?**
A: 데이터의 특성 수의 1/2~1/4 정도가 좋습니다. 28차원 데이터면 16-32가 적절합니다.

**Q: 모델이 수렴하지 않으면?**
A: 학습률을 낮추거나, 에포크를 늘리거나, 배치 정규화를 추가하세요.

**Q: 생성 데이터를 실제 분류 모델 학습에 사용할 수 있나요?**
A: 네, 생성된 데이터를 원본 데이터와 함께 사용하면 분류 성능이 향상됩니다.

---

**문제가 있거나 개선 사항이 있으면 피드백을 주세요!** ✨
