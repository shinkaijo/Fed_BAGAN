"""
Federated Learning with BAGAN (Balanced Generative Adversarial Networks)
연합학습에 BAGAN을 적용한 프레임워크
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import List, Tuple, Dict
import copy
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


# ==================== 1. AutoEncoder ====================
class AutoEncoder(nn.Module):
    """사전학습용 오토인코더"""
    def __init__(self, input_dim: int, latent_dim: int = 32):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)


# ==================== 2. Generator (생성기) ====================
class Generator(nn.Module):
    """GAN 생성기"""
    def __init__(self, latent_dim: int, output_dim: int, init_weights=None):
        super().__init__()
        
        self.main = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.Sigmoid()
        )
        
        if init_weights is not None:
            self._init_with_autoencoder(init_weights)
    
    def _init_with_autoencoder(self, ae_weights):
        """오토인코더 가중치로 초기화"""
        with torch.no_grad():
            # 첫 번째 레이어를 디코더로 초기화
            if hasattr(ae_weights, 'decoder'):
                ae_dict = ae_weights.state_dict()
                self_dict = self.state_dict()
                for name, param in self_dict.items():
                    if 'decoder' in name or '0.' in name:
                        try:
                            param.copy_(ae_dict[name.replace('main.', 'decoder.')])
                        except:
                            pass
    
    def forward(self, z):
        return self.main(z)


# ==================== 3. Discriminator (판별기) ====================
class Discriminator(nn.Module):
    """GAN 판별기"""
    def __init__(self, input_dim: int, init_weights=None):
        super().__init__()
        
        self.main = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        if init_weights is not None:
            self._init_with_autoencoder(init_weights)
    
    def _init_with_autoencoder(self, ae_weights):
        """오토인코더 가중치로 초기화"""
        with torch.no_grad():
            if hasattr(ae_weights, 'encoder'):
                ae_dict = ae_weights.state_dict()
                self_dict = self.state_dict()
                for name, param in self_dict.items():
                    if 'encoder' in name or '0.' in name:
                        try:
                            param.copy_(ae_dict[name.replace('main.', 'encoder.')])
                        except:
                            pass
    
    def forward(self, x):
        return self.main(x)


# ==================== 4. Local Client ====================
class LocalClient:
    """로컬 클라이언트"""
    def __init__(self, client_id: int, data: torch.Tensor, labels: torch.Tensor, 
                 latent_dim: int = 32, device: str = 'cpu'):
        self.client_id = client_id
        self.data = data
        self.labels = labels
        self.latent_dim = latent_dim
        self.device = device
        
        self.generator = None
        self.discriminator = None
        self.autoencoder = None
        
        # 클래스별 데이터 인덱스
        self.class_indices = self._get_class_indices()
    
    def _get_class_indices(self) -> Dict:
        """클래스별 데이터 인덱스 반환"""
        indices = {}
        for label in torch.unique(self.labels):
            indices[label.item()] = torch.where(self.labels == label)[0]
        return indices
    
    def pretrain_autoencoder(self, epochs: int = 20, batch_size: int = 32):
        """오토인코더 사전학습"""
        print(f"[Client {self.client_id}] AutoEncoder 사전학습 시작...")
        
        input_dim = self.data.shape[1]
        self.autoencoder = AutoEncoder(input_dim, self.latent_dim).to(self.device)
        
        optimizer = optim.Adam(self.autoencoder.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        dataset = TensorDataset(self.data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        for epoch in range(epochs):
            total_loss = 0
            for batch_data, in dataloader:
                batch_data = batch_data.to(self.device)
                
                optimizer.zero_grad()
                reconstruction = self.autoencoder(batch_data)
                loss = criterion(reconstruction, batch_data)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")
        
        print(f"[Client {self.client_id}] AutoEncoder 사전학습 완료")
        return self.autoencoder
    
    def initialize_gan(self, init_with_ae: bool = True):
        """GAN 초기화"""
        input_dim = self.data.shape[1]
        
        if init_with_ae and self.autoencoder is not None:
            self.generator = Generator(self.latent_dim, input_dim, 
                                      init_weights=self.autoencoder).to(self.device)
            self.discriminator = Discriminator(input_dim, 
                                              init_weights=self.autoencoder).to(self.device)
        else:
            self.generator = Generator(self.latent_dim, input_dim).to(self.device)
            self.discriminator = Discriminator(input_dim).to(self.device)
    
    def adversarial_training(self, real_data: torch.Tensor = None, 
                           epochs: int = 20, batch_size: int = 32,
                           minority_class: int = None):
        """적대학습 시행"""
        if real_data is None:
            real_data = self.data
        
        print(f"[Client {self.client_id}] 적대학습 시작...")
        
        if self.generator is None or self.discriminator is None:
            self.initialize_gan()
        
        optimizer_g = optim.Adam(self.generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        optimizer_d = optim.Adam(self.discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        criterion = nn.BCELoss()
        
        dataset = TensorDataset(real_data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        for epoch in range(epochs):
            g_loss_total = 0
            d_loss_total = 0
            
            for batch_data, in dataloader:
                batch_data = batch_data.to(self.device)
                batch_size_actual = batch_data.size(0)
                
                # 라벨
                real_labels = torch.ones(batch_size_actual, 1).to(self.device)
                fake_labels = torch.zeros(batch_size_actual, 1).to(self.device)
                
                # ========== Discriminator 학습 ==========
                optimizer_d.zero_grad()
                
                # 실제 데이터
                d_real = self.discriminator(batch_data)
                d_loss_real = criterion(d_real, real_labels)
                
                # 생성된 데이터
                z = torch.randn(batch_size_actual, self.latent_dim).to(self.device)
                fake_data = self.generator(z)
                d_fake = self.discriminator(fake_data.detach())
                d_loss_fake = criterion(d_fake, fake_labels)
                
                d_loss = d_loss_real + d_loss_fake
                d_loss.backward()
                optimizer_d.step()
                d_loss_total += d_loss.item()
                
                # ========== Generator 학습 ==========
                optimizer_g.zero_grad()
                
                z = torch.randn(batch_size_actual, self.latent_dim).to(self.device)
                fake_data = self.generator(z)
                d_fake = self.discriminator(fake_data)
                g_loss = criterion(d_fake, real_labels)
                g_loss.backward()
                optimizer_g.step()
                g_loss_total += g_loss.item()
            
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, D Loss: {d_loss_total/len(dataloader):.4f}, "
                      f"G Loss: {g_loss_total/len(dataloader):.4f}")
        
        print(f"[Client {self.client_id}] 적대학습 완료")
    
    def generate_minority_class_data(self, minority_class: int, 
                                     target_count: int, 
                                     batch_size: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
        """소수 클래스 데이터 생성"""
        print(f"[Client {self.client_id}] 클래스 {minority_class} 데이터 생성 중...")
        
        if self.generator is None:
            raise ValueError("Generator가 초기화되지 않았습니다")
        
        generated_data = []
        generated_labels = []
        
        self.generator.eval()  # 평가 모드 설정
        
        with torch.no_grad():
            while len(generated_data) < target_count:
                batch_size_actual = min(batch_size, target_count - len(generated_data))
                z = torch.randn(batch_size_actual, self.latent_dim).to(self.device)
                fake_data = self.generator(z)
                
                generated_data.append(fake_data.cpu())
                generated_labels.extend([minority_class] * batch_size_actual)
        
        self.generator.train()  # 다시 학습 모드로
        
        generated_data = torch.cat(generated_data, dim=0)
        generated_labels = torch.tensor(generated_labels, dtype=torch.long)
        
        print(f"[Client {self.client_id}] 생성 완료: {generated_data.shape}")
        
        return generated_data, generated_labels
    
    def get_model_weights(self) -> Dict:
        """모델 가중치 반환"""
        return {
            'generator': copy.deepcopy(self.generator.state_dict()),
            'discriminator': copy.deepcopy(self.discriminator.state_dict())
        }
    
    def set_model_weights(self, weights: Dict):
        """모델 가중치 설정"""
        if self.generator is None or self.discriminator is None:
            self.initialize_gan()
        
        self.generator.load_state_dict(weights['generator'])
        self.discriminator.load_state_dict(weights['discriminator'])


# ==================== 5. Federated Server ====================
class FederatedServer:
    """연합학습 서버"""
    def __init__(self, num_clients: int = 5, device: str = 'cpu'):
        self.num_clients = num_clients
        self.device = device
        self.clients: List[LocalClient] = []
        self.global_generator = None
        self.global_discriminator = None
    
    def register_client(self, client: LocalClient):
        """클라이언트 등록"""
        self.clients.append(client)
    
    def aggregate_models(self) -> Dict:
        """모델 평균화 (집계)"""
        print("\n[Server] 모델 집계 시작...")
        
        g_weights = []
        d_weights = []
        
        for client in self.clients:
            weights = client.get_model_weights()
            g_weights.append(weights['generator'])
            d_weights.append(weights['discriminator'])
        
        # Generator 가중치 평균화
        avg_g_weights = {}
        for key in g_weights[0].keys():
            avg_g_weights[key] = torch.stack(
                [w[key].float() for w in g_weights]
            ).mean(dim=0)
        
        # Discriminator 가중치 평균화
        avg_d_weights = {}
        for key in d_weights[0].keys():
            avg_d_weights[key] = torch.stack(
                [w[key].float() for w in d_weights]
            ).mean(dim=0)
        
        print("[Server] 모델 집계 완료")
        
        return {
            'generator': avg_g_weights,
            'discriminator': avg_d_weights
        }
    
    def distribute_models(self, aggregated_weights: Dict):
        """집계된 모델을 로컬에 배포"""
        print("[Server] 모델 배포 시작...")
        
        for client in self.clients:
            client.set_model_weights(aggregated_weights)
        
        print("[Server] 모델 배포 완료\n")


# ==================== 6. FL-BAGAN Framework ====================
class FLBAGANFramework:
    """FL-BAGAN 전체 프레임워크"""
    def __init__(self, data: torch.Tensor, labels: torch.Tensor, 
                 num_clients: int = 5, latent_dim: int = 32, 
                 device: str = 'cpu'):
        self.data = data
        self.labels = labels
        self.num_clients = num_clients
        self.latent_dim = latent_dim
        self.device = device
        
        self.server = FederatedServer(num_clients, device)
        self.minority_class = None
        self.majority_class = None
        
        self._distribute_data()
    
    def _distribute_data(self):
        """클래스 불균형 데이터를 패치화해서 로컬에 분배"""
        print("="*60)
        print("Step 1: 데이터 분배")
        print("="*60)
        
        # 클래스별 데이터 분리
        unique_labels = torch.unique(self.labels)
        class_data = {}
        
        for label in unique_labels:
            mask = self.labels == label
            class_data[label.item()] = self.data[mask]
        
        # 소수/다수 클래스 파악
        class_counts = {label: len(data) for label, data in class_data.items()}
        sorted_classes = sorted(class_counts.items(), key=lambda x: x[1])
        self.minority_class = sorted_classes[0][0]
        self.majority_class = sorted_classes[-1][0]
        
        print(f"클래스 분포: {class_counts}")
        print(f"소수 클래스: {self.minority_class}, 다수 클래스: {self.majority_class}")
        
        # 각 클래스별 데이터를 로컬에 분배
        for client_id in range(self.num_clients):
            client_data = []
            client_labels = []
            
            for label, data in class_data.items():
                # 각 클래스 데이터를 균등하게 분배
                split_size = len(data) // self.num_clients
                start_idx = client_id * split_size
                
                if client_id == self.num_clients - 1:
                    # 마지막 클라이언트는 나머지 모두 받음
                    end_idx = len(data)
                else:
                    end_idx = start_idx + split_size
                
                client_data.append(data[start_idx:end_idx])
                client_labels.extend([label] * (end_idx - start_idx))
            
            client_data = torch.cat(client_data, dim=0)
            client_labels = torch.tensor(client_labels, dtype=torch.long)
            
            # 클라이언트 생성
            client = LocalClient(client_id, client_data, client_labels, 
                               self.latent_dim, self.device)
            self.server.register_client(client)
            
            print(f"Client {client_id}: {client_data.shape}, Labels: {Counter(client_labels.tolist())}")
    
    def pretrain_autoencoders(self, epochs: int = 20):
        """Step 2: 오토인코더로 사전학습"""
        print("\n" + "="*60)
        print("Step 2: 오토인코더 사전학습")
        print("="*60)
        
        for client in self.server.clients:
            client.pretrain_autoencoder(epochs=epochs)
    
    def initialize_gans_with_autoencoder(self):
        """Step 3: 오토인코더의 가중치를 활용해서 판별기와 생성기 초기화"""
        print("\n" + "="*60)
        print("Step 3: GAN 초기화 (오토인코더 가중치 활용)")
        print("="*60)
        
        for client in self.server.clients:
            client.initialize_gan(init_with_ae=True)
            print(f"Client {client.client_id}: Generator & Discriminator 초기화 완료")
    
    def round_adversarial_training(self, round_num: int, epochs: int = 10):
        """적대학습 라운드"""
        print(f"\n[라운드 {round_num}] 적대학습 시행...")
        
        for client in self.server.clients:
            client.adversarial_training(epochs=epochs)
    
    def round_generate_minority(self, round_num: int, target_multiplier: float = 1.0):
        """소수 클래스 데이터 생성"""
        print(f"\n[라운드 {round_num}] 소수 클래스 데이터 생성...")
        
        target_count = int(len(self.server.clients[0].class_indices[self.majority_class]) 
                          * target_multiplier / self.num_clients)
        
        for client in self.server.clients:
            generated_data, generated_labels = client.generate_minority_class_data(
                self.minority_class, target_count
            )
            
            # 생성된 데이터를 클라이언트 데이터에 추가
            client.data = torch.cat([client.data, generated_data], dim=0)
            client.labels = torch.cat([client.labels, generated_labels], dim=0)
    
    def round_aggregate_and_distribute(self, round_num: int):
        """판별기와 생성기를 avg로 추합해서 다시 로컬에 뿌려"""
        print(f"\n[라운드 {round_num}] 모델 집계 및 배포...")
        
        aggregated_weights = self.server.aggregate_models()
        self.server.distribute_models(aggregated_weights)
    
    def run_fl_bagan_rounds(self, num_rounds: int = 3, ae_epochs: int = 20, 
                           gan_epochs: int = 10, target_multiplier: float = 1.0):
        """FL-BAGAN 전체 실행"""
        print("\n" + "="*60)
        print("FL-BAGAN 프레임워크 실행")
        print("="*60)
        
        # Step 2-3: 오토인코더 사전학습 및 GAN 초기화
        self.pretrain_autoencoders(epochs=ae_epochs)
        self.initialize_gans_with_autoencoder()
        
        # Step 4-10: 반복적 적대학습
        for round_num in range(1, num_rounds + 1):
            print(f"\n{'='*60}")
            print(f"ROUND {round_num} 시작")
            print(f"{'='*60}")
            
            # Step 4: 적대학습
            self.round_adversarial_training(round_num, epochs=gan_epochs)
            
            # Step 5: 소수 클래스 데이터 생성
            self.round_generate_minority(round_num, target_multiplier=target_multiplier)
            
            # Step 6: 모델 추합
            self.round_aggregate_and_distribute(round_num)
            
            # (Step 7-10은 다음 라운드로 반복)
        
        print("\n" + "="*60)
        print("FL-BAGAN 프레임워크 실행 완료")
        print("="*60)


# ==================== 메인 실행 ====================
if __name__ == "__main__":
    # GPU 사용 가능 여부 확인
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 장치: {device}\n")
    
    # 더미 데이터셋 생성 (테스트용)
    print("더미 데이터셋 생성 중...")
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 불균형된 데이터 생성
    n_samples_majority = 1000
    n_samples_minority = 100
    n_features = 28
    
    # 클래스 0 (다수): 1000개
    data_majority = torch.randn(n_samples_majority, n_features)
    labels_majority = torch.zeros(n_samples_majority, dtype=torch.long)
    
    # 클래스 1 (소수): 100개
    data_minority = torch.randn(n_samples_minority, n_features) + 2
    labels_minority = torch.ones(n_samples_minority, dtype=torch.long)
    
    # 데이터 합치기
    data = torch.cat([data_majority, data_minority], dim=0)
    labels = torch.cat([labels_majority, labels_minority], dim=0)
    
    print(f"전체 데이터셋: {data.shape}, 레이블 분포: {Counter(labels.tolist())}\n")
    
    # FL-BAGAN 프레임워크 실행
    framework = FLBAGANFramework(
        data=data,
        labels=labels,
        num_clients=5,
        latent_dim=16,
        device=device
    )
    
    # 학습 실행
    framework.run_fl_bagan_rounds(
        num_rounds=3,          # 3라운드 실행
        ae_epochs=10,          # 오토인코더 사전학습 에포크
        gan_epochs=10,         # 각 라운드 GAN 에포크
        target_multiplier=1.0  # 생성 데이터: 다수 클래스의 1.0배
    )
    
    print("\n✓ 프레임워크 실행 완료!")
