# 🎮 Deep Q-Learning (DQN) 완전 학습 가이드

## 📚 목차
1. [강화학습 기초 개념](#1-강화학습-기초-개념)
2. [Q-Learning의 이해](#2-q-learning의-이해)
3. [Deep Q-Network (DQN)](#3-deep-q-network-dqn)
4. [코드 구조 상세 분석](#4-코드-구조-상세-분석)
5. [핵심 알고리즘 수식](#5-핵심-알고리즘-수식)
6. [학습 과정 시각화](#6-학습-과정-시각화)
7. [하이퍼파라미터 튜닝 가이드](#7-하이퍼파라미터-튜닝-가이드)
8. [자주 묻는 질문 (FAQ)](#8-자주-묻는-질문-faq)

---

## 1. 강화학습 기초 개념

### 1.1 강화학습이란?
**강화학습(Reinforcement Learning)**은 에이전트가 환경과 상호작용하며 시행착오를 통해 최적의 행동 정책을 학습하는 기계학습 패러다임입니다.

### 1.2 핵심 구성 요소

#### 🤖 Agent (에이전트)
- **정의**: 학습하고 의사결정을 하는 주체
- **역할**: 환경을 관찰하고 행동을 선택
- **우리 코드에서**: `Agent` 클래스로 구현된 달 착륙선

#### 🌍 Environment (환경)
- **정의**: 에이전트가 상호작용하는 외부 세계
- **역할**: 에이전트의 행동에 반응하여 새로운 상태와 보상 제공
- **우리 코드에서**: `gym.make('LunarLander-v3')` - OpenAI Gym의 달 착륙 시뮬레이션

#### 📊 State (상태, s)
- **정의**: 특정 시점의 환경 상황을 나타내는 정보
- **우리 코드에서**: 8차원 벡터
  ```python
  # LunarLander의 상태 벡터 구성
  state = [
      x_position,      # 수평 위치
      y_position,      # 수직 위치
      x_velocity,      # 수평 속도
      y_velocity,      # 수직 속도
      angle,           # 각도
      angular_velocity,# 각속도
      left_leg_contact,# 왼쪽 다리 접지 여부 (0 또는 1)
      right_leg_contact# 오른쪽 다리 접지 여부 (0 또는 1)
  ]
  ```

#### 🎯 Action (행동, a)
- **정의**: 에이전트가 취할 수 있는 선택
- **우리 코드에서**: 4가지 이산 행동
  ```python
  actions = {
      0: "아무것도 하지 않음",
      1: "왼쪽 엔진 점화",
      2: "메인 엔진 점화",
      3: "오른쪽 엔진 점화"
  }
  ```

#### 💰 Reward (보상, r)
- **정의**: 행동의 즉각적인 피드백
- **우리 코드에서**: 
  - 착륙 성공: +100 ~ +140
  - 추락: -100
  - 각 스텝: 연료 사용에 따른 작은 음의 보상
  - 착륙 패드에 가까워질수록: 양의 보상

#### 🎬 Episode (에피소드)
- **정의**: 시작부터 종료까지의 한 게임
- **종료 조건**: 착륙 성공, 추락, 또는 최대 스텝 도달

### 1.3 강화학습의 목표
**누적 보상의 최대화**: 단기적 보상이 아닌 장기적 관점에서 총 보상을 최대화하는 정책 학습

수식으로 표현:
```
목표: maximize E[Σ(γᵗ × rₜ)]
여기서:
- γ (gamma): 할인 계수 (0 < γ < 1)
- t: 시간 스텝
- rₜ: 시간 t에서의 보상
```

---

## 2. Q-Learning의 이해

### 2.1 Q-Function (Q함수)
**정의**: 상태-행동 가치 함수

```
Q(s, a) = 상태 s에서 행동 a를 취했을 때 기대되는 미래 보상의 총합
```

### 2.2 Bellman Equation (벨만 방정식)
Q-Learning의 핵심 수식:

```
Q(s, a) = r + γ × max[Q(s', a')]
         ︎        a'
```

- `r`: 즉각적인 보상
- `γ`: 할인 계수 (미래 보상의 현재 가치)
- `s'`: 다음 상태
- `max Q(s', a')`: 다음 상태에서의 최대 Q값

### 2.3 Q-Learning 알고리즘
```python
# 의사 코드
Initialize Q(s,a) arbitrarily
for each episode:
    Initialize state s
    for each step:
        Choose action a using ε-greedy policy
        Take action a, observe r, s'
        Q(s,a) ← Q(s,a) + α[r + γ×max Q(s',a') - Q(s,a)]
        s ← s'
```

### 2.4 Q-Table의 한계
- **문제**: 상태 공간이 크거나 연속적일 때 테이블 저장 불가능
- **예시**: LunarLander는 8차원 연속 상태 → 무한한 상태 조합
- **해결책**: 신경망을 사용한 함수 근사 → **Deep Q-Network**

---

## 3. Deep Q-Network (DQN)

### 3.1 DQN의 핵심 아이디어
Q-Table 대신 **신경망**을 사용하여 Q함수를 근사:
```
신경망: State → Q-values for all actions
```

### 3.2 DQN의 주요 혁신

#### 🔄 Experience Replay (경험 재생)
**문제**: 연속된 경험으로 학습 시 상관관계가 높아 불안정
**해결**: 경험을 메모리에 저장 후 무작위 샘플링

```python
class ReplayMemory:
    def __init__(self, capacity):
        self.capacity = capacity  # 메모리 크기 (예: 100,000)
        self.memory = []          # 경험 저장소
    
    def push(self, experience):
        # 경험 = (state, action, reward, next_state, done)
        self.memory.append(experience)
        if len(self.memory) > self.capacity:
            del self.memory[0]  # FIFO 방식
    
    def sample(self, batch_size):
        # 무작위로 batch_size만큼 샘플링
        return random.sample(self.memory, batch_size)
```

**효과**:
- ✅ 데이터 효율성 증가
- ✅ 과거 경험 재사용
- ✅ 시간적 상관관계 제거

#### 🎯 Target Network (타겟 네트워크)
**문제**: 같은 네트워크로 Q값 예측과 타겟 계산 → 불안정 (moving target)
**해결**: 두 개의 네트워크 사용

```python
# 두 개의 네트워크
self.local_qnetwork = Network()   # 학습용 (빠르게 업데이트)
self.target_qnetwork = Network()  # 타겟용 (천천히 업데이트)

# Soft Update: 타겟 네트워크를 천천히 업데이트
def soft_update(local_model, target_model, tau):
    for target_param, local_param in zip(target_model.parameters(), 
                                         local_model.parameters()):
        target_param.data.copy_(
            tau * local_param.data + (1.0 - tau) * target_param.data
        )
```

**효과**:
- ✅ 학습 안정성 향상
- ✅ 발산 방지
- ✅ 수렴 속도 개선

#### 🎲 Epsilon-Greedy Policy (ε-그리디 정책)
**탐험과 활용의 균형**:

```python
def act(self, state, epsilon):
    if random.random() > epsilon:
        # Exploitation (활용): 최선의 행동 선택
        return argmax(Q(state, a))
    else:
        # Exploration (탐험): 무작위 행동
        return random_action()
```

**Epsilon Decay**:
```python
epsilon = max(epsilon_end, epsilon_decay * epsilon)
# 예: 1.0 → 0.995 → 0.990 → ... → 0.01
```

---

## 4. 코드 구조 상세 분석

### 4.1 Network 클래스 (신경망 아키텍처)

```python
class Network(nn.Module):
    def __init__(self, state_size, action_size, seed=42):
        super(Network, self).__init__()
        self.seed = torch.manual_seed(seed)
        
        # 3층 완전연결 신경망
        self.fc1 = nn.Linear(state_size, 64)   # 입력층 → 은닉층1
        self.fc2 = nn.Linear(64, 64)           # 은닉층1 → 은닉층2
        self.fc3 = nn.Linear(64, action_size)  # 은닉층2 → 출력층
    
    def forward(self, state):
        x = F.relu(self.fc1(state))  # ReLU 활성화
        x = F.relu(self.fc2(x))       # ReLU 활성화
        return self.fc3(x)            # Q값 출력 (활성화 없음)
```

**구조 설명**:
- **입력**: 8차원 상태 벡터
- **은닉층**: 64개 뉴런 × 2층 (특징 추출)
- **출력**: 4개 행동의 Q값
- **활성화 함수**: ReLU (Rectified Linear Unit)
  - 수식: `ReLU(x) = max(0, x)`
  - 이유: 비선형성 추가, 기울기 소실 문제 완화

### 4.2 ReplayMemory 클래스 (경험 재생 버퍼)

```python
class ReplayMemory(object):
    def __init__(self, capacity):
        self.capacity = capacity
        self.memory = []
    
    def push(self, event):
        # event = (state, action, reward, next_state, done)
        self.memory.append(event)
        if len(self.memory) > self.capacity:
            del self.memory[0]  # 오래된 경험 삭제
    
    def sample(self, batch_size):
        # 배치 샘플링 및 텐서 변환
        experiences = random.sample(self.memory, k=batch_size)
        
        # 각 요소를 분리하여 텐서로 변환
        states = torch.from_numpy(np.vstack([e[0] for e in experiences]))
        actions = torch.from_numpy(np.vstack([e[1] for e in experiences]))
        rewards = torch.from_numpy(np.vstack([e[2] for e in experiences]))
        next_states = torch.from_numpy(np.vstack([e[3] for e in experiences]))
        dones = torch.from_numpy(np.vstack([e[4] for e in experiences]))
        
        return states, next_states, actions, rewards, dones
```

**핵심 기능**:
- **저장**: 최대 100,000개 경험 저장
- **샘플링**: 배치 단위로 무작위 추출
- **변환**: NumPy 배열 → PyTorch 텐서

### 4.3 Agent 클래스 (DQN 에이전트)

```python
class Agent():
    def __init__(self, state_size, action_size):
        # 네트워크 초기화
        self.local_qnetwork = Network(state_size, action_size)
        self.target_qnetwork = Network(state_size, action_size)
        
        # 옵티마이저
        self.optimizer = optim.Adam(self.local_qnetwork.parameters(), 
                                   lr=learning_rate)
        
        # 경험 재생 메모리
        self.memory = ReplayMemory(replay_buffer_size)
        
        # 학습 주기 카운터
        self.t_step = 0
```

#### 4.3.1 step 메서드 (경험 저장 및 학습 트리거)
```python
def step(self, state, action, reward, next_state, done):
    # 경험 저장
    self.memory.push((state, action, reward, next_state, done))
    
    # 4스텝마다 학습
    self.t_step = (self.t_step + 1) % 4
    if self.t_step == 0:
        if len(self.memory.memory) > minibatch_size:
            experiences = self.memory.sample(100)
            self.learn(experiences, discount_factor)
```

**학습 주기**: 4스텝마다 한 번 (계산 효율성과 안정성의 균형)

#### 4.3.2 act 메서드 (행동 선택)
```python
def act(self, state, epsilon=0.):
    state = torch.from_numpy(state).float().unsqueeze(0)
    
    # 네트워크를 평가 모드로 (드롭아웃 등 비활성화)
    self.local_qnetwork.eval()
    with torch.no_grad():
        action_values = self.local_qnetwork(state)
    self.local_qnetwork.train()
    
    # Epsilon-greedy 행동 선택
    if random.random() > epsilon:
        return np.argmax(action_values.cpu().data.numpy())
    else:
        return random.choice(np.arange(self.action_size))
```

#### 4.3.3 learn 메서드 (신경망 학습)
```python
def learn(self, experiences, discount_factor):
    states, next_states, actions, rewards, dones = experiences
    
    # 타겟 Q값 계산 (타겟 네트워크 사용)
    next_q_targets = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
    q_targets = rewards + discount_factor * next_q_targets * (1 - dones)
    
    # 현재 Q값 계산 (로컬 네트워크 사용)
    q_expected = self.local_qnetwork(states).gather(1, actions)
    
    # 손실 계산 및 역전파
    loss = F.mse_loss(q_expected, q_targets)
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    
    # 타겟 네트워크 소프트 업데이트
    self.soft_update(self.local_qnetwork, self.target_qnetwork, tau)
```

---

## 5. 핵심 알고리즘 수식

### 5.1 DQN 손실 함수
```
L(θ) = E[(r + γ × max Q(s', a'; θ⁻) - Q(s, a; θ))²]
          a'
```

여기서:
- `θ`: 로컬 네트워크 파라미터
- `θ⁻`: 타겟 네트워크 파라미터
- `E[...]`: 배치에 대한 기댓값

### 5.2 그래디언트 디센트
```
θ ← θ - α × ∇L(θ)
```

- `α`: 학습률 (learning rate)
- `∇L(θ)`: 손실 함수의 그래디언트

### 5.3 소프트 업데이트
```
θ⁻ ← τ × θ + (1 - τ) × θ⁻
```

- `τ`: 보간 파라미터 (일반적으로 0.001)

### 5.4 Epsilon Decay
```
ε(t) = max(ε_end, ε_decay^t × ε_start)
```

예시:
- `ε_start = 1.0`
- `ε_end = 0.01`
- `ε_decay = 0.995`

---

## 6. 학습 과정 시각화

### 6.1 학습 곡선 예상 패턴

```
Average Score
    ↑
200 |                                    ________
    |                                ___/
150 |                            ___/
    |                        ___/
100 |                    ___/
    |                ___/
 50 |            ___/
    |        ___/
  0 |    ___/
    |___/
-100|________________________
    0   500   1000   1500   2000  Episodes →
```

### 6.2 학습 단계별 특징

| 단계 | 에피소드 | 특징 | Epsilon |
|------|----------|------|---------|
| 초기 | 0-500 | 무작위 탐험, 낮은 점수 | 1.0→0.6 |
| 중기 | 500-1500 | 빠른 학습, 점수 상승 | 0.6→0.1 |
| 후기 | 1500-2000 | 안정화, 미세 조정 | 0.1→0.01 |

### 6.3 주요 학습 지표

```python
# 모니터링할 지표들
metrics = {
    "episode_score": score,                    # 에피소드 점수
    "average_score": np.mean(last_100_scores), # 100회 평균
    "epsilon": epsilon,                        # 탐험 비율
    "loss": loss.item(),                       # 손실값
    "q_value_mean": q_values.mean().item()     # Q값 평균
}
```

---

## 7. 하이퍼파라미터 튜닝 가이드

### 7.1 주요 하이퍼파라미터

| 파라미터 | 기본값 | 범위 | 영향 | 튜닝 팁 |
|---------|--------|------|------|---------|
| **Learning Rate** | 5e-4 | 1e-5 ~ 1e-3 | 학습 속도 | 너무 크면 발산, 너무 작으면 느림 |
| **Batch Size** | 100 | 32 ~ 256 | 학습 안정성 | 클수록 안정적, 작을수록 빠름 |
| **Discount Factor (γ)** | 0.99 | 0.9 ~ 0.999 | 미래 보상 중요도 | 긴 에피소드는 높게 |
| **Replay Buffer Size** | 1e5 | 1e4 ~ 1e6 | 메모리 사용량 | 클수록 다양한 경험 |
| **Tau (τ)** | 1e-3 | 1e-4 ~ 1e-2 | 타겟 업데이트 속도 | 작을수록 안정적 |
| **Epsilon Start** | 1.0 | 0.5 ~ 1.0 | 초기 탐험량 | 복잡한 환경은 높게 |
| **Epsilon End** | 0.01 | 0.001 ~ 0.1 | 최종 탐험량 | 너무 낮으면 국소 최적 |
| **Epsilon Decay** | 0.995 | 0.99 ~ 0.999 | 탐험 감소 속도 | 느릴수록 충분한 탐험 |

### 7.2 네트워크 아키텍처 튜닝

```python
# 현재 구조
layers = [
    nn.Linear(8, 64),    # 변경 가능: 64 → 128, 256
    nn.Linear(64, 64),   # 변경 가능: 층 추가/제거
    nn.Linear(64, 4)
]

# 대안 1: 더 깊은 네트워크
layers_deep = [8, 128, 128, 64, 32, 4]

# 대안 2: 더 넓은 네트워크
layers_wide = [8, 256, 256, 4]
```

### 7.3 학습 최적화 팁

#### 🚀 성능 향상 방법
1. **Prioritized Experience Replay**: 중요한 경험 우선 샘플링
2. **Double DQN**: 과대평가 문제 해결
3. **Dueling DQN**: 가치와 이점 분리
4. **Noisy Networks**: 파라미터 노이즈로 탐험

#### ⚡ 학습 속도 향상
1. **GPU 사용**: CUDA 활성화
2. **병렬 환경**: 여러 환경 동시 실행
3. **프레임 스킵**: 일부 프레임 건너뛰기

---

## 8. 자주 묻는 질문 (FAQ)

### Q1: 왜 두 개의 네트워크가 필요한가요?
**A**: 같은 네트워크로 예측과 타겟을 계산하면 "움직이는 목표" 문제가 발생합니다. 타겟 네트워크를 분리하고 천천히 업데이트하면 학습이 안정화됩니다.

### Q2: Experience Replay의 메모리 크기는 어떻게 정하나요?
**A**: 일반적으로 10,000~1,000,000 사이. 크면 다양한 경험을 저장할 수 있지만 메모리를 많이 사용합니다. 환경의 복잡도에 따라 조정하세요.

### Q3: 학습이 수렴하지 않아요. 어떻게 해야 하나요?
**A**: 
1. 학습률을 낮춰보세요 (예: 5e-4 → 1e-4)
2. Epsilon decay를 늦춰보세요 (0.995 → 0.999)
3. 타겟 네트워크 업데이트를 느리게 하세요 (tau: 1e-3 → 1e-4)

### Q4: Q값이 발산하는 이유는?
**A**: 
- 학습률이 너무 높음
- 보상 스케일이 너무 큼
- 네트워크가 너무 깊거나 복잡함

### Q5: 언제 학습을 중단해야 하나요?
**A**: 
- 목표 점수 달성 (예: 평균 200점)
- 점수가 더 이상 향상되지 않음
- Q값이 수렴함

### Q6: Epsilon-greedy vs Boltzmann exploration?
**A**: 
- **Epsilon-greedy**: 단순하고 효과적, 대부분 경우 충분
- **Boltzmann**: Q값에 비례한 확률적 선택, 더 정교한 탐험

### Q7: 왜 ReLU 활성화 함수를 사용하나요?
**A**: 
- 계산이 간단 (max(0, x))
- 기울기 소실 문제 없음
- 희소성(sparsity) 유도
- 학습 속도 빠름

### Q8: Batch size가 학습에 미치는 영향은?
**A**: 
- **큰 배치**: 안정적, 느린 학습, GPU 효율적
- **작은 배치**: 불안정, 빠른 학습, 노이즈 많음

---

## 🎯 실습 과제

### 초급
1. Epsilon 값을 변경하며 탐험/활용 비율 관찰
2. 네트워크 층 수를 변경하여 성능 비교
3. 학습률을 조정하여 수렴 속도 관찰

### 중급
1. Prioritized Experience Replay 구현
2. Double DQN 구현
3. 다른 Gym 환경에 적용 (CartPole, MountainCar)

### 고급
1. Dueling DQN 구현
2. Rainbow DQN 구현
3. 연속 행동 공간을 위한 DDPG 구현

---

## 📖 추가 학습 자료

### 논문
- [DQN Original Paper (2015)](https://www.nature.com/articles/nature14236)
- [Double DQN (2016)](https://arxiv.org/abs/1509.06461)
- [Prioritized Experience Replay (2016)](https://arxiv.org/abs/1511.05952)
- [Dueling DQN (2016)](https://arxiv.org/abs/1511.06581)
- [Rainbow DQN (2018)](https://arxiv.org/abs/1710.02298)

### 온라인 코스
- [Deep Reinforcement Learning (UC Berkeley)](http://rail.eecs.berkeley.edu/deeprlcourse/)
- [Reinforcement Learning Specialization (Coursera)](https://www.coursera.org/specializations/reinforcement-learning)

### 책
- "Reinforcement Learning: An Introduction" - Sutton & Barto
- "Deep Reinforcement Learning Hands-On" - Maxim Lapan

---

## 💡 핵심 요약

1. **DQN = Q-Learning + Deep Learning**: 신경망으로 Q함수 근사
2. **두 가지 핵심 혁신**: Experience Replay + Target Network
3. **탐험과 활용의 균형**: Epsilon-greedy 정책
4. **안정적인 학습**: 소프트 업데이트, 배치 학습
5. **실제 응용**: 게임, 로봇공학, 자율주행, 추천시스템

---

## 🔍 디버깅 체크리스트

학습이 잘 안될 때 확인사항:

- [ ] 환경이 제대로 리셋되는가?
- [ ] 보상이 올바르게 계산되는가?
- [ ] 경험이 메모리에 제대로 저장되는가?
- [ ] 네트워크 출력이 합리적인 범위인가?
- [ ] 손실이 감소하는가?
- [ ] Epsilon이 제대로 감소하는가?
- [ ] GPU/CPU 메모리가 충분한가?
- [ ] 그래디언트가 폭발/소실되지 않는가?

---

*이 가이드는 Deep Q-Learning의 이론과 실습을 모두 다루도록 설계되었습니다. 코드와 함께 학습하며 각 개념을 실제로 확인해보세요!*