# Deep Q-Learning for Lunar Landing
# 달 착륙 게임을 위한 심층 Q-러닝 구현

"""
================================================================================
딥러닝 초심자를 위한 핵심 용어 설명 및 개념 정리
================================================================================

1. Deep Q-Learning (DQN - Deep Q-Network)
   - Q-Learning: 강화학습의 한 방법으로, 각 상태에서 각 행동의 가치(Q값)를 학습
   - Deep: 신경망(Neural Network)을 사용하여 Q값을 근사
   - 왜 사용하는가? 상태 공간이 너무 크거나 연속적일 때 테이블로 Q값을 저장할 수 없어서
   
2. 강화학습(Reinforcement Learning)의 핵심 요소
   - Agent(에이전트): 학습하고 행동하는 주체 (여기서는 달 착륙선)
   - Environment(환경): 에이전트가 상호작용하는 세계 (LunarLander 게임)
   - State(상태): 현재 환경의 상황 (착륙선의 위치, 속도, 각도 등 8개 값)
   - Action(행동): 에이전트가 취할 수 있는 선택 (4가지: 아무것도 안함, 왼쪽/오른쪽/메인 엔진)
   - Reward(보상): 행동의 결과로 받는 점수 (착륙 성공시 +100, 추락시 -100 등)
   - Episode(에피소드): 게임의 한 판 (시작부터 착륙/추락까지)

3. Q값(Q-value)과 Q함수
   - Q(s,a): 상태 s에서 행동 a를 했을 때 기대되는 미래 보상의 총합
   - 목표: 최적의 Q함수를 학습하여 가장 높은 Q값을 가진 행동 선택
   - 벨만 방정식: Q(s,a) = reward + γ * max(Q(s',a'))
     * γ(감마): 할인 계수, 미래 보상을 현재 가치로 환산 (0.99 = 미래도 중요)

4. 신경망(Neural Network) 구조
   - Input Layer(입력층): 8개 상태값 입력
   - Hidden Layers(은닉층): 64개 뉴런 × 2층 (특징 추출)
   - Output Layer(출력층): 4개 행동의 Q값 출력
   - 활성화 함수(ReLU): 비선형성 추가로 복잡한 패턴 학습 가능

5. DQN의 핵심 기법들

   a) Experience Replay (경험 재생)
      - 문제: 연속된 경험으로 학습하면 과적합되고 이전 경험을 잊음
      - 해결: 경험을 메모리에 저장하고 무작위로 샘플링하여 학습
      - 효과: 데이터 효율성 증가, 안정적인 학습
   
   b) Target Network (타겟 네트워크)
      - 문제: Q값 계산시 같은 네트워크를 사용하면 불안정 (움직이는 목표)
      - 해결: 학습용(Local)과 타겟용(Target) 네트워크 분리
      - Soft Update: 타겟 네트워크를 천천히 업데이트 (τ=0.001)
   
   c) Epsilon-Greedy Policy (엡실론-그리디 정책)
      - Exploration(탐험): 새로운 행동 시도 (ε 확률로 랜덤 행동)
      - Exploitation(활용): 학습한 지식 활용 (1-ε 확률로 최선 행동)
      - Decay: 학습 초기엔 탐험 많이(ε=1.0), 후반엔 활용 위주(ε=0.01)

6. 학습 과정의 흐름
   1) 환경 초기화 → 초기 상태 관찰
   2) ε-greedy로 행동 선택
   3) 행동 실행 → 보상과 다음 상태 받기
   4) 경험(s,a,r,s',done)을 리플레이 메모리에 저장
   5) 메모리에서 배치 샘플링 → 손실 계산 → 역전파로 학습
   6) 타겟 네트워크 소프트 업데이트
   7) 에피소드 종료까지 2-6 반복
   8) 여러 에피소드 반복하며 성능 향상

7. 하이퍼파라미터 이해
   - Learning Rate (학습률): 0.0005 - 너무 크면 발산, 너무 작으면 학습 느림
   - Batch Size: 100 - 한번에 학습할 경험 개수
   - Discount Factor (γ): 0.99 - 미래 보상의 중요도
   - Replay Buffer: 100,000 - 저장할 경험 개수
   - Update Frequency: 4스텝마다 - 학습 주기

8. 성공 기준
   - 100회 연속 에피소드 평균 점수 ≥ 200점
   - 안정적인 착륙 = 학습 성공

이 코드는 이러한 개념들을 구현하여 AI가 스스로 달 착륙을 학습하도록 합니다.
================================================================================
"""

# Part 0 - Installing the required packages and importing the libraries
# 파트 0 - 필요한 패키지 설치 및 라이브러리 임포트

# Installing Gymnasium
# Gymnasium 설치 (OpenAI Gym의 유지보수 버전)

# !pip install gymnasium  # Gymnasium 기본 패키지 설치
# !pip install "gymnasium[atari, accept-rom-license]"  # Atari 게임 환경 설치
# !apt-get install -y swig  # Box2D 컴파일을 위한 SWIG 설치
# !pip install gymnasium[box2d]  # LunarLander 환경을 위한 Box2D 물리 엔진 설치

# Importing the libraries
# 필요한 라이브러리들 임포트

import os  # 운영체제 관련 기능
import random  # 무작위 선택을 위한 라이브러리 (epsilon-greedy 정책에 사용)
import numpy as np  # 수치 계산을 위한 라이브러리
import torch  # PyTorch 딥러닝 프레임워크
import torch.nn as nn  # 신경망 구성 요소들
import torch.optim as optim  # 최적화 알고리즘들 (Adam 등)
import torch.nn.functional as F  # 활성화 함수 등 신경망 기능들
import torch.autograd as autograd  # 자동 미분 기능
from torch.autograd import Variable  # 텐서를 변수로 감싸는 클래스 (구버전 호환성)
from collections import deque, namedtuple  # deque: 고정 크기 큐, namedtuple: 명명된 튜플

# Part 1 - Building the AI
# 파트 1 - AI 구축하기

# Creating the architecture of the Neural Network
# 신경망 아키텍처 생성

class Network(nn.Module):  # PyTorch의 nn.Module을 상속받아 신경망 클래스 정의
  
  def __init__(self, state_size, action_size, seed = 42):  # 초기화 함수: 상태 크기, 행동 크기, 랜덤 시드를 입력받음
    super(Network, self).__init__()  # 부모 클래스(nn.Module)의 초기화 함수 호출
    self.seed = torch.manual_seed(seed)  # 재현 가능한 결과를 위한 랜덤 시드 설정
    self.fc1 = nn.Linear(state_size, 64)  # 첫 번째 완전연결층: 입력(상태) -> 64개 뉴런
    self.fc2 = nn.Linear(64, 64)  # 두 번째 완전연결층: 64개 뉴런 -> 64개 뉴런
    self.fc3 = nn.Linear(64, action_size)  # 세 번째 완전연결층: 64개 뉴런 -> 출력(각 행동의 Q값)

  def forward(self, state):  # 순전파 함수: 입력 상태를 받아 각 행동의 Q값을 출력
    x = self.fc1(state)  # 첫 번째 층 통과
    x = F.relu(x)  # ReLU 활성화 함수 적용 (음수를 0으로, 양수는 그대로)
    x = self.fc2(x)  # 두 번째 층 통과
    x = F.relu(x)  # ReLU 활성화 함수 적용
    return self.fc3(x)  # 세 번째 층 통과 후 Q값들 반환 (활성화 함수 없음)

# Part 2 - Training the AI
# 파트 2 - AI 학습시키기

# Setting up the environment
# 환경 설정하기

import gymnasium as gym  # Gymnasium 라이브러리 임포트
env = gym.make('LunarLander-v3')  # LunarLander-v3 환경 생성 (달 착륙 시뮬레이션)
state_shape = env.observation_space.shape  # 상태 공간의 형태 (8차원 벡터)
state_size = env.observation_space.shape[0]  # 상태 벡터의 크기 (8)
number_actions = env.action_space.n  # 가능한 행동의 개수 (4: 아무것도 안함, 왼쪽 엔진, 메인 엔진, 오른쪽 엔진)
print('State shape: ', state_shape)  # 상태 형태 출력
print('State size: ', state_size)  # 상태 크기 출력
print('Number of actions: ', number_actions)  # 행동 개수 출력

# Initializing the hyperparameters
# 하이퍼파라미터 초기화

learning_rate = 5e-4  # 학습률: 0.0005 (가중치 업데이트 크기)
minibatch_size = 100  # 미니배치 크기 (한 번에 학습할 경험의 개수)
discount_factor = 0.99  # 할인 계수 (미래 보상의 현재 가치)
replay_buffer_size = int(1e5)  # 리플레이 버퍼 크기: 100,000개 경험 저장
interpolation_parameter = 1e-3  # 소프트 업데이트 보간 파라미터: 0.001 (타겟 네트워크 업데이트 속도)

# Implementing Experience Replay
# 경험 재생 구현

class ReplayMemory(object):  # 경험 재생 메모리 클래스
  
  def __init__(self, capacity):  # 초기화: 메모리 용량 설정
    self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # GPU 사용 가능하면 GPU, 아니면 CPU 사용
    self.capacity = capacity  # 메모리 최대 용량 저장
    self.memory = []  # 경험을 저장할 리스트 초기화
  
  def push(self, event):  # 새로운 경험 추가 함수
    self.memory.append(event)  # 경험을 메모리에 추가
    if len(self.memory) > self.capacity:  # 메모리가 용량을 초과하면
      del self.memory[0]  # 가장 오래된 경험 삭제 (FIFO)
  
  def sample(self, batch_size):  # 랜덤하게 배치 샘플링하는 함수
    experiences = random.sample(self.memory, k = batch_size)  # 메모리에서 batch_size만큼 무작위 샘플링
    states = torch.from_numpy(np.vstack([e[0] for e in experiences if e is not None])).float().to(self.device)  # 상태들을 텐서로 변환
    actions = torch.from_numpy(np.vstack([e[1] for e in experiences if e is not None])).long().to(self.device)  # 행동들을 텐서로 변환
    rewards = torch.from_numpy(np.vstack([e[2] for e in experiences if e is not None])).float().to(self.device)  # 보상들을 텐서로 변환
    next_states = torch.from_numpy(np.vstack([e[3] for e in experiences if e is not None])).float().to(self.device)  # 다음 상태들을 텐서로 변환
    dones = torch.from_numpy(np.vstack([e[4] for e in experiences if e is not None]).astype(np.uint8)).float().to(self.device)  # 종료 플래그들을 텐서로 변환
    return states, next_states, actions, rewards, dones  # 변환된 경험 데이터 반환

# Implementing the DQN class
# DQN 에이전트 클래스 구현

class Agent():  # DQN 에이전트 클래스
  
  def __init__(self, state_size, action_size):  # 초기화: 상태 크기와 행동 크기 입력
    self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # GPU/CPU 디바이스 설정
    self.state_size = state_size  # 상태 크기 저장
    self.action_size = action_size  # 행동 크기 저장
    self.local_qnetwork = Network(state_size, action_size).to(self.device)  # 로컬 Q-네트워크 (학습용) 생성
    self.target_qnetwork = Network(state_size, action_size).to(self.device)  # 타겟 Q-네트워크 (안정성용) 생성
    self.optimizer = optim.Adam(self.local_qnetwork.parameters(), lr = learning_rate)  # Adam 최적화기 설정
    self.memory = ReplayMemory(replay_buffer_size)  # 경험 재생 메모리 생성
    self.t_step = 0  # 타임스텝 카운터 초기화 (4스텝마다 학습)
  
  def step(self, state, action, reward, next_state, done):  # 환경과 상호작용 후 학습 스텝
    self.memory.push((state, action, reward, next_state, done))  # 경험을 메모리에 저장
    self.t_step = (self.t_step + 1) % 4  # 타임스텝 카운터 증가 (4로 나눈 나머지)
    if self.t_step == 0:  # 4스텝마다 한 번씩
      if len(self.memory.memory) > minibatch_size:  # 메모리에 충분한 경험이 쌓였으면
        experiences = self.memory.sample(100)  # 100개 경험 샘플링
        self.learn(experiences, discount_factor)  # 샘플로 학습 수행
  
  def act(self, state, epsilon = 0.):  # epsilon-greedy 정책으로 행동 선택
    state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)  # 상태를 텐서로 변환하고 배치 차원 추가
    self.local_qnetwork.eval()  # 네트워크를 평가 모드로 설정 (드롭아웃 등 비활성화)
    with torch.no_grad():  # 그래디언트 계산 비활성화
      action_values = self.local_qnetwork(state)  # Q값들 계산
    self.local_qnetwork.train()  # 네트워크를 다시 학습 모드로 설정
    if random.random() > epsilon:  # epsilon 확률로 탐험, 1-epsilon 확률로 활용
      return np.argmax(action_values.cpu().data.numpy())  # Q값이 가장 큰 행동 선택 (활용)
    else:
      return random.choice(np.arange(self.action_size))  # 무작위 행동 선택 (탐험)
  
  def learn(self, experiences, discount_factor):  # 경험으로부터 학습하는 함수
    states, next_states, actions, rewards, dones = experiences  # 경험 데이터 언패킹
    next_q_targets = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)  # 타겟 네트워크로 다음 상태의 최대 Q값 계산
    q_targets = rewards + discount_factor * next_q_targets * (1 - dones)  # 벨만 방정식으로 타겟 Q값 계산
    q_expected = self.local_qnetwork(states).gather(1, actions)  # 로컬 네트워크로 현재 Q값 계산
    loss = F.mse_loss(q_expected, q_targets)  # 평균 제곱 오차 손실 계산
    self.optimizer.zero_grad()  # 그래디언트 초기화
    loss.backward()  # 역전파로 그래디언트 계산
    self.optimizer.step()  # 가중치 업데이트
    self.soft_update(self.local_qnetwork, self.target_qnetwork, interpolation_parameter)  # 타겟 네트워크 소프트 업데이트
  
  def soft_update(self, local_model, target_model, interpolation_parameter):  # 타겟 네트워크 소프트 업데이트 함수
    for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):  # 각 파라미터에 대해
      target_param.data.copy_(interpolation_parameter * local_param.data + (1.0 - interpolation_parameter) * target_param.data)  # 가중 평균으로 천천히 업데이트

# Initializing the DQN agent
# DQN 에이전트 초기화

agent = Agent(state_size, number_actions)  # 상태 크기와 행동 개수로 에이전트 생성

# Training the DQN agent
# DQN 에이전트 학습

number_episodes = 2000  # 총 에피소드 수 (최대 2000회 게임 플레이)
maximum_number_timesteps_per_episode = 1000  # 에피소드당 최대 타임스텝 (1000스텝 제한)
epsilon_starting_value  = 1.0  # epsilon 시작값 (100% 탐험)
epsilon_ending_value  = 0.01  # epsilon 최종값 (1% 탐험)
epsilon_decay_value  = 0.995  # epsilon 감소율 (매 에피소드마다 0.995배)
epsilon = epsilon_starting_value  # 현재 epsilon 값 초기화
scores_on_100_episodes = deque(maxlen = 100)  # 최근 100개 에피소드 점수 저장용 큐

for episode in range(1, number_episodes + 1):  # 각 에피소드 반복
  state, _ = env.reset()  # 환경 초기화하고 초기 상태 받기
  score = 0  # 현재 에피소드 점수 초기화
  for t in range(maximum_number_timesteps_per_episode):  # 각 타임스텝 반복
    action = agent.act(state, epsilon)  # epsilon-greedy로 행동 선택
    next_state, reward, done, _, _ = env.step(action)  # 환경에서 행동 수행하고 결과 받기
    agent.step(state, action, reward, next_state, done)  # 에이전트 학습 스텝
    state = next_state  # 상태 업데이트
    score += reward  # 점수 누적
    if done:  # 에피소드가 끝났으면
      break  # 타임스텝 루프 종료
  scores_on_100_episodes.append(score)  # 점수를 큐에 추가
  epsilon = max(epsilon_ending_value, epsilon_decay_value * epsilon)  # epsilon 감소 (최솟값 제한)
  print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)), end = "")  # 진행 상황 출력 (같은 줄에)
  if episode % 100 == 0:  # 100 에피소드마다
    print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)))  # 새 줄에 출력
  if np.mean(scores_on_100_episodes) >= 200.0:  # 평균 점수가 200점 이상이면
    print('\nEnvironment solved in {:d} episodes!\tAverage Score: {:.2f}'.format(episode - 100, np.mean(scores_on_100_episodes)))  # 성공 메시지 출력
    torch.save(agent.local_qnetwork.state_dict(), 'checkpoint.pth')  # 학습된 모델 저장
    break  # 학습 종료

# Part 3 - Visualizing the results
# 파트 3 - 결과 시각화 (로컬 실행용)

import imageio  # 이미지/비디오 입출력 라이브러리
import os  # 파일 경로 관련 기능
from datetime import datetime  # 타임스탬프용

def save_video_of_model(agent, env_name, video_filename=None):  # 학습된 모델의 플레이 영상 생성 및 저장 함수
    """
    학습된 에이전트의 플레이를 비디오로 저장
    
    Parameters:
    - agent: 학습된 DQN 에이전트
    - env_name: Gymnasium 환경 이름
    - video_filename: 저장할 비디오 파일명 (None이면 자동 생성)
    
    Returns:
    - 저장된 비디오 파일 경로
    """
    # 비디오 파일명 생성 (제공되지 않은 경우)
    if video_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 현재 시간으로 고유한 파일명 생성
        video_filename = f"lunar_landing_{timestamp}.mp4"  # 타임스탬프를 포함한 파일명
    
    print(f"\n{'='*60}")  # 구분선 출력
    print("학습된 모델의 플레이 영상을 생성 중...")  # 상태 메시지
    
    # 환경 생성 및 초기화
    env = gym.make(env_name, render_mode='rgb_array')  # 렌더링 가능한 환경 생성
    state, _ = env.reset()  # 환경 초기화
    done = False  # 종료 플래그 초기화
    frames = []  # 프레임 저장용 리스트
    total_reward = 0  # 총 보상 누적용
    steps = 0  # 스텝 카운트
    
    # 에피소드 실행 및 프레임 수집
    while not done:  # 에피소드가 끝날 때까지
        frame = env.render()  # 현재 프레임 렌더링
        frames.append(frame)  # 프레임 저장
        action = agent.act(state)  # 학습된 정책으로 행동 선택 (epsilon=0, 순수 활용)
        state, reward, done, _, _ = env.step(action.item())  # 행동 수행
        total_reward += reward  # 보상 누적
        steps += 1  # 스텝 증가
    
    env.close()  # 환경 종료
    
    # 비디오 저장
    print(f"총 {len(frames)}개 프레임 수집 완료")  # 수집된 프레임 수 출력
    print(f"비디오 저장 중: {video_filename}")  # 저장 상태 메시지
    
    imageio.mimsave(video_filename, frames, fps=30)  # 프레임들을 비디오로 저장 (30fps)
    
    # 파일 크기 확인
    file_size_mb = os.path.getsize(video_filename) / (1024 * 1024)  # 파일 크기를 MB로 변환
    
    # 결과 출력
    print(f"✓ 비디오 저장 완료!")  # 성공 메시지
    print(f"  - 파일명: {video_filename}")  # 파일명
    print(f"  - 파일 크기: {file_size_mb:.2f} MB")  # 파일 크기
    print(f"  - 총 스텝 수: {steps}")  # 실행된 스텝 수
    print(f"  - 총 보상: {total_reward:.2f}")  # 획득한 총 보상
    print(f"  - 경로: {os.path.abspath(video_filename)}")  # 절대 경로
    print(f"{'='*60}\n")  # 구분선
    
    return video_filename  # 저장된 파일명 반환

# 학습 완료 후 비디오 저장
print("\n" + "="*60)  # 구분선
print("학습이 완료되었습니다!")  # 완료 메시지
print("="*60)  # 구분선

# 비디오 생성 및 저장
saved_video = save_video_of_model(agent, 'LunarLander-v3', 'trained_lunar_landing.mp4')  # 모델 플레이 영상 생성 및 저장

# 추가로 여러 에피소드 저장 (선택사항)
save_multiple_episodes = False  # 여러 에피소드 저장 여부 (True로 변경하면 3개 추가 비디오 생성)

if save_multiple_episodes:  # 여러 에피소드를 저장하려면
    print("\n추가 에피소드 비디오 생성 중...")  # 상태 메시지
    for i in range(3):  # 3개의 추가 비디오 생성
        save_video_of_model(agent, 'LunarLander-v3', f'lunar_landing_episode_{i+1}.mp4')  # 각 에피소드 저장

print("\n모든 작업이 완료되었습니다!")  # 최종 완료 메시지
print("생성된 비디오 파일을 확인하세요.")  # 안내 메시지