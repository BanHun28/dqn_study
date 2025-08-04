# DQN Lunar Lander 학습 프로젝트

## 📌 프로젝트 소개
이 프로젝트는 Deep Q-Learning (DQN) 알고리즘을 사용하여 AI가 달 착륙선을 조종하는 방법을 스스로 학습하도록 하는 강화학습 구현입니다.

## 🚀 빠른 시작

### 자동 설정 및 실행
```bash
# 1. 스크립트 실행
./setup_and_run.sh

# 2. 메뉴에서 원하는 옵션 선택
#    1) 학습 즉시 시작
#    2) 대화형 Python 쉘 시작
#    3) 나중에 수동 실행
```

### 수동 실행 (가상환경이 이미 설정된 경우)
```bash
# 1. 가상환경 활성화
source dqn_lunar_env/bin/activate

# 2. 학습 실행
python3 deep_q_learning_for_lunar_landing_complete_code.py
```

## 📋 필요 사항
- Python 3.6 이상
- macOS 또는 Linux (Windows는 WSL 사용 권장)
- 약 1GB의 디스크 공간

## 📦 설치되는 패키지
- `numpy`: 수치 계산
- `torch`: PyTorch 딥러닝 프레임워크
- `gymnasium`: 강화학습 환경
- `gymnasium[box2d]`: LunarLander 환경
- `imageio`: 학습 결과 비디오 저장

## 🎮 학습 과정
1. **초기 단계 (에피소드 1-500)**: 랜덤한 행동으로 환경 탐험
2. **중간 단계 (에피소드 500-1500)**: 점진적인 학습과 개선
3. **최종 단계 (에피소드 1500-2000)**: 안정적인 착륙 능력 획득

## 📊 성공 기준
- 100회 연속 에피소드 평균 점수 ≥ 200점
- 학습 완료 시 `checkpoint.pth` 파일 생성

## 💡 팁
- 학습 중단: `Ctrl+C`
- 학습 시간: 약 30분-2시간 (하드웨어에 따라 다름)
- GPU가 있으면 자동으로 GPU 사용

## 🔧 문제 해결
- **"Python3가 설치되어 있지 않습니다"**: 
  ```bash
  # macOS
  brew install python3
  
  # Ubuntu/Debian
  sudo apt-get install python3
  ```

- **가상환경 생성 실패**:
  ```bash
  # Ubuntu/Debian
  sudo apt-get install python3-venv
  ```

- **Box2D 설치 실패**:
  ```bash
  # macOS
  brew install swig
  
  # Ubuntu/Debian
  sudo apt-get install swig
  ```

## 📚 학습 자료
코드에는 딥러닝 초심자를 위한 상세한 한국어 주석이 포함되어 있습니다:
- 각 라인별 설명
- 핵심 용어 및 개념 정리
- DQN 알고리즘의 동작 원리

## 🎯 프로젝트 구조
```
.
├── deep_q_learning_for_lunar_landing_complete_code.py  # 메인 학습 코드
├── setup_and_run.sh                                    # 자동 설정 스크립트
├── README.md                                           # 프로젝트 설명서
├── dqn_lunar_env/                                      # Python 가상환경 (생성 후)
├── checkpoint.pth                                      # 학습된 모델 (학습 완료 후)
└── video.mp4                                          # 학습 결과 영상 (생성 시)
```