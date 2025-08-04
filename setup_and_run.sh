#!/bin/bash

# DQN Lunar Lander 학습 환경 설정 및 실행 스크립트
# 이 스크립트는 Python 가상환경을 생성하고, 필요한 패키지를 설치한 후 학습을 시작합니다.

echo "=================================================="
echo "DQN Lunar Lander 학습 환경 설정 스크립트"
echo "=================================================="
echo ""

# 색상 정의 (터미널 출력을 보기 좋게)
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Python 버전 확인
echo -e "${YELLOW}1. Python 버전 확인 중...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python3가 설치되어 있지 않습니다. Python3를 먼저 설치해주세요.${NC}"
    echo "   설치 방법: brew install python3 (macOS) 또는 apt-get install python3 (Linux)"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | grep -Po '(?<=Python )\d+\.\d+')
echo -e "${GREEN}✓ Python 버전: $(python3 --version)${NC}"

# 가상환경 이름 설정
VENV_NAME="dqn_lunar_env"
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# 기존 가상환경 확인
if [ -d "$SCRIPT_DIR/$VENV_NAME" ]; then
    echo -e "${YELLOW}2. 기존 가상환경이 발견되었습니다.${NC}"
    read -p "   기존 가상환경을 삭제하고 새로 만드시겠습니까? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo -e "${YELLOW}   기존 가상환경 삭제 중...${NC}"
        rm -rf "$SCRIPT_DIR/$VENV_NAME"
    else
        echo -e "${YELLOW}   기존 가상환경을 사용합니다.${NC}"
    fi
else
    echo -e "${YELLOW}2. 새로운 가상환경을 생성합니다.${NC}"
fi

# 가상환경 생성 (없는 경우에만)
if [ ! -d "$SCRIPT_DIR/$VENV_NAME" ]; then
    echo -e "${YELLOW}3. Python 가상환경 생성 중...${NC}"
    python3 -m venv "$SCRIPT_DIR/$VENV_NAME"
    
    if [ $? -ne 0 ]; then
        echo -e "${RED}❌ 가상환경 생성 실패!${NC}"
        echo "   python3-venv 패키지가 필요할 수 있습니다:"
        echo "   Ubuntu/Debian: sudo apt-get install python3-venv"
        exit 1
    fi
    echo -e "${GREEN}✓ 가상환경 생성 완료: $VENV_NAME${NC}"
else
    echo -e "${GREEN}3. 기존 가상환경 사용: $VENV_NAME${NC}"
fi

# 가상환경 활성화
echo -e "${YELLOW}4. 가상환경 활성화 중...${NC}"
source "$SCRIPT_DIR/$VENV_NAME/bin/activate"

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ 가상환경 활성화 실패!${NC}"
    exit 1
fi
echo -e "${GREEN}✓ 가상환경 활성화 완료${NC}"

# pip 업그레이드
echo -e "${YELLOW}5. pip 업그레이드 중...${NC}"
pip install --upgrade pip > /dev/null 2>&1
echo -e "${GREEN}✓ pip 업그레이드 완료${NC}"

# 필요한 패키지 설치
echo -e "${YELLOW}6. 필요한 패키지 설치 중... (시간이 걸릴 수 있습니다)${NC}"
echo "   설치할 패키지 목록:"
echo "   - numpy (수치 계산)"
echo "   - torch (PyTorch 딥러닝 프레임워크)"
echo "   - gymnasium (강화학습 환경)"
echo "   - gymnasium[box2d] (LunarLander 환경)"
echo "   - imageio (비디오 저장)"
echo "   - ipython (향상된 Python 쉘)"
echo ""

# 패키지 설치 함수
install_package() {
    local package=$1
    local description=$2
    echo -n "   $description 설치 중..."
    if pip install "$package" > /dev/null 2>&1; then
        echo -e " ${GREEN}✓${NC}"
        return 0
    else
        echo -e " ${RED}❌${NC}"
        return 1
    fi
}

# 각 패키지 설치
install_package "numpy" "NumPy"
install_package "torch" "PyTorch"
install_package "gymnasium" "Gymnasium"

# Box2D 설치 (플랫폼별 처리)
echo -n "   Box2D 설치 중..."
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    # Linux
    sudo apt-get install -y swig > /dev/null 2>&1
elif [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS
    if command -v brew &> /dev/null; then
        brew install swig > /dev/null 2>&1
    fi
fi

if pip install "gymnasium[box2d]" > /dev/null 2>&1; then
    echo -e " ${GREEN}✓${NC}"
else
    echo -e " ${YELLOW}⚠ Box2D 설치 실패 (학습은 가능하지만 시각화가 제한될 수 있습니다)${NC}"
fi

install_package "imageio" "ImageIO"
install_package "imageio[ffmpeg]" "FFmpeg 플러그인"
install_package "ipython" "IPython"

echo -e "${GREEN}✓ 패키지 설치 완료${NC}"
echo ""

# 설치된 패키지 확인
echo -e "${YELLOW}7. 설치된 패키지 확인:${NC}"
echo "=================================================="
pip list | grep -E "numpy|torch|gymnasium|imageio|ipython"
echo "=================================================="
echo ""

# 학습 시작 옵션
echo -e "${YELLOW}8. 학습 준비 완료!${NC}"
echo ""
echo "다음 중 하나를 선택하세요:"
echo "1) 학습 즉시 시작"
echo "2) 대화형 Python 쉘 시작 (코드를 직접 실행)"
echo "3) 종료 (나중에 수동으로 실행)"
echo ""
read -p "선택 (1/2/3): " choice

case $choice in
    1)
        echo ""
        echo -e "${GREEN}학습을 시작합니다...${NC}"
        echo "=================================================="
        echo "팁: Ctrl+C를 눌러 언제든지 중단할 수 있습니다."
        echo "학습이 완료되면 'checkpoint.pth' 파일이 생성됩니다."
        echo "=================================================="
        echo ""
        python3 "$SCRIPT_DIR/deep_q_learning_for_lunar_landing_complete_code.py"
        ;;
    2)
        echo ""
        echo -e "${GREEN}IPython 쉘을 시작합니다...${NC}"
        echo "=================================================="
        echo "팁: 다음 명령으로 코드를 실행할 수 있습니다:"
        echo "  exec(open('deep_q_learning_for_lunar_landing_complete_code.py').read())"
        echo "또는 각 부분을 복사하여 실행할 수 있습니다."
        echo "종료하려면 'exit()' 또는 Ctrl+D를 누르세요."
        echo "=================================================="
        echo ""
        cd "$SCRIPT_DIR"
        ipython
        ;;
    3)
        echo ""
        echo -e "${GREEN}설정이 완료되었습니다!${NC}"
        echo "=================================================="
        echo "나중에 학습을 시작하려면:"
        echo "1. 터미널에서 이 디렉토리로 이동: cd \"$SCRIPT_DIR\""
        echo "2. 가상환경 활성화: source $VENV_NAME/bin/activate"
        echo "3. 학습 시작: python3 deep_q_learning_for_lunar_landing_complete_code.py"
        echo "=================================================="
        ;;
    *)
        echo -e "${RED}잘못된 선택입니다.${NC}"
        ;;
esac

echo ""
echo -e "${YELLOW}스크립트 종료${NC}"