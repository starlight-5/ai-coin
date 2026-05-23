1. Git 설치 및 저장소 가져오기 (클론)
새로운 컴퓨터에 Git이 설치되어 있지 않다면 먼저 Git을 설치해 주세요. 그 후 터미널(PowerShell, Bash 등)을 열고 프로젝트를 다운로드할 폴더로 이동한 뒤 아래 명령어를 실행합니다.

bash
# 원격 저장소 복제하기
git clone https://github.com/starlight-5/ai-coin.git
# 프로젝트 폴더로 이동
cd ai-coin
2. 개발 환경 구축 및 라이브러리 설치
현재 프로젝트는 Python 기반 프로젝트로 보입니다. 프로젝트 폴더 안에 requirements.txt가 있으므로 아래 순서대로 가상환경을 만들고 패키지를 설치해 줍니다.

Windows 기준:

powershell
# 1. 가상환경 생성 (myenv라는 이름으로 생성)
python -m venv myenv
# 2. 가상환경 활성화
.\myenv\Scripts\activate
# 3. 필요한 외부 라이브러리 일괄 설치
pip install -r requirements.txt
(참고: macOS/Linux 환경이라면 가상환경 활성화 시 source myenv/bin/activate 명령어를 사용합니다.)

3. 환경 변수 설정 (.env 파일 생성)
보안이 필요한 API Key나 설정 값들은 .gitignore에 의해 GitHub에 올라가지 않았을 것입니다. 따라서 다른 컴퓨터에서도 **프로젝트 루트 디렉토리(최상위 폴더)**에 .env 파일을 직접 생성하고, 기존 컴퓨터에서 사용하던 API Key 등의 환경 변수 내용을 그대로 복사해서 넣어주어야 프로그램이 정상 작동합니다.

4. 앞으로 두 컴퓨터를 오가며 작업할 때의 기본 흐름 (중요)
여러 컴퓨터에서 작업할 때는 코드가 꼬이지 않도록 아래 흐름을 습관화하시는 것이 좋습니다.

컴퓨터를 바꿔서 작업을 시작할 때 (무조건 pull 먼저!):

bash
git pull origin master
이전 컴퓨터에서 올린 최신 코드를 로컬로 가져옵니다.

컴퓨터에서 작업을 마치고 자리를 뜰 때 (무조건 push!):

bash
git add .
# 룰에 따른 커밋 메시지 형식 예시: [YYYY-MM-DD HH:MM] - 진행사항
git commit -m "[2026-05-23 10:20] - 다른 컴으로 이동 전 작업 저장"
git push origin master