#!/bin/bash

# KoBERT 기반 긍/부정 감정 분류 모델을 위한 패키지 설치 스크립트

echo "KoBERT 감정 분석 패키지 설치를 시작합니다..."

# 기본 Python 패키지 설치
echo "Python 패키지 설치 중..."
pip install numpy
pip install transformers pandas scikit-learn tqdm openpyxl joblib sentencepiece

# 시스템 패키지 설치 (Ubuntu/Debian 기준)
echo "시스템 패키지 설치 중..."
apt-get update -qq
apt-get install -qq mecab libmecab-dev mecab-ipadic-utf8 python3-dev

pip install mecab-python3

# 시스템 패키지 재설치 (중복이지만 원본에 있던 내용)
apt-get install -qq mecab libmecab-dev mecab-ipadic-utf8 python3-dev

pip install konlpy

# KoNLPy 추가 설치 옵션들
pip install konlpy
pip install --upgrade pip
pip3 install JPype1-py3

# mecab-ko install (주석처리되어있던 부분)
echo "mecab-ko 설치 중..."
cd /content
wget https://bitbucket.org/eunjeon/mecab-ko/downloads/mecab-0.996-ko-0.9.2.tar.gz
tar xvfz mecab-0.996-ko-0.9.2.tar.gz
cd /content/mecab-0.996-ko-0.9.2
./configure
make
make check
sudo make install
sudo ldconfig
mecab --version

# mecab-ko-dic install (주석처리되어있던 부분)
echo "mecab-ko-dic 설치 중..."
cd /content
wget https://bitbucket.org/eunjeon/mecab-ko-dic/downloads/mecab-ko-dic-2.1.1-20180720.tar.gz
tar xvfz mecab-ko-dic-2.1.1-20180720.tar.gz
cd /content/mecab-ko-dic-2.1.1-20180720
sudo apt install autoconf
autoreconf
./configure
make
sudo make install

# mecab-python-0.996 설치 (주석처리되어있던 부분)
echo "mecab-python-0.996 설치 중..."
cd /content
git clone https://bitbucket.org/eunjeon/mecab-python-0.996.git
cd mecab-python-0.996
python3 setup.py build
python3 setup.py install

# 추가 mecab 패키지
pip install mecab-python

# mecab 자동 설치 스크립트
bash <(curl -s https://raw.githubusercontent.com/konlpy/konlpy/master/scripts/mecab.sh)

# 최종 통합 패키지 설치
echo "최종 통합 패키지 설치..."
pip install transformers pandas scikit-learn tqdm openpyxl joblib sentencepiece konlpy

echo "모든 패키지 설치가 완료되었습니다!"
echo "KoBERT 감정 분석 환경 설정 완료!"