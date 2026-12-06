# AI_data_biasfree

Synthetic text data generator with bias metrics.
편향 지표로 검증하는 합성 텍스트 데이터 생성기. (프로토타입)

## Features

- GPT-2 / T5 / BERT 앙상블 생성
- 도메인별 제약 규칙 (의료, 금융, 법률)
- 편향 지표: demographic parity, disparate impact, equalized odds
- 품질 지표: 다양성, 중복도
- 작업 관리·지표 대시보드

## Stack

FastAPI · PostgreSQL · Redis · Celery · transformers · React · Vite · Tailwind

## Run

```bash
cp backend/.env.example backend/.env
docker compose up --build
```

또는

```bash
cd backend && pip install -r requirements.txt && uvicorn app.main:app --reload
cd frontend && npm install && npx vite
```
