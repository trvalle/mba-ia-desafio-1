Ingestao e Busca Semantica com LangChain e Postgres

Objetivo
Este projeto faz ingestao de um PDF, gera embeddings e armazena em PostgreSQL + pgVector. Depois, permite consultas via CLI com respostas baseadas apenas no conteudo do PDF.

Requisitos
- Python 3.10+ (recomendado)
- Docker e Docker Compose
- Chave de API do Google (Gemini)

Configuracao
1) Crie e ative um ambiente virtual

Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

Linux/macOS
python3 -m venv .venv
source .venv/bin/activate

2) Instale as dependencias
pip install -r requirements.txt

3) Configure o .env
Crie um arquivo .env na raiz com as variaveis abaixo:

GOOGLE_API_KEY=xxxx
DB_USER=postgres
DB_PASS=postgres
DB_HOST=localhost
DB_PORT=5432
DB_NAME=agroscholar_db

Opcional:
EMBED_BATCH_SIZE=50
CHUNK_OVERLAP=150

4) Suba o banco com Docker
docker compose up -d

Execucao
1) Ingestao do PDF
python src/ingest.py caminho/do/arquivo.pdf

2) Chat (CLI)
python src/chat.py

Exemplo no CLI
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhoes de reais.

Perguntas fora do contexto
PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Nao tenho informacoes necessarias para responder sua pergunta.

Estrutura do projeto
├── docker-compose.yml
├── requirements.txt
├── config.py
├── se.py
├── src/
│   ├── ingest.py
│   ├── search.py
│   ├── chat.py
└── README.md
