"""
Módulo de Configuração do Banco de Dados

Implementa o padrão Singleton para gerenciamento de conexões SQLAlchemy.
Garante a inicialização da extensão 'vector' e fornece a engine para a aplicação.

Uso para verificação independente:
    python se.py
"""

import os
import time
from typing import Optional
from sqlalchemy import create_engine, text, Engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import SQLAlchemyError, OperationalError
from dotenv import load_dotenv

from config import (
    DB_USER, DB_PASS, DB_HOST, DB_PORT, DB_NAME,
    DB_POOL_SIZE, DB_MAX_OVERFLOW, DATABASE_URL as CONFIG_DATABASE_URL
)

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()


class DatabaseSingleton:
    """
    Gerenciador de conexão com o banco de dados usando o padrão Singleton.
    
    Garante que existe apenas uma instância de conexão durante toda a execução
    da aplicação, otimizando recursos e evitando conflitos de concorrência.
    """
    
    _instance: Optional['DatabaseSingleton'] = None
    _engine: Optional[Engine] = None
    _session_factory: Optional[sessionmaker] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DatabaseSingleton, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self) -> None:
        """Inicializa a engine e verifica a extensão vector."""
        # Validar que todas as variáveis necessárias estão presentes
        if not all([DB_USER, DB_PASS, DB_HOST, DB_PORT, DB_NAME]):
            raise ValueError("❌ Variáveis de ambiente de banco de dados incompletas.")

        self.database_url = CONFIG_DATABASE_URL or (
            f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        )

        try:
            self._engine = create_engine(
                self.database_url,
                pool_size=DB_POOL_SIZE,
                max_overflow=DB_MAX_OVERFLOW,
                pool_pre_ping=True
            )
            self._session_factory = sessionmaker(
                autocommit=False,
                autoflush=False,
                bind=self._engine
            )
            self._enable_vector_extension()
            print("✅ Banco de dados inicializado com sucesso.")
            
        except SQLAlchemyError as e:
            print(f"❌ Erro crítico na inicialização do Singleton: {e}")
            raise

    def _enable_vector_extension(self) -> None:
        """
        Garante que a extensão vector existe com mecanismo de retry.
        
        Tenta criar a extensão várias vezes para contabilizar possíveis
        falhas momentâneas de conexão.
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                with self._engine.connect() as connection:
                    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
                    connection.commit()
                print("✅ Extensão 'vector' verificada/habilitada.")
                return
                
            except OperationalError as e:
                print(f"⚠️  Tentativa {attempt + 1}/{max_retries} falhou: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                    
        raise ConnectionError("❌ Não foi possível conectar ao banco após várias tentativas.")

    def get_engine(self) -> Engine:
        """Retorna a engine SQLAlchemy."""
        if self._engine is None:
            self._initialize()
        return self._engine

    def get_session(self) -> Session:
        """Retorna uma nova sessão de banco de dados."""
        if self._session_factory is None:
            self._initialize()
        return self._session_factory()


# Instância global
db_instance = DatabaseSingleton()
DATABASE_URL = db_instance.database_url


def get_db_connection() -> Engine:
    """
    Retorna uma instância da engine de conexão do SQLAlchemy.
    
    Returns:
        Engine: SQLAlchemy Engine configurada
    """
    return db_instance.get_engine()


def get_db_session() -> Session:
    """
    Retorna uma nova sessão de banco de dados.
    
    Returns:
        Session: SQLAlchemy Session para operações com o BD
    """
    return db_instance.get_session()


if __name__ == "__main__":
    print("🔍 Iniciando verificação da infraestrutura do banco de dados...")
    try:
        _ = get_db_connection()
        print("✅ Validação da conexão e extensão concluída com sucesso!")
    except Exception as e:
        print(f"❌ Falha na verificação da infraestrutura: {e}")
        exit(1)
