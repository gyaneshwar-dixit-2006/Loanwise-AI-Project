"""
LoanWise AI - Configuration Settings
Supports SQLite (default), PostgreSQL, and MySQL via DATABASE_URL.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "LoanWise AI"
    APP_VERSION: str = "1.0.0"
    DATABASE_URL: str = "sqlite:///./loanwise.db"
    SECRET_KEY: str = "loanwise-super-secret-jwt-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 120

    class Config:
        env_file = ".env"


settings = Settings()
