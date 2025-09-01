from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from app.routers import cv_router, job_router
from app.services.database_service import DatabaseService

# FastAPI uygulaması oluşturma
app = FastAPI(
    title="TalentMatch NLP API",
    description="CV Analizi ve Aday Eşleştirme Sistemi",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security middleware
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "*.herokuapp.com"]
)

# Database bağlantısını başlatma
@app.on_event("startup")
async def startup_event():
    """Uygulama başlarken veritabanı bağlantısını başlatır"""
    await DatabaseService.get_instance().connect()

@app.on_event("shutdown")
async def shutdown_event():
    """Uygulama kapanırken bağlantıları kapatır"""
    await DatabaseService.get_instance().disconnect()

# Router'ları kaydetme
app.include_router(cv_router, prefix="/api/v1", tags=["CV"])
app.include_router(job_router, prefix="/api/v1", tags=["Jobs"])

# Matching router'ı da ekleyin
from app.routers.matching_router import router as matching_router
app.include_router(matching_router, prefix="/api/v1", tags=["Matching"])

# Health check endpoint
@app.get("/health")
async def health_check():
    """Sistem sağlık durumunu kontrol eder"""
    return {
        "status": "healthy",
        "service": "TalentMatch NLP",
        "version": "1.0.0"
    }

@app.get("/")
async def root():
    """Ana endpoint - API bilgilerini döner"""
    return {
        "message": "TalentMatch NLP API",
        "docs": "/api/docs",
        "version": "1.0.0"
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )