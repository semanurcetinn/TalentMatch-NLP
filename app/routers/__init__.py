"""
TalentMatch NLP - API Routers

Bu modül API endpoint'lerini organize eder:
- CV işlemleri
- Job işlemleri
- Matching işlemleri
"""

from .cv_router import router as cv_router
from .job_router import router as job_router
from .matching_router import router as matching_router

__all__ = [
    'cv_router',
    'job_router',
    'matching_router'
]

# API versioning
API_VERSION = "v1"
API_PREFIX = f"/api/{API_VERSION}"