"""
TalentMatch NLP - Utility Functions

Yardımcı fonksiyonları ve sınıfları içerir:
- Dosya işlemleri
- Validation
- Helper functions
"""

from .file_handler import (
    FileHandler,
    TempFileManager
)

__all__ = [
    'FileHandler',
    'TempFileManager'
]

# Utility version
__version__ = "1.0.0"