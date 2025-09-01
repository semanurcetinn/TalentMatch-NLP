"""
TalentMatch NLP - Service Layer

Tüm business logic servislerini içerir:
- CV parsing servisi
- NLP işlemleri
- Database işlemleri
- Matching algoritmaları
- Dosya işlemleri
"""

from .cv_parser import (
    create_cv_parser,
    parse_cv,
    CVParser,
    CVData,
    LanguageDetector,
    ContactInfoExtractor,
    PersonalInfoExtractor,
    SkillsExtractor,
    ExperienceExtractor,
    EducationExtractor
)

from .database_service import DatabaseService
from .nlp_service import NLPService
from .matching_service import (
    MatchingService,
    FAISSVectorStore,
    MatchResult,
    create_matching_service,
    initialize_matching_service
)

from .text_io import (
    extract_text_from_file,
    create_text_extractor,
    get_supported_file_types,
    is_supported_file,
    TextExtractor,
    FileType,
    FileReader,
    PDFReader,
    DocxReader,
    FileTypeDetector,
    FileValidator,
    ReaderFactory
)

__all__ = [
    # CV Parser
    'create_cv_parser',
    'parse_cv',
    'CVParser',
    'CVData',
    'LanguageDetector',
    'ContactInfoExtractor',
    'PersonalInfoExtractor',
    'SkillsExtractor',
    'ExperienceExtractor',
    'EducationExtractor',

    # Database
    'DatabaseService',

    # NLP
    'NLPService',

    # Matching
    'MatchingService',
    'FAISSVectorStore',
    'MatchResult',
    'create_matching_service',
    'initialize_matching_service',

    # Text IO
    'extract_text_from_file',
    'create_text_extractor',
    'get_supported_file_types',
    'is_supported_file',
    'TextExtractor',
    'FileType',
    'FileReader',
    'PDFReader',
    'DocxReader',
    'FileTypeDetector',
    'FileValidator',
    'ReaderFactory'
]

# Service version
__version__ = "1.0.0"