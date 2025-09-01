"""
TalentMatch NLP - Data Models

Bu modül projedeki tüm veri modellerini içerir:
- CV, Job verileri ve işlemleri
- Matching algoritmaları
"""

# CV Model imports
from .cv_model import (
    CVData,
    EmbeddingGenerator,
    SentenceTransformerEmbedding,
    TextPreprocessor,
    SkillMatcher,
    ExperienceMatcher,
    EducationMatcher,
    CVEmbeddingGenerator,
    CVMatchingEngine,
    create_embedding_generator,
    create_cv_embedding_generator,
    create_matching_engine,
    generate_cv_embedding,
    calculate_cv_match_score,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    VECTOR_DTYPE
)

# Job Model imports
from .job_model import (
    JobData,
    JobDetails,
    JobRequirements,
    JobStatus,
    ExperienceLevel,
    WorkType,
    RemoteType,
    SkillExtractor,
    ExperienceExtractor,
    JobTextProcessor,
    JobValidator,
    JobBuilder,
    JobProcessor,
    create_job_builder,
    create_job_processor,
    create_job_from_description,
    validate_job,
    extract_job_requirements
)

__all__ = [
    # CV Model
    'CVData',
    'EmbeddingGenerator',
    'SentenceTransformerEmbedding',
    'TextPreprocessor',
    'SkillMatcher',
    'ExperienceMatcher',
    'EducationMatcher',
    'CVEmbeddingGenerator',
    'CVMatchingEngine',
    'create_embedding_generator',
    'create_cv_embedding_generator',
    'create_matching_engine',
    'generate_cv_embedding',
    'calculate_cv_match_score',
    'DEFAULT_EMBEDDING_MODEL',
    'EMBEDDING_DIMENSION',
    'VECTOR_DTYPE',

    # Job Model
    'JobData',
    'JobDetails',
    'JobRequirements',
    'JobStatus',
    'ExperienceLevel',
    'WorkType',
    'RemoteType',
    'SkillExtractor',
    'ExperienceExtractor',
    'JobTextProcessor',
    'JobValidator',
    'JobBuilder',
    'JobProcessor',
    'create_job_builder',
    'create_job_processor',
    'create_job_from_description',
    'validate_job',
    'extract_job_requirements'
]

# Version info
__version__ = "1.0.0"
__author__ = "TalentMatch Team"