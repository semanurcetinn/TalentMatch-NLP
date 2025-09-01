import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"  # çok dilli hazır dil
EMBEDDING_DIMENSION = 768
VECTOR_DTYPE = np.float32


@dataclass  # verileri kolayca saklar, tek tek yazmaya gerek yok
class CVData:
    # CV verilerini tutan immutable data class
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None  # olabilir de olmayabilir de
    skills: List[str] = None
    experience_years: int = 0
    education_level: int = 0
    raw_text: str = ""
    embedding: Optional[np.ndarray] = None  # cv'nin vektör gösterimi

    def __post_init__(self):
        if self.skills is None:
            self.skills = []

    def to_dict(self) -> Dict[str, Any]:
        # dict formatına dönüştürür
        return {
            "name": self.name,
            "email": self.email,
            "phone": self.phone,
            "skills": self.skills,
            "experience_years": self.experience_years,
            "education_level": self.education_level,
            "raw_text": self.raw_text,
            "embedding": self.embedding.tolist() if self.embedding is not None else None
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CVData":
        # Dict'ten CVData oluşturur
        embedding = None
        if data.get("embedding"):
            embedding = np.array(data["embedding"], dtype=VECTOR_DTYPE)

        return cls(
            name=data.get("name"),
            email=data.get("email"),
            phone=data.get("phone"),
            skills=data.get("skills", []),
            experience_years=data.get("experience_years", 0),
            education_level=data.get("education_level", 0),
            raw_text=data.get("raw_text", ""),
            embedding=embedding
        )


class EmbeddingGenerator(ABC):
    # embedding üretim arayüzü
    @abstractmethod
    def generate(self, text: str) -> np.ndarray:
        # metinden embedding üretir
        pass


class SentenceTransformerEmbedding(EmbeddingGenerator):
    # sentence transformer ile embedding üretimi
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self) -> SentenceTransformer:
        # lazy loading ile modeli yükler
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def generate(self, text: str) -> np.ndarray:
        # metni embeddinge dönüştürür
        if not text or not text.strip():
            return np.zeros(EMBEDDING_DIMENSION, dtype=VECTOR_DTYPE)

        embeddings = self.model.encode([text], normalize_embeddings=True)
        return embeddings[0].astype(VECTOR_DTYPE)


class TextPreprocessor:
    # metni önişler
    @staticmethod
    def clean_text(text: str) -> str:
        # metni temizler
        if not text:
            return ""

        # boşlukları normalize eder
        cleaned = " ".join(text.split())

        # çok uzun metinleri kısaltır
        max_lenght = 5000
        if len(cleaned) > max_lenght:
            cleaned = cleaned[:max_lenght]

        return cleaned

    @staticmethod
    def create_searchable_text(cv_data: CVData) -> str:
        # cv verilerinden aranabilir metin oluşturur
        text_parts = []

        if cv_data.name:
            text_parts.append(cv_data.name)

        if cv_data.skills:
            text_parts.append(" ".join(cv_data.skills))

        if cv_data.raw_text:
            summary_part = cv_data.raw_text[: 1000]
            text_parts.append(summary_part)

        if cv_data.experience_years > 0:
            text_parts.append(f"{cv_data.experience_years} yıl tecrübeli")

        combined_text = " ".join(text_parts)
        return TextPreprocessor.clean_text(combined_text)


class SkillMatcher:
    # Beceri eşleştirme sınıfı

    @staticmethod
    def calculate_skill_overlap(cv_skills: List[str], required_skills: List[str]) -> float:
        if not required_skills:
            return 1.0

        cv_skills_lower = {skill.lower() for skill in cv_skills}
        required_skills_lower = {skill.lower() for skill in required_skills}

        intersection = cv_skills_lower.intersection(required_skills_lower)
        return len(intersection) / len(required_skills_lower)

    @staticmethod
    def get_missing_skills(cv_skills: List[str], required_skills: List[str]) -> List[str]:
        # eksik yetenekleri döner
        cv_skills_lower = {skill.lower() for skill in cv_skills}
        required_skills_lower = {skill.lower() for skill in required_skills}

        missing = required_skills_lower - cv_skills_lower

        original_case_missing = []
        for required in required_skills:
            if required.lower() in missing:
                original_case_missing.append(required)

        return original_case_missing


class ExperienceMatcher:
    # tecrübeyi eşleştirir

    @staticmethod
    def calculate_experience_score(cv_experience: int, required_experience: int) -> float:
        # tecrübe skorunu hesaplar
        if required_experience <= 0:
            return 1.0

        if cv_experience >= required_experience:
            # fazla tecrübe bonus verir
            bonus_factor = min(cv_experience / required_experience, 1.5)
            return min(bonus_factor, 1.0)

        return max(cv_experience / required_experience, 0.0)


class EducationMatcher:
    # eğitim seviyesini eşleştirir
    @staticmethod
    def calculate_education_score(cv_education: int, required_education: int) -> float:
        # eğitim seviyesi skorunu hesaplar
        if required_education <= 0:
            return 1.0

        if cv_education >= required_education:
            return 1.0

        # eğitim seviyesi eksikliği cezalandırılır
        score = cv_education / required_education
        return max(score * 0.8, 0.0)


class CVEmbeddingGenerator:

    def __init__(self, embedding_generator: EmbeddingGenerator = None):
        self.embedding_generator = embedding_generator or SentenceTransformerEmbedding()
        self.text_preprocessor = TextPreprocessor()

    def generate_cv_embedding(self, cv_data: CVData) -> np.ndarray:
        # cv verilerinden embedding üretir
        searchable_text = self.text_preprocessor.create_searchable_text(cv_data)
        return self.embedding_generator.generate(searchable_text)


class CVMatchingEngine:
    # cv eşleştirir
    def __init__(self):
        self.skill_matcher = SkillMatcher()
        self.experience_matcher = ExperienceMatcher()
        self.education_matcher = EducationMatcher()

    def calculate_overall_score(self, cv_data: CVData,
                                required_skills: List[str],
                                min_experience: int = 0,
                                min_education: int = 0,
                                weights: Dict[str, float] = None) -> Dict[str, Any]:
        if weights is None:
            weights = {
                "skills": 0.5,
                "experience": 0.3,
                "education": 0.2
            }

        # alt skorları hesaplar
        skill_score = self.skill_matcher.calculate_skill_overlap(cv_data.skills,required_skills)
        experience_score = self.experience_matcher.calculate_experience_score(cv_data.experience_years, min_experience)
        education_score = self.education_matcher.calculate_education_score(cv_data.education_level, min_education)

        overall_score = (
            skill_score * weights["skills"] + experience_score * weights["experience"] + education_score * weights["education"]
        )

        return {
            "overall_score": round(overall_score, 3),
            "skill_score": round(skill_score, 3),
            "experience_score": round(experience_score, 3),
            "education_score": round(education_score, 3),
            "missing_skills": self.skill_matcher.get_missing_skills(cv_data.skills,required_skills),
            "match_percentage": round(overall_score * 100, 1)
        }


def create_embedding_generator(model_name: str = None) -> EmbeddingGenerator:
    return SentenceTransformerEmbedding(model_name or DEFAULT_EMBEDDING_MODEL)


def create_cv_embedding_generator(embedding_generator: EmbeddingGenerator = None) -> CVEmbeddingGenerator:
    return CVEmbeddingGenerator(embedding_generator)


def create_matching_engine() -> CVMatchingEngine:
    return CVMatchingEngine()


def generate_cv_embedding(cv_data: CVData) -> np.ndarray:
    generator = create_cv_embedding_generator()
    return generator.generate_cv_embedding(cv_data)


def calculate_cv_match_score(cv_data: CVData,
                             required_skills: List[str],
                             min_experience: int = 0,
                             min_education: int = 0) -> Dict[str, Any]:
    engine = create_matching_engine()
    return engine.calculate_overall_score(cv_data, required_skills, min_experience, min_education)