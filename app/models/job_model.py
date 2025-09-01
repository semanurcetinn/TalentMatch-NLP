import re
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta


class JobStatus(Enum):
    # iş ilanı durumları
    ACTIVE = "active"
    PAUSED = "paused"
    CLOSED = "closed"
    DRAFT = "draft"


class ExperienceLevel(Enum):
    # tecrübe seviyesi
    ENTRY = "entry"  # 0-2
    JUNIOR = "junior"  # 1-3
    MID = "mid"  # 3-5
    SENIOR = "senior"  # 5-8
    LEAD = "lead"  # 8+ yıl


class WorkType(Enum):
    # çalışma türü
    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    INTERNSHIP = "internship"
    FREELANCE = "freelance"


class RemoteType(Enum):
    # uzaktan çalışma türleri
    ON_SITE = "on_site"
    REMOTE = "remote"
    HYBRID = "hybrid"


@dataclass
class JobRequirements:
    # İş ilanı gereksinimleri
    required_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    min_experience_years: int = 0
    max_experience_years: int = 50
    min_education_level: int = 0
    languages: List[str] = field(default_factory=list)
    certifications: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:  # jsona'a çevirmek için dict döndürür
        return {
            "required_skills": self.required_skills,
            "preferred_skills": self.preferred_skills,
            "min_experience_years": self.min_experience_years,
            "max_experience_years": self.max_experience_years,
            "min_education_level": self.min_education_level,
            "languages": self.languages,
            "certifications": self.certifications
        }


@dataclass
class JobDetails:
    # iş ilanı detay bilgileri
    company: str = ""
    department: str = ""
    title: str = ""
    description: str = ""
    responsibilities: List[str] = field(default_factory=list)
    benefits: List[str] = field(default_factory=list)
    location: str = ""
    work_type: WorkType = WorkType.FULL_TIME  # kullanıcı bir şey belirtmezse default seçenek
    remote_type: RemoteType = RemoteType.ON_SITE
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_currency: str = "TRY"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "company": self.company,
            "department": self.department,
            "title": self.title,
            "description": self.description,
            "responsibilities": self.responsibilities,
            "benefits": self.benefits,
            "location": self.location,
            "work_type": self.work_type,
            "remote_type": self.remote_type,
            "salary_min": self.salary_min,
            "salary_max": self.salary_max,
            "salary_currency": self.salary_currency
        }


@dataclass
class JobData:
    # iş ilanının tam verisini temsil eder
    job_id: Optional[str] = None
    details: JobDetails = field(default_factory=JobDetails)
    requirements: JobRequirements = field(default_factory=JobRequirements)
    status: JobStatus = JobStatus.DRAFT
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    view_count: int = 0
    application_count: int = 0
    embedding: Optional[np.ndarray] = None

    def __post_init__(self):
        # eğer ilan için bitiş tarihi girilmemişse otomatik 30 gün sonrasını atar
        if not self.expires_at:
            self.expires_at = self.created_at + timedelta(days=30)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "details": self.details.to_dict(),
            "requirements": self.requirements.to_dict(),
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "view_count": self.view_count,
            "application_count": self.application_count,
            "embedding": self.embedding.tolist() if self.embedding is not None else None
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobData":
        # Dışarıdan dict ile JobData nesnesini oluşturur.

        details_data = data.get("details", {})
        details = JobDetails(
            company=details_data.get("company", ""),
            department=details_data.get("department", ""),
            title=details_data.get("title", ""),
            description=details_data.get("description", ""),
            responsibilities=details_data.get("responsibilities", []),
            benefits=details_data.get("benefits", []),
            location=details_data.get("location", ""),
            work_type=WorkType(details_data.get("work_type", WorkType.FULL_TIME.value)),
            remote_type=RemoteType(details_data.get("remote_type", RemoteType.ON_SITE.value)),
            salary_min=details_data.get("salary_min"),
            salary_max=details_data.get("salary_max"),
            salary_currency=details_data.get("salary_currency", "TRY")
        )

        req_data = data.get("requirements", {})
        requirements = JobRequirements(
            required_skills=req_data.get("required_skills", []),
            preferred_skills=req_data.get("preferred_skills", []),
            min_experience_years=req_data.get("min_experience_years", 0),
            max_experience_years=req_data.get("max_experience_years", 50),
            min_education_level=req_data.get("min_education_level", 0),
            languages=req_data.get("languages", []),
            certifications=req_data.get("certifications", [])
        )

        embedding = None
        if data.get("embedding"):
            embedding = np.ndarray(data["embedding"], dtype=np.float32)

        return cls(job_id=data.get("job_id"),
                   details=details,
                   requirements=requirements,
                   status=JobStatus(data.get("status", JobStatus.DRAFT.value)),
                   created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(),
                   updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else datetime.now(),
                   expires_at=datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None,
                   view_count=data.get("view_count", 0),
                   application_count=data.get("application_count", 0),
                   embedding=embedding
                   )


class SkillExtractor:
    # iş ilanlarından yetenek çıkarır
    COMMON_SKILLS = [
        "Python", "Java", "JavaScript", "TypeScript", "React", "Vue", "Angular",
        "Node.js", "Django", "Flask", "Spring", "Express", "Docker", "Kubernetes",
        "AWS", "Azure", "GCP", "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis",
        "Git", "Linux", "Nginx", "Apache", "Jenkins", "CI/CD", "Agile", "Scrum",
        "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Pandas",
        "NumPy", "Scikit-learn", "NLP", "Computer Vision", "Data Science",
        "HTML", "CSS", "SASS", "Bootstrap", "Tailwind", "REST", "GraphQL",
        "Microservices", "DevOps", "Terraform", "Ansible", "Monitoring"
    ]

    @classmethod
    def extract_from_text(cls, text: str) -> List[str]:
        # metni alıp listeyle karşılaştırarak becerileri döner
        if not text:
            return []

        found_skills = set()
        text_lower = text.lower()

        for skill in cls.COMMON_SKILLS:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, text_lower):
                found_skills.add(skill)

        return sorted(found_skills)

    @classmethod
    def extract_from_job_description(cls, description: str) -> Dict[str, List[str]]:
        # İş açıklamasından required ve preferred yeteneklerini ayırır
        skills = cls.extract_from_text(description)

        description_lower = description.lower()
        preferred_indicators = ["tercih edilir", "artı", "plus", "preferred", "nice to have", "bonus"]

        required_skills = []
        preferred_skills = []

        for skill in skills:
            skill_context = cls._get_skill_context(description_lower, skill.lower())
            is_preffered = any(indicator in skill_context for indicator in preferred_indicators)
            # any ile bu koşullardan biri bile True çıkarsa sonuç True döner.

            if is_preffered:
                preferred_skills.append(skill)
            else:
                required_skills.append(skill)

        return {
            "required": required_skills,
            "preferred": preferred_skills
        }

    @staticmethod
    def _get_skill_context(text: str, skill: str, context_window: int = 100) -> str:
        # skillin etrafındaki metni döner
        skill_index = text.find(skill)
        if skill_index == -1:
            return ""

        start = max(0, skill_index - context_window)
        end = min(len(text), skill_index + len(skill) + context_window)

        return text[start:end]


class ExperienceExtractor:
    # tecrübe gereksinimlerini çıkarır
    EXPERIENCE_PATTERNS = [
        r"(\d+)-(\d+)\s*(?:yıl|year|sene)",  # ".. - .. yıl"
        r"(\d+)\+?\s*(?:yıl|year|sene)",  # ".. + yıl"
        r"minimum\s*(\d+)\s*(?:yıl|year|sene)",  # "minimum .. yıl"
        r"en az\s*(\d+)\s*(?:yıl|year|sene)"  # "en az .. yıl
        r"(\d+)\s*(?:yıl|year|sene)\s*(?:tecrübe|deneyim|experience)"  # .. yıl
    ]

    @classmethod
    def extract_from_text(cls, text: str) -> Dict[str, int]:
        # metinden tecrübe gereksinimlerini çıkarır
        if not text:
            return {"min_experience": 0, "max_experience": 50}

        text_lower = text.lower()
        min_experience = 0
        max_experience = 50

        for pattern in cls.EXPERIENCE_PATTERNS:
            matches = re.findall(pattern, text_lower)

            for match in matches:
                if isinstance(match, tuple) and len(match) == 2:
                    min_value, max_value = int(match[0]), int(match[1])
                    min_experience = max(min_experience, min_value)
                    max_experience = min(max_experience, max_value)

                elif isinstance(match, str):
                    experience_value = int(match)
                    min_experience = max(min_experience, experience_value)

        return {"min_experience": min_experience, "max_experience": max_experience}


class JobTextProcessor:
    # iş ilanı metinlerini temizler ve parçalar

    @staticmethod
    def clean_description(description: str) -> str:
        # iş ilanı açıklamasını temizler
        if not description:
            return ""

        # html tagleri varsa temizler
        clean_text = re.sub(r'<[^>]+>', '', description)

        # fazla boşlukları temizler
        clean_text = re.sub(r'\s+', ' ', clean_text)

        return clean_text.strip()

    @staticmethod
    def extract_responsibilities(description: str) -> List[str]:
        # açıklamadan sorumlulukları çıkarır
        if not description:
            return []

        # sorumluluklar başlıklarını arar
        responsibility_patterns = [
            r"(?:sorumluluklar|responsibilities)[:\s]*\n?(.*?)(?=\n\n|\n[A-Z]|$)",
            r"(?:görevler|duties)[:\s]*\n?(.*?)(?=\n\n|\n[A-Z]|$)"
        ]

        responsibilities = []
        description_lower = description.lower()

        for pattern in responsibility_patterns:
            matches = re.findall(pattern, description_lower, re.DOTALL | re.IGNORECASE) # IGNORECASE, küçük/büyük harf farkını yok sayar.

            for match in matches:
                items = re.split(r'[•\-\*]\s*', match)
                responsibilities.extend([item.strip() for item in items if item.strip()])

        return responsibilities[:10]  # ilk 10 maddeyi alır.

    @staticmethod
    def create_searcable_text(job_data: JobData) -> str:
        # iş ilanından arama yapılabilir özet metni oluşturur
        text_parts = []

        # başlık
        if job_data.details.title:
            text_parts.append(job_data.details.title)

        # şirket
        if job_data.details.company:
            text_parts.append(job_data.details.company)

        # gerekli yetenekler
        if job_data.requirements.required_skills:
            text_parts.append(" ".join(job_data.requirements.required_skills))

        # tercih edilen beceriler
        if job_data.requirements.preferred_skills:
            text_parts.append(" ".join(job_data.requirements.preferred_skills))

        # açıklama
        if job_data.details.description:
            text_parts.append(job_data.details.description[:1000])

        # lokasyon
        if job_data.details.location:
            text_parts.append(job_data.details.location)

        combined_text = " ".join(text_parts)
        return JobTextProcessor.clean_description(combined_text)


class JobValidator:
    # iş ilanını doğrular

    @staticmethod
    def validate_job_data(job_data: JobData) -> Dict[str, Any]:
        # iş ilanı verilerini doğrular
        errors = []
        warnings = []

        # zorunlu alanları kontrol eder, strip boşlukları siler
        if not job_data.details.title.strip():
            errors.append("İş başlığı gerekli")
        if not job_data.details.company.strip():
            errors.append("Şirket adı gerekli")
        if not job_data.details.description.strip():
            errors.append("İş açıklaması gerekli")

        # iş açıklaması çok kısaysa
        if len(job_data.details.description) < 100:
            warnings.append("İş açıklaması çok kısa")

        # gerekli beceri var mı
        if not job_data.requirements.required_skills:
            warnings.append("Gerekli beceriler belirtilmemiş")

        # tecrübe aralığı mantıklı mı
        if job_data.requirements.max_experience_years > job_data.requirements.max_experience_years:
            errors.append("Min tecrübe maxdan fazla olamaz")

        # maas aralığı mantıklı mı
        if job_data.details.salary_min and job_data.details.salary_max and job_data.details.salary_min > job_data.details.salary_max:
            errors.append("min maaş maxdan fazla olamaz")

        return {
            "is_valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings
        }


class JobBuilder:
    # iş ilanı oluşturur
    def __init__(self):
        self.reset()

    def reset(self) -> "JobBuilder":
        # yeni ilan başlatır
        self._job_data = JobData()
        return self

    def with_basic_info(self, title: str, company: str, description: str) -> "JobBuilder":
        # temel bilgileri ekler
        self._job_data.details.title = title
        self._job_data.details.company = company
        self._job_data.details.description = description
        return self

    def with_location(self, location: str, remote_type: RemoteType = RemoteType.ON_SITE) -> "JobBuilder":
        # lokasyon bilgilerini ekler
        self._job_data.details.location = location
        self._job_data.details.remote_type = remote_type
        return self

    def with_skills(self, required_skills: List[str], preferred_skills: List[str] = None) -> "JobBuilder":
        # yetenekleri ekler
        self._job_data.requirements.required_skills = required_skills or []
        self._job_data.requirements.preferred_skills = preferred_skills or []
        return self

    def with_experience(self, min_years: int, max_years: int = 50) -> "JobBuilder":
        # min/max tecrübe ekler
        self._job_data.requirements.min_experience_years = min_years
        self._job_data.requirements.max_experience_years = max_years
        return self

    def with_education(self, min_level: int) -> 'JobBuilder':
        # Eğitim gereksinimlerini ekler
        self._job_data.requirements.min_education_level = min_level
        return self

    def with_salary(self, min_salary: int, max_salary: int, currency: str = "TRY") -> 'JobBuilder':
        # Maaş bilgilerini ekler
        self._job_data.details.salary_min = min_salary
        self._job_data.details.salary_max = max_salary
        self._job_data.details.salary_currency = currency
        return self

    def with_work_type(self, work_type: WorkType) -> 'JobBuilder':
        # Çalışma türünü ekler
        self._job_data.details.work_type = work_type
        return self

    def build(self) -> JobData:
        # iş ilanını oluşturur
        job_data = self._job_data
        self.reset()
        return job_data


class JobProcessor:
    # iş ilanını işler

    def __init__(self):
        self.skill_extractor = SkillExtractor()
        self.experience_extractor = ExperienceExtractor()
        self.text_processor = JobTextProcessor()
        self.validator = JobValidator()

    def auto_extract_requirements(self, job_data: JobData) -> JobData:
        # açıklamadan otomatik gereksinimleri çıkarır
        description = job_data.details.description

        # becerileri çıkarır
        skills_data = self.skill_extractor.extract_from_job_description(description)

        if not job_data.requirements.required_skills:
            job_data.requirements.required_skills = skills_data.get("required", [])
        if not job_data.requirements.preferred_skills:
            job_data.requirements.preferred_skills = skills_data.get("preferred", [])

        # tecrübe için gereksinimleri çıkartır
        experience_data = self.experience_extractor.extract_from_text(description)

        if job_data.requirements.min_experience_years == 0:
            job_data.requirements.min_experience_years = experience_data.get("min_experience", 0)
        if job_data.requirements.max_experience_years == 50:
            job_data.requirements.max_experience_years = experience_data.get("max_experience", 50)

        # sorumlulukları çıkartır
        if not job_data.details.responsibilities:
            job_data.details.responsibilities = self.text_processor.extract_responsibilities(description)

        return job_data

    def process_job(self, job_data: JobData) -> Dict[str, Any]:
        # iş ilanını tam olarak işler
        processed_job = self.auto_extract_requirements(job_data)

        # doğrular
        validation_result = self.validator.validate_job_data(processed_job)

        # aranabilir metin oluşturur
        searchable_text = self.text_processor.create_searcable_text(processed_job)

        return {
            "job_data": processed_job,
            "validation": validation_result,
            "searchable_text": searchable_text
        }


def create_job_builder() -> JobBuilder:
    return JobBuilder()


def create_job_processor() -> JobProcessor:
    return JobProcessor()


def create_job_from_description(title: str, company: str, description: str, **kwargs) -> JobData:
    builder = create_job_builder()

    job_data = (
        builder.with_basic_info(title, company, description).with_location(kwargs.get("location", "")).with_work_type(
            WorkType(kwargs.get("work_type", WorkType.FULL_TIME.value))).build())

    processor = create_job_processor()
    result = processor.process_job(job_data)

    return result["job_data"]


def validate_job(job_data: JobData) -> Dict[str, Any]:
    validator = JobValidator()
    return validator.validate_job_data(job_data)


def extract_job_requirements(description: str) -> Dict[str, Any]:
    skill_extractor = SkillExtractor()
    experience_extractor = ExperienceExtractor()

    skills = skill_extractor.extract_from_job_description(description)
    experience = experience_extractor.extract_from_text(description)

    return {
        "required_skills": skills.get("required", []),
        "preferred_skills": skills.get("preferred", []),
        "min_experience": experience.get("min_experience", 0),
        "max_experience": experience.get("max_experience", 50)
    }
