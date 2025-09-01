import re  # regular expressions (regex) kütüphanesi, e-posta, telefon yakalamak için
import spacy
from langdetect import detect
from rapidfuzz import process, fuzz
from dataclasses import dataclass
from typing import Dict, Optional, Set, List

EMAIL_REGEX = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
PHONE_REGEX = r"(\+?\d{1,4}[\s\-]?)?(\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}"
SKILL_MATCH_THRESHOLD = 85
MAX_REASONABLE_EXPERIENCE = 50

TECHNICAL_SKILLS = ["Python", "Docker", "Kubernetes", "SQL", "MongoDB", "FastAPI", "NLP",
                    "Pandas", "NumPy", "Linux", "Git", "Makine Öğrenmesi", "Machine Learning",
                    "JavaScript", "React", "Vue", "Angular", "NodeJS", "Django", "Flask",
                    "PostgreSQL", "MySQL", "Redis", "AWS", "Azure", "GCP", "TensorFlow",
                    "PyTorch", "Scikit-learn", "Java", "C#", ".NET", "Spring", "Hibernate"]

EXPERIENCE_PATTERNS = [
    r"(\d+)\s*(yıl|year|sene)\s*(tecrübe|experience|deneyim)",
    r"(tecrübe|experience|deneyim).*?(\d+)\s*(yıl|year|sene)",
    r"(\d+)\+?\s*(yıl|year|sene)"
]

EDUCATION_LEVELS = {
    "doktora": 5, "phd": 5,
    "yüksek lisans": 4, "master": 4,
    "lisans": 3, "bachelor": 3,
    "ön lisans": 2, "associate": 2,
    "lise": 1, "high school": 1
}


@dataclass
class CVData:
    # cv verilerini tutar
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    skills: List[str] = None
    experience_years: int = 0
    education_level: int = 0
    raw_text: str = ""

    # CV’den çıkarılmış tüm bilgiler tutulur
    def __post_init__(self):
        if self.skills is None:
            self.skills = []


class LanguageDetector:
    # cv'nin dil tespiti
    @staticmethod
    def detect_language(text: str) -> str:
        return detect(text)

    @staticmethod
    def get_spacy_model_name(language: str) -> str:
        # Dile göre spaCy model adını döner
        model_mapping = {
            "tr": "tr_core_news_sm",
            "en": "en_core_web_sm"
        }
        return model_mapping.get(language, "xx_ent_wiki_sm")


class ContactInfoExtractor:
    # iletişim bilgilerini çıkarır
    @staticmethod
    def extract_email(text: str) -> Optional[str]:
        match = re.search(EMAIL_REGEX, text)
        return match.group(0) if match else None # group(0), tam eşleşen metni alır

    @staticmethod
    def extract_phone(text: str) -> Optional[str]:
        match = re.search(PHONE_REGEX, text)
        return match.group(0) if match else None


class PersonalInfoExtractor:
    # kişisel bilgileri çıkarır
    def __init__(self, nlp_model):
        self.nlp = nlp_model

    def extract_name(self, text: str) -> Optional[str]:
        doc = self.nlp(text)

        for entity in doc.ents:
            if entity.label_ in ("PER", "PERSON"):  # PER türkçe, PERSON ingilizce modelde
                return entity.text

        return None


class SkillsExtractor:
    # yetenekleri çıkarır

    @staticmethod
    def extract_tokens_from_text(text: str) -> Set[str]:
        # metinden tokenları(kelimeleri) çıkarır
        return set(re.findall(r"[A-Za-zçğıöşüÇĞIÖŞÜ\#\+\.\-]{2,}", text))

    @staticmethod
    def find_matching_skills(tokens: Set[str], skill_list: List[str] = None) -> Set[str]:
        # tokenları yetenek listesiyle eşleştirir.
        if skill_list is None:
            skill_list = TECHNICAL_SKILLS

        matched_skills = set()

        for token in tokens:
            match, score, *_ = process.extractOne(token, skill_list, scorer=fuzz.WRatio)
            if score >= SKILL_MATCH_THRESHOLD:  # %85 benzerlikten fazlaysa o beceri var sayıyor.
                # pythn yazılmışsa bile Python diye eşleşir.
                matched_skills.add(match)

        return matched_skills

    def extract_skills(self, text: str) -> List[str]:
        # metinden becerileri çıkarıp sıralar
        tokens = self.extract_tokens_from_text(text)
        matched_skills = self.find_matching_skills(tokens)
        return sorted(matched_skills)


class ExperienceExtractor:
    # tecrübe bilgisini çıkarır
    @staticmethod
    def extract_numbers_from_match(match_text: str) -> List[int]:
        numbers = re.findall(r'\d+', match_text)
        return [int(num) for num in numbers]

    @staticmethod
    def get_experience_from_numbers(numbers: List[int]) -> int:
        # sayılardan tecrübe yılını çıkarır.
        if not numbers:
            return 0

        # birden fazla sayı varsa en yüksek değeri al
        experience = max(numbers) if len(numbers) > 1 else numbers[0]

        # makul aralık kontrolü
        return experience if 0 <= experience <= MAX_REASONABLE_EXPERIENCE else 0

    def extract_experience_years(self, text: str) -> int:
        # metinden tecrübe yılını çıkarır.
        text_lower = text.lower()

        for pattern in EXPERIENCE_PATTERNS:
            match = re.search(pattern, text_lower)
            if match:
                numbers = self.extract_numbers_from_match(match.group())
                experience = self.get_experience_from_numbers(numbers)
                if experience > 0:
                    return experience

        return 0


class EducationExtractor:
    # eğitim seviyesi çıkarır.

    @staticmethod
    def extract_education_level(text: str) -> int:
        text_lower = text.lower()

        # en yüksek eğitim seviyesini bulur
        max_level = 0
        for keyword, level in EDUCATION_LEVELS.items():
            if keyword in text_lower:
                max_level = max(max_level, level)

        return max_level


class CVParser:

    def __init__(self):
        self.language_detector = LanguageDetector()
        self.contact_extractor = ContactInfoExtractor()
        self.skills_extractor = SkillsExtractor()
        self.experience_extractor = ExperienceExtractor()
        self.education_extractor = EducationExtractor()
        self._nlp_models = {}  # daha önce yüklenmiş spaCy modellerini her seferinde yüklenmesin diye cache’liyor.

    def _get_nlp_model(self, text: str):
        # CV’nin diline göre spaCy modelini yükleyip saklıyor.
        language = self.language_detector.detect_language(text)
        model_name = self.language_detector.get_spacy_model_name(language)

        if model_name not in self._nlp_models:
            self._nlp_models[model_name] = spacy.load(model_name)

        return self._nlp_models[model_name]

    def parse(self, text: str) -> CVData:

        if not text or not text.strip():
            return CVData(raw_text=text)

        # spaCy modelini yükler
        nlp_model = self._get_nlp_model(text)
        personal_extractor = PersonalInfoExtractor(nlp_model)

        cv_data = CVData(
            name=personal_extractor.extract_name(text),
            email=self.contact_extractor.extract_email(text),
            phone=self.contact_extractor.extract_phone(text),
            skills=self.skills_extractor.extract_skills(text),
            experience_years=self.experience_extractor.extract_experience_years(text),
            education_level=self.education_extractor.extract_education_level(text),
            raw_text=text
        )
        return cv_data


def create_cv_parser() -> CVParser:
    return CVParser()


def parse_cv(text: str) -> Dict:
    parser = create_cv_parser()
    cv_data = parser.parse(text)

    return {
        "name": cv_data.name,
        "email": cv_data.email,
        "phone": cv_data.phone,
        "skills": cv_data.skills,
        "experience_years": cv_data.experience_years,
        "education_level": cv_data.education_level,
        "raw_text": cv_data.raw_text
    }