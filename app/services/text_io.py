import os  # Dosya var mı, okunabilir mi gibi kontrol için
from pathlib import Path  # dosya uzantısını bulmak için
from typing import Optional, Protocol
from enum import Enum  # sabit değerleri tanımlamak için
import docx
import fitz


class FileType(Enum):
    PDF = "pdf"
    DOCX = "docx"
    UNKNOWN = "unknown"


class FileReader(Protocol):  # protocol, sınıfın hangi metodları içermesi gerektiğini tanımlar
    # dosya okuyucu arayüzü
    def read(self, file_path: str) -> str:
        ...   # Burada kod olmayacak, sadece tanım


class PDFReader:

    @staticmethod  # Bu fonksiyon sınıfa ait ama self kullanmaz.
    def read(file_path: str) -> str:
        pdf_document = fitz.open(file_path)
        text_content = []

        for page in pdf_document:
            page_text = page.get_text().strip()
            if page_text:
                text_content.append(page_text)

        pdf_document.close()
        return "\n".join(text_content)


class DocxReader:
    @staticmethod
    def read(file_path: str) -> str:
        # docx dosyasından metin çıkarır
        document = docx.Document(file_path)
        paragraphs = []

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                paragraphs.append(text)

        return "\n".join(paragraphs)


class FileTypeDetector:
    # dosya tipi belirlenir
    @staticmethod
    def detect(file_path: str) -> FileType:
        # dosya uzantısından tip belirlenir
        if not file_path:
            return FileType.UNKNOWN

        extension = Path(file_path).suffix.lower()

        type_mapping = {
            '.pdf': FileType.PDF,
            '.docx': FileType.DOCX
        }

        return type_mapping.get(extension, FileType.UNKNOWN)


class FileValidator:
    # dosya doğrular
    @staticmethod
    def exists(file_path: str) -> bool:
        # dosyanın var olup olmadığını kontrol eder
        return os.path.exists(file_path) and os.path.isfile(file_path)

    @staticmethod
    def is_readable(file_path: str) -> bool:
        # dosyanın okunabilir olmasını kontrol eder
        return os.access(file_path, os.R_OK)

    @staticmethod
    def has_content(file_path: str) -> bool:
        # dosyanın içeriği olup olmadığını kontrol eder
        return os.path.getsize(file_path) > 0

    @classmethod  # cls parametresi ile aynı sınıfın metodlarını çağırır
    def validate(cls, file_path: str) -> bool:
        # dosyayı tam olarak doğrular
        return cls.exists(file_path) and cls.is_readable(file_path) and cls.has_content(file_path)


class ReaderFactory:
    # dosya tipine göre doğru readerı verir
    _readers = {
        FileType.PDF: PDFReader(),
        FileType.DOCX: DocxReader()
    }

    @classmethod
    def get_reader(cls, file_type: FileType) -> Optional[FileReader]:
        # dosya tipine uygun reader döner
        return cls._readers.get(file_type)


class TextExtractor:
    # ana metin çıkarır

    def __init__(self):
        self.file_validator = FileValidator()
        self.type_detector = FileTypeDetector()
        self.reader_factory = ReaderFactory()

    def extract(self, file_path: str) -> str:
        # dosya doğrulama
        if not self.file_validator.validate(file_path):
            return ""

        # dosya tipini belirler
        file_type = self.type_detector.detect(file_path)

        if file_type == FileType.UNKNOWN:
            return ""

        # uygun readerı alır
        reader = self.reader_factory.get_reader(file_type)

        if not reader:
            return ""

        # metin çıkarır
        return reader.read(file_path)


def create_text_extractor() -> TextExtractor:
    # TextExtractor factory fonksiyonu
    return TextExtractor()


# bu fonksiyonu çağırınca tüm işlemler otomatik yapılır
def extract_text_from_file(file_path: str) -> str:
    # dosyadan metin çıkarmak için ana fonksiyon
    extractor = create_text_extractor()
    return extractor.extract(file_path)


def get_supported_file_types() -> list[str]:
    # desteklenen dosya türlerini döner
    return [file_type.value for file_type in FileType if file_type != FileType.UNKNOWN]


def is_supported_file(file_path: str) -> bool:
    # dosyanın desteklenip deteklenmediğini kontrol eder
    file_type = FileTypeDetector.detect(file_path)
    return file_type != FileType.UNKNOWN
