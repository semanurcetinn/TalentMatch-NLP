import asyncio
import logging
import os.path
import tempfile
from pathlib import Path
from typing import Optional
from fastapi import UploadFile
from datetime import datetime
import shutil

logger = logging.getLogger(__name__)


class FileHandler:
    # Bu sınıf, dosya yükleme, doğrulama, kaydetme ve silme gibi işlemleri yönetir.
    # Statik, @classmethod kullanarak sınıfın bir nesnesini oluşturmaya gerek kalmadan metotları çağırabiliriz.

    # Desteklenen dosya formatları
    SUPPORTED_EXTENSIONS = {'.pdf', '.docx'}
    SUPPORTED_MIME_TYPES = {
        'application/pdf',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
    }

    # Dosya boyutu limitleri (bytes)
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    MIN_FILE_SIZE = 100  # 100 bytes

    @classmethod
    def validate_file(cls, file: UploadFile) -> bool:
        # Yüklenen dosyayı geçerli kural setine göre doğrular.
        # Dosya adı, uzantısı, MIME türü ve boyutu kontrol edilir.
        try:
            # dosya adını kontrol eder
            if not file.filename:
                logger.warning("Dosya adı bulunamadı")
                return False

            # uzantı kontrolü
            file_extension = Path(file.filename).suffix.lower()  # uzantıyı alır
            if file_extension not in cls.SUPPORTED_EXTENSIONS:
                logger.warning(f"Desteklenmeyen dosya uzantısı: {file_extension}")
                return False

            # MIME type kontrolü
            if file.content_type not in cls.SUPPORTED_MIME_TYPES:
                logger.warning(f"Desteklenmeyen MIME type: {file.content_type}")
                return False

            # dosya boyutu kontrolü
            if hasattr(file, "size") and file.size:
                if file.size > cls.MAX_FILE_SIZE:
                    logger.warning(f"Dosya çok büyük: {file.size} bytes")
                    return False
                if file.size < cls.MIN_FILE_SIZE:
                    logger.warning(f"Dosya çok küçük: {file.size} bytes")
                    return False

            return True  # Tüm kontroller başarılı
        except Exception as e:
            logger.error(f"Dosya validasyon hatası: {e}")
            return False

    @classmethod
    async def save_temp_file(cls, file_content: bytes, filename: str) -> str:
        # Gelen dosya içeriğini (byte cinsinden) geçici bir dizine kaydeder.
        # Bu işlem, ana iş parçacığını (thread) bloklamamak için 'asyncio.to_thread' ile yapılır.
        try:
            safe_filename = cls._sanitize_filename(filename)
            file_extension = Path(safe_filename).suffix

            # geçici dosya oluşturur
            with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_extension,
                    prefix="cv_"
            ) as temp_file:
                await asyncio.to_thread(temp_file.write, file_content)
                temp_path = temp_file.name

            logger.debug(f"Geçici dosya oluşturuldu: {temp_path}")
            return temp_path
        except Exception as e:
            logger.error(f"Geçici dosya oluşturma hatası: {e}")
            raise

    @classmethod
    async def cleanup_temp_file(cls, file_path: str) -> bool:
        # geçici dosyayı siler
        try:
            if os.path.exists(file_path):
                await asyncio.to_thread(os.remove, file_path)
                logger.debug(f"Geçici dosya silindi: {file_path}")
                return True
            return False
        except Exception as e:
            logger.error(f"Geçici dosya silme hatası: {e}")
            return False

    @classmethod
    def _sanitize_filename(cls, filename: str) -> str:
        # dosya adını güvenli hale getirir

        dangerous_chars = '<>:"/\\|?*'
        safe_filename = filename

        for char in dangerous_chars:
            safe_filename = safe_filename.replace(char, "_")

        # dosya adını kısaltır
        if len(safe_filename) > 255:
            name_part = Path(safe_filename).stem[:200]
            extension = Path(safe_filename).suffix
            safe_filename = f"{name_part}{extension}"
        return safe_filename

    @classmethod
    def get_file_info(cls, file: UploadFile) -> dict:
        # Yüklenen dosya hakkında bilgi (ad, uzantı, MIME, boyut vb.) döndürür.
        # Hata durumunda varsayılan bir bilgi seti döndürür.
        try:
            file_path = Path(file.filename) if file.filename else Path("unknown")
            return {
                "original_name": file.filename,
                "safe_name": cls._sanitize_filename(file.filename or "unknown"),
                "extension": file_path.suffix.lower(),
                "content_type": file.content_type,
                "size_estimate": getattr(file, 'size', None)
            }
        except Exception as e:
            logger.error(f"Dosya bilgisi çıkarma hatası: {e}")
            return {
                "original_name": "unknown",
                "safe_name": "unknown",
                "extension": "",
                "content_type": "application/octet-stream",
                "size_estimate": None
            }

    @classmethod
    async def validate_file_content(cls, file_content: bytes, expected_extension: str) -> bool:
        # Dosyanın içeriğini "magic bytes" (dosya başlığı) kullanarak doğrular.
        # dosyanın uzantısıyla gerçekten uyumlu olup olmadığını kontrol etmenin basit bir yoludur.
        try:
            if len(file_content) < 4:
                return False

            magic_bytes = file_content[:4]

            if expected_extension == ".pdf":
                return magic_bytes.startswith(b"%PDF")
            elif expected_extension == ".docx":
                # DOCX magic bytes: PK ile başlar (ZIP formatı)
                return magic_bytes.startswith(b"PK")

            return True
        except Exception as e:
            logger.error(f"Dosya içerik validasyon hatası: {e}")
            return False

    @classmethod
    async def create_file_backup(cls, file_path: str, backup_dir: str) -> Optional[str]:
        # dosyanın yedeğini oluşturur
        try:
            if not os.path.exists(file_path):
                return None
            # yedek dizin
            os.makedirs(backup_dir, exist_ok=True)

            # yedek dosya adı
            original_name = Path(file_path).name
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_filename = f"{timestamp}_{original_name}"
            backup_path = os.path.join(backup_dir, backup_filename)

            # dosyayı kopyalar
            await asyncio.to_thread(lambda: shutil.copy2(file_path, backup_path))
            logger.info(f"Dosya yedeği oluşturuldu: {backup_path}")
            return backup_path
        except Exception as e:
            logger.error(f"Dosya yedekleme hatası: {e}")
            return None

    @classmethod
    def get_supported_formats(cls) -> dict:
        # desteklenen dosya formatlarını döner
        return {
            "extensions": list(cls.SUPPORTED_EXTENSIONS),
            "mime_types": list(cls.SUPPORTED_MIME_TYPES),
            "max_size_mb": cls.MAX_FILE_SIZE / (1024 * 1024),
            "min_size_bytes": cls.MIN_FILE_SIZE
        }


class TempFileManager:
    # Bu sınıf, Python'ın `async with` ifadesiyle kullanılabilen bir asenkron context manager'dır.
    # aenter ve aexit metotları sayesinde, dosyanın otomatik olarak oluşturulmasını iş bittiğinde silinmesini sağlar.
    def __init__(self, file_content: bytes, filename: str):
        self.file_content = file_content
        self.filename = filename
        self.temp_path: Optional[str] = None

    async def __aenter__(self) -> str:
        # context manager girişi
        self.temp_path = await FileHandler.save_temp_file(
            self.file_content,
            self.filename
        )
        return self.temp_path

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # context manager çıkışı
        if self.temp_path:
            await FileHandler.cleanup_temp_file(self.temp_path)
