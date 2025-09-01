"""import pytest
import os
import tempfile
import io


# fastapi.UploadFile ve Headers'ı import et
from fastapi import UploadFile
from starlette.datastructures import Headers


# Test edilecek sınıfı göreceli yoldan import et
from app.utils.file_handler import FileHandler, TempFileManager


# --- Fikstürler (Fixtures) ---
# Bu fixtürler, testler için tekrar kullanılabilir veri ve nesneler sağlar.

@pytest.fixture
def mock_upload_file_pdf():
    # Sahte dosya içeriğini minimum boyutu aşacak şekilde büyütür.
    # Varsayılan minimum boyut 1000 byte olabilir, bu yüzden daha büyük bir değer kullanalım.
    file_content = b"%PDF-1.4\n" + b'a' * 1500  # 1500 byte ekleyerek boyutu artırıyoruz
    file_like_object = io.BytesIO(file_content)
    headers = Headers({"content-type": "application/pdf"})
    file_mock = UploadFile(filename="test_file.pdf", file=file_like_object, headers=headers)
    file_mock.size = len(file_content)
    return file_mock


@pytest.fixture
def mock_upload_file_docx():
    # Sahte bir DOCX dosya içeriği ve doğru MIME türü ile bir UploadFile nesnesi oluşturur.
    file_content = b"PK\x03\x04...fake docx content..."
    file_like_object = io.BytesIO(file_content)
    headers = Headers({"content-type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"})
    file_mock = UploadFile(filename="test_document.docx", file=file_like_object, headers=headers)
    file_mock.size = len(file_content)
    return file_mock


@pytest.fixture
def mock_upload_file_invalid_ext():
    # Desteklenmeyen uzantıya sahip sahte bir dosya oluşturur.
    file_content = b"content"
    file_like_object = io.BytesIO(file_content)
    headers = Headers({"content-type": "text/plain"})
    file_mock = UploadFile(filename="invalid.txt", file=file_like_object, headers=headers)
    file_mock.size = len(file_content)
    return file_mock


# --- Unit Testleri (Unit Tests) ---
# @pytest.mark.asyncio, asenkron test fonksiyonlarını çalıştırmak için gereklidir.

@pytest.mark.asyncio
async def test_validate_file_success(mock_upload_file_pdf):
    # Geçerli bir dosyanın başarılı bir şekilde doğrulanmasını test eder.
    assert FileHandler.validate_file(mock_upload_file_pdf) is True


def test_validate_file_invalid_extension(mock_upload_file_invalid_ext):
    # Geçersiz uzantıya sahip dosyanın doğru bir şekilde reddedilmesini test eder.
    assert FileHandler.validate_file(mock_upload_file_invalid_ext) is False


def test_validate_file_size_too_large():
    # Çok büyük dosyanın reddedilmesini test eder.
    file_content = b'a' * (FileHandler.MAX_FILE_SIZE + 1)
    file_like_object = io.BytesIO(file_content)
    headers = Headers({"content-type": "application/pdf"})
    file_mock = UploadFile(filename="large_file.pdf", file=file_like_object, headers=headers)
    file_mock.size = len(file_content)
    assert FileHandler.validate_file(file_mock) is False


@pytest.mark.asyncio
async def test_save_and_cleanup_temp_file():
    # Dosya kaydetme ve silme işlemini baştan sona test eder.
    file_content = b"This is a test file."
    filename = "test_save_file.pdf"

    # 1. Dosyayı kaydet
    temp_path = await FileHandler.save_temp_file(file_content, filename)

    # 2. Dosyanın varlığını kontrol et
    assert os.path.exists(temp_path)

    # 3. Dosyanın içeriğini kontrol et
    with open(temp_path, "rb") as f:
        content = f.read()
    assert content == file_content

    # 4. Dosyayı sil
    result = await FileHandler.cleanup_temp_file(temp_path)
    assert result is True

    # 5. Dosyanın silindiğini doğrula
    assert not os.path.exists(temp_path)


@pytest.mark.asyncio
async def test_validate_file_content_pdf():
    # PDF içeriğinin doğru şekilde doğrulandığını test eder.
    pdf_content = b"%PDF-1.4\nThis is a PDF file."
    assert await FileHandler.validate_file_content(pdf_content, ".pdf") is True


@pytest.mark.asyncio
async def test_validate_file_content_docx():
    # DOCX içeriğinin doğru şekilde doğrulandığını test eder.
    docx_content = b"PK\x03\x04...docx content..."
    assert await FileHandler.validate_file_content(docx_content, ".docx") is True


def test_sanitize_filename():
    # Dosya adını temizleme metodunu test eder.
    filename = 'test:file<name>|with\\dangerous/chars'
    sanitized = FileHandler._sanitize_filename(filename)
    # Beklenen çıktı, ardışık tehlikeli karakterler için ardışık alt çizgilerdir.
    assert sanitized == 'test_file_name__with_dangerous_chars'


@pytest.mark.asyncio
async def test_temp_file_manager_context():
    # TempFileManager sınıfının context manager olarak çalışmasını test eder.
    file_content = b"Hello, async context manager!"
    filename = "test_context.pdf"

    # `async with` bloğu otomatik olarak dosyayı oluşturacak ve silecek.
    async with TempFileManager(file_content, filename) as temp_path:
        assert os.path.exists(temp_path)
        with open(temp_path, "rb") as f:
            content = f.read()
        assert content == file_content

    # Bloktan çıkınca dosyanın silindiğini doğrula.
    assert not os.path.exists(temp_path)


@pytest.mark.asyncio
async def test_create_file_backup():
    # Yedekleme fonksiyonunu test eder.
    temp_dir = tempfile.gettempdir()
    test_file_path = os.path.join(temp_dir, "test_backup_file.txt")
    backup_dir = os.path.join(temp_dir, "test_backups")

    # Geçici test dosyasını oluştur.
    with open(test_file_path, "w") as f:
        f.write("test content")

    try:
        # Yedeklemeyi başlat.
        backup_path = await FileHandler.create_file_backup(test_file_path, backup_dir)

        # Sonuçların doğru olduğunu doğrula.
        assert backup_path is not None
        assert os.path.exists(backup_path)

        # Yedek dosyasının içeriğini kontrol et.
        with open(backup_path, "r") as f:
            content = f.read()
        assert content == "test content"

    finally:
        # Test sonrası temizlik yap.
        if os.path.exists(test_file_path):
            os.remove(test_file_path)
        if os.path.exists(backup_path):
            os.remove(backup_path)"""