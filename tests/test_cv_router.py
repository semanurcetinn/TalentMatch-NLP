"""import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch, MagicMock
import io


# Test edilecek router'ı ve uygulamanın kendisini import et
from main import app  # main.py dosyasındaki FastAPI uygulamanız
from services.cv_parser import CVData
from utils.file_handler import FileHandler

# Test için bir TestClient oluşturuyoruz
client = TestClient(app)


# --- Fikstürler (Bağımlılıkları sahteleme) ---

@pytest.fixture
def mock_db_service():
    # Veritabanı servisini sahteleyen fixtür
    with patch("services.database_service.DatabaseService") as mock:
        instance = mock.get_instance.return_value
        instance.save_file = AsyncMock(return_value="file_mock_id")
        instance.save_cv = AsyncMock(return_value="cv_mock_id")
        instance.find_cv_by_id = AsyncMock(return_value=None)
        instance.update_cv = AsyncMock(return_value=True)
        instance.delete_file = AsyncMock(return_value=None)
        instance.database = MagicMock()
        instance.database.cvs.delete_one = AsyncMock(return_value=MagicMock(deleted_count=1))
        yield instance


@pytest.fixture
def mock_nlp_service():
    # NLP servisini sahteleyen fixtür
    with patch("services.nlp_service.NLPService") as mock:
        instance = mock.get_instance.return_value
        instance.generate_cv_embeddings = AsyncMock(return_value=MagicMock(tolist=lambda: [0.1, 0.2, 0.3]))
        yield instance


@pytest.fixture
def mock_file_handler():
    # FileHandler servisini sahteleyen fixtür
    with patch("utils.file_handler.FileHandler") as mock:
        mock.validate_file = MagicMock(return_value=True)
        mock.save_temp_file = AsyncMock(return_value="mock_temp_path")
        mock.cleanup_temp_file = AsyncMock()
        yield mock


@pytest.fixture
def mock_cv_parser():
    # CV Parser servisini sahteleyen fixtür
    with patch("services.cv_parser.create_cv_parser") as mock:
        parser_instance = mock.return_value
        parser_instance.parse.return_value = CVData(
            name="Test User",
            email="test@example.com",
            phone="1234567890",
            skills=["Python", "FastAPI"],
            experience_years=5,
            education_level="Lisans",
            raw_text="Bu bir test metnidir."
        )
        yield parser_instance


# --- Test Fonksiyonları ---

def test_upload_cv_success(mock_db_service, mock_nlp_service, mock_file_handler, mock_cv_parser):
    # Başarılı bir CV yükleme senaryosunu test eder.
    # Sahte bir PDF dosyası oluşturur. Sadece ASCII karakterleri kullanıldı.
    file_content = b"This is a fake PDF file content."
    files = {"file": ("test_cv.pdf", io.BytesIO(file_content), "application/pdf")}

    # API'ye POST isteği gönderir
    response = client.post("/cv/upload", files=files)

    # Yanıtın durum kodunu ve içeriğini doğrular
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["cv_id"] == "cv_mock_id"
    assert data["data"]["has_embeddings"] is True

    # Mock edilen fonksiyonların doğru çağrıldığını doğrular
    mock_file_handler.validate_file.assert_called_once()
    mock_file_handler.save_temp_file.assert_awaited_once()
    mock_nlp_service.generate_cv_embeddings.assert_awaited_once()
    mock_file_handler.cleanup_temp_file.assert_awaited_once()


def test_upload_cv_invalid_file(mock_file_handler):
    # Geçersiz dosya formatı senaryosunu test eder.
    # validate_file fonksiyonunun False dönmesi için ayarlar
    mock_file_handler.validate_file.return_value = False

    file_content = b"plain text"
    files = {"file": ("invalid.txt", io.BytesIO(file_content), "text/plain")}

    response = client.post("/cv/upload", files=files)

    # Beklenen 400 durum kodunu ve hata detayını doğrular
    assert response.status_code == 400
    assert "Geçersiz dosya formatı" in response.json()["detail"]

"""