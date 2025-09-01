"""import pytest
import numpy as np

# Test edilecek servis ve modelleri import et
from app.services.nlp_service import NLPService
from app.models.cv_model import CVData
from app.models.job_model import JobData, JobDetails, JobRequirements


# --- Birim Testleri (Unit Tests) ---
# Bu testler, servisin küçük ve tekil parçalarını test eder.
# Gerçek ve yavaş olan modeli yüklemeden, sadece kodun mantığını test ederiz.

def test_preprocess_text():
    # _preprocess_text metodunun doğru çalışıp çalışmadığını test eder.
    service = NLPService.get_instance()
    # Fazla boşlukları temizleme testi
    assert service._preprocess_text("  hello   world  ") == "hello world"
    # Metin kırpma testi
    long_text = "a" * (service.max_text_length + 10)
    assert len(service._preprocess_text(long_text)) == service.max_text_length
    # Boş metin testi
    assert service._preprocess_text("") == ""


@pytest.mark.asyncio
async def test_calculate_similarity():
    # İki vektör arasındaki benzerlik hesaplamasını test eder.
    service = NLPService.get_instance()
    vec1 = np.array([1.0, 0.0, 0.0])
    vec2 = np.array([1.0, 0.0, 0.0])
    vec3 = np.array([-1.0, 0.0, 0.0])
    vec4 = np.array([0.0, 1.0, 0.0])

    # İki aynı vektörün benzerliği 1.0 olmalı
    assert await service.calculate_similarity(vec1, vec2) == 1.0
    # İki zıt vektörün benzerliği 0.0 olmalı (normalize edildiği için)
    assert await service.calculate_similarity(vec1, vec3) == 0.0
    # İki dikey vektörün benzerliği 0.5 olmalı (normalize edildiği için)
    assert await service.calculate_similarity(vec1, vec4) == 0.5


# --- Entegrasyon Testleri (Integration Tests) ---
# Bu testler, servisin farklı parçalarının birlikte ve gerçek modelle nasıl çalıştığını test eder.
# Bu testler daha yavaştır çünkü gerçek modeli yüklerler.

@pytest.fixture(scope="module")
def nlp_service() -> NLPService:
    # Testler için NLPService nesnesi oluşturan bir fixture.
    # `get_instance` kullanarak servisin tek kopyasını alıyoruz
    return NLPService.get_instance()


@pytest.mark.asyncio
async def test_model_loading(nlp_service: NLPService):
    # Modelin başarılı bir şekilde yüklendiğini test eder.
    # Modele ilk erişim burada olacak ve yüklenmesini tetikleyecek
    model = nlp_service.embedding_model
    assert model is not None
    info = nlp_service.get_model_info()
    assert info["is_loaded"] is True
    assert info["model_name"] is not None


@pytest.mark.asyncio
async def test_generate_text_embedding(nlp_service: NLPService):
    # Tek bir metin için embedding oluşturmayı test eder
    text = "Bu bir test cümlesidir."
    embedding = await nlp_service.generate_text_embedding(text)

    assert embedding is not None
    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (nlp_service.embedding_dim,)
    assert embedding.dtype == np.float32


@pytest.mark.asyncio
async def test_generate_cv_and_job_embeddings(nlp_service: NLPService):
    #CV ve İş İlanı nesnelerinden embedding oluşturmayı test eder.
    # Örnek bir CV verisi
    cv = CVData(
        name="Ahmet Yılmaz",
        skills=["Python", "Django", "JavaScript"],
        raw_text="Deneyimli bir yazılım geliştirici.",
        experience_years=5,
        education_level=3  # Lisans
    )
    cv_embedding = await nlp_service.generate_cv_embeddings(cv)
    assert cv_embedding is not None
    assert cv_embedding.shape == (nlp_service.embedding_dim,)

    # Örnek bir iş ilanı verisi
    job = JobData(
        details=JobDetails(title="Kıdemli Python Geliştirici", company="Teknoloji A.Ş."),
        requirements=JobRequirements(required_skills=["Python", "PostgreSQL"], min_experience_years=4)
    )
    job_embedding = await nlp_service.generate_job_embeddings(job)
    assert job_embedding is not None
    assert job_embedding.shape == (nlp_service.embedding_dim,)


@pytest.mark.asyncio
async def test_find_similar_embeddings(nlp_service: NLPService):
    # Benzer embedding'leri bulma fonksiyonunu test eder.
    query_text = "Yazılım geliştirici"
    candidates_text = [
        "Software developer with Python experience",  # En benzer
        "Data scientist role",
        "Product manager position",
        "Pazarlama uzmanı aranıyor"  # En az benzer
    ]

    query_embedding = await nlp_service.generate_text_embedding(query_text)
    candidate_embeddings = await nlp_service.batch_generate_embeddings(candidates_text)

    results = await nlp_service.find_similar_embeddings(query_embedding, candidate_embeddings, top_k=2)

    # Sonuçların doğru formatta ve sayıda olduğundan emin ol
    assert len(results) == 2
    assert "index" in results[0]
    assert "similarity" in results[0]

    # En benzer sonucun, beklendiği gibi "Software developer..." metni (indeks 0) olduğundan emin ol
    assert results[0]["index"] == 0
    # Benzerlik skorunun 0 ile 1 arasında olduğundan emin ol
    assert 0 <= results[0]["similarity"] <= 1"""