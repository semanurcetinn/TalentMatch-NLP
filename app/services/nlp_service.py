import asyncio
import logging
from typing import Optional, List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
from concurrent.futures import ThreadPoolExecutor   # CPU-yoğun senkron işlemleri asenkron kod içinde çalıştırmak için.
import os  # Ortam değişkenlerini (environment variables) okumak için

from app.models.cv_model import CVData
from app.models.job_model import JobData

# logların hangi modülden geldiğini belirtir.
logger = logging.getLogger(__name__)


class NLPService:
    # Bu sınıf Singleton tasarım desenini kullanır. Yani uygulamada bu sınıftan sadece bir tane nesne oluşturulur.
    # _instance değişkeni bu tek nesneyi tutar.
    _instance: Optional["NLPService"] = None

    def __init__(self):
        # Model, ilk ihtiyaç duyulduğunda yüklenecek (Lazy Loading).
        self._embedding_model: Optional[SentenceTransformer] = None
        self._executor = ThreadPoolExecutor(max_workers=2)  # aynı anda en fazla 2 thread'in bu işler için kullanılacağını belirtir.

        # model cofiguration
        self.model_name = os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
        )
        self.embedding_dim = 768
        self.max_text_length = 5000  # Modele gönderilecek metinlerin max karakter uzunluğu

    @classmethod
    def get_instance(cls) -> "NLPService":
        if cls._instance is None:  # Eğer nesne daha önce oluşturulmadıysa, yeni bir tane oluşturur.
            cls._instance = cls()
        return cls._instance

    @property
    def embedding_model(self) -> SentenceTransformer:
        # Lazy loading ile embedding modelini yükler
        if self._embedding_model is None:
            logger.info(f"Embedding modeli yükleniyor: {self.model_name}")
            # SentenceTransformer kütüphanesi ile modeli indirip belleğe yükler
            self._embedding_model = SentenceTransformer(self.model_name)
            logger.info("Embedding modeli yüklendi")
        return self._embedding_model

    def _preprocess_text(self, text: str) -> str:
        # Metni embedding modeline vermeden önce temizlemek ve hazırlamak için kullanılan özel metot.
        if not text:
            return ""

        # boşlukları normalize eder
        cleaned_text = " ".join(text.split())

        # çok uzun metinleri kısaltır
        if len(cleaned_text) > self.max_text_length:
            cleaned_text = cleaned_text[:self.max_text_length]
            logger.debug(f"Metin kısaltıldı: {len(text)} -> {len(cleaned_text)} karakter")

        return cleaned_text

    async def generate_text_embedding(self, text: str) -> Optional[np.ndarray]:
        # Verilen tek bir metin için asenkron olarak bir embedding vektörü oluşturur
        try:
            # Gelen metin boş veya sadece boşluklardan oluşuyorsa, işlem yapma.
            if not text or not text.strip():
                logger.warning("Boş metin için embedding oluşturulamaz")
                return None

            # metni ön işler
            processed_text = self._preprocess_text(text)

            if not processed_text:
                return None

            # `run_in_executor` ile CPU-yoğun senkron fonksiyonu (_generate_embedding_sync)
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                self._executor,
                self._generate_embedding_sync,
                processed_text
            )

            return embedding
        except Exception as e:
            logger.error(f"Embedding oluşturma hatası: {e}")
            return None

    def _generate_embedding_sync(self, text: str) -> np.ndarray:
        # senkron embedding oluşturur
        embeddings = self.embedding_model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embeddings[0].astype(np.float32)

    async def generate_cv_embeddings(self, cv_data: CVData) -> Optional[np.ndarray]:
        # cv verisi için embedding oluşturur
        try:
            # cv için aranabilir metin oluşturur
            searchable_text_parts = []

            # isim
            if cv_data.name:
                searchable_text_parts.append(cv_data.name)

            # beceriler
            if cv_data.skills:
                searchable_text_parts.append(" ".join(cv_data.skills))

            # ham metin özeti
            if cv_data.raw_text:
                summary_part = cv_data.raw_text[:1000]
                searchable_text_parts.append(summary_part)

            # tecrübe bilgisi
            if cv_data.experience_years > 0:
                searchable_text_parts.append(f"{cv_data.experience_years} yıl deneyim")

            # eğitim seviyesi
            education_map = {
                1: "lise",
                2: "ön lisans",
                3: "lisans",
                4: "yüksek lisans",
                5: "doktora"
            }
            if cv_data.education_level > 0:
                education_text = education_map.get(cv_data.education_level, "")
                if education_text:
                    searchable_text_parts.append(f"{education_text} mezunu")

            # metinleri birleştirir
            combined_text = " ".join(searchable_text_parts)

            if not combined_text.strip():
                logger.warning("CV için embedding metni oluşturulamadı")
                return None

            return await self.generate_text_embedding(combined_text)

        except Exception as e:
            logger.error(f"CV embedding oluşturma hatası: {e}")
            return None

    async def generate_job_embeddings(self, job_data: JobData) -> Optional[np.ndarray]:
        # iş ilanı için embedding oluşturur
        try:
            searchable_text_parts = []

            # iş başlığı
            if job_data.details.title:
                searchable_text_parts.append(job_data.details.title)

            # şirket
            if job_data.details.company:
                searchable_text_parts.append(job_data.details.company)

            # gerekli beceriler
            if job_data.requirements.required_skills:
                searchable_text_parts.append(" ".join(job_data.requirements.required_skills))

            # Tercih edilen beceriler
            if job_data.requirements.preferred_skills:
                searchable_text_parts.append(" ".join(job_data.requirements.preferred_skills))

            # İş açıklaması (özet)
            if job_data.details.description:
                description_summary = job_data.details.description[:1000]
                searchable_text_parts.append(description_summary)

            # Lokasyon
            if job_data.details.location:
                searchable_text_parts.append(job_data.details.location)

            # Tecrübe gereksinimleri
            if job_data.requirements.min_experience_years > 0:
                searchable_text_parts.append(
                    f"minimum {job_data.requirements.min_experience_years} yıl tecrübe"
                )

            # Metinleri birleştir
            combined_text = " ".join(searchable_text_parts)

            if not combined_text.strip():
                logger.warning("İş ilanı için embedding metni oluşturulamadı")
                return None

            return await self.generate_text_embedding(combined_text)

        except Exception as e:
            logger.error(f"İş ilanı embedding oluşturma hatası: {e}")
            return None

    async def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        # Verilen iki embedding vektörü arasındaki anlamsal benzerliği hesaplar.
        try:
            if embedding1 is None or embedding2 is None:
                return 0.0

            # Vektörler normalize edildiği için, dot product işlemi kosinüs benzerliğini verir.
            # Kosinüs benzerliği, iki vektör arasındaki açının kosinüsüdür ve -1  ile 1 arasında bir değer alır.
            similarity = np.dot(embedding1, embedding2)

            # -1, 1 aralığından 0, 1 aralığına dönüştürür
            normalized_similarity = (similarity + 1) / 2
            # Olası sayısal hatalara karşı sonucu 0.0 ile 1.0 arasında kalacak şekilde kırpar
            return float(np.clip(normalized_similarity, 0.0, 1.0))

        except Exception as e:
            logger.error(f"Benzerlik hesaplama hatası: {e}")
            return 0.0

    async def batch_generate_embeddings(self, texts: List[str]) -> List[Optional[np.ndarray]]:
        # Birden çok metin için toplu (batch) olarak embedding oluşturur tek tek oluşturmaktan daha verimli.
        try:
            if not texts:
                return []

            # metinleri ön işler
            processed_texts = [self._preprocess_text(text) for text in texts]

            # İçinde geçerli metin olanları ve orijinal indekslerini sakla.
            valid_texts = [(i, text) for i, text in enumerate(processed_texts) if text.strip()]

            if not valid_texts:
                return [None] * len(texts)

            # toplu embedding oluşturur
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                self._executor,
                self._batch_generate_embeddings_sync,
                [text for _, text in valid_texts]
            )

            # sonuçları orijinal sıraya göre düzenler
            result = [None] * len(texts)
            for embedding, (original_index, _) in zip(embeddings, valid_texts):
                result[original_index] = embedding

            return result
        except Exception as e:
            logger.error(f"Toplu embedding oluşturma hatası: {e}")
            return [None] * len(texts)

    def _batch_generate_embeddings_sync(self, texts: List[str]) -> List[np.ndarray]:
        # Toplu embedding oluşturan senkron yardımcı metot
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=8  # Modelin aynı anda kaç metni işleyeceğini belirtir.
        )
        return [emb.astype(np.float32) for emb in embeddings]

    async def find_similar_embeddings(self,
                                      query_embedding: np.ndarray,
                                      candidate_embeddings: List[np.ndarray],  # Aday embedding'ler
                                      top_k: int = 10) -> List[Dict[str, Any]]:  # Döndürülecek sonuç sayısı
        # Bir sorgu embedding'ine en çok benzeyen aday embedding'leri bulur.
        try:
            if not candidate_embeddings:
                return []

            similarities = []
            # Her bir aday embedding ile sorgu embedding'i arasındaki benzerliği hesaplar
            for i, candidate_emb in enumerate(candidate_embeddings):
                if candidate_emb is not None:
                    similarity = await self.calculate_similarity(query_embedding, candidate_emb)
                    similarities.append({
                        "index": i,
                        "similarity": similarity
                    })

            # benzerlik skoruna göre sıralar
            similarities.sort(key=lambda x: x["similarity"], reverse=True)

            return similarities[:top_k]
        except Exception as e:
            logger.error(f"Benzer embedding bulma hatası: {e}")
            return []

    def get_model_info(self) -> Dict[str, Any]:
        # model bilgilerini döner
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dim,
            "max_text_length": self.max_text_length,
            "is_loaded": self._embedding_model is not None
        }

    async def cleanup(self):
        # kaynakları temizler
        if self._executor:
            self._executor.shutdown(wait=True)
            logger.info("NLP Service kaynakları temizlendi.")
