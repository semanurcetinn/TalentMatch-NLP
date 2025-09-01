import json
import logging  # Uygulama içinde olayları kaydetmek (loglamak) için.
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
import faiss  # Vektör benzerlik araması için Facebook AI Similarity Search kütüphanesi.
import os
import numpy as np

from app.services.database_service import DatabaseService
from app.services.nlp_service import NLPService
from app.models.job_model import JobData
from app.models.cv_model import CVData, calculate_cv_match_score

# Hata ayıklama ve takip için kullanılır.
logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    cv_id: str
    job_id: str
    overall_score: float  # Tüm puanların ağırlıklı ortalaması olan genel eşleşme puanı.
    skill_score: float
    experience_score: float
    education_score: float
    similarity_score: float  # Vektörel (anlamsal) benzerlik puanı
    missing_skills: List[str]  # CV'de eksik olan yeteneklerin listesi.
    match_percentage: float  # Genel puanın yüzde olarak ifadesi.
    created_at: datetime

    # Veritabanına kaydetmek veya API yanıtı olarak göndermek için nesneyi dictionary formatına çevirir.
    def to_dict(self) -> Dict[str, Any]:
        return {
            "cv_id": self.cv_id,
            "job_id": self.job_id,
            "overall_score": self.overall_score,
            "skill_score": self.skill_score,
            "experience_score": self.experience_score,
            "education_score": self.education_score,
            "similarity_score": self.similarity_score,
            "missing_skills": self.missing_skills,
            "match_percentage": self.match_percentage,
            "created_at": self.created_at
        }


# FAISS kullanarak vektörleri depolayan ve arayan sınıf.
class FAISSVectorStore:

    def __init__(self, dimension: int = 768):
        self.dimension = dimension  # Vektörlerin boyutu
        self.cv_index: Optional[faiss.Index] = None  # CV vektörlerini tutacak FAISS indeksi
        self.job_index: Optional[faiss.Index] = None
        self.cv_ids: List[str] = []  # CV idlerini vektör sırasıyla tutan liste.
        self.job_ids: List[str] = []

        # indeks ve ID listelerinin kaydedileceği dosya yolları.
        self.cv_index_path = "data/cv_faiss.index"
        self.job_index_path = "data/job_faiss.index"
        self.cv_ids_path = "data/cv_ids.json"
        self.job_ids_path = "data/job_ids.json"

        # data klasörünün var olduğundan emin ol, yoksa oluştur.
        os.makedirs("data", exist_ok=True)

        # FAISS indekslerini başlat veya diskten yükle.
        self._initialize_indexes()

    # faiss indexlerini başlatır
    def _initialize_indexes(self):
        try:
            # Eğer CV indeks dosyası ve ID dosyası varsa diskten yükler
            if os.path.exists(self.cv_index_path) and os.path.exists(self.cv_ids_path):
                self.cv_index = faiss.read_index(self.cv_index_path)
                with open(self.cv_ids_path, "r") as f:
                    self.cv_ids = json.load(f)
                logger.info(f"CV index yüklendi: {len(self.cv_ids)} kayıt")
            else:
                # yoksa yeni bir boş FAISS indeksi oluştur.
                self.cv_index = faiss.IndexFlatIP(self.dimension)
                logger.info("Yeni CV index oluşturuldu")

            # aynı işlemi iş ilanı indexi için de yapar
            if os.path.exists(self.job_index_path) and os.path.exists(self.job_ids_path):
                self.job_index = faiss.read_index(self.job_index_path)
                with open(self.job_ids_path, "r") as f:
                    self.job_ids = json.load(f)
                logger.info(f"Job index yüklendi: {len(self.job_ids)} kayıt")
            else:
                self.job_index = faiss.IndexFlatIP(self.dimension)
                logger.info("Yeni Job Index oluşturuldu")

        except Exception as e:
            # Herhangi bir hata olursa logla ve sıfırdan boş indeksler oluşturur
            logger.error(f"FAISS index başlatma hatası: {e}")

            self.cv_index = faiss.IndexFlatIP(self.dimension)
            self.job_index = faiss.IndexFlatIP(self.dimension)
            self.cv_ids = []
            self.job_ids = []

    # CV vektörünü indekse ekleyen metot.
    def add_cv_embedding(self, cv_id: str, embedding: np.ndarray):
        try:
            # vektörün geçerli olup olmadığını kontrol eder
            if embedding is None or len(embedding) != self.dimension:
                logger.warning(f"Geçersiz CV embedding: {cv_id}")
                return False

            # vektörü normalize eder
            embedding = embedding / np.linalg.norm(embedding)

            # Vektörü FAISS'in beklediği formata getirir (2D array) ve indekse ekler
            self.cv_index.add(embedding.reshape(1, -1).astype(np.float32))
            self.cv_ids.append(cv_id)

            logger.debug(f"CV embedding eklendi: {cv_id}")
            return True

        except Exception as e:
            logger.error(f"CV embedding ekleme hatası: {e}")
            return False

    # iş ilanı vektörünü indekse ekler
    def add_job_embedding(self, job_id: str, embedding: np.ndarray):
        try:
            if embedding is None or len(embedding) != self.dimension:
                logger.warning(f"Geçersiz Job embeddiing: {job_id}")
                return False

            embedding = embedding / np.linalg.norm(embedding)

            self.job_index.add(embedding.reshape(1, -1).astype(np.float32))
            self.job_ids.append(job_id)

            logger.debug(f"Job embedding eklendi: {job_id}")
            return True

        except Exception as e:
            logger.error(f"Job embedding ekleme hatası: {e}")
            return False

    # iş ilanı vektörüne en benzer CV'leri arayan metot.
    def search_similar_cvs(self, job_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        try:
            # eğer cv indexi boşsa boş liste döndürür
            if self.cv_index.ntotal == 0:
                return []

            # arama yapılacak vektörü normalize eder
            job_embedding = job_embedding / np.linalg.norm(job_embedding)

            # FAISS'te arama yapar min ile top_k'nın indeksteki eleman sayısını geçmemesini sağlar
            scores, indices = self.cv_index.search(
                job_embedding.reshape(1, -1).astype(np.float32),
                min(top_k, self.cv_index.ntotal))

            results = []
            # Sonuçları (puan ve indeks) dolaşarak ID'leri bul ve listeye ekler
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.cv_ids):
                    results.append((self.cv_ids[idx], float(score)))

            return results

        except Exception as e:
            logger.error(f"CV arama hatası: {e}")
            return []

    # CV vektörüne en benzer iş ilanlarını arayan metot.
    def search_similar_jobs(self, cv_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        try:
            if self.job_index.ntotal == 0:
                return []

            cv_embedding = cv_embedding / np.linalg.norm(cv_embedding)

            scores, indices = self.job_index.search(
                cv_embedding.reshape(1, -1).astype(np.float32),
                min(top_k, self.job_index.ntotal))

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.job_ids):
                    results.append((self.job_ids[idx], float(score)))

            return results

        except Exception as e:
            logger.error(f"Job arama hatası: {e}")
            return []

    # Hafızadaki indeksleri ve ID listelerini diske kaydeder
    def save_indexes(self):
        try:
            # CV indeksi doluysa hem FAISS indeksini hem de ID listesini (JSON olarak) kaydeder
            if self.cv_index and self.cv_index.ntotal > 0:
                faiss.write_index(self.cv_index, self.cv_index_path)
                with open(self.cv_ids_path, "w") as f:
                    json.dump(self.cv_ids, f)
                logger.info(f"CV index kaydedildi: {len(self.cv_ids)} kayıt")

            # aynı işlem iş ilanı için
            if self.job_index and self.job_index.ntotal > 0:
                faiss.write_index(self.job_index, self.job_index_path)
                with open(self.job_ids_path, "w") as f:
                    json.dump(self.job_ids, f)
                logger.info(f"Job index kaydedildi: {len(self.job_ids)} kayıt")

        except Exception as e:
            logger.error(f"Index kaydetme hatası: {e}")

    def reset_indexes(self):
        # Mevcut tüm indeksleri ve ID listelerini temizler.

        try:
            # CV indeksi için hafızayı temizler ve boş bir indeks oluşturur
            self.cv_index = faiss.IndexFlatIP(self.dimension)
            self.cv_ids = []
            logger.info("CV indeksi sıfırlandı.")

            # İş ilanı indeksi için aynı şekilde
            self.job_index = faiss.IndexFlatIP(self.dimension)
            self.job_ids = []
            logger.info("Job indeksi sıfırlandı.")

        except Exception as e:
            logger.error(f"İndeksleri sıfırlama hatası: {e}")

    def get_stats(self) -> Dict[str, int]:
        return {
            "cv_count": len(self.cv_ids),
            "job_count": len(self.job_ids),
            "cv_index_size": self.cv_index.ntotal if self.cv_index else 0,
            "job_index_size": self.job_index.ntotal if self.job_index else 0
        }


class MatchingService:
    _instance: Optional["MatchingService"] = None  # Sınıfın tek bir örneğini tutacak değişken.

    def __init__(self):
        self.vector_store = FAISSVectorStore()  # Vektör deposu nesnesini oluştur.
        self.db: Optional[DatabaseService] = None
        self.nlp: Optional[NLPService] = None

        # Puanlama için varsayılan ağırlıklar. Toplamları 1.0 olmalı.
        self.default_weights = {
            "skills": 0.4,
            "experience": 0.3,
            "education": 0.2,
            "similarity": 0.1
        }

        self.min_match_threshold = 0.3  # Eşleşme olarak kabul edilecek minimum puan.
        self.top_k_candidates = 50  # Vektör aramasında getirilecek aday sayısı.

    @classmethod
    def get_instance(cls) -> "MatchingService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # Servisi başlatan asenkron metot.
    async def initialize(self):
        try:
            self.db = DatabaseService.get_instance()
            self.nlp = NLPService.get_instance()

            # Veritabanında zaten var olan vektörleri FAISS'e yükle.
            await self._load_existing_embeddings()

            logger.info("MatchingService başlatıldı")

        except Exception as e:
            logger.error(f"MatchingService başlatma hatası: {e}")

    # Veritabanındaki mevcut vektörleri FAISS'e yükler
    async def _load_existing_embeddings(self):
        try:
            # Veritabanından "embeddings" alanı olan CV'leri bul.
            cvs = await self.db.find_cvs({"embeddings": {"$exists": True, "$ne": None}})
            for cv in cvs:
                cv_id = str(cv["_id"])
                embeddings = cv.get("embeddings")
                if embeddings:
                    embedding_array = np.array(embeddings, dtype=np.float32)
                    self.vector_store.add_cv_embedding(cv_id, embedding_array)

            # aynı işlemler iş ilanı için
            jobs = await self.db.find_jobs({"embeddings": {"$exists": True, "$ne": None}})
            for job in jobs:
                job_id = job.get("job_id")
                embeddings = job.get("embeddings")
                if job_id and embeddings:
                    embedding_array = np.array(embeddings, dtype=np.float32)
                    self.vector_store.add_job_embedding(job_id, embedding_array)

            logger.info(f"Embeddings yüklendi - CVs: {len(cvs)}, Jobs: {len(jobs)}")

        except Exception as e:
            logger.error(f"Embedding yükleme hatası: {e}")

    # Yeni bir CV'yi indekse ekleyen metot
    async def add_cv_to_index(self, cv_id: str, embedding: np.ndarray = None):
        try:
            # Eğer embedding doğrudan verilmemişse, veritabanından çeker
            if embedding is None:
                cv_data = await self.db.find_cv_by_id(cv_id)
                if not cv_data or not cv_data.get("embeddings"):
                    logger.warning(f"CV embedding bulunamadı: {cv_id}")
                    return False

                embedding = np.array(cv_data["embeddings"], dtype=np.float32)

            # Vektörü FAISS'e ekler
            success = self.vector_store.add_cv_embedding(cv_id, embedding)
            if success:
                # Başarılı olursa indeksi diske kaydeder
                self.vector_store.save_indexes()

            return success

        except Exception as e:
            logger.error(f"CV indexe ekleme hatası: {e}")
            return False

    # Yeni bir iş ilanını indekse ekle
    async def add_job_to_index(self, job_id: str, embedding: np.ndarray = None):
        try:
            # Eğer embedding verilmemişse veritabanından bulur
            if embedding is None:
                jobs = await self.db.find_jobs({"job_id": job_id})
                if not jobs or not jobs[0].get("embeddings"):
                    logger.warning(f"Job embedding bulunamadı: {job_id}")
                    return False

                embedding = np.array(jobs[0]["embeddings"], dtype=np.float32)

            success = self.vector_store.add_job_embedding(job_id, embedding)
            if success:
                self.vector_store.save_indexes()

            return success
        except Exception as e:
            logger.error(f"Job indexe ekleme hatası: {e}")
            return False

    # Belirli bir iş ilanı için en uygun CV'leri bulan ana metot.
    async def find_matching_cvs_for_job(self, job_id: str,
                                        top_k: int = None,
                                        min_score: float = None,
                                        weights: Dict[str, float] = None) -> List[MatchResult]:
        try:
            # Eğer parametreler verilmemişse varsayılan değerleri kullan
            top_k = top_k or self.top_k_candidates
            min_score = min_score or self.min_match_threshold
            weights = weights or self.default_weights

            # İlgili iş ilanını veritabanından bulur
            jobs = await self.db.find_jobs({"job_id": job_id})
            if not jobs:
                logger.warning(f"Job bulunamadı: {job_id}")
                return []

            # Veriyi JobData modeline dönüştürür
            job_data = JobData.from_dict(jobs[0])
            job_embedding = jobs[0].get("embeddings")

            if not job_embedding:
                logger.warning(f"Job embedding bulunamadı: {job_id}")
                return []

            # FAISS kullanarak anlamsal olarak en benzer CV'leri bulur top_k * 2 ile geniş havuz alıp sonra filtreler
            job_embedding_array = np.array(job_embedding, dtype=np.float32)
            similar_cvs = self.vector_store.search_similar_cvs(job_embedding_array, top_k * 2)

            match_results = []
            # Benzer CV'ler listesini dolaş.
            for cv_id, similarity_score in similar_cvs:
                try:
                    # Her bir CV'nin detayını veritabanından çek.
                    cv_data = await self.db.find_cv_by_id(cv_id)
                    if not cv_data:
                        continue

                    # Veriyi CVData modeline dönüştür.
                    cv_obj = CVData(
                        name=cv_data.get("name"),
                        email=cv_data.get("email"),
                        phone=cv_data.get("phone"),
                        skills=cv_data.get("skills", []),
                        experience_years=cv_data.get("experience_years", 0),
                        education_level=cv_data.get("education_level", 0),
                        raw_text=cv_data.get("raw_text", "")
                    )

                    match_score = calculate_cv_match_score(
                        cv_obj,
                        job_data.requirements.required_skills,
                        job_data.requirements.min_experience_years,
                        job_data.requirements.min_education_level
                    )

                    # Tüm puanları ağırlıklarla birleştirerek genel puanı hesaplar.
                    overall_score = (
                            match_score["skill_score"] * weights["skills"] +
                            match_score["experience_score"] * weights["experience"] +
                            match_score["education_score"] * weights["education"] +
                            similarity_score * weights["similarity"]
                    )

                    # Eğer genel puan belirlenen eşik değerinden yüksekse MatchResult nesnesi oluşturu
                    if overall_score >= min_score:
                        match_result = MatchResult(
                            cv_id=cv_id,
                            job_id=job_id,
                            overall_score=overall_score,
                            skill_score=match_score["skill_score"],
                            experience_score=match_score["experience_score"],
                            education_score=match_score["education_score"],
                            similarity_score=similarity_score,
                            missing_skills=match_score["missing_skills"],
                            match_percentage=overall_score * 100,
                            created_at=datetime.utcnow()
                        )

                        match_results.append(match_result)
                except Exception as e:
                    logger.error(f"CV matching hatası {cv_id}: {e}")
                    continue

            # Sonuçları en yüksek puandan en düşüğe doğru sıralar
            match_results.sort(key=lambda x: x.overall_score, reverse=True)

            # Sadece istenen `top_k` kadar sonucu alır
            final_results = match_results[:top_k]

            # Bulunan eşleşmeleri veritabanına kaydeder
            await self._save_match_results(final_results)

            return final_results

        except Exception as e:
            logger.error(f"CV matching hatası: {e}")
            return []

    # Belirli bir CV için en uygun iş ilanlarını bulan metot üstteki fonk simetriği
    async def find_matching_jobs_for_cv(self, cv_id: str,
                                        top_k: int = None,
                                        min_score: float = None,
                                        weights: Dict[str, float] = None) -> List[MatchResult]:
        try:
            top_k = top_k or self.top_k_candidates
            min_score = min_score or self.min_match_threshold
            weights = weights or self.default_weights

            cv_data = await self.db.find_cv_by_id(cv_id)
            if not cv_data:
                logger.warning(f"CV bulunamadı: {cv_id}")
                return []

            cv_embedding = cv_data.get("embeddings")
            if not cv_embedding:
                logger.warning(f"CV embedding bulunamadı: {cv_id}")
                return []

            cv_obj = CVData(
                name=cv_data.get("name"),
                email=cv_data.get("email"),
                phone=cv_data.get("phone"),
                skills=cv_data.get("skills", []),
                experience_years=cv_data.get("experience_years", 0),
                education_level=cv_data.get("education_level", 0),
                raw_text=cv_data.get("raw_text", "")
            )

            cv_embedding_array = np.array(cv_embedding, dtype=np.float32)
            similar_jobs = self.vector_store.search_similar_jobs(cv_embedding_array, top_k * 2)

            match_results = []

            for job_id, similarity_score in similar_jobs:
                try:
                    jobs = await self.db.find_jobs({"job_id": job_id})
                    if not jobs:
                        continue

                    job_data = JobData.from_dict(jobs[0])

                    match_score = calculate_cv_match_score(
                        cv_obj,
                        job_data.requirements.required_skills,
                        job_data.requirements.min_experience_years,
                        job_data.requirements.min_education_level
                    )

                    overall_score = (
                            match_score["skill_score"] * weights["skills"] +
                            match_score["experience_score"] * weights["experience"] +
                            match_score["education_score"] * weights["education"] +
                            similarity_score * weights["similarity"]
                    )

                    if overall_score >= min_score:
                        match_result = MatchResult(
                            cv_id=cv_id,
                            job_id=job_id,
                            overall_score=overall_score,
                            skill_score=match_score["skill_score"],
                            experience_score=match_score["experience_score"],
                            education_score=match_score["education_score"],
                            similarity_score=similarity_score,
                            missing_skills=match_score["missing_skills"],
                            match_percentage=overall_score * 100,
                            created_at=datetime.utcnow()
                        )
                        match_results.append(match_result)
                except Exception as e:
                    logger.error(f"Job matching hatası {job_id}: {e}")
                    continue

            match_results.sort(key=lambda x: x.overall_score, reverse=True)
            final_results = match_results[:top_k]

            await self._save_match_results(final_results)

            return final_results

        except Exception as e:
            logger.error(f"Job matching hatası: {e}")
            return []

    # Eşleşme sonuçlarını veritabanına kaydeder
    async def _save_match_results(self, results: List[MatchResult]):
        try:
            for result in results:
                # Eşleşmenin (CV-İlan çifti) daha önce kaydedilip edilmediğini kontrol eder
                existing = await self.db.database.matches.find_one({
                    "cv_id": result.cv_id,
                    "job_id": result.job_id
                })

                if existing:
                    # Eğer varsa kaydı yeni sonuçla günceller
                    await self.db.database.matches.update_one(
                        {"cv_id": result.cv_id, "job_id": result.job_id},
                        {"$set": result.to_dict()}
                    )
                else:
                    # Yoksa yeni bir kayıt olarak ekler
                    await self.db.database.matches.insert_one(result.to_dict())

        except Exception as e:
            logger.error(f"Match sonuçları kaydetme hatası: {e}")

    # Veritabanından kaydedilmiş eşleşme sonuçlarını getirir
    async def get_match_results(self, cv_id: str = None, job_id: str = None,
                                min_score: float = None) -> List[Dict[str, Any]]:
        try:
            filters = {}  # Boş filtre sözlüğü oluşturur

            # Parametreler verilmişse filtreye ekler
            if cv_id:
                filters["cv_id"] = cv_id
            if job_id:
                filters["job_id"] = job_id
            if min_score:
                filters["overall_score"] = {"$gte": min_score}  # Belirtilen puandan büyük veya eşit olanlar

            # Filtreye göre veritabanında arama yap ve puana göre tersten sırala.
            cursor = self.db.database.matches.find(filters).sort("overall_score", -1)
            results = await cursor.to_list(length=None)

            return results

        except Exception as e:
            logger.error(f"Match sonuçları getirme hatası: {e}")
            return []

    # Eşleştirme ağırlıklarını güncelleyen metot.
    def update_weights(self, weights: Dict[str, float]):

        total = sum(weights.values())
        # Ağırlıkların toplamının 1 olmasını sağlamak için normalize eder
        if total > 0:
            self.default_weights = {k: v / total for k, v in weights.items()}
            logger.info(f"Matching ağırlıkları güncellendi: {self.default_weights}")

    # Servisin genel istatistiklerini döndürür
    def get_stats(self) -> Dict[str, Any]:
        vector_stats = self.vector_store.get_stats()
        return {
            "vector_store": vector_stats,
            "weights": self.default_weights,
            "min_threshold": self.min_match_threshold,
            "top_k_default": self.top_k_candidates
        }

    async def cleanup(self):
        try:
            # Hafızadaki en son haliyle indeksleri diske kaydeder
            self.vector_store.save_indexes()
            logger.info("MatchingService temizlendi")
        except Exception as e:
            logger.error(f"Cleanup hatası: {e}")

    async def remove_cv(self, cv_id: str) -> bool:
        # CV'yi veritabanından siler ve ardından FAISS CV indeksini yeniden oluşturur.

        try:
            delete_result = await self.db.delete_cv_by_id(cv_id)

            if not delete_result:
                logger.warning(f"Veritabanından silinecek CV bulunamadı: {cv_id}")
                return False

            logger.info(f"CV veritabanından silindi: {cv_id}")

            # FAISS CV indeksini yeniden oluştur.
            await self._rebuild_cv_index_from_db()

            # Güncellenmiş indeksi diske kaydet.
            self.vector_store.save_indexes()

            return True
        except Exception as e:
            logger.error(f"CV silme ve index güncelleme hatası: {e}")
            return False

    async def remove_job(self, job_id: str) -> bool:
        # iş ilanını veritabanından siler ve ardından FAISS Job indeksini yeniden oluşturur.
        try:
            # İşi veritabanından siler
            delete_result = await self.db.delete_job_by_id(job_id)

            if not delete_result:
                logger.warning(f"Veritabanından silinecek iş ilanı bulunamadı: {job_id}")
                return False

            logger.info(f"İş ilanı veritabanından silindi: {job_id}")

            # FAISS Job indeksini yeniden oluşturur
            await self._rebuild_job_index_from_db()

            # Güncellenmiş indeksi diske kaydeder
            self.vector_store.save_indexes()

            return True
        except Exception as e:
            logger.error(f"İş ilanı silme ve index güncelleme hatası: {e}")
            return False

    async def _rebuild_cv_index_from_db(self):
        # CV indeksini sıfırlar ve veritabanındaki tüm CV'lerle yeniden doldurur.
        logger.info("CV indeksi veritabanından yeniden oluşturuluyor...")

        # FAISSVectorStore'daki CV indeksini ve ID listesini sıfırla.
        self.vector_store.cv_index = faiss.IndexFlatIP(self.vector_store.dimension)
        self.vector_store.cv_ids = []

        # Veritabanından embedding'i olan tüm CV'leri çek.
        cvs = await self.db.find_cvs({"embeddings": {"$exists": True, "$ne": None}})

        # Her bir CV'yi sıfırlanmış indekse yeniden ekle.
        for cv in cvs:
            cv_id = str(cv["_id"])
            embedding = cv.get("embeddings")
            if embedding:
                embedding_array = np.array(embedding, dtype=np.float32)
                self.vector_store.add_cv_embedding(cv_id, embedding_array)

        logger.info(f"CV indeksi {len(self.vector_store.cv_ids)} kayıt ile yeniden oluşturuldu.")

    async def _rebuild_job_index_from_db(self):
        # Job indeksini sıfırlar ve veritabanındaki tüm iş ilanlarıyla yeniden doldurur.

        logger.info("Job indeksi veritabanından yeniden oluşturuluyor...")

        # FAISSVectorStore'daki Job indeksini ve ID listesini sıfırla.
        self.vector_store.job_index = faiss.IndexFlatIP(self.vector_store.dimension)
        self.vector_store.job_ids = []

        # Veritabanından embedding'i olan tüm iş ilanlarını çek.
        jobs = await self.db.find_jobs({"embeddings": {"$exists": True, "$ne": None}})

        # Her bir ilanı sıfırlanmış indekse yeniden ekle.
        for job in jobs:
            job_id = job.get("job_id")
            embedding = job.get("embeddings")
            if job_id and embedding:
                embedding_array = np.array(embedding, dtype=np.float32)
                self.vector_store.add_job_embedding(job_id, embedding_array)

        logger.info(f"Job indeksi {len(self.vector_store.job_ids)} kayıt ile yeniden oluşturuldu.")


def create_matching_service() -> MatchingService:
    return MatchingService.get_instance()


# servisi oluşturup başlatır
async def initialize_matching_service() -> MatchingService:
    service = create_matching_service()
    await service.initialize()
    return service
