import logging
import numpy as np
from datetime import datetime
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, Query, BackgroundTasks
from pydantic import BaseModel, Field

from app.services.database_service import DatabaseService
from app.services.matching_service import MatchingService, initialize_matching_service
from app.services.nlp_service import NLPService

logger = logging.getLogger(__name__)
router = APIRouter()


# modeller API'ye gelen isteklerin yapısını ve veri tiplerini tanımlar.
# FastAPI, bu modelleri kullanarak otomatik veri doğrulama ve dökümantasyon oluşturur.
class MatchingWeightsRequest(BaseModel):
    # Field ile alanlara varsayılan değerler, validasyon kuralları (ge=büyük veya eşit, le=küçük veya eşit) ve açıklamalar eklenir
    skills: float = Field(0.4, ge=0.0, le=1.0, description="Beceri ağırlığı")
    experience: float = Field(0.3, ge=0.0, le=1.0, description="Deneyim ağırlığı")
    education: float = Field(0.2, ge=0.0, le=1.0, description="Eğitim ağırlığı")
    similarity: float = Field(0.1, ge=0.0, le=1.0, description="Benzerlik ağırlığı")


class BulkMatchRequest(BaseModel):
    # Toplu eşleştirme isteği için model
    job_ids: Optional[List[str]] = Field(None, description="İş ilanı ID'leri (boşsa tümü)")
    cv_ids: Optional[List[str]] = Field(None, description="CV ID'leri (boşsa tümü)")
    top_k: int = Field(10, ge=1, le=100, description="Döndürülecek sonuç sayısı")
    min_score: float = Field(0.3, ge=0.0, le=1.0, description="Minimum eşleşme skoru")
    weights: Optional[MatchingWeightsRequest] = Field(None, description="Özel ağırlıklar")


# --- Dependencies ---
# Endpoint fonksiyonları, bu fonksiyonları parametre olarak alarak ihtiyaç duydukları servis örneklerine ulaşır.
async def get_database() -> DatabaseService:
    # Veritabanı servisi örneğini döndüren bağımlılık fonksiyonu
    return DatabaseService.get_instance()


async def get_matching_service() -> MatchingService:
    return await initialize_matching_service()


async def get_nlp_service() -> NLPService:
    return NLPService.get_instance()


# --- Helper Functions ---
# kod tekrarını önlemek ve endpoint'lerin mantığını daha temiz tutmak için kullanılır.
def _format_match_response(results: List[Any], job_id: str = None, cv_id: str = None) -> Dict[str, Any]:
    # Servisten gelen eşleştirme sonuçlarını standart bir API yanıt formatına dönüştürür
    if not results:
        return {
            "success": True,
            "message": "Uygun eşleşme bulunamadı",
            "job_id": job_id,
            "cv_id": cv_id,
            "matches": [],
            "total_matches": 0
        }

    # Sonuçları döngüye alarak her birini bir dictionary'e çevirir
    matches = []
    for result in results:
        matches.append({
            "cv_id": result.cv_id,
            "job_id": result.job_id,
            "overall_score": result.overall_score,
            "skill_score": result.skill_score,
            "experience_score": result.experience_score,
            "education_score": result.education_score,
            "similarity_score": result.similarity_score,
            "match_percentage": result.match_percentage,
            "missing_skills": result.missing_skills,
            "created_at": result.created_at
        })

    return {
        "success": True,
        "message": f"{len(results)} uygun eşleşme bulundu",
        "job_id": job_id,
        "cv_id": cv_id,
        "matches": matches,
        "total_matches": len(results)
    }


def _convert_weights_to_dict(weights: Optional[MatchingWeightsRequest]) -> Optional[Dict[str, float]]:
    # Pydantic MatchingWeightsRequest modelini, servisin kullanabileceği bir dictionary'e çevirir
    if not weights:
        return None

    return {
        "skills": weights.skills,
        "experience": weights.experience,
        "education": weights.education,
        "similarity": weights.similarity
    }


# --- API Endpoints ---
@router.post("/matching/find-cvs-for-job/{job_id}")
async def find_cvs_for_job(
        job_id: str,  # URL'den gelen dinamik parametre
        top_k: int = Query(10, ge=1, le=100, description="Döndürülecek CV sayısı"),
        min_score: float = Query(0.3, ge=0.0, le=1.0, description="Minimum eşleşme skoru"),
        weights: Optional[MatchingWeightsRequest] = None,
        matching_service: MatchingService = Depends(get_matching_service)) -> Dict[str, Any]: # Bağımlılık enjeksiyonu

    # Belirli bir iş ilanı ID'si için en uygun CV'leri bulur ve listeler.
    try:
        weight_dict = _convert_weights_to_dict(weights)  # Ağırlık modelini dictionary'e çevirir

        # Asıl işi yapması için matching_service'deki ilgili metodu çağırır
        results = await matching_service.find_matching_cvs_for_job(
            job_id=job_id,
            top_k=top_k,
            min_score=min_score,
            weights=weight_dict
        )

        # Dönen sonuçları standart bir API yanıtına formatlar
        response = _format_match_response(results, job_id=job_id)
        # Yanıta hangi parametrelerin kullanıldığına dair ek bilgi ekler
        response["parameters"] = {
            "top_k": top_k,
            "min_score": min_score,
            "weights_used": weight_dict or matching_service.default_weights
        }

        return response

    except Exception as e:
        logger.error(f"CV matching hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"CV eşleştirme işlemi başarısız: {str(e)}"
        )


@router.post("/matching/find-jobs-for-cv/{cv_id}")
async def find_jobs_for_cv(
        cv_id: str,
        top_k: int = Query(10, ge=1, le=100),
        min_score: float = Query(0.3, ge=0.0, le=1.0),
        weights: Optional[MatchingWeightsRequest] = None,
        only_active: bool = Query(True, description="Sadece aktif iş ilanları"),
        matching_service: MatchingService = Depends(get_matching_service),
        db: DatabaseService = Depends(get_database)) -> Dict[str, Any]:

    # Belirli bir CV ID'si için en uygun iş ilanlarını bulur ve listeler
    try:
        weight_dict = _convert_weights_to_dict(weights)

        # Eşleştirme servisini çağırarak anlamsal ve kural bazlı en uygun iş ilanlarını bulur
        results = await matching_service.find_matching_jobs_for_cv(
            cv_id=cv_id,
            top_k=top_k,
            min_score=min_score,
            weights=weight_dict
        )

        # Eğer servis hiç sonuç döndürmediyse işlemi sonlandırır
        if not results:
            return _format_match_response([], cv_id=cv_id)

        # Job detaylarını ekle ve filtrele
        matches = await _add_job_details_to_matches(results, db, only_active)

        return {
            "success": True,
            "message": f"{len(matches)} uygun iş ilanı bulundu",
            "cv_id": cv_id,
            "matches": matches,
            "total_matches": len(matches),
            "parameters": {
                "top_k": top_k, "min_score": min_score, "only_active": only_active,
                "weights_used": weight_dict or matching_service.default_weights
            }
        }

    except Exception as e:
        logger.error(f"Job matching hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"İş ilanı eşleştirme işlemi başarısız: {str(e)}"
        )


async def _add_job_details_to_matches(results: List[Any], db: DatabaseService, only_active: bool) -> List[
    Dict[str, Any]]:
    # Eşleştirme sonuçlarına iş ilanı detaylarını ekler
    matches = []

    for result in results:
        try:
            jobs = await db.find_jobs({"job_id": result.job_id})
            if not jobs:
                continue

            job_data = jobs[0]

            # Eğer sadece aktif ilanlar isteniyorsa ve mevcut ilan aktif değilse bu sonucu atlar
            if only_active and job_data.get("status") != "active":
                continue

            # Yanıta eklenecek iş bilgisi dictionary'sini oluşturur
            job_info = {
                "title": job_data.get("details", {}).get("title"),
                "company": job_data.get("details", {}).get("company"),
                "location": job_data.get("details", {}).get("location"),
                "work_type": job_data.get("details", {}).get("work_type"),
                "status": job_data.get("status")
            }

            match_dict = {
                "job_id": result.job_id,
                "job_info": job_info,
                "overall_score": result.overall_score,
                "skill_score": result.skill_score,
                "experience_score": result.experience_score,
                "education_score": result.education_score,
                "similarity_score": result.similarity_score,
                "match_percentage": result.match_percentage,
                "missing_skills": result.missing_skills,
                "created_at": result.created_at
            }

            matches.append(match_dict)

        except Exception as e:
            logger.error(f"Job detail ekleme hatası {result.job_id}: {e}")
            continue

    return matches


@router.post("/matching/bulk-match")
async def bulk_match(
        request: BulkMatchRequest,
        background_tasks: BackgroundTasks, # Uzun süren işlemleri arka planda çalıştırmak için
        matching_service: MatchingService = Depends(get_matching_service)) -> Dict[str, Any]:
    # Toplu eşleştirme işlemini bir arka plan görevi olarak başlatır
    try:
        weight_dict = _convert_weights_to_dict(request.weights)

        # _perform_bulk_matching fonksiyonunu isteğin parametreleriyle bir arka plan görevi olarak atar
        # FastAPI, bu endpoint'ten yanıt döndükten sonra bu görevi çalıştırmaya devam eder.
        background_tasks.add_task(
            _perform_bulk_matching,matching_service, request.job_ids,
            request.cv_ids, request.top_k, request.min_score, weight_dict
        )

        return {
            "success": True,
            "message": "Toplu eşleştirme işlemi başlatıldı",
            "status": "processing",
            "parameters": {
                "job_count": len(request.job_ids) if request.job_ids else "all",
                "cv_count": len(request.cv_ids) if request.cv_ids else "all",
                "top_k": request.top_k,
                "min_score": request.min_score
            }
        }

    except Exception as e:
        logger.error(f"Bulk matching başlatma hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Toplu eşleştirme başlatılamadı: {str(e)}"
        )


async def _perform_bulk_matching(
        matching_service: MatchingService,
        job_ids: Optional[List[str]],
        cv_ids: Optional[List[str]],
        top_k: int,
        min_score: float,
        weights: Optional[Dict[str, float]]
) -> None:
    # Arka planda toplu eşleştirme yapar
    try:
        db = DatabaseService.get_instance()

        # Eğer istekte belirli job_id'leri verilmişse onları, verilmemişse tüm aktif iş ilanlarını alır
        if job_ids:
            jobs_to_process = []
            for job_id in job_ids:
                jobs = await db.find_jobs({"job_id": job_id})
                jobs_to_process.extend(jobs)
        else:
            jobs_to_process = await db.find_jobs({"status": "active"})

        total_matches = 0
        for job in jobs_to_process:
            job_id = job.get("job_id")
            if not job_id:
                continue

            try:
                results = await matching_service.find_matching_cvs_for_job(
                    job_id=job_id,
                    top_k=top_k,
                    min_score=min_score,
                    weights=weights
                )
                total_matches += len(results)

            except Exception as e:
                logger.error(f"Job {job_id} için matching hatası: {e}")
                continue

        logger.info(f"Toplu eşleştirme tamamlandı: {total_matches} sonuç")

    except Exception as e:
        logger.error(f"Bulk matching hatası: {e}")


@router.get("/matching/results")
async def get_matching_results(
        # Filtreleme ve sayfalama için URL Query parametreleri tanımlanır
        cv_id: Optional[str] = Query(None, description="CV ID filtresi"),
        job_id: Optional[str] = Query(None, description="Job ID filtresi"),
        min_score: float = Query(0.0, ge=0.0, le=1.0, description="Minimum skor"),
        skip: int = Query(0, ge=0),
        limit: int = Query(20, ge=1, le=100),
        matching_service: MatchingService = Depends(get_matching_service)) -> Dict[str, Any]:

    # Veritabanına kaydedilmiş eşleştirme sonuçlarını filtreleyerek ve sayfalayarak getirir
    try:
        results = await matching_service.get_match_results(
            cv_id=cv_id,
            job_id=job_id,
            min_score=min_score
        )

        total_results = len(results)
        paginated_results = results[skip:skip + limit]

        return {
            "success": True,
            "results": paginated_results,
            "pagination": {"total": total_results, "skip": skip, "limit": limit, "has_more": skip + limit < total_results},
            "filters": {"cv_id": cv_id, "job_id": job_id, "min_score": min_score}
        }

    except Exception as e:
        logger.error(f"Match sonuçları getirme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="Eşleştirme sonuçları getirilemedi"
        )


@router.post("/matching/update-weights")
async def update_matching_weights(
        weights: MatchingWeightsRequest,
        matching_service: MatchingService = Depends(get_matching_service)) -> Dict[str, Any]:

    # Eşleştirme algoritmasının varsayılan ağırlıklarını günceller
    try:
        weight_dict = _convert_weights_to_dict(weights)

        total_weight = sum(weight_dict.values())
        # Gönderilen ağırlıkların toplamının 1.0 olup olmadığını kontrol eder
        if abs(total_weight - 1.0) > 0.01:
            raise HTTPException(
                status_code=400,
                detail=f"Ağırlıkların toplamı 1.0 olmalı. Mevcut toplam: {total_weight}"
            )

        # Servisteki ağırlıkları günceller
        matching_service.update_weights(weight_dict)

        return {
            "success": True,
            "message": "Matching ağırlıkları güncellendi",
            "new_weights": weight_dict
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ağırlık güncelleme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="Ağırlıklar güncellenemedi"
        )


@router.get("/matching/stats")
async def get_matching_stats(matching_service: MatchingService = Depends(get_matching_service)) -> Dict[str, Any]:
    # Matching servisi istatistiklerini döner
    try:
        stats = matching_service.get_stats()

        return {
            "success": True,
            "stats": stats,
            "timestamp": datetime.utcnow()
        }

    except Exception as e:
        logger.error(f"Stats getirme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="İstatistikler getirilemedi"
        )


@router.post("/matching/similarity")
async def calculate_similarity(
        cv_id: str,
        job_id: str,
        nlp_service: NLPService = Depends(get_nlp_service),
        db: DatabaseService = Depends(get_database)) -> Dict[str, Any]:

    # Belirli bir CV ve iş ilanı arasındaki anlamsal benzerlik skorunu anlık olarak hesaplar
    try:
        # CV ve Job embedding'lerini al
        cv_data = await db.find_cv_by_id(cv_id)
        if not cv_data or not cv_data.get("embeddings"):
            raise HTTPException(status_code=404, detail="CV embedding bulunamadı")

        jobs = await db.find_jobs({"job_id": job_id})
        if not jobs or not jobs[0].get("embeddings"):
            raise HTTPException(status_code=404, detail="Job embedding bulunamadı")

        # Embeddingleri numpy array'e çevir
        cv_embedding = np.array(cv_data["embeddings"], dtype=np.float32)
        job_embedding = np.array(jobs[0]["embeddings"], dtype=np.float32)

        # NLP servisi aracılığıyla iki vektör arasındaki kosinüs benzerliğini hesaplar
        similarity = await nlp_service.calculate_similarity(cv_embedding, job_embedding)

        return {
            "success": True, "cv_id": cv_id, "job_id": job_id,
            "similarity_score": similarity, "similarity_percentage": round(similarity * 100, 2)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Benzerlik hesaplama hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="Benzerlik hesaplanamadı"
        )