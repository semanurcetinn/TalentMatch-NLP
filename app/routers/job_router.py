import logging
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

from app.models.job_model import (JobData, JobStatus, RemoteType, create_job_from_description, validate_job,
                              extract_job_requirements)
from app.services.database_service import DatabaseService
from app.services.nlp_service import NLPService
from app.services.matching_service import MatchingService

logger = logging.getLogger(__name__)
router = APIRouter()


# pydantic models for API requests
class JobCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)  # Field(...) -> zorunlu alan
    company: str = Field(..., min_length=1, max_length=100)
    description: str = Field(..., min_length=50)
    department: Optional[str] = Field(None, max_length=100)
    location: Optional[str] = Field(None, max_length=200)
    work_type: Optional[str] = Field(default="full_time", pattern="^(full_time|part_time|contract|internship|freelance)$")
    remote_type: Optional[str] = Field(default="on_site", pattern="^(on_site|remote|hybrid)$")
    required_skills: Optional[List[str]] = Field(default_factory=list)
    preferred_skills: Optional[List[str]] = Field(default_factory=list)
    min_experience_years: Optional[int] = Field(0, ge=0, le=50)
    max_experience_years: Optional[int] = Field(50, ge=0, le=50)
    min_education_level: Optional[int] = Field(0, ge=0, le=5)
    salary_min: Optional[int] = Field(None, ge=0)
    salary_max: Optional[int] = Field(None, ge=0)
    salary_currency: Optional[str] = Field("TRY", max_length=3)


class JobUpdateRequest(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=200)
    description: Optional[str] = Field(None, min_length=50)
    status: Optional[str] = Field(None, pattern="^(active|paused|closed|draft)$")
    required_skills: Optional[List[str]] = None
    preferred_skills: Optional[List[str]] = None
    min_experience_years: Optional[List[str]] = None
    salary_min: Optional[int] = Field(None, ge=0)
    salary_max: Optional[int] = Field(None, ge=0)


# dependencies
async def get_database() -> DatabaseService:
    return DatabaseService.get_instance()


async def get_nlp_service() -> NLPService:
    return NLPService.get_instance()


async def get_matching_service() -> MatchingService:
    return MatchingService.get_instance()


@router.post("/jobs", response_model=Dict[str, Any])
async def create_job(
        request: JobCreateRequest,
        auto_extract: bool = Query(True, description="Otomatik gereksinim çıkarımı"),
        generate_embeddings: bool = Query(True, description="Embedding oluştur"),
        db: DatabaseService = Depends(get_database),
        nlp: NLPService = Depends(get_nlp_service)
):
    # yeni iş ilanı oluşturur
    try:
        # jobdata oluşturur
        job_data = create_job_from_description(
            title=request.title,
            company=request.company,
            description=request.description,
            location=request.location or "",
            work_type=request.work_type or "full_time"
        )

        # manual olarak verilen gereksinimleri ekler
        if request.required_skills:
            job_data.requirements.required_skills = request.required_skills
        if request.preferred_skills:
            job_data.requirements.preferred_skills = request.preferred_skills
        if request.min_experience_years is not None:
            job_data.requirements.min_experience_years = request.min_experience_years
        if request.max_experience_years is not None:
            job_data.requirements.max_experience_years = request.max_experience_years
        if request.min_education_level is not None:
            job_data.requirements.min_education_level = request.min_education_level

        # Diğer detayları ekle
        if request.department:
            job_data.details.department = request.department
        if request.remote_type:
            job_data.details.remote_type = RemoteType(request.remote_type)
        if request.salary_min:
            job_data.details.salary_min = request.salary_min
        if request.salary_max:
            job_data.details.salary_max = request.salary_max
        if request.salary_currency:
            job_data.details.salary_currency = request.salary_currency

        # validasyon
        validation_result = validate_job(job_data)
        if not validation_result["is_valid"]:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "İş ilanı validasyonu başarısız",
                    "errors": validation_result["errors"],
                    "warnings": validation_result["warnings"]
                }
            )

        # embeddings oluşturur
        if generate_embeddings:
            try:
                embeddings = await nlp.generate_job_embeddings(job_data)
                if embeddings is not None:
                    job_data.embedding = embeddings
            except Exception as e:
                logger.warning(f"Job embedding oluşturma hatası: {e}")

        # job ID oluşturur
        import uuid
        job_data.job_id = str(uuid.uuid4())
        job_data.status = JobStatus.DRAFT

        # veritabanına kaydeder
        job_dict = job_data.to_dict()
        job_db_id = await db.save_job(job_dict)

        return {
            "success": True,
            "job_id": job_data.job_id,
            "db_id": job_db_id,
            "message": "İş ilanı başarıyla oluşturuldu",
            "data": {
                "title": job_data.details.title,
                "company": job_data.details.company,
                "required_skills": job_data.requirements.required_skills,
                "min_experience": job_data.requirements.min_experience_years,
                "status": job_data.status.value,
                "has_embeddings": job_data.embedding is not None
            },
            "validation": validation_result
        }

    except Exception as e:
        logger.error(f"İş ilanı oluşturma hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"İş ilanı oluşturulamadı: {str(e)}"
        )


@router.get("/jobs/{job_id}", response_model=Dict[str, Any])
async def get_job(
        job_id: str,
        include_embeddings: bool = Query(False, description="Embeddingleri dahil et"),
        db: DatabaseService = Depends(get_database)
):
    # iş ilanı detaylarını getirir
    try:
        job_data = await db.find_job_by_id(job_id)

        if not job_data:
            jobs = await db.find_jobs({"job_id": job_id}, limit=1)
            if not jobs:
                raise HTTPException(status_code=404, detail="İş ilanı bulunamadı")
            job_data = jobs[0]

        # response hazırlar
        response_data = {
            "job_id": job_data.get("job_id"),
            "details": job_data.get("details", {}),
            "requirements": job_data.get("requirements", {}),
            "status": job_data.get("status"),
            "created_at": job_data.get("created_at"),
            "updated_at": job_data.get("updated_at"),
            "expires_at": job_data.get("expires_at"),
            "view_count": job_data.get("view_count", 0),
            "application_count": job_data.get("application_count", 0)
        }

        if include_embeddings:
            response_data["embeddings"] = job_data.get("embeddings")

        return response_data

    except Exception as e:
        logger.error(f"İş ilanı getirme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="İş ilanı getirilemedi"
        )


@router.get("/jobs", response_model=List[Dict[str, Any]])
async def list_jobs(
        skip: int = Query(0, ge=0, description="Atlanacak kayıt sayısı"),
        limit: int = Query(20, ge=1, le=100, description="Getirilecek kayıt sayısı"),
        status: Optional[str] = Query(None, description="İş ilanı durumu"),
        company: Optional[str] = Query(None, description="Şirket adı"),
        skills: Optional[List[str]] = Query(None, description="Gerekli beceriler"),
        min_experience: Optional[int] = Query(None, ge=0, description="Minimum tecrübe"),
        remote_type: Optional[str] = Query(None, description="Uzaktan çalışma türü"),
        db: DatabaseService = Depends(get_database)
):
    # iş ilanı listesini getirir
    try:
        filters = {}

        if status:
            filters["status"] = status

        if company:
            filters["details.company"] = {"$regex": company, "$options": "i"}

        if skills:
            filters["$or"] = [
                {"requirements.required_skills": {"$in": skills}},
                {"requirements.preferred_skills": {"$in": skills}}
            ]
        if min_experience is not None:
            filters["requirements.min_experience_years"] = {"$lte": min_experience}

        if remote_type:
            filters["details.remote_type"] = remote_type

        # iş ilanlarını getirir
        jobs = await db.find_jobs(filters, limit, skip)

        response_data = []
        for job in jobs:
            job_summary = {
                "job_id": job.get("job_id"),
                "title": job.get("details", {}).get("title"),
                "company": job.get("details", {}).get("company"),
                "location": job.get("details", {}).get("location"),
                "work_type": job.get("details", {}).get("work_type"),
                "remote_type": job.get("details", {}).get("remote_type"),
                "required_skills": job.get("requirements", {}).get("required_skills", []),
                "min_experience_years": job.get("requirements", {}).get("min_experience_years", 0),
                "salary_min": job.get("details", {}).get("salary_min"),
                "salary_max": job.get("details", {}).get("salary_max"),
                "status": job.get("status"),
                "created_at": job.get("created_at"),
                "view_count": job.get("view_count", 0),
                "application_count": job.get("application_count", 0)
            }
            response_data.append(job_summary)

        return response_data

    except Exception as e:
        logger.error(f"İş ilanı listesi getirme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="İş ilanı listesi getirilemedi"
        )


@router.put("/jobs/{job_id}")
async def update_job(
        job_id: str,
        request: JobUpdateRequest,
        regenerate_embeddings: bool = Query(False, description="Embeddingleri yeniden oluştur"),
        db: DatabaseService = Depends(get_database),
        nlp: NLPService = Depends(get_nlp_service)
):
    # iş ilanı günceller
    try:
        jobs = await db.find_jobs({"job_id": job_id}, limit=1)
        if not jobs:
            raise HTTPException(status_code=404, detail="İş ilanı bulunamadı")
        current_job = jobs[0]

        update_data = {"updated_at": datetime.utcnow()}

        if request.title:
            update_data["details.title"] = request.title
        if request.description:
            update_data["details.description"] = request.description
        if request.status:
            update_data["status"] = request.status
        if request.required_skills is not None:
            update_data["requirements.required_skills"] = request.required_skills
        if request.preferred_skills is not None:
            update_data["requirements.preferred_skills"] = request.preferred_skills
        if request.min_experience_years is not None:
            update_data["requirements.min_experience_years"] = request.min_experience_years
        if request.salary_min is not None:
            update_data["details.salary_min"] = request.salary_min
        if request.salary_max is not None:
            update_data["details.salary_max"] = request.salary_max

        if regenerate_embeddings:
            try:
                updated_job_dict = current_job.copy()
                for key, value in update_data.items():
                    if "." in key:
                        main_key, sub_key = key.split(".", 1)
                        if main_key not in updated_job_dict:
                            updated_job_dict[main_key] = {}
                        updated_job_dict[main_key][sub_key] = value
                    else:
                        updated_job_dict[key] = value

                job_data = JobData.from_dict(updated_job_dict)
                embeddings = await nlp.generate_job_embeddings(job_data)

                if embeddings is not None:
                    update_data["embeddings"] = embeddings.tolist()
                    update_data["embeddings_updated_at"] = datetime.utcnow()

            except Exception as e:
                logger.warning(f"Embedding güncelleme hatası: {e}")

        from bson import ObjectId
        update_result = await db.database.jobs.update_one(
            {"_id": ObjectId(current_job["_id"])},
            {"$set": update_data}
        )

        if update_result.modified_count == 0:
            raise HTTPException(
                status_code=500,
                detail="İş ilanı güncellenemedi"
            )

        return {
            "success": True,
            "message": "İş ilanı başarıyla güncellendi",
            "job_id": job_id,
            "updated_fields": list(update_data.keys()),
            "embeddings_regenerated": regenerate_embeddings and "embeddings" in update_data
        }
    except Exception as e:
        logger.error(f"İş ilanı güncelleme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="İş ilanı güncellenemedi"
        )


@router.delete("/jobs/{job_id}")
async def delete_job(
        job_id: str,
        db: DatabaseService = Depends(get_database)
):
    # iş ilanını siler
    try:
        # Job'ı bul
        jobs = await db.find_jobs({"job_id": job_id}, limit=1)
        if not jobs:
            raise HTTPException(status_code=404, detail="İş ilanı bulunamadı")

        job_data = jobs[0]

        # İş ilanını sil
        from bson import ObjectId
        delete_result = await db.database.jobs.delete_one({"_id": ObjectId(job_data["_id"])})

        if delete_result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="İş ilanı silinemedi")

        # İlişkili matching sonuçlarını da sil
        try:
            await db.database.matches.delete_many({"job_id": job_id})
        except Exception as e:
            logger.warning(f"Matching sonuçları silme hatası: {e}")

        return {
            "success": True,
            "message": "İş ilanı başarıyla silindi",
            "job_id": job_id
        }

    except Exception as e:
        logger.error(f"İş ilanı silme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="İş ilanı silinemedi"
        )


@router.post("/jobs/{job_id}/activate")
async def activate_job(
        job_id: str,
        db: DatabaseService = Depends(get_database)
):
    # iş ilanını aktif hale getirir
    try:
        jobs = await db.find_jobs({"job_id": job_id}, limit=1)
        if not jobs:
            raise HTTPException(status_code=404, detail="İş ilanı bulunamadı")

        job_data = jobs[0]

        # Validasyon kontrolü
        job_obj = JobData.from_dict(job_data)
        validation_result = validate_job(job_obj)

        if not validation_result["is_valid"]:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "İş ilanı aktif edilemez - validasyon hataları var",
                    "errors": validation_result["errors"]
                }
            )

        # Durumu aktif yap
        from bson import ObjectId
        await db.database.jobs.update_one(
            {"_id": ObjectId(job_data["_id"])},
            {"$set": {"status": "active", "updated_at": datetime.utcnow()}}
        )

        return {
            "success": True,
            "message": "İş ilanı aktif edildi",
            "job_id": job_id
        }

    except Exception as e:
        logger.error(f"İş ilanı aktifleştirme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="İş ilanı aktif edilemedi"
        )


@router.get("/jobs/{job_id}/extract-requirements")
async def extract_job_requirements_endpoint(
        job_id: str,
        db: DatabaseService = Depends(get_database)
):
    # İş ilanı açıklamasından gereksinimleri çıkarır
    try:
        jobs = await db.find_jobs({"job_id": job_id}, limit=1)
        if not jobs:
            raise HTTPException(status_code=404, detail="İş ilanı bulunamadı")

        job_data = jobs[0]
        description = job_data.get("details", {}).get("description", "")

        if not description:
            raise HTTPException(
                status_code=400,
                detail="İş açıklaması bulunamadı"
            )

        # Gereksinimleri çıkar
        requirements = extract_job_requirements(description)

        return {
            "success": True,
            "job_id": job_id,
            "extracted_requirements": requirements,
            "message": "Gereksinimler başarıyla çıkarıldı"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Gereksinim çıkarma hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="Gereksinimler çıkarılamadı"
        )
