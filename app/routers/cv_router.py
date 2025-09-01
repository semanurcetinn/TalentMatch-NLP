import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Query
from typing import List, Optional, Dict, Any
from datetime import datetime
from fastapi.responses import Response
import asyncio
from bson import ObjectId

from app.services.cv_parser import create_cv_parser, CVData
from app.services.text_io import extract_text_from_file
from app.services.database_service import DatabaseService
from app.services.nlp_service import NLPService
from app.utils.file_handler import FileHandler
from app.models.cv_model import CVData

logger = logging.getLogger(__name__)
router = APIRouter()


# Bağımlılık enjeksiyonu (Dependency Injection) için fonksiyonlar
# her istekte veritabanı ve NLP servislerinin tekil (singleton) örneğini sağlar.
async def get_database() -> DatabaseService:
    return DatabaseService.get_instance()


async def get_nlp_service() -> NLPService:
    return NLPService.get_instance()


# -- ENDPOINTS --
@router.post("/cv/upload", response_model=Dict[str, Any])
async def upload_cv(
        file: UploadFile = File(...),  # yüklenecek dosya
        extract_embeddings: bool = Query(True, description="Embedding vektörlerini çıkar"),  # Embedding çıkarılıp çıkarılmayacağını belirleyen sorgu parametresi
        db: DatabaseService = Depends(get_database),  # Veritabanı servisini enjekte eder
        nlp: NLPService = Depends(get_nlp_service)  # NLP servisini enjekte eder
):
    # cv dosyasını yükleyip analiz eder ve veritabanına kaydeder.
    try:
        # dosya doğrulama
        if not FileHandler.validate_file(file):
            raise HTTPException(
                status_code=400,
                detail="Geçersiz dosya formatı. Sadece PDF ve DOCX desteklenir"
            )

        file_content = await file.read()  # dosya içeriğini asenkron olarak okur
        # geçici dosya oluşturur
        temp_path = await FileHandler.save_temp_file(file_content, file.filename)

        try:
            # Metin çıkarma işlemi
            # asyncio.to_thread() kullanarak bu işlemi ayrı bir thread'de çalıştırılır, ana event loop bloke olmaz.
            extracted_text = await asyncio.to_thread(extract_text_from_file, temp_path)

            if not extracted_text.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Dosyadan metin çıkarılamadı veya dosya boş"
                )
            # cvyi ayrıştırma
            cv_parser = create_cv_parser()
            cv_data = cv_parser.parse(extracted_text)
            # dosyayı veritabanına kaydeder
            file_id = await db.save_file(
                file_content,
                file.filename,
                file.content_type,
                metadata={
                    "original_name": file.filename,
                    "size": len(file_content),
                    "extracted_text_length": len(extracted_text)
                }
            )
            # cv verilerini sözlüğe dönüştürür
            cv_dict = {
                "name": cv_data.name,
                "email": cv_data.email,
                "phone": cv_data.phone,
                "skills": cv_data.skills,
                "experience_years": cv_data.experience_years,
                "education_level": cv_data.education_level,
                "raw_text": extracted_text,
                "file_id": file_id,
                "original_filename": file.filename,
                "file_size": len(file_content),
                "status": "processed"
            }
            # embeddingleri oluşturur
            if extract_embeddings:
                try:
                    embeddings = await nlp.generate_cv_embeddings(cv_data)
                    cv_dict["embeddings"] = embeddings.tolist() if embeddings is not None else None
                except Exception as e:
                    logger.warning(f"Embedding çıkarma hatası: {e}")
                    cv_dict["embeddings"] = None
            # analiz edilen cv verilerini veritabanına kaydeder
            cv_id = await db.save_cv(cv_dict)

            return {
                "success": True,
                "cv_id": cv_id,
                "message": "CV başarıyla yüklendi ve analiz edildi",
                "data": {
                    "name": cv_data.name,
                    "email": cv_data.email,
                    "phone": cv_data.phone,
                    "skills_count": len(cv_data.skills),
                    "experience_years": cv_data.experience_years,
                    "education_level": cv_data.education_level,
                    "text_length": len(extracted_text),
                    "has_embeddings": extract_embeddings and cv_dict.get("embeddings") is not None
                }
            }
        finally:
            # geçici dosyayı her durumda siler
            await FileHandler.cleanup_temp_file(temp_path)

    except Exception as e:
        # diğer beklenmeyen hataları yakalar ve 500 hatası döndürür
        logger.error(f"CV yükleme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"CV işleme sırasında hata oluştu: {str(e)}"
        )

@router.get("/cv/{cv_id}", response_model=Dict[str, Any])
async def get_cv(
        cv_id: str,
        include_text: bool = Query(False, description="Ham metni dahil et"),
        include_embeddings: bool = Query(False, description="Embeddingleri dahil et"),
        db: DatabaseService = Depends(get_database)
):
    # cv bilgilerini getirir
    try:
        cv_data = await db.find_cv_by_id(cv_id)

        if not cv_data:
            raise HTTPException(status_code=404, detail="CV bulunamadı")
        # yanıta eklenecek temel verileri hazırlar
        response_data = {
            "cv_id": str(cv_data["_id"]),
            "name": cv_data.get("name"),
            "email": cv_data.get("email"),
            "phone": cv_data.get("phone"),
            "skills": cv_data.get("skills", []),
            "experience_years": cv_data.get("experience_years", 0),
            "education_level": cv_data.get("education_level", 0),
            "original_filename": cv_data.get("original_filename"),
            "file_size": cv_data.get("file_size"),
            "status": cv_data.get("status"),
            "created_at": cv_data.get("created_at"),
            "updated_at": cv_data.get("updated_at")
        }
        # isteğe bağlı alanları yanıta ekler
        if include_text:
            response_data["raw_text"] = cv_data.get("raw_text", "")

        if include_embeddings:
            response_data["embeddings"] = cv_data.get("embeddings")

        return response_data

    except Exception as e:
        logger.error(f"CV getirme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="CV bilgileri getirilemedi"
        )


@router.get("/cv", response_model=List[Dict[str, Any]])
async def list_cvs(
        skip: int = Query(0, ge=0, description="Atlanacak kayıt sayısı"),
        limit: int = Query(20, ge=1, le=100, description="Getirilecek kayıt sayısı"),
        skills: Optional[List[str]] = Query(None, description="Filtrelenecek beceriler"),
        min_experience: Optional[int] = Query(None, ge=0, description="Minimum tecrübe"),
        db: DatabaseService = Depends(get_database)
):
    # filtreleme ve sayfalama yaparak cv listesini getirir
    try:
        filters = {}

        if skills:
            # mongodb'nin $in operatörü ile becerilere göre filtreler
            filters["skills"] = {"$in": skills}

        if min_experience is not None:
            # MongoDB'nin $gte operatörü ile minimum tecrübeye göre filtreleme
            filters["experience_years"] = {"$gte": min_experience}

        cvs = await db.find_cvs(filters, limit, skip)
        response_data = []
        for cv in cvs:
            response_data.append({
                "cv_id": str(cv["_id"]),
                "name": cv.get("name"),
                "email": cv.get("email"),
                "skills": cv.get("skills", []),
                "experience_years": cv.get("experience_years", 0),
                "education_level": cv.get("education_level", 0),
                "created_at": cv.get("created_at"),
                "status": cv.get("status")
            })

        return response_data
    except Exception as e:
        logger.error(f"CV listesi getirme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="CV listesi getirilemedi"
        )


@router.put("/cv/{cv_id}/regenerate-embeddings")
async def regenerate_embeddings(
        cv_id: str,
        db: DatabaseService = Depends(get_database),
        nlp: NLPService = Depends(get_nlp_service)
):
    # cv embeddinglerini yeniden oluşturur
    try:
        cv_data = await db.find_cv_by_id(cv_id)
        if not cv_data:
            raise HTTPException(status_code=404, detail="CV bulunamadı")
        # mongodbden alınan veriyi CVData modeline dönüştürür
        cv_obj = CVData(
            name=cv_data.get("name"),
            email=cv_data.get("email"),
            phone=cv_data.get("phone"),
            skills=cv_data.get("skills", []),
            experience_years=cv_data.get("experience_years", 0),
            education_level=cv_data.get("education_level", 0),
            raw_text=cv_data.get("raw_text", "")
        )
        # NLP servisiyle embeddingleri yeniden oluşturur
        embeddings = await nlp.generate_cv_embeddings(cv_obj)
        # veritabanında embeddingleri günceller
        update_result = await db.update_cv(cv_id, {
            "embeddings": embeddings.tolist() if embeddings is not None else None,
            "embeddings_updated_at": datetime.utcnow()
        })

        if not update_result:
            raise HTTPException(
                status_code=500,
                detail="Embeddingler güncellenemedi"
            )
        return {
            "success": True,
            "message": "Embeddingler yeniden oluşturuldu",
            "cv_id": cv_id,
            "has_embeddings": embeddings is not None
        }

    except Exception as e:
        logger.error(f"Embedding yenileme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="Embeddingler yenilenemedi"
        )


@router.delete("/cv/{cv_id}")
async def delete_cv(
        cv_id: str,
        delete_file: bool = Query(True, description="Dosyayı da sil"),
        db: DatabaseService = Depends(get_database)
):
    # cvyi ve ilişkili dosyasını siler
    try:
        cv_data = await db.find_cv_by_id(cv_id)
        if not cv_data:
            raise HTTPException(status_code=404, detail="CV bulunamadı")
        # ilişkili dosya varsa ve silme true ise dosyayı siler
        if delete_file and cv_data.get("file_id"):
            try:
                await db.delete_file(cv_data["file_id"])
            except Exception as e:
                logger.warning(f"Dosya silme hatası: {e}")
        # cv kaydını veritabanından siler

        delete_result = await db.database.cvs.delete_one({"_id": ObjectId(cv_id)})

        if delete_result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="CV silinemedi")

        return {
            "success": True,
            "message": "CV silindi",
            "cv_id": cv_id
        }

    except Exception as e:
        logger.error(f"CV silme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="CV silinemedi"
        )


@router.get("/cv/{cv_id}/download")
async def download_cv_file(
        cv_id: str,
        db: DatabaseService = Depends(get_database)
):
    try:
        # cv dosyasını indirir
        cv_data = await db.find_cv_by_id(cv_id)
        if not cv_data:
            raise HTTPException(status_code=404, detail="CV bulunamadı")

        file_id = cv_data.get("file_id")
        if not file_id:
            raise HTTPException(status_code=404, detail="CV dosyası bulunamadı")
        # veritabanından dosya içeriğini alır
        file_content = await db.get_file(file_id)
        if not file_content:
            raise HTTPException(status_code=404, detail="Dosya içeriği bulunamadı")

        headers = {
            "Content-Disposition": f"attachment; filename={cv_data.get('original_filename', 'cv.pdf')}"
        }

        return Response(
            content=file_content,
            media_type="application/octet-stream",  # İndirilebilir dosya türü
            headers=headers
        )

    except Exception as e:
        logger.error(f"CV indirme hatası: {e}")
        raise HTTPException(
            status_code=500,
            detail="CV dosyası indilemedi"
        )


@router.post("/cv/manual")
async def create_cv_manual(cv_data: dict):
    """Manuel CV oluşturur (basit test)"""
    try:
        db = DatabaseService.get_instance()

        # Database bağlantısı var mı kontrol et
        if not hasattr(db, '_database') or db._database is None:
            await db.connect()

        # Basit CV verisi hazırla
        save_data = {
            "name": cv_data.get("name"),
            "email": cv_data.get("email"),
            "phone": cv_data.get("phone"),
            "skills": cv_data.get("skills", []),
            "experience_years": cv_data.get("experience_years", 0),
            "education_level": cv_data.get("education_level", 0),
            "raw_text": cv_data.get("raw_text", ""),
            "status": "manual",
            "created_at": datetime.utcnow()
        }

        # Veritabanına kaydet
        result = await db.database.cvs.insert_one(save_data)
        cv_id = str(result.inserted_id)

        return {
            "success": True,
            "cv_id": cv_id,
            "message": "CV başarıyla oluşturuldu"
        }

    except Exception as e:
        logger.error(f"Manuel CV hatası: {e}")
        raise HTTPException(status_code=500, detail=f"CV oluşturulamadı: {str(e)}")