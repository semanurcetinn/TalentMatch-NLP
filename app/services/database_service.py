import os
import logging
from typing import Optional, Dict, Any, List
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorGridFSBucket, \
    AsyncIOMotorDatabase  # MongoDB ile async çalışabilmek için
from datetime import datetime
from pymongo.errors import ConnectionFailure

logger = logging.getLogger(__name__)


class DatabaseService:
    # MongoDB bağlantı ve işlemleri
    _instance: Optional["DatabaseService"] = None

    def __init__(self):
        self._client: Optional[AsyncIOMotorClient] = None
        self._database: Optional[AsyncIOMotorDatabase] = None
        self._gridfs: Optional[AsyncIOMotorGridFSBucket] = None

        # environment variables
        self.connection_string = os.getenv(
            "MONGODB_URL",
            "mongodb://localhost:27017"
        )
        self.database_name = os.getenv("DATABASE_NAME", "talentmatch_db")

    @classmethod
    def get_instance(cls) -> "DatabaseService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    async def connect(self) -> None:
        try:
            self._client = AsyncIOMotorClient(self.connection_string)

            # bağlantıyı test eder
            await self._client.admin.command("ping")
            logger.info("MongoDB bağlantısı başarılı")

            # database ve gridfs'i initialize eder
            self._database = self._client[self.database_name]
            self._gridfs = AsyncIOMotorGridFSBucket(self._database)

            # index oluşturur
            await self._create_indexes()

        except ConnectionFailure as e:
            logger.error(f"MongoDB bağlantı hatası: {e}")
            raise

    async def disconnect(self) -> None:
        # veritabanı bağlantısını kapatır
        if self._client:
            self._client.close()
            logger.info("MongoDB bağlantısı kapatıldı")

    async def _create_indexes(self) -> None:
        # gerekli indexleri oluşturur
        try:
            # CV collection indexes
            await self._database.cvs.create_index("email", unique=True, sparse=True)
            await self._database.cvs.create_index("created_at")
            await self._database.cvs.create_index("skills")

            # Jobs collection indexes
            await self._database.jobs.create_index("job_id", unique=True)
            await self._database.jobs.create_index("status")
            await self._database.jobs.create_index("created_at")
            await self._database.jobs.create_index("requirements.required_skills")

            # Matches collection indexes
            await self._database.matches.create_index([("cv_id", 1), ("job_id", 1)], unique=True)
            await self._database.matches.create_index("match_score")

            logger.info("Database indexes oluşturuldu")

        except Exception as e:
            logger.error(f"Index oluşturma hatası: {e}")

    @property
    def database(self) -> AsyncIOMotorDatabase:
        # Database instance'ını döner
        if self._database is None:
            raise RuntimeError("Database bağlantısı kurulmamış")
        return self._database

    @property
    def gridfs(self) -> AsyncIOMotorGridFSBucket:
        # gridfs instance döner
        if not self._gridfs:
            raise RuntimeError("GridFS bağlantısı kurulmamış")
        return self._gridfs

    # --- cv operations ---
    async def save_cv(self, cv_data: Dict[str, Any]) -> str:
        # CV verisini kaydeder
        try:
            cv_data["created_at"] = datetime.utcnow()
            cv_data["updated_at"] = datetime.utcnow()

            result = await self.database.cvs.insert_one(cv_data)
            return str(result.inserted_id)
        except Exception as e:
            logger.error(f"CV kaydetme hatası: {e}")
            raise

    async def find_cv_by_id(self, cv_id: str) -> Optional[Dict[str, Any]]:
        # ID'ye göre cv bulur
        from bson import ObjectId
        try:
            return await self.database.cvs.find_one({"_id": ObjectId(cv_id)})

        except:
            return None

    async def find_cvs(self, filters: Dict[str, Any] = None, limit: int = 100, skip: int = 0) -> List[Dict[str, Any]]:
        # filtrelere göre cvleri bulur
        filters = filters or {}
        cursor = self.database.cvs.find(filters).skip(skip).limit(limit)
        return await cursor.to_list(length=limit)

    async def update_cv(self, cv_id: str, update_data: Dict[str, Any]) -> bool:
        # cv'yi günceller
        from bson import ObjectId
        try:
            update_data["updated_at"] = datetime.utcnow()
            result = await self.database.cvs.update_one(
                {"_id": ObjectId(cv_id)},
                {"$set": update_data}
            )
            return result.modified_count > 0
        except:
            return False

    async def delete_cv_by_id(self, cv_id: str) -> bool:
        # ID’ye göre CV siler
        from bson import ObjectId
        try:
            result = await self.database.cvs.delete_one({"_id": ObjectId(cv_id)})
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"CV silme hatası: {e}")
            return False

    # --- job operations ---
    async def save_job(self, job_data: Dict[str, Any]) -> str:
        # İş ilanını kaydeder
        job_data["created_at"] = datetime.utcnow()
        job_data["updated_at"] = datetime.utcnow()

        result = await self.database.jobs.insert_one(job_data)
        return str(result.inserted_id)

    async def find_job_by_id(self, job_id: str) -> Optional[Dict[str, Any]]:
        # ID'ye göre iş ilanı bulur
        from bson import ObjectId
        try:
            return await self.database.jobs.find_one({"_id": ObjectId(job_id)})
        except:
            return None

    async def find_jobs(self, filters: Dict[str, Any] = None,
                        limit: int = 100, skip: int = 0) -> List[Dict[str, Any]]:
        # Filtrelere göre iş ilanlarını bulur
        filters = filters or {}
        cursor = self.database.jobs.find(filters).skip(skip).limit(limit)
        return await cursor.to_list(length=limit)

    async def delete_job_by_id(self, job_id: str) -> bool:
        # ID’ye göre iş ilanı siler
        from bson import ObjectId
        try:
            result = await self.database.jobs.delete_one({"_id": ObjectId(job_id)})
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"Job silme hatası: {e}")
            return False

    # --- File Operations (GridFS) ---
    async def save_file(self, file_data: bytes, filename: str,
                        content_type: str, metadata: Dict[str, Any] = None) -> str:
        # Dosyayı GridFS'e kaydeder
        metadata = metadata or {}
        metadata.update({
            "upload_date": datetime.utcnow(),
            "content_type": content_type
        })

        file_id = await self.gridfs.upload_from_stream(
            filename, file_data, metadata=metadata
        )
        return str(file_id)

    async def get_file(self, file_id: str) -> Optional[bytes]:
        # GridFS'ten dosyayı alır
        from bson import ObjectId
        try:
            grid_out = await self.gridfs.open_download_stream(ObjectId(file_id))
            return await grid_out.read()
        except:
            return None

    async def delete_file(self, file_id: str) -> bool:
        # GridFS'ten dosyayı siler
        from bson import ObjectId
        try:
            await self.gridfs.delete(ObjectId(file_id))
            return True
        except:
            return False

    # Matching Operations
    async def save_match_result(self, match_data: Dict[str, Any]) -> str:
        # eşleştirme sonucunu kaydeder
        match_data["created_at"] = datetime.utcnow()

        result = await self.database.matches.insert_one(match_data)
        return str(result.inserted_id)

    async def find_matches_for_job(self, job_id: str, min_score: float = 0.0) -> List[Dict[str, Any]]:
        # iş için eşleştirme sonuçlarını bulur
        cursor = self.database.matches.find({
            "job_id": job_id,
            "match_score": {"$gte": min_score}
        }).sort("match_score", -1)

        return await cursor.to_list(length=None)

    async def find_matches_for_cv(self, cv_id: str, min_score: float = 0.0) -> List[Dict[str, Any]]:
        # cv için eşleştirme sonuçlarını bulur
        cursor = self.database.matches.find({
            "cv_id": cv_id,
            "match_score": {"$gte": min_score}
        }).sort("match_score", -1)

        return await cursor.to_list(length=None)
