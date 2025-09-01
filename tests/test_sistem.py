import requests
import time
from pathlib import Path

# Test Configuration
API_BASE_URL = "http://localhost:8000"
TEST_DATA_DIR = "test_data"


class SystemTester:
    def __init__(self):
        self.api_url = API_BASE_URL
        self.session = requests.Session()
        self.created_cv_id = None
        self.created_job_id = None

    def print_step(self, step: str, description: str):
        print(f"\n{'=' * 60}")
        print(f"ADIM {step}: {description}")
        print(f"{'=' * 60}")

    def print_result(self, success: bool, message: str):
        status = "BAŞARILI" if success else "HATA"
        print(f"{status}: {message}")

    # Sistem Sağlığı Kontrolü
    def test_health_check(self):
        self.print_step("1", "Sistem Sağlık Kontrolü")

        try:
            response = self.session.get(f"{self.api_url}/health")
            if response.status_code == 200:
                data = response.json()
                self.print_result(True, f"API çalışıyor - Version: {data.get('version')}")
                return True
            else:
                self.print_result(False, f"API yanıt vermiyor - Status: {response.status_code}")
                return False
        except Exception as e:
            self.print_result(False, f"API'ye erişilemiyor: {e}")
            return False

    # Test CV Dosyası Oluşturma
    def create_test_cv_file(self):
        self.print_step("2", "Test CV Dosyası Oluşturma")

        # Test CV içeriği
        test_cv_content = """
        Ahmet Yılmaz
        ahmet.yilmaz@email.com
        +90 555 123 4567

        PROFİL
        5 yıllık deneyime sahip Python geliştiricisi. Web uygulamaları ve API geliştirmede uzman.

        DENEYİM
        Senior Python Developer - ABC Teknoloji (2019-2024)
        • FastAPI ve Django ile web servisleri geliştirme
        • PostgreSQL ve MongoDB veritabanı tasarımı
        • Docker ve Kubernetes ile containerization
        • AWS bulut servisleri yönetimi

        Junior Developer - XYZ Yazılım (2017-2019)
        • Python ve JavaScript ile web uygulamaları
        • SQL veritabanı optimizasyonu

        EĞİTİM
        Bilgisayar Mühendisliği Lisans - İstanbul Teknik Üniversitesi (2013-2017)

        BECERİLER
        • Programlama: Python, JavaScript, SQL
        • Framework'ler: Django, FastAPI, React
        • Veritabanları: PostgreSQL, MongoDB, Redis
        • DevOps: Docker, Kubernetes, AWS, Git
        • Diğer: Machine Learning, NLP, REST API
        """

        try:
            # Geçici PDF dosyası oluştur (simülasyon)
            test_file_path = Path(TEST_DATA_DIR) / "test_cv.txt"
            test_file_path.parent.mkdir(exist_ok=True)

            with open(test_file_path, 'w', encoding='utf-8') as f:
                f.write(test_cv_content)

            self.print_result(True, f"Test CV dosyası oluşturuldu: {test_file_path}")
            return str(test_file_path)

        except Exception as e:
            self.print_result(False, f"CV dosyası oluşturulamadı: {e}")
            return None

    # CV Upload Testi
    def test_cv_upload(self, cv_file_path: str):
        self.print_step("3", "CV Upload Testi")

        try:
            # Gerçek PDF yerine text dosyası kullanıyoruz

            test_cv_data = {
                "name": "Ahmet Yılmaz",
                "email": "ahmet.yilmaz@email.com",
                "phone": "+90 555 123 4567",
                "skills": ["Python", "Django", "FastAPI", "PostgreSQL", "Docker", "AWS"],
                "experience_years": 5,
                "education_level": 3,
                "raw_text": open(cv_file_path, 'r', encoding='utf-8').read()
            }

            # Manuel CV ekleme (API'de böyle bir endpoint yoksa ekleyebilirsiniz)
            response = self.session.post(
                f"{self.api_url}/api/v1/cv/manual",
                json=test_cv_data
            )

            if response.status_code in [200, 201]:
                data = response.json()
                self.created_cv_id = data.get("cv_id")
                self.print_result(True, f"CV eklendi - ID: {self.created_cv_id}")
                return True
            else:
                self.print_result(False, f"CV upload başarısız - Status: {response.status_code}")
                print(f"Response: {response.text}")
                return False

        except Exception as e:
            self.print_result(False, f"CV upload hatası: {e}")
            return False

    # Job Oluşturma Testi
    def test_job_creation(self):
        self.print_step("4", "İş İlanı Oluşturma Testi")

        test_job_data = {
            "title": "Senior Python Developer",
            "company": "TechCorp A.Ş.",
            "description": """
            Aramızda yer alacak Senior Python Developer için aranan özellikler:

            Gereksinimler:
            • 3+ yıl Python deneyimi
            • Django veya FastAPI framework bilgisi
            • PostgreSQL veya MongoDB deneyimi
            • Docker containerization bilgisi
            • Git versiyon kontrol sistemi
            • REST API geliştirme deneyimi

            Tercih Edilenler:
            • AWS bulut servisleri bilgisi
            • Kubernetes deneyimi
            • Machine Learning bilgisi
            • Agile metodolojileri deneyimi

            Sunduklarımız:
            • Rekabetçi maaş
            • Esnek çalışma saatleri
            • Uzaktan çalışma imkanı
            • Eğitim ve gelişim fırsatları
            """,
            "location": "İstanbul, Türkiye",
            "work_type": "full_time",
            "remote_type": "hybrid",
            "required_skills": ["Python", "Django", "PostgreSQL", "Docker", "Git"],
            "preferred_skills": ["AWS", "Kubernetes", "Machine Learning"],
            "min_experience_years": 3,
            "max_experience_years": 10,
            "min_education_level": 3,
            "salary_min": 15000,
            "salary_max": 25000,
            "salary_currency": "TRY"
        }

        try:
            response = self.session.post(
                f"{self.api_url}/api/v1/jobs",
                json=test_job_data
            )

            if response.status_code in [200, 201]:
                data = response.json()
                self.created_job_id = data.get("job_id")
                self.print_result(True, f"İş ilanı oluşturuldu - ID: {self.created_job_id}")
                print(f"   Gerekli beceriler: {data.get('data', {}).get('required_skills')}")
                return True
            else:
                self.print_result(False, f"Job oluşturma başarısız - Status: {response.status_code}")
                print(f"Response: {response.text}")
                return False

        except Exception as e:
            self.print_result(False, f"Job oluşturma hatası: {e}")
            return False

    # Job Aktivasyon
    def test_job_activation(self):
        self.print_step("5", "İş İlanı Aktivasyonu")

        if not self.created_job_id:
            self.print_result(False, "Aktifleştirilecek job yok")
            return False

        try:
            response = self.session.post(
                f"{self.api_url}/api/v1/jobs/{self.created_job_id}/activate"
            )

            if response.status_code == 200:
                self.print_result(True, "İş ilanı aktifleştirildi")
                return True
            else:
                self.print_result(False, f"Aktivasyon başarısız - Status: {response.status_code}")
                return False

        except Exception as e:
            self.print_result(False, f"Aktivasyon hatası: {e}")
            return False

    # CV Listesi Kontrolü
    def test_cv_list(self):
        self.print_step("6", "CV Listesi Kontrolü")

        try:
            response = self.session.get(f"{self.api_url}/api/v1/cv")

            if response.status_code == 200:
                data = response.json()
                cv_count = len(data)
                self.print_result(True, f"{cv_count} CV bulundu")

                if cv_count > 0:
                    print("   İlk CV:")
                    first_cv = data[0]
                    print(f"   - ID: {first_cv.get('cv_id')}")
                    print(f"   - İsim: {first_cv.get('name')}")
                    print(f"   - Beceriler: {first_cv.get('skills')}")
                    print(f"   - Deneyim: {first_cv.get('experience_years')} yıl")

                return True
            else:
                self.print_result(False, f"CV listesi alınamadı - Status: {response.status_code}")
                return False

        except Exception as e:
            self.print_result(False, f"CV listesi hatası: {e}")
            return False

    # Job Listesi Kontrolü
    def test_job_list(self):
        self.print_step("7", "İş İlanı Listesi Kontrolü")

        try:
            response = self.session.get(f"{self.api_url}/api/v1/jobs")

            if response.status_code == 200:
                data = response.json()
                job_count = len(data)
                self.print_result(True, f"{job_count} iş ilanı bulundu")

                if job_count > 0:
                    print("   İlk İş İlanı:")
                    first_job = data[0]
                    print(f"   - ID: {first_job.get('job_id')}")
                    print(f"   - Başlık: {first_job.get('title')}")
                    print(f"   - Şirket: {first_job.get('company')}")
                    print(f"   - Durum: {first_job.get('status')}")

                return True
            else:
                self.print_result(False, f"Job listesi alınamadı - Status: {response.status_code}")
                return False

        except Exception as e:
            self.print_result(False, f"Job listesi hatası: {e}")
            return False

    # Matching Testi
    def test_cv_job_matching(self):
        self.print_step("8", "CV-Job Eşleştirme Testi")

        if not self.created_cv_id or not self.created_job_id:
            self.print_result(False, "Test için CV veya Job eksik")
            return False

        try:
            # Job için CV'leri ara
            response = self.session.post(
                f"{self.api_url}/api/v1/matching/find-cvs-for-job/{self.created_job_id}?top_k=5&min_score=0.1"
            )

            if response.status_code == 200:
                data = response.json()
                matches = data.get("matches", [])

                self.print_result(True, f"Job için {len(matches)} CV eşleşmesi bulundu")

                if matches:
                    print("   En iyi eşleşme:")
                    best_match = matches[0]
                    print(f"   - CV ID: {best_match.get('cv_id')}")
                    print(f"   - Genel Skor: {best_match.get('overall_score'):.3f}")
                    print(f"   - Beceri Skoru: {best_match.get('skill_score'):.3f}")
                    print(f"   - Deneyim Skoru: {best_match.get('experience_score'):.3f}")
                    print(f"   - Eşleşme %: {best_match.get('match_percentage'):.1f}%")
                    print(f"   - Eksik Beceriler: {best_match.get('missing_skills')}")

                return True
            else:
                self.print_result(False, f"Matching başarısız - Status: {response.status_code}")
                print(f"Response: {response.text}")
                return False

        except Exception as e:
            self.print_result(False, f"Matching hatası: {e}")
            return False

    # Ters Matching Testi
    def test_job_for_cv_matching(self):
        self.print_step("9", "CV için Job Arama Testi")

        if not self.created_cv_id:
            self.print_result(False, "Test için CV eksik")
            return False

        try:
            response = self.session.post(
                f"{self.api_url}/api/v1/matching/find-jobs-for-cv/{self.created_cv_id}?top_k=5&min_score=0.1"
            )

            if response.status_code == 200:
                data = response.json()
                matches = data.get("matches", [])

                self.print_result(True, f"CV için {len(matches)} job eşleşmesi bulundu")

                if matches:
                    print("   En iyi job eşleşmesi:")
                    best_match = matches[0]
                    job_info = best_match.get("job_info", {})
                    print(f"   - Job ID: {best_match.get('job_id')}")
                    print(f"   - Başlık: {job_info.get('title')}")
                    print(f"   - Şirket: {job_info.get('company')}")
                    print(f"   - Eşleşme %: {best_match.get('match_percentage'):.1f}%")

                return True
            else:
                self.print_result(False, f"CV-Job matching başarısız - Status: {response.status_code}")
                return False

        except Exception as e:
            self.print_result(False, f"CV-Job matching hatası: {e}")
            return False

    # Similarity Testi
    def test_similarity_calculation(self):
        self.print_step("10", "Benzerlik Hesaplama Testi")

        if not self.created_cv_id or not self.created_job_id:
            self.print_result(False, "Test için CV veya Job eksik")
            return False

        try:
            response = self.session.post(
                f"{self.api_url}/api/v1/matching/similarity",
                json={
                    "cv_id": self.created_cv_id,
                    "job_id": self.created_job_id
                }
            )

            if response.status_code == 200:
                data = response.json()
                similarity = data.get("similarity_score")
                percentage = data.get("similarity_percentage")

                self.print_result(True, f"Benzerlik hesaplandı: {similarity:.3f} ({percentage}%)")
                return True
            else:
                self.print_result(False, f"Benzerlik hesaplanamadı - Status: {response.status_code}")
                return False

        except Exception as e:
            self.print_result(False, f"Benzerlik hesaplama hatası: {e}")
            return False

    # Stats Kontrolü
    def test_system_stats(self):
        self.print_step("11", "Sistem İstatistikleri")

        try:
            response = self.session.get(f"{self.api_url}/api/v1/matching/stats")

            if response.status_code == 200:
                data = response.json()
                stats = data.get("stats", {})
                vector_stats = stats.get("vector_store", {})

                self.print_result(True, "Sistem istatistikleri alındı")
                print(f"   - CV Index Boyutu: {vector_stats.get('cv_count')}")
                print(f"   - Job Index Boyutu: {vector_stats.get('job_count')}")
                print(f"   - Weights: {stats.get('weights')}")

                return True
            else:
                self.print_result(False, f"Stats alınamadı - Status: {response.status_code}")
                return False

        except Exception as e:
            self.print_result(False, f"Stats hatası: {e}")
            return False

    # API Dokümantasyon Kontrolü
    def test_api_docs(self):
        self.print_step("12", "API Dokümantasyon Kontrolü")

        try:
            response = self.session.get(f"{self.api_url}/api/docs")

            if response.status_code == 200:
                self.print_result(True, "API dokümantasyonu erişilebilir")
                print(f"   Swagger UI: {self.api_url}/api/docs")
                return True
            else:
                self.print_result(False, f"API docs erişilemiyor - Status: {response.status_code}")
                return False

        except Exception as e:
            self.print_result(False, f"API docs hatası: {e}")
            return False

    def run_full_test(self):
        """Tüm testleri sırayla çalıştırır"""
        print("TalentMatch NLP - Full System Test")
        print("Sistem test edilmeye başlıyor...")

        tests = [
            ("Health Check", self.test_health_check),
            ("CV File Creation", self.create_test_cv_file),
            ("Job Creation", self.test_job_creation),
            ("Job Activation", self.test_job_activation),
            ("CV List", self.test_cv_list),
            ("Job List", self.test_job_list),
            ("CV-Job Matching", self.test_cv_job_matching),
            ("Job-CV Matching", self.test_job_for_cv_matching),
            ("Similarity Test", self.test_similarity_calculation),
            ("System Stats", self.test_system_stats),
            ("API Docs", self.test_api_docs)
        ]

        results = []
        cv_file = None

        for test_name, test_func in tests:
            try:
                if test_name == "CV File Creation":
                    result = test_func()
                    cv_file = result
                    results.append((test_name, cv_file is not None))
                elif test_name == "CV Upload" and cv_file:
                    result = test_func(cv_file)
                    results.append((test_name, result))
                else:
                    result = test_func()
                    results.append((test_name, result))

                # Test'ler arası kısa bekleme
                time.sleep(1)

            except Exception as e:
                print(f" {test_name} test failed: {e}")
                results.append((test_name, False))

        # Final Report
        self.print_final_report(results)

    def print_final_report(self, results):
        """Final test raporunu yazdırır"""
        print(f"\n{'=' * 60}")
        print("FINAL TEST RAPORU")
        print(f"{'=' * 60}")

        passed = sum(1 for _, result in results if result)
        total = len(results)

        for test_name, result in results:
            status = "PASS" if result else "FAIL"
            print(f"{status:>6}: {test_name}")

        print(f"\nSonuç: {passed}/{total} test başarılı")

        if passed == total:
            print("Tüm testler başarılı! Sistem hazır.")
        else:
            print("Bazı testler başarısız. Loglara bakın.")

        # Kullanım önerileri
        print(f"\n📋 Kullanım Bilgileri:")
        print(f"- API Docs: {self.api_url}/api/docs")
        print(f"- Health Check: {self.api_url}/health")
        if self.created_cv_id:
            print(f"- Test CV ID: {self.created_cv_id}")
        if self.created_job_id:
            print(f"- Test Job ID: {self.created_job_id}")


def main():
    """Ana test fonksiyonu"""
    print("TalentMatch NLP sistemini test etmeye başlıyoruz...")
    print("API'nin http://localhost:8000'de çalıştığından emin olun!")

    input("Enter'a basarak teste başlayın...")

    tester = SystemTester()
    tester.run_full_test()


if __name__ == "__main__":
    main()