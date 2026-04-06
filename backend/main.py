from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from typing import List
import os
import subprocess
import asyncio
from contextlib import asynccontextmanager

# Importations locales
from backend.database import engine, get_db, Base
from backend.models import Patient, SessionInteraction, Analyse
from backend.schemas import (
    PatientCreate, PatientResponse,
    SessionCreate, SessionResponse,
    AnalyseResponse
)
from backend.services import (
    transcrire_audio_groq, 
    generer_reponse_chatbot_openai,
    generer_audio_reponse_openai_tts,
    sauvegarder_audio, 
    analyser_audio_ia
)

ADRESSE_IP_SERVEUR = "172.20.10.2"

# Création tables
Base.metadata.create_all(bind=engine)

# ============= CYCLE DE VIE (AVANT app) =============
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestion du cycle de vie de l'application"""
    # STARTUP
    print("\n Démarrage du serveur...")
    
    dossiers = [
        "audios",
        "audios/reponses",
        "audios/temp"
    ]
    
    for dossier in dossiers:
        if not os.path.exists(dossier):
            os.makedirs(dossier)
            print(f" Dossier '{dossier}' créé")
        else:
            print(f"  Dossier '{dossier}' existe déjà")
    
    # Vérifier FFmpeg
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        print(" FFmpeg détecté")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("  AVERTISSEMENT : FFmpeg non trouvé !")
        print("   Windows : https://www.gyan.dev/ffmpeg/builds/")
        print("   Linux : sudo apt install ffmpeg")
    
    print(" Serveur prêt !\n")
    
    yield
    
    # SHUTDOWN
    print("\n Arrêt du serveur...")

# ============= CRÉATION APP =============
app = FastAPI(
    title="Medical IoT API - Dépistage Troubles du Langage (Tunisie)",
    version="1.3.0",
    lifespan=lifespan
)

# ============= CORS =============
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============= FICHIERS STATIQUES/servir les fichiers audio sauvegardés via une URL =============
app.mount("/static-audios", StaticFiles(directory="audios"), name="static_audios")

# ============= ROUTE ACCUEIL =============
@app.get("/")
def accueil():
    return {
        "message": "API Médicale Tunisienne - v1.3 (OpenAI Upgrade)",
        "status": "Ready",
        "STT_Model": "Whisper Large v3 (Groq)",
        "Chatbot_Model": "GPT-4o-mini (OpenAI)",
        "TTS_Model": "TTS-1-HD (OpenAI) → WAV",
        "format_audio": "WAV 16kHz Mono"
    }

# ============= ROUTES PATIENTS =============
@app.post("/patients", response_model=PatientResponse)
def creer_patient(patient: PatientCreate, db: Session = Depends(get_db)):
    nouveau_patient = Patient(**patient.dict())
    db.add(nouveau_patient)
    db.commit()
    db.refresh(nouveau_patient)
    return nouveau_patient

@app.get("/patients", response_model=List[PatientResponse])
def liste_patients(db: Session = Depends(get_db)):
    return db.query(Patient).all()

@app.get("/patients/{patient_id}", response_model=PatientResponse)
def get_patient(patient_id: int, db: Session = Depends(get_db)):
    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient non trouvé")
    return patient

# ============= ROUTE PRINCIPALE =============
@app.post("/sessions/upload-audio/{patient_id}")
async def upload_audio_session(
    patient_id: int,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    if not file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être un audio")

    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient non trouvé")
    
    print(f"\n{'='*50}")
    print(f" NOUVELLE REQUÊTE - Patient #{patient_id}")
    print(f"{'='*50}")
    
    # 1. Créer session
    nouvelle_session = SessionInteraction(
        patient_id=patient_id, 
        type_interaction="conversation"
    )
    db.add(nouvelle_session)
    db.commit()
    db.refresh(nouvelle_session)
    print(f" Session #{nouvelle_session.id} créée")

    # 2. Sauvegarder audio
    audio_content = await file.read()
    chemin_audio_enfant = sauvegarder_audio(audio_content, patient_id, nouvelle_session.id)
    print(f" Audio sauvegardé : {chemin_audio_enfant}")

    # 3. STT (Groq Whisper)
    print("  Transcription (Groq Whisper)...")
    texte_enfant = transcrire_audio_groq(chemin_audio_enfant)
    print(f" Enfant : \"{texte_enfant}\"")

    # 4. Mémoire
    anciennes_interactions = db.query(SessionInteraction).filter(
        SessionInteraction.patient_id == patient_id
    ).order_by(SessionInteraction.timestamp.desc()).offset(1).limit(4).all()
    
    historique_ia = []
    for sess in reversed(anciennes_interactions):
        if sess.chatbot_response_text:
            historique_ia.append({
                "role": "assistant", 
                "content": sess.chatbot_response_text
            })
    
    if historique_ia:
        print(f" Mémoire : {len(historique_ia)} messages")

    # 5. Chatbot OpenAI
    print(" Génération réponse (GPT-4o-mini)...")
    reponse_tunisienne = generer_reponse_chatbot_openai(texte_enfant, historique_ia)
    print(f" ELIO : \"{reponse_tunisienne}\"")
    
    # 6. TTS OpenAI
    print(" Génération audio OpenAI TTS...")
    chemin_audio_reponse = await generer_audio_reponse_openai_tts(
        reponse_tunisienne, 
        nouvelle_session.id
    )
    print(f" WAV généré : {chemin_audio_reponse}")

    # 7. Analyse IA
    background_tasks.add_task(
        analyser_audio_ia, 
        chemin_audio_enfant, 
        db, 
        nouvelle_session.id
    )
    print(" Analyse IA lancée")

    # 8. Mise à jour session
    nouvelle_session.audio_path = chemin_audio_enfant
    nouvelle_session.chatbot_response_text = reponse_tunisienne
    nouvelle_session.chatbot_response_audio_path = chemin_audio_reponse
    db.commit()

    # 9. URL
    nom_fichier = os.path.basename(chemin_audio_reponse)
    url_audio = f"http://{ADRESSE_IP_SERVEUR}:8000/static-audios/reponses/{nom_fichier}"
    
    print(f" URL : {url_audio}")
    print(f"{'='*50}\n")

    return {
        "session_id": nouvelle_session.id,
        "transcription_enfant": texte_enfant,
        "reponse_jouet": reponse_tunisienne,
        "url_audio": url_audio
    }

# ============= ROUTES DASHBOARD =============
@app.get("/sessions/{patient_id}", response_model=List[SessionResponse])
def get_sessions_patient(patient_id: int, db: Session = Depends(get_db)):
    return db.query(SessionInteraction).filter(
        SessionInteraction.patient_id == patient_id
    ).all()

@app.get("/analyses/{patient_id}", response_model=List[AnalyseResponse])
def get_analyses_patient(patient_id: int, db: Session = Depends(get_db)):
    return db.query(Analyse).join(SessionInteraction).filter(
        SessionInteraction.patient_id == patient_id
    ).all()

@app.get("/dashboard/stats/{patient_id}")
def get_patient_stats(patient_id: int, db: Session = Depends(get_db)):
    nb_sessions = db.query(SessionInteraction).filter(
        SessionInteraction.patient_id == patient_id
    ).count()
    
    analyses = db.query(Analyse).join(SessionInteraction).filter(
        SessionInteraction.patient_id == patient_id
    ).all()
    
    alerte = 0
    if analyses:
        troubles = [a for a in analyses if a.classe_predite not in ["normal", "En attente"]]
        alerte = (len(troubles) / len(analyses)) * 100

    return {
        "patient_id": patient_id,
        "total_sessions": nb_sessions,
        "taux_alerte": f"{round(alerte, 2)}%",
        "derniere_analyse": analyses[-1].classe_predite if analyses else "Aucune"
    }

# ============= ROUTE TEST =============
@app.get("/test/audio-wav")
async def test_generation_wav():
    try:
        texte_test = "مرحبا ! هذا اختبار للصوت"
        chemin_wav = await generer_audio_reponse_openai_tts(texte_test, 9999)
        
        nom_fichier = os.path.basename(chemin_wav)
        url = f"http://{ADRESSE_IP_SERVEUR}:8000/static-audios/reponses/{nom_fichier}"
        
        return {
            "status": "success",
            "message": "Fichier WAV généré avec succès (OpenAI TTS)",
            "url": url,
            "chemin_local": chemin_wav,
            "taille": os.path.getsize(chemin_wav)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============= AUTRES ROUTES =============
@app.get("/download/audio/{session_id}")
def telecharger_audio(session_id: int, db: Session = Depends(get_db)):
    session = db.query(SessionInteraction).filter(SessionInteraction.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée")
    if not session.chatbot_response_audio_path:
        raise HTTPException(status_code=404, detail="Pas d'audio")
    if not os.path.exists(session.chatbot_response_audio_path):
        raise HTTPException(status_code=404, detail="Fichier introuvable")
    
    return FileResponse(
        session.chatbot_response_audio_path,
        media_type="audio/wav",
        filename=f"response_{session_id}.wav"
    )

@app.get("/admin/cleanup")
def nettoyer_fichiers_temp(api_key: str = ""):
    if api_key != "cleanup_secret_2025":
        raise HTTPException(status_code=403, detail="Accès refusé")
    
    temp_dir = "audios/temp"
    fichiers_supprimes = 0
    
    if os.path.exists(temp_dir):
        for fichier in os.listdir(temp_dir):
            chemin = os.path.join(temp_dir, fichier)
            if os.path.isfile(chemin):
                os.remove(chemin)
                fichiers_supprimes += 1
    
    return {
        "status": "success",
        "fichiers_supprimes": fichiers_supprimes,
        "message": f"{fichiers_supprimes} fichiers temporaires supprimés"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "version": "1.3.0",
        "services": {
            "database": "ok",
            "ffmpeg": "ok" if os.system("which ffmpeg > /dev/null 2>&1") == 0 else "missing",
            "openai": "ok"
        }
    }