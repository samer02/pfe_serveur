from sqlalchemy import Column, Integer, String, Date, DateTime, Float, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from backend.database import Base

# ============= TABLE PATIENTS =============
class Patient(Base):
    __tablename__ = "patients"
    
    id = Column(Integer, primary_key=True, index=True)
    prenom = Column(String, nullable=False)
    nom = Column(String, nullable=False)
    date_naissance = Column(Date, nullable=False)
    sexe = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relations (un patient a plusieurs sessions)
    sessions = relationship("SessionInteraction", back_populates="patient")
    
    def __repr__(self):
        return f"<Patient {self.prenom} {self.nom}>"


# ============= TABLE SESSIONS (interactions audio) =============
class SessionInteraction(Base):
    __tablename__ = "sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    
    # Fichier audio
    audio_path = Column(String)  # Ex: "audios/patient_1_session_5.wav"
    duree_secondes = Column(Integer)
    
    # Réponse du chatbot
    chatbot_response_text = Column(Text)  # La réponse textuelle
    chatbot_response_audio_path = Column(String)  # Le fichier audio de réponse
    
    # Métadonnées
    timestamp = Column(DateTime, default=datetime.utcnow)
    type_interaction = Column(String)  # "repetition", "conversation", "denomination"
    
    # Relations
    patient = relationship("Patient", back_populates="sessions")
    analyse = relationship("Analyse", back_populates="session", uselist=False)
    
    def __repr__(self):
        return f"<Session {self.id} - Patient {self.patient_id}>"


# ============= TABLE ANALYSES (résultats IA) =============
class Analyse(Base):
    __tablename__ = "analyses"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False)
    
    # Résultats du modèle IA
    classe_predite = Column(String)  # "normal", "trouble_articulation", etc.
    confiance = Column(Float)  # 0.0 à 1.0
    
    # Détails (JSON stocké comme texte)
    biomarqueurs = Column(Text)  # {"mfcc": [...], "formants": [...]}
    
    # Statut
    statut = Column(String, default="en_attente")  # "en_attente", "analyse", "valide"
    
    # Métadonnées
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relations
    session = relationship("SessionInteraction", back_populates="analyse")
    
    def __repr__(self):
        return f"<Analyse {self.classe_predite} - {self.confiance}%>"