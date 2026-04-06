from pydantic import BaseModel
from datetime import date, datetime
from typing import Optional

# ============= PATIENTS =============
class PatientCreate(BaseModel):
    prenom: str
    nom: str
    date_naissance: date
    sexe: Optional[str] = None

class PatientResponse(BaseModel):
    id: int
    prenom: str
    nom: str
    date_naissance: date
    sexe: Optional[str] = None
    
    class Config:
        from_attributes = True


# ============= SESSIONS =============
class SessionCreate(BaseModel):
    patient_id: int
    type_interaction: str  # "repetition", "conversation", "denomination"

class SessionResponse(BaseModel):
    id: int
    patient_id: int
    audio_path: Optional[str] = None
    duree_secondes: Optional[int] = None
    chatbot_response_text: Optional[str] = None
    timestamp: datetime
    type_interaction: str
    
    class Config:
        from_attributes = True


# ============= ANALYSES =============
class AnalyseResponse(BaseModel):
    id: int
    session_id: int
    classe_predite: Optional[str] = None
    confiance: Optional[float] = None
    statut: str
    created_at: datetime
    
    class Config:
        from_attributes = True