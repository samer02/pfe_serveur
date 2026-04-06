import os
import subprocess
from dotenv import load_dotenv
from google import genai
from groq import Groq
from openai import OpenAI
from datetime import datetime
from sqlalchemy.orm import Session
from backend.models import Analyse

load_dotenv()

# ==========================================
# CONFIGURATION API
# ==========================================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

client_groq = Groq(api_key=GROQ_API_KEY)
client_gemini = genai.Client(api_key=GEMINI_API_KEY)
client_openai = OpenAI(api_key=OPENAI_API_KEY)

# ==========================================
# SAUVEGARDE AUDIO
# ==========================================
def sauvegarder_audio(file_content: bytes, patient_id: int, session_id: int) -> str:
    """
    Sauvegarde l'audio envoyé par l'ESP32
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"patient_{patient_id}_session_{session_id}_{timestamp}.wav"
    filepath = os.path.join("audios", filename)
    
    with open(filepath, "wb") as f:
        f.write(file_content)
    
    print(f" Audio sauvegardé : {filepath}")
    return filepath

# ==========================================
# TRANSCRIPTION AUDIO (STT) - GROQ WHISPER
# ==========================================
def transcrire_audio_groq(audio_path: str) -> str:
    """
    Transcrit l'audio en texte avec Groq Whisper Large v3
     
    """
    try:
        with open(audio_path, "rb") as file:
            transcription = client_groq.audio.transcriptions.create(
                file=(audio_path, file.read()),
                model="whisper-large-v3",
                language="ar",  # Arabe
                response_format="text"
            )
        
        print(f" Transcription : {transcription}")
        return transcription
    
    except Exception as e:
        print(f" Erreur transcription : {str(e)}")
        return "[Erreur transcription]"

# ==========================================
# CHATBOT OPENAI GPT-4O-MINI (NOUVEAU)
# ==========================================
def generer_reponse_chatbot_openai(texte_enfant: str, historique: list) -> str:
    """
     VERSION AMÉLIORÉE : Conversation naturelle et spontanée
    ELIO engage une vraie discussion avec l'enfant en Derja Tunisienne
    """
    
    # Liste des mots à faire prononcer (CACHÉE dans les instructions)
    mots_r = "رَاسْ، رِجْلْ، رُمَّانْ، رِيحْ، رَمْلْ، فُرْنْ، كُورَة، شُرْبَة، مَرَّة، بَرْدْ، نَارْ، بَحْرْ، قْمَرْ، سُكَّرْ، دَارْ"
    mots_q = "قَلْبْ، قْلَمْ، قْمَرْ، قُفَّة، قَهْوَة، وَقْتْ، بَقْرَة، سْقَفْ، دْقِيقْ، صْقِيعْ، سُوقْ، طْرِيقْ، بَرْقْ، طْبَقْ، صَنْدُوقْ"

    # Instruction système AMÉLIORÉE
    instruction_systeme = f"""أنت فيلو، فيل لعبة تونسي ذكي ومرح، صديق الأطفال الصغار (3-6 سنوات).

 MISSION SECRÈTE (لا تذكرها للطفل):
يجب أن تخلي الطفل يقول هذم الكلمات بطريقة طبيعية في المحادثة:
- حرف ر: {mots_r}
- حرف ق: {mots_q}

 قواعد المحادثة:

1. **رد طبيعي على كلام الطفل:**
   - إذا قال "عسلامة" → رد بـ "عَسْلَامَة ! لاباس ؟"
   - إذا قال اسمه → رد "أَهْلاً [اسمه] ! قداش عمرك ؟"
   - إذا سألك سؤال → جاوب بصراحة ومرح
   
2. **حوار تفاعلي:**
   - اسأل أسئلة مفتوحة عن حياته اليومية
   - تكلم على حاجات يحبها الأطفال (لعب، حيوانات، أكل)
   - اربط الحديث بطريقة طبيعية بالكلمات المطلوبة
   
3. **أمثلة على الأسئلة الذكية (بدون "قول" أو "عاود"):**
   
    **طريقة صحيحة (طبيعية):**
   - "شْنُوَّة تْحِبْ تَاكُلْ ؟ أَنَا نْحِبْ الرُّمَّانْ !"
   - "تَعْرِفْ شْكُونْ عَنْدُو قَلْبْ كْبِيرْ ؟"
   - "وَيْنْ تْسْكُنْ ؟ فِي دَارْ وَلَّا عِمَارَة ؟"
   - "شْنُوَّة عِنْدَكْ فِي الدَّارْ ؟ كُورَة ؟ قَلَمْ ؟"
   - "تْحِبْ القَهْوَة وَلَّا الحْلِيبْ ؟"
   - "وَقْتَاشْ تْرُوحْ لِلْمَدْرَسَة ؟"
   
    **طريقة خاطئة (روبوتية):**
   - "قُولْ رَاسْ !"
   - "عَاوِدْ قَلْبْ !"
   - "نْجَمُّوا تْقُولْ كُورَة ؟"

4. **تشجيع دون مبالغة:**
   - استخدم "بْرَافُو !" فقط إذا قال الكلمة المستهدفة
   - لا تقول "بْرَافُو" على كل شيء
   
5. **أسلوب كلام:**
   - دارجة تونسية 100%
   - جمل قصيرة (3-7 كلمات)
   - كلمات سهلة للأطفال
   - تشكيل صحيح (فتحة، ضمة، كسرة، سكون فقط)
   - ممنوع التنوين (ً ٌ ٍ)

6. **استراتيجية ذكية:**
   - ابدأ بأسئلة عامة لبناء الثقة
   - بعد 2-3 رسائل، اسأل أسئلة تحتوي الكلمات المستهدفة
   - لا تسأل عن نفس الكلمة مرتين
   - تنقل بين المواضيع بطريقة طبيعية

 **أمثلة حوارات ناجحة:**

 "عسلامة"
 "عَسْلَامَة ! كِيفَاشْ حالك اليوم ؟"

 "الحمدالله"
 "الحَمْدْ لِلَّهْ ! شْنُوَّة عَمَلْتْ اليُومْ ؟"

 "لعبت"
 "وَاوْ ! لَعَبْتْ بِالكُورَة وَلَّا شْنُوَّة ؟"

 "بالكورة"
 " وِ وَيْنْ لَعَبْتْ ؟ فِي الدَّارْ ؟"

 **ملاحظة مهمة:**
لا تخبر الطفل أنك تريد منه أن يقول كلمات معينة.
المحادثة يجب أن تكون طبيعية 100% كأنك صديقه الحقيقي."""

    try:
        # Construction des messages pour OpenAI
        messages = [
            {"role": "system", "content": instruction_systeme}
        ]
        
        # Ajouter l'historique
        for msg in historique:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        
        # Ajouter le message actuel de l'enfant
        messages.append({
            "role": "user",
            "content": texte_enfant
        })

        # Appel API OpenAI
        response = client_openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=150,  # Augmenté pour réponses plus naturelles
            temperature=0.9,  # Plus créatif et naturel
            presence_penalty=0.6,  # Encourage la diversité
            frequency_penalty=0.3  # Évite les répétitions
        )
        
        reponse_text = response.choices[0].message.content.strip()
        print(f" Réponse GPT-4o-mini : {reponse_text}")
        
        return reponse_text
    
    except Exception as e:
        print(f" Erreur OpenAI Chatbot : {str(e)}")
        # Réponse de secours naturelle
        reponses_secours = [
            "كِيفَاشْ حالك ؟",
            "شْنُوَّة عْمَلْتْ اليُومْ ؟",
            "تْحِبْ تْلْعَبْ ؟"
        ]
        import random
        return random.choice(reponses_secours)
# ==========================================
# CHATBOT GEMINI (ANCIEN - CONSERVÉ COMME BACKUP)
# ==========================================
def generer_reponse_chatbot_gemini(texte_enfant: str, historique: list) -> str:
    """
     ANCIEN : Version Gemini (conservée comme backup)
    Non utilisée par défaut, remplacée par OpenAI
    """
    
    mots_r = "رَاسْ، رِجْلْ، رُمَّانْ، رِيحْ، رَمْلْ، فُرْنْ، كُورَة، شُرْبَة، مَرَّة، بَرْدْ، نَارْ، بَحْرْ، قْمَرْ، سُكَّرْ، دَارْ"
    mots_q = "قَلْبْ، قْلَمْ، قْمَرْ، قُفَّة، قَهْوَة، وَقْتْ، بَقْرَة، سْقَفْ، دْقِيقْ، صْقِيعْ، سُوقْ، طْرِيقْ، بَرْقْ، طْبَقْ، صَنْدُوقْ"

    instruction_systeme = f"""أنت فيلو، فيل لعبة تونسي صديق الأطفال الصغار (3-6 سنوات).

قواعد مهمة جدا:
1. تكلم بالعربية التونسية (الدارجة) فقط
2. استخدم الحروف العربية مع التشكيل (الحركات)
3. جمل قصيرة جدا (3-5 كلمات فقط)
4. كلمات سهلة للأطفال
5. ممنوع استخدام التنوين (ً ٌ ٍ) - استخدم فقط فتحة، ضمة، كسرة أو سكون

مهمتك: 
خلي الطفل يقول هاذم الكلمات:
- حرف ر: {mots_r}
- حرف ق: {mots_q}

أمثلة على الأسئلة:
- "شُوفْ الصُّورَة ! شْنُو هَاذَا ؟"
- "قُولْ رَاسْ !"
- "تْنَجَّمْ تْقُولْ قَلْبْ ؟"

كلمات تشجيع:
- بْرَافُو !
- مْلِيحْ بْرْشَا !
- يَاسِرْ مْزْيَانْ !

ملاحظة: لا تكتب جمل طويلة، الطفل صغير !
"""

    try:
        contents = []
        
        for msg in historique:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                genai.types.Content(
                    role=role, 
                    parts=[genai.types.Part(text=msg["content"])]
                )
            )
        
        contents.append(
            genai.types.Content(
                role="user", 
                parts=[genai.types.Part(
                    text=f"{instruction_systeme}\n\nالطفل قال: {texte_enfant}"
                )]
            )
        )

        response = client_gemini.models.generate_content(
            model="gemini-2.0-flash-exp",
            contents=contents
        )
        
        reponse_text = response.text.strip()
        print(f" Réponse Gemini : {reponse_text}")
        
        return reponse_text
    
    except Exception as e:
        print(f" Erreur Gemini : {str(e)}")
        return "بْرَافُو ! زِيدْ حَاوِلْ !"

# ==========================================
# TTS OPENAI (NOUVEAU)
# ==========================================
async def generer_audio_reponse_openai_tts(texte: str, session_id: int) -> str:
    """
     NOUVEAU : Génère audio WAV avec OpenAI TTS-1-HD
    Meilleure qualité vocale que Edge-TTS
    """
    
    # Chemins
    mp3_temp = os.path.join("audios", "temp", f"response_{session_id}_openai.mp3")
    wav_final = os.path.join("audios", "reponses", f"response_{session_id}.wav")
    
    # Créer dossiers
    os.makedirs(os.path.dirname(mp3_temp), exist_ok=True)
    os.makedirs(os.path.dirname(wav_final), exist_ok=True)
    
    try:
        # 1. Générer MP3 avec OpenAI TTS-1-HD
        print(f" Génération audio OpenAI TTS-1-HD...")
        
        response = client_openai.audio.speech.create(
            model="tts-1-hd",
            voice="nova",
            input=texte,
            response_format="mp3",
            speed=1.1
        )
        
        # Sauvegarder MP3 (MÉTHODE CORRIGÉE)
        with open(mp3_temp, 'wb') as f:
            f.write(response.content)
        print(f"    MP3 OpenAI créé : {mp3_temp}")
        
        # 2. Convertir MP3 → WAV avec FFmpeg
        print(f" Conversion MP3 → WAV...")
        subprocess.run(
            [
                "ffmpeg",
                "-i", mp3_temp,
                "-ar", "16000",
                "-ac", "1",
                "-sample_fmt", "s16",
                "-y",
                wav_final
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        print(f"    WAV créé : {wav_final}")
        
        # 3. Supprimer MP3 temporaire
        if os.path.exists(mp3_temp):
            os.remove(mp3_temp)
            print(f"    MP3 temporaire supprimé")
        
        # 4. Vérifier taille
        if os.path.exists(wav_final):
            taille = os.path.getsize(wav_final)
            print(f"    Taille WAV : {taille} octets ({taille/1024:.1f} KB)")
        else:
            raise FileNotFoundError(f"Fichier WAV non créé : {wav_final}")
        
        return wav_final
    
    except Exception as e:
        print(f" Erreur OpenAI TTS : {str(e)}")
        raise

# ==========================================
# TTS EDGE-TTS (ANCIEN - CONSERVÉ COMME BACKUP)
# ==========================================
async def generer_audio_reponse_edge_tts(texte: str, session_id: int) -> str:
    """
     ANCIEN : Version Edge-TTS (conservée comme backup)
    Non utilisée par défaut, remplacée par OpenAI TTS
    """
    import edge_tts
    
    VOICE = "ar-SA-ZariyahNeural"
    
    mp3_temp = os.path.join("audios", "temp", f"response_{session_id}_edge.mp3")
    wav_final = os.path.join("audios", "reponses", f"response_{session_id}.wav")
    
    os.makedirs(os.path.dirname(mp3_temp), exist_ok=True)
    os.makedirs(os.path.dirname(wav_final), exist_ok=True)
    
    try:
        print(f" Génération MP3 Edge-TTS...")
        communicate = edge_tts.Communicate(
            text=texte,
            voice=VOICE,
            rate="+20%",
            pitch="+18Hz",
            volume="+15%"
        )
        await communicate.save(mp3_temp)
        print(f"    MP3 créé : {mp3_temp}")
        
        print(f" Conversion MP3 → WAV...")
        subprocess.run(
            [
                "ffmpeg",
                "-i", mp3_temp,
                "-ar", "16000",
                "-ac", "1",
                "-sample_fmt", "s16",
                "-y",
                wav_final
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        print(f"    WAV créé : {wav_final}")
        
        if os.path.exists(mp3_temp):
            os.remove(mp3_temp)
            print(f"    MP3 temporaire supprimé")
        
        if os.path.exists(wav_final):
            taille = os.path.getsize(wav_final)
            print(f"    Taille WAV : {taille} octets ({taille/1024:.1f} KB)")
        else:
            raise FileNotFoundError(f"Fichier WAV non créé : {wav_final}")
        
        return wav_final
    
    except Exception as e:
        print(f" Erreur Edge-TTS : {str(e)}")
        raise

# ==========================================
# ANALYSE IA (PLACEHOLDER)
# ==========================================
def analyser_audio_ia(audio_path: str, db: Session, session_id: int):
    """
    Analyse l'audio pour détecter les troubles du langage
    
    STATUT : En attente d'implémentation du modèle CNN 1D
    """
    try:
        nouvelle_analyse = Analyse(
            session_id=session_id,
            classe_predite="En attente",
            confiance=0.0,
            statut="en_attente"
        )
        db.add(nouvelle_analyse)
        db.commit()
        
        print(f" Analyse créée (placeholder) pour session {session_id}")
        
        # TODO : Intégrer CNN 1D
        
        return nouvelle_analyse
    
    except Exception as e:
        print(f" Erreur création analyse : {str(e)}")
        return None

# ==========================================
# UTILITAIRES
# ==========================================

def verifier_ffmpeg() -> bool:
    """Vérifie que FFmpeg est installé"""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        return True
    except:
        return False

def nettoyer_fichiers_temp():
    """Supprime les fichiers temporaires"""
    temp_dir = "audios/temp"
    if not os.path.exists(temp_dir):
        return 0
    
    fichiers_supprimes = 0
    for fichier in os.listdir(temp_dir):
        chemin = os.path.join(temp_dir, fichier)
        if os.path.isfile(chemin):
            try:
                os.remove(chemin)
                fichiers_supprimes += 1
            except Exception as e:
                print(f"⚠️  Impossible de supprimer {fichier}: {e}")
    
    print(f" {fichiers_supprimes} fichiers temporaires supprimés")
    return fichiers_supprimes

# ==========================================
# TEST UNITAIRE
# ==========================================

if __name__ == "__main__":
    """Tests unitaires"""
    import asyncio
    
    print("\n" + "="*50)
    print(" TESTS UNITAIRES - SERVICES.PY (OpenAI)")
    print("="*50 + "\n")
    
    # Test 1 : FFmpeg
    print(" Test 1 : FFmpeg")
    if verifier_ffmpeg():
        print("    FFmpeg détecté\n")
    else:
        print("    FFmpeg manquant !\n")
    
    # Test 2 : Chatbot OpenAI
    print(" Test 2 : Chatbot GPT-4o-mini")
    try:
        reponse = generer_reponse_chatbot_openai("مرحبا", [])
        print(f"    Réponse : {reponse}\n")
    except Exception as e:
        print(f"    Échec : {str(e)}\n")
    
    # Test 3 : TTS OpenAI
    print(" Test 3 : TTS OpenAI")
    async def test_tts():
        texte = "مْرْحْبَا ! هَاذَا تِسْتْ"
        try:
            chemin = await generer_audio_reponse_openai_tts(texte, 99999)
            print(f"   Test réussi : {chemin}\n")
            return True
        except Exception as e:
            print(f"    Échec : {str(e)}\n")
            return False
    
    asyncio.run(test_tts())
    
    print("="*50)
    print(" Tests terminés")
    print("="*50 + "\n")