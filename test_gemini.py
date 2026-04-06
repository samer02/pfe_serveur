import google.generativeai as genai

# Remplace par ta vraie clé Gemini
genai.configure(api_key="AIzaSyC_oo_H5gzqNO2NB8CmhEeNI42bbW4gN8k")

print("--- Vérification des modèles disponibles ---")
try:
    models = genai.list_models()
    found_flash = False
    for m in models:
        if 'generateContent' in m.supported_generation_methods:
            print(f"Modèle trouvé : {m.name}")
            if "gemini-1.5-flash" in m.name:
                found_flash = True
    
    if found_flash:
        print("\n✅ SUCCÈS : Le modèle gemini-1.5-flash est bien disponible pour ta clé.")
    else:
        print("\n❌ ERREUR : Le modèle flash n'est pas dans la liste.")
        
except Exception as e:
    print(f"\nCritique : Impossible de contacter Google. Erreur : {e}")