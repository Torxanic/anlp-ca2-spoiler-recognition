from anlp_ca2_spoiler_recognition.prompts.prompt import Prompt
from google import genai
from enum import Enum


class Models(Enum):
    GEMINI_3_5_FLASH_LITE = "gemini-3.5-flash-lite"
    GEMINI_HELIUM = "gemini-helium"

class GeminiAPI:
    """
    Wrapper class for the Gemini API.
    """
    def __init__(self, model_name: Models = Models.GEMINI_3_5_FLASH_LITE):
        self.model_name = model_name
        self.client = genai.Client()


    def call(self, prompt: Prompt) -> str:
        """
        Calls the Gemini API with the given prompt and returns the response.
        """
        interaction = self.client.interactions.create(
            model=self.model_name.value,
            input=prompt.get_prompt()
        )
        out =  interaction.output_text

        return out if isinstance(out, str) else ""



# client = genai.Client()

# interaction = client.interactions.create(
#     #model="gemini-helium", # 1M-token context window, five configurable thinking levels, 
#     model="gemini-3.5-flash-lite", #Kleines Sparsames

    
    
#     input="Explain how AI works in a few words",
# )

# print(interaction.output_text)

# ###  „Kostenlose API“ → **Reproduzierbarkeit &amp; Praxisrelevanz**

# * **Reproduzierbarkeit:** Bezahlte APIs erschweren die unabhängige Nachprüfung durch Dritte. Ein öffentlich zugänglicher Free Tier stellt sicher, dass das Experiment ohne finanzielle Hürden und ohne kostenpflichtige Accounts reproduziert werden kann.
# * **Praxisbezug (Production Constraints):** Für einen realen Anwendungsfall wie *SpoilerGuard* (automatische Filterung großer Mengen von Filmrezensionen) ist ein kosten- und ressourcenschonender Betrieb entscheidend – eine teure Frontier-API wäre im Live-Betrieb wirtschaftlich kaum tragfähig.

# ### 2\. „Einfach das kleinste und das größte Modell“ → **Abdeckung der Leistungsgrenzen (Lower vs. Upper Bound)**

# * **Minimales vs. maximales Kapazitätsspektrum:** Statt willkürlicher Zwischenstufen bilden das kleinste (`gemini-3.5-flash-lite`) und das größte verfügbare Modell (`gemini-helium`) derselben Familie bewusst die **untere und obere Schranke** (*Lower* und *Upper Bound*) ab.
# * **Klare Forschungsfrage:** Damit beantwortest du zwei Fragen auf einmal: Reicht bereits das kleinste, latenzoptimierte Modell aus, um die klassische Baseline zu schlagen – und wie hoch liegt das theoretische Leistungslimit (*Ceiling*) des größten Modells im Vergleich zur dabei entstehenden Latenz?

# ---

# ### Direkt einsetzbarer Textbaustein für deinen Bericht

# &gt; **Begründung der Modellauswahl (Kommerzieller API-Strang)**

# &gt; Für die Evaluation kommerzieller Sprachmodelle fiel die Wahl auf die Gemini-API, da deren kostenfrei zugänglicher *Free Tier* eine vollständige Automatisierung (`temperature = 0`, strukturiertes JSON-Format, Archivierung aller Rohantworten) erlaubt und somit die **Reproduzierbarkeit** der Experimente ohne finanzielle Zugangsbarrieren gewährleistet. Gleichzeitig entspricht die Fokussierung auf kostenfreie bzw. ressourcenschonende API-Stufen den realen Rahmenbedingungen eines produktiven Rezensionsfilters.

# &gt; Innerhalb dieser Modellfamilie wurden gezielt die **beiden Extrempunkte des verfügbaren Kapazitätsspektrums** ausgewählt: das kompakte, auf geringe Latenz ausgelegte `gemini-3.5-flash-lite` als *Lower Bound* sowie das leistungsstärkere `gemini-helium` als *Upper Bound*. Durch diese bewusste Klammerung lassen sich einerseits die minimal erreichbare Latenz und andererseits die maximal erzielbare Klassifikationsgüte innerhalb derselben Architektur- und Tokenisierungsfamilie direkt gegenüberstellen, ohne Zwischenstufen redundant testen zu müssen. Zudem unterstützen beide Modelle die API-Steuerung von `thinking_level = "minimal"` bis `"high"`, was eine symmetrische *Ceteris-paribus*\-Untersuchung des Reasoning-Effekts an beiden Kapazitätsgrenzen ermöglicht.