import threading
import customtkinter as ctk
from tkinter import filedialog, messagebox
import os
import json
import re
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
import requests

# ------------------ LM Studio Client ------------------
class LMStudioClient:
    def __init__(self, base_url="http://localhost:1234/v1", model="Bielik-11B-v2.6-instruct"):
        self.endpoint = f"{base_url}/chat/completions"
        self.model = model

    def analyze(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0
        }
        resp = requests.post(self.endpoint, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

# ------------------ Prompt Dispatcher ------------------
class PromptDispatcher:
    TEMPLATES = {
        'language_tone': r'''
Jesteś ekspertem od stylu. W poniższym fragmencie wykryj i wypisz następujące cechy:
1) przesadne podkreślanie wagi (np. "Edukacja to klucz. Edukacja to fundament sukcesu."),
2) promocyjny ton (np. "To fakt."),
3) subiektywne opinie przedstawione jako fakty,
4) nadużywanie spójników (np. "dlatego właśnie..."),
5) powtórzenia informacji (np. wielokrotne "Edukacja jest ważna."),
6) zbyt ogólne generalizacje (np. "Dla wszystkich. Na całym świecie.").

Dla każdej wykrytej cechy zwróć listę obiektów z polami:
- "znaleziona_fraza": dokładne zdanie lub fragment,
- "kontekst": krótki otoczenie tekstu (max 2 zdania),
- "wyjasnienie": dlaczego ta fraza pasuje do danej kategorii.

Zwróć odpowiedź w czystym JSON, bez znaków markdown lub dodatkowego tekstu, np.:
{
  "nadmierne_podkreślenie": [{"znaleziona_fraza":"...","kontekst":"...","wyjasnienie":"..."}],
  "promocyjny_ton": [...]
}
---
{text}
''',
        'formatting_citations': r'''
Jesteś korektorem i bibliotekoznawcą. W poniższym fragmencie wykryj:
- emoji (np. 🌟, 📘),
- listy numerowane (np. 1., 2., 3.),
- pogrubienia (oznaczone ** **),
- nadużycia półpauz (– zamiast -),
- niespójne cudzysłowy (" ... '),
- niepoprawnie sformatowane odwołania bibliograficzne (np. brak autora, błędny rok),
- podejrzane pozycje (np. publikacje z przyszłych dat).

Dla każdej cechy zwróć obiekt z polami:
- "znaleziona_fraza": ...
- "kontekst": ...
- "wyjasnienie": ...

Zwróć czysty JSON, np.:
{
  "formatowanie": [...],
  "bibliografia": [...]
}
---
{text}
''',
        'phrases_disclosures': r'''
Jesteś ekspertem od retoryki i cytowań. W poniższym fragmencie wykryj:
- wzorce "jak pisze w swoim artykule [Imię Nazwisko]",
- frazy "autorzy twierdzą", "według badaczy",
- nadużycie fraz wprowadzających referencje (np. "jak wskazuje powyższy przegląd"),
- bezosobowe formy (np. "stwierdza się, że...").

Dla każdej zwróć obiekt z polami:
- "znaleziona_fraza": ...
- "kontekst": ...
- "wyjasnienie": ...

Zwróć czysty JSON, np.:
{
  "odwolania": [...]
}
---
{text}
''',
        'content_consistency': r'''
Jesteś analitykiem merytorycznym. W poniższym fragmencie wykryj:
- nadmierne generalizacje merytoryczne (np. "Edukacja jest jak tlen dla społeczeństwa."),
- brak krytycznej oceny lub alternatywnych perspektyw,
- powtórzenia tych samych pomysłów,
- niespójność stylu (zmiany tonu w obrębie akapitu).

Dla każdej cechy zwróć obiekt z polami:
- "znaleziona_fraza": ...
- "kontekst": ...
- "wyjasnienie": ...

Zwróć czysty JSON, np.:
{
  "generalizacje_merytoryczne": [...],
  "brak_krytyki": [...],
  "powtorzenia_pomyslow": [...],
  "niespojnosc_stylu": [...]
}
---
{text}
'''
    }

    @staticmethod
    def build_prompts(chunk_text: str) -> dict:
        return {key: template.replace("{text}", chunk_text)
                for key, template in PromptDispatcher.TEMPLATES.items()}

# ------------------ Text Extraction ------------------
def extract_text(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".txt":
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    elif ext == ".docx":
        doc = Document(filepath)
        return "\n".join(p.text for p in doc.paragraphs)
    else:
        raise ValueError("Nieobsługiwany format pliku")

# ------------------ Report Generation ------------------
class ReportGenerator:
    @staticmethod
    def to_html(results: dict) -> str:
        html = ['<html><head><style>mark { background: yellow; }</style></head><body>']
        for category, features in results.items():
            html.append(f"<h2>{category}</h2>")
            for feat, items in features.items():
                if not items:
                    continue
                html.append(f"<h3>{feat.replace('_', ' ').title()}</h3>")
                for it in items:
                    phrase = it.get('znaleziona_fraza')
                    context = it.get('kontekst')
                    expl = it.get('wyjasnienie')
                    html.append(f"<p><mark>{phrase}</mark>: {expl}</p>")
                    html.append(f"<pre>{context}</pre>")
        html.append('</body></html>')
        return "\n".join(html)

# ------------------ Main Analyzer ------------------
class Analyzer:
    def __init__(self):
        self.client = LMStudioClient()
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)

    def analyze_text(self, text: str) -> dict:
        chunks = self.text_splitter.split_text(text)
        aggregated = {
            'Język i ton': {},
            'Formatowanie i cytowania': {},
            'Zwroty i ujawnienia': {},
            'Treść merytoryczna': {}
        }
        for chunk in chunks:
            prompts = PromptDispatcher.build_prompts(chunk)
            for key, prompt in prompts.items():
                raw = self.client.analyze(prompt)
                # Extract pure JSON between braces
                match = re.search(r'{[\s\S]*}', raw)
                if not match:
                    continue
                try:
                    data = json.loads(match.group(0))
                except json.JSONDecodeError:
                    continue
                cat = {
                    'language_tone': 'Język i ton',
                    'formatting_citations': 'Formatowanie i cytowania',
                    'phrases_disclosures': 'Zwroty i ujawnienia'
                }.get(key, 'Treść merytoryczna')
                for subcat, objs in data.items():
                    aggregated[cat].setdefault(subcat, []).extend(objs)
        return aggregated

# ------------------ GUI ------------------
class AIAnalyzerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AI Text Analyzer")
        self.geometry("600x400")
        self.analyzer = Analyzer()

        self.label = ctk.CTkLabel(self, text="Wybierz plik .txt lub .docx do analizy:")
        self.label.pack(pady=20)

        self.button = ctk.CTkButton(self, text="Wybierz plik", command=self.select_file)
        self.button.pack(pady=10)

        self.progress = ctk.CTkProgressBar(self, mode="indeterminate")
        self.progress.pack(pady=10, fill='x', padx=50)
        self.progress.stop()

    def select_file(self):
        filepath = filedialog.askopenfilename(filetypes=[("Text files","*.txt"),("Word files","*.docx")])
        if not filepath:
            return
        self.progress.start()
        threading.Thread(target=self.run_analysis, args=(filepath,), daemon=True).start()

    def run_analysis(self, filepath):
        try:
            text = extract_text(filepath)
            results = self.analyzer.analyze_text(text)
            html = ReportGenerator.to_html(results)
            self.show_report(html)
        except Exception as e:
            messagebox.showerror("Błąd", str(e))
        finally:
            self.progress.stop()

    def show_report(self, html: str):
        report_path = os.path.join(os.getcwd(), "report.html")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html)
        try:
            os.startfile(report_path)
        except AttributeError:
            import webbrowser
            webbrowser.open_new_tab(f"file://{report_path}")

if __name__ == "__main__":
    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")
    app = AIAnalyzerApp()
    app.mainloop()
