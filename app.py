from flask import Flask, render_template, request, jsonify
import os
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import sys
import PyPDF2
import requests
from rake_nltk import Rake
import nltk

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

# Add src to path to import config
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
try:
    import config
    MAX_INPUT_LENGTH = config.MAX_INPUT_LENGTH
    MAX_TARGET_LENGTH = config.MAX_TARGET_LENGTH
except ImportError:
    MAX_INPUT_LENGTH = 512
    MAX_TARGET_LENGTH = 128

from lab_parser import parse_lab_report, format_structured_html
import sys
import os

# Add src directory to path to allow importing local modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from chatbot import generate_chat_response

app = Flask(__name__)
# Add a global variable to act as a session memory for the local single-user app
current_lab_data = []

# Global variables for caching the model
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
CURRENT_MODEL_NAME = None
tokenizer = None
model = None

def load_model(model_name):
    global CURRENT_MODEL_NAME, tokenizer, model
    if model_name != CURRENT_MODEL_NAME:
        model_path = os.path.join(MODEL_DIR, model_name)
        if not os.path.exists(model_path):
            raise ValueError(f"Model {model_name} not found in {MODEL_DIR}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        CURRENT_MODEL_NAME = model_name

def get_available_models():
    if not os.path.exists(MODEL_DIR):
        return []
    return [d for d in os.listdir(MODEL_DIR) if os.path.isdir(os.path.join(MODEL_DIR, d))]

MEDICAL_DICTIONARY = {
    "myocardial infarction": "A heart attack caused by lack of blood flow to the heart muscle.",
    "hypertension": "High blood pressure, which can lead to heart disease.",
    "tachycardia": "A heart rate that's too fast.",
    "bradycardia": "A heart rate that's too slow.",
    "arrhythmia": "An irregular heartbeat.",
    "ischemia": "Inadequate blood supply to an organ, especially the heart.",
    "thrombosis": "A blood clot in a blood vessel.",
    "edema": "Swelling caused by excess fluid trapped in your body's tissues.",
    "dyspnea": "Shortness of breath.",
    "syncope": "Fainting or passing out.",
    "hyperlipidemia": "High cholesterol levels in the blood.",
    "diabetes mellitus": "A disease where your blood sugar levels are too high.",
    "hypoglycemia": "Low blood sugar.",
    "hyperglycemia": "High blood sugar.",
    "pneumonia": "An infection that inflames the air sacs in one or both lungs.",
    "bronchitis": "Inflammation of the lining of your bronchial tubes.",
    "asthma": "A condition in which your airways narrow and swell.",
    "arthritis": "Inflammation of one or more of your joints.",
    "osteoporosis": "A disease that weakens bones, making them fragile.",
    "anemia": "A condition in which you lack enough healthy red blood cells."
}

def highlight_dictionary_terms(text):
    highlighted_text = text
    import re
    for term, definition in MEDICAL_DICTIONARY.items():
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        replacement = f'<span class="dict-term" title="{definition}">\\g<0></span>'
        highlighted_text = pattern.sub(replacement, highlighted_text)
    return highlighted_text

def translate_and_romanize(text, target_lang, get_hinglish=False, source_lang="en"):
    url = "https://translate.googleapis.com/translate_a/single"
    params = {
        "client": "gtx",
        "sl": source_lang,
        "tl": target_lang,
        "dt": ["t", "rm"],
        "q": text
    }
    response = requests.get(url, params=params)
    data = response.json()
    
    translated_text = ""
    for segment in data[0]:
        if segment[0] is not None:
            translated_text += segment[0]
            
    if not get_hinglish:
        return translated_text
        
    try:
        last_segment = data[0][-1]
        if last_segment[0] is None and last_segment[1] is None:
            hinglish = last_segment[2]
            hinglish = hinglish.replace('\u0964', '.')
            return hinglish
    except Exception:
        pass
        
    return translated_text

def post_process_hinglish(text):
    # Fix common phonetic spellings of English acronyms from Google Translate
    replacements = {
        "eeseejee": "ECG",
        "esatee-tee": "ST-T",
        "esatee": "ST",
        "taicheekaardiya": "tachycardia",
        "sainas": "sinus",
        "emaraee": "MRI",
        "seetee": "CT",
        "kovid": "COVID",
        "aeeseeu": "ICU",
        "teeematee": "TMT",
        "seeveees": "CVS",
        "beepee": "BP",
        "echabee": "Hb"
    }
    for bad, good in replacements.items():
        # case insensitive replace
        import re
        text = re.sub(bad, good, text, flags=re.IGNORECASE)
    return text

def generate_questions(text):
    r = Rake()
    r.extract_keywords_from_text(text)
    raw_keywords = r.get_ranked_phrases()
    
    # Filter out administrative words and restrict to 1-2 words for cleaner questions
    bad_words = ['hospital', 'patient', 'id', 'name', 'date', 'age', 'sex', 'gender', 'dr', 'doctor', 'report', 'test', 'result', 'year', 'month', 'day', 'week']
    keywords = []
    for kw in raw_keywords:
        words = kw.split()
        if not any(bw in kw.lower() for bw in bad_words) and 1 <= len(words) <= 2:
            # Strip numbers/special chars if they got caught
            import re
            clean_kw = re.sub(r'[^a-zA-Z\s]', '', kw).strip()
            if len(clean_kw) > 2:
                keywords.append(clean_kw)
            if len(keywords) == 3:
                break
    
    questions = []
    if not keywords:
        return ["What does this report mean for my overall health?", 
                "Are there any specific lifestyle changes I should make?",
                "When should I follow up or take another test?"]
                
    templates = [
        "Doctor, can you explain what '{}' means for my long-term health?",
        "Are there any specific treatments or medications required for my '{}'?",
        "Should I make any diet or lifestyle changes to improve my '{}'?"
    ]
    
    for i, kw in enumerate(keywords):
        if i < len(templates):
            questions.append(templates[i].format(kw))
            
    while len(questions) < 3:
        questions.append("When should I schedule a follow-up appointment?")
        
    return questions

@app.route("/")
def index():
    models = get_available_models()
    return render_template("index.html", models=models)

@app.route("/api/extract_pdf", methods=["POST"])
def extract_pdf():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
        
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({"error": "Please upload a PDF file"}), 400

    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=file.read(), filetype="pdf")
        text = ""
        for page in doc:
            extracted = page.get_text()
            if extracted:
                text += extracted + "\n"
        doc.close()
        
        if not text.strip():
            return jsonify({"error": "Could not extract any text from this PDF. It might be a scanned image without text."}), 400
            
        return jsonify({"text": text.strip()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/simplify", methods=["POST"])
def simplify_text():
    global current_lab_data
    data = request.json
    text = data.get("text", "")
    model_name = data.get("model", "")
    target_lang = data.get("target_language", "en")

    if not text.strip():
        return jsonify({"error": "Please provide text to simplify."}), 400
    
    if not model_name:
        return jsonify({"error": "Please select a model."}), 400

    try:
        load_model(model_name)
        
        is_hinglish = target_lang == "hinglish"
        actual_lang = "hi" if is_hinglish else target_lang
        
        # 1. HYBRID ENGINE: Try parsing as a structured Lab Report first
        parsed_lab_results = parse_lab_report(text)
        
        if parsed_lab_results and len(parsed_lab_results) > 0:
            current_lab_data = parsed_lab_results # Save to global context for chatbot
            structured_html, questions = format_structured_html(parsed_lab_results)
            
            final_html = structured_html
            if actual_lang != "en":
                try:
                    final_html = translate_and_romanize(structured_html, actual_lang, is_hinglish)
                    if is_hinglish:
                        final_html = post_process_hinglish(final_html)
                except Exception as e:
                    print("Translation error:", e)
                    
            if actual_lang != "en":
                translated_qs = []
                for q in questions:
                    try:
                        tq = translate_and_romanize(q, actual_lang, is_hinglish)
                        if is_hinglish:
                            tq = post_process_hinglish(tq)
                        translated_qs.append(tq)
                    except:
                        translated_qs.append(q)
                questions = translated_qs
                
            return jsonify({
                "simplified_text": final_html,
                "questions": questions
            })

        # 2. FALLBACK: Prose Report (MRI, ECG, Notes). Use T5 Model.
        inputs = text
        if "t5" in model_name.lower():
            inputs = "simplify: " + text
            
        input_ids = tokenizer(inputs, return_tensors="pt", max_length=MAX_INPUT_LENGTH, truncation=True).input_ids
        outputs = model.generate(input_ids, max_length=MAX_TARGET_LENGTH, num_beams=4, early_stopping=True)
        simplified_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if actual_lang != "en":
            try:
                simplified_text = translate_and_romanize(simplified_text, actual_lang, is_hinglish)
            except Exception as trans_err:
                print(f"Translation Error: {trans_err}")
                return jsonify({"error": f"Model simplified the text, but translation failed: {str(trans_err)}"}), 500
                
        if is_hinglish:
            simplified_text = post_process_hinglish(simplified_text)
            
        if target_lang == "en":
            simplified_text = highlight_dictionary_terms(simplified_text)
            
        # Format the T5 output to be more readable
        formatted_prose = f'''
        <div style="background: rgba(255,255,255,0.02); padding: 15px; border-radius: 8px; border-left: 4px solid #a78bfa;">
            <h4 style="color: #f8fafc; margin-top: 0; margin-bottom: 10px;">📋 Simplified Summary</h4>
            <p style="color: #cbd5e1; line-height: 1.6; margin: 0;">{simplified_text}</p>
        </div>
        '''
            
        questions = generate_questions(text)
        
        # Translate Questions too
        if actual_lang != "en":
            translated_qs = []
            for q in questions:
                try:
                    tq = translate_and_romanize(q, actual_lang, is_hinglish)
                    if is_hinglish:
                        tq = post_process_hinglish(tq)
                    translated_qs.append(tq)
                except:
                    translated_qs.append(q) # fallback
            questions = translated_qs
            
        return jsonify({
            "simplified_text": formatted_prose,
            "questions": questions
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    global current_lab_data
    try:
        data = request.json
        user_message = data.get('message', '')
        target_lang = data.get('target_language', 'en')
        
        is_hinglish = target_lang == "hinglish"
        actual_lang = "hi" if is_hinglish else target_lang
        
        # 1. Translate User Message -> English (for NLP processing)
        user_msg_english = user_message
        if actual_lang != "en":
            try:
                user_msg_english = translate_and_romanize(user_message, "en", False, source_lang="auto")
            except Exception as e:
                print("Failed to translate user msg to English:", e)
                
        # 2. Generate NLP Response in English
        response = generate_chat_response(user_msg_english, current_lab_data)
        
        # 3. Translate Output Response -> Target Language
        if actual_lang != "en":
            try:
                response = translate_and_romanize(response, actual_lang, is_hinglish)
                if is_hinglish:
                    response = post_process_hinglish(response)
            except Exception as e:
                print("Failed to translate bot response:", e)
        
        return jsonify({
            "response": response
        })
    except Exception as e:
        print("Chat API Error:", str(e))
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    import threading
    import webbrowser
    import time
    
    def open_browser():
        time.sleep(1.5) # Wait for server to start
        webbrowser.open_new("http://127.0.0.1:5001")
        
    # Start the browser thread
    threading.Thread(target=open_browser).start()
    
    # Start the Flask server
    app.run(debug=False, host="0.0.0.0", port=5001)
