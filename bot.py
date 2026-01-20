import google.generativeai as genai
import PyPDF2
import os
import tkinter as tk
from tkinter import scrolledtext
from sentence_transformers import SentenceTransformer
import numpy as np

# ================== Embedding Model ==================
embed_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# ================== Gemini API ==================
genai.configure(api_key=("AIzaSyDKFLK8PiCZIu_bxZkYybMrnJQ30Nm9uAk"))
model = genai.GenerativeModel("gemini-3-flash-preview")
chat = model.start_chat(history=[])

# ================== PDF PATH ==================
PDF_PATH = os.path.join(os.path.dirname(__file__),"scout.pdf")

# ================== Load PDF ==================
def load_pdf_chunks(path, chunk_size=800):
    text = ""
    with open(path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text() + "\n"

    chunks = []
    current = ""
    for line in text.split("\n"):
        current += line + " "
        if len(current) >= chunk_size:
            chunks.append(current.strip())
            current = ""
    if current.strip():
        chunks.append(current.strip())

    return chunks

try:
    pdf_chunks = load_pdf_chunks(PDF_PATH)
    print("PDF Loaded:", len(pdf_chunks))
except Exception as e:
    print("PDF ERROR:", e)
    pdf_chunks = []

# ================== Embeddings ==================
if pdf_chunks:
    chunk_embeddings = embed_model.encode(
        pdf_chunks, normalize_embeddings=True
    )
else:
    chunk_embeddings = np.array([])

def semantic_search(question, chunks, embeddings, top_k=10):
    if embeddings.size == 0:
        return []

    q_vec = embed_model.encode(
        [question], normalize_embeddings=True
    )[0]
    scores = np.dot(embeddings, q_vec)
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [chunks[i] for i in top_indices if scores[i] > 0.12]

# ================== Keyword Search ==================
def normalize_text(text):
    stop_words = [
        "ما", "هو", "هي", "من", "عن", "هل",
        "اذكر", "عرف", "تعريف", "عدد", "كم",
        "متى", "أين", "لماذا", "كيف",
        "ماهو", "ماهي", "مم", "بم", "بما",
        "وضح", "اشرح", "قارن", "رتب"
    ]

    words = text.replace("؟", "").split()
    return [w for w in words if w not in stop_words]

synonyms = {
    # عامة
    "أنواع": ["تنقسم", "تصنف", "أقسام"],
    "تعريف": ["ما هو", "ماهي", "عرّف"],
    "أهداف": ["الهدف", "غايات", "أهمية"],
    "مبادئ": ["أسس", "قيم"],
    "طريقة": ["الطريقة الكشفية", "نظام"],

    # الحركة الكشفية
    "مؤسس": ["أنشأ", "تأسست", "مؤسس الحركة"],
    "حركة": ["الحركة الكشفية", "الكشافة"],
    "غير سياسية": ["لا تنحاز", "غير حزبية"],

    # الوعد والقانون
    "وعد": ["الوعد الكشفي", "يتعهد", "التعهد"],
    "قانون": ["قانون الكشافة", "قوانين"],

    # المراحل
    "مراحل": ["المراحل الكشفية", "مستويات"],
    "براعم": ["البراعم"],
    "أشبال": ["الأشبال", "شبال"],
    "كشافة": ["الكشاف", "الكشافة"],
    "جوالة": ["الجوالة"],

    # التنظيم
    "طليعة": ["الطليعة", "رهط", "سداسي"],
    "عريف": ["عريف الطليعة"],
    "مسئوليات": ["مهام", "واجبات"],

    # التحية والعلامة
    "تحية": ["التحية الكشفية"],
    "علامة": ["العلامة الكشفية"],

    # الشعار والجمع
    "شعار": ["شعار الكشافة", "رمز"],
    "جمع": ["تقاليد الجمع", "التجمع"],
    "نداء": ["النداء", "أساليب النداء"],

    # مهارات
    "إسعافات": ["الإسعافات الأولية"],
    "مخيمات": ["التخييم", "المخيمات"],
    "اتجاهات": ["الجهات", "تحديد الاتجاه"],
    "شفرات": ["الشفرة", "الشفرات"]
}


def expand_keywords(words):
    expanded = set(words)
    for w in words:
        if w in synonyms:
            expanded.update(synonyms[w])
    return expanded

def find_relevant_chunks(question, chunks, max_chunks=5):
    keywords = expand_keywords(normalize_text(question))
    scored_chunks = []

    for chunk in chunks:
        score = 0
        for word in keywords:
            if word in chunk:
                score += chunk.count(word) * 2
        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    return [c[1] for c in scored_chunks[:max_chunks]]
def is_list_question(question):
    keywords = [
        "اذكر", "عدد", "ما هي", "ما هو",
        "أنواع", "أقسام", "قانون", "مراحل"
    ]
    
# ================== Identity ==================
BOT_IDENTITY_QUESTIONS = [
    "انت مين", "مين انت", "اسمك ايه",
    "انت ايه", "بتشتغل ايه"
]

def is_identity_question(question):
    q = question.strip().lower()
    return any(k in q for k in BOT_IDENTITY_QUESTIONS)

    # ================== Cipher Detection ==================
def detect_cipher_type(text):
    if "بسيطة" in text:
        return "simple"
    if "معكوسة" in text:
        return "reverse"
    if "يسوع" in text:
        return "jesus"
    if "تصاعدية" in text:
        return "ascending"
    if "مربعة" in text:
        return "square"
    if "مثلثة" in text:
        return "triangle"
    return None
    
def is_semaphore_question(text):
    return "سيمافور" in text or "الاعلام" in text

def is_morse_question(text):
    return "مورس" in text
# ================== Cipher Solvers ==================
ARABIC_LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")

REVERSE_MAP = {
    ARABIC_LETTERS[i]: ARABIC_LETTERS[-(i+1)]
    for i in range(len(ARABIC_LETTERS))
}

def reverse_cipher(text):
    return "".join(REVERSE_MAP.get(ch, ch) for ch in text)

SIMPLE_TABLE = {
    1:"أ",2:"ب",3:"ت",4:"ث",5:"ج",6:"ح",7:"خ",
    8:"د",9:"ذ",10:"ر",11:"ز",12:"س",13:"ش",
    14:"ص",15:"ض",16:"ط",17:"ظ",18:"ع",19:"غ",
    20:"ف",21:"ق",22:"ك",23:"ل",24:"م",25:"ن",
    26:"ه",27:"و",28:"ي"
}

def simple_cipher_decode(text):
    nums = re.findall(r"\d+", text)
    return "".join(SIMPLE_TABLE.get(int(n), "") for n in nums)

def jesus_cipher_decode(text):
    return "⚠️ شفرة يسوع تحتاج جدول المنهج اليدوي ولا يمكن فكها تلقائيًا بدون المفتاح."

def ascending_cipher_decode(text):
    return "⚠️ الشفرة التصاعدية تعتمد على مفتاح عددي حسب المنهج."

def square_cipher_decode(text):
    return "⚠️ الشفرة المربعة تعتمد على شكل ثابت بالمنهج."

def triangle_cipher_decode(text):
    return "⚠️ الشفرة المثلثة تعتمد على الرسم الاتجاهي بالمنهج."

# ================== Typing Animation ==================
def type_writer(text, widget, tag="bot", delay=15):
    def write(i=0):
        if i < len(text):
            widget.insert(tk.END, text[i], tag)
            widget.see(tk.END)
            widget.after(delay, write, i + 1)
    write()

# ================== Send Message ==================

    return any(k in question for k in keywords)
def extract_list_items(chunks):
    items = []
    for chunk in chunks:
        for line in chunk.split("\n"):
            line = line.strip()
            if (
                line.startswith("•")
                or line.startswith("-")
                or line.startswith("–")
                or line[:2].isdigit()
            ):
                items.append(line)

    # إزالة التكرار مع الحفاظ على الترتيب
    seen = set()
    final_items = []
    for item in items:
        if item not in seen:
            seen.add(item)
            final_items.append(item)

    return final_items

def send_message(event=None):
    user_input = entry.get().strip()
    if not user_input:
        return

    chat_box.insert(tk.END, f"أنت: {user_input}\n", "user")
    entry.delete(0, tk.END)

     cipher_type = detect_cipher_type(user_input)

    if cipher_type == "reverse":
        type_writer(reverse_cipher(user_input) + "\n\n", chat_box)
        return

    if cipher_type == "simple":
        type_writer(simple_cipher_decode(user_input) + "\n\n", chat_box)
        return

    if cipher_type == "jesus":
        type_writer(jesus_cipher_decode(user_input) + "\n\n", chat_box)
        return

    if cipher_type == "ascending":
        type_writer(ascending_cipher_decode(user_input) + "\n\n", chat_box)
        return

    if cipher_type == "square":
        type_writer(square_cipher_decode(user_input) + "\n\n", chat_box)
        return

    if cipher_type == "triangle":
        type_writer(triangle_cipher_decode(user_input) + "\n\n", chat_box)
        return

    if is_semaphore_question(user_input):
        type_writer("🚩 شرح السيمافور موجود في المنهج.\n\n", chat_box)
        return

    if is_morse_question(user_input):
        type_writer("📡 شرح شفرة مورس موجود في المنهج.\n\n", chat_box)
        return

    if is_identity_question(user_input):
        type_writer("👤 أنا قائد كشفي متخصص في شرح المنهج.\n\n", chat_box)
        return

    if not pdf_chunks:
        chat_box.insert(
            tk.END, "❌ لم يتم تحميل المنهج.\n\n", "error"
        )
        return

    relevant_text = semantic_search(
        user_input, pdf_chunks, chunk_embeddings, top_k=12
    )

    if not relevant_text:
        relevant_text = find_relevant_chunks(
            user_input, pdf_chunks
        )

    if not relevant_text:
        chat_box.insert(
            tk.END,
            "⚠️ هذه المعلومة غير موجودة في المنهج.\n\n",
            "bot"
        )
        return

    prompt = f"""
أنت قائد عام خبير في الكشافة.
مهمتك شرح المنهج للمخدوم.

📘 نص من المنهج:
{' '.join(relevant_text)}

❓ سؤال الطالب:
{user_input}

📌 قواعد صارمة:
- أجب من النص فقط
- لا تضف أي معلومة خارج المنهج
- اكتب الإجابة أولًا كما وردت في المنهج
- إذا كانت الإجابة تعدادًا فاذكر جميع البنود كاملة دون اختصار
- بعدها قدّم شرحًا مبسطًا للمخدوم
- لو لم تجد إجابة واضحة قل:
⚠️ هذه المعلومة غير موجودة في المنهج
- العربية فقط
"""

    try:
        response = chat.send_message(prompt)
        chat_box.insert(
            tk.END,
            f"البوت: {response.text}\n\n",
            "bot"
        )
    except Exception as e:
        chat_box.insert(
            tk.END,
            f"❌ خطأ في الاتصال بالنموذج: {e}\n\n",
            "error"
        )

# ================== UI ==================
root = tk.Tk()
root.title("🤖 Scout Chatbot")
root.configure(bg="#0f172a")

chat_box = scrolledtext.ScrolledText(
    root,
    width=75,
    height=22,
    bg="black",
    fg="white",
    font=("Arial", 11)
)
chat_box.pack(padx=10, pady=10)

chat_box.tag_config("user", foreground="cyan")
chat_box.tag_config("bot", foreground="lightgreen")
chat_box.tag_config("error", foreground="red")

entry = tk.Entry(
    root,
    font=("Arial", 12),
    bg="gray15",
    fg="white",
    insertbackground="white"
)
entry.pack(padx=10, pady=5, fill=tk.X)

send_btn = tk.Button(
    root,
    text="إرسال",
    command=send_message,
    bg="green",
    fg="white"
)
send_btn.pack(pady=5)

root.bind("<Return>", send_message)

root.mainloop()
