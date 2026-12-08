"""SmartSpend: веб-интерфейс. Модель грузится ОДИН раз при старте, обучения здесь нет."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask, render_template, request, session  # noqa: E402

from smartspend.amount import parse_amount  # noqa: E402
from smartspend.model import load_model, predict  # noqa: E402
from smartspend.models import RulesModel  # noqa: E402
from smartspend.text import clean  # noqa: E402

MAX_LEN = 200
THRESHOLD = 0.5  # ниже этого уверенность считается низкой (обсудить с участницей 3)
HISTORY_SIZE = 10
MODEL_PATH = ROOT / "models" / "model.pkl"


def get_model(path=MODEL_PATH):
    if Path(path).exists():
        return load_model(path), False
    return RulesModel(), True


def analyze(model, text, threshold=THRESHOLD):
    """Возвращает словарь для шаблона: либо error, либо результат (+ warning/uncertain)."""
    text = (text or "").strip()
    if not text:
        return {"error": "Введите текст расхода, например: «такси 15000»."}
    if len(text) > MAX_LEN:
        return {"error": f"Слишком длинный текст ({len(text)} символов). Максимум {MAX_LEN}."}
    words = clean(text)
    if not words:
        return {"error": "В тексте нет слов, только числа или символы. Опишите, на что потрачено."}
    res = predict(model, text)
    res["amount"] = parse_amount(text)
    res["uncertain"] = res["confidence"] < threshold
    vocab = getattr(model, "vocab", None)
    if vocab is not None and not any(w in vocab for w in words):
        res["warning"] = "Модель не знает этих слов, ответ может быть неточным."
        res["uncertain"] = True
    return res


def create_app(model=None, stub=None):
    app = Flask(__name__)
    app.secret_key = os.environ.get("SECRET_KEY", "smartspend-dev")
    if model is None:
        model, stub = get_model()
    app.config.update(MODEL=model, IS_STUB=bool(stub))

    @app.route("/", methods=["GET", "POST"])
    def index():
        result, text = None, ""
        if request.method == "POST":
            text = request.form.get("text", "")
            result = analyze(app.config["MODEL"], text)
            if "error" not in result:
                hist = session.get("history", [])
                hist.insert(0, {"text": text.strip(), "category": result["category"],
                                "amount": result["amount"], "uncertain": result["uncertain"]})
                session["history"] = hist[:HISTORY_SIZE]
        return render_template("index.html", result=result, text=text, max_len=MAX_LEN,
                               history=session.get("history", []), is_stub=app.config["IS_STUB"],
                               threshold=int(THRESHOLD * 100))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False)
