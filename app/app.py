"""SmartSpend: веб-интерфейс. Модель грузится ОДИН раз при старте, обучения здесь нет."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask, redirect, render_template, request, session, url_for  # noqa: E402

from smartspend.analyze import MAX_LEN, THRESHOLD, analyze, format_money, format_pct, get_model  # noqa: E402,F401

HISTORY_SIZE = 10


def create_app(model=None, stub=None):
    app = Flask(__name__)
    app.secret_key = os.environ.get("SECRET_KEY", "smartspend-dev")
    if model is None:
        model, stub = get_model()
    app.config.update(MODEL=model, IS_STUB=bool(stub))

    app.add_template_filter(format_money, "money")
    app.add_template_filter(format_pct, "pct")

    @app.route("/", methods=["GET", "POST"])
    def index():
        if request.method == "POST":  # POST -> redirect -> GET: обновление страницы не шлёт форму повторно
            text = request.form.get("text", "")
            result = analyze(app.config["MODEL"], text)
            if "error" not in result:
                hist = session.get("history", [])
                hist.insert(0, {"text": text.strip()[:80], "category": result["category"],
                                "amount": result["amount"], "uncertain": result["uncertain"]})
                session["history"] = hist[:HISTORY_SIZE]
            session["last"] = {"text": text[:MAX_LEN + 50], "result": result}
            return redirect(url_for("index"))
        last = session.pop("last", None) or {}
        return render_template("index.html", result=last.get("result"), text=last.get("text", ""), max_len=MAX_LEN,
                               history=session.get("history", []), is_stub=app.config["IS_STUB"],
                               threshold=int(THRESHOLD * 100))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False)
