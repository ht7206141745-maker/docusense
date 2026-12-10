"""Optional live check. Uses the configured Groq account and synthetic demo data."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def main():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=100).run()
    next(b for b in app.button if b.label == "Load demo library").click().run()
    app.chat_input[0].set_value("How long can I borrow a book?").run()
    turns = app.session_state["turns"]
    assert turns, "No answer returned. Check the account, network and app status."
    answer = turns[-1]["answer"].lower()
    assert ("fourteen" in answer or "14" in answer) and "[1]" in answer, f"Unexpected demo answer: {answer!r}"
    assert turns[-1]["hits"][0]["location"]["source"] == "library.txt"
    print("Passed: demo indexing, Groq streaming, loan duration and handbook citation.")


if __name__ == "__main__":
    main()
