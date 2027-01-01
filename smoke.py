"""Validate the basic-chat example without GPU, weights or a running server."""
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


folder = Path("example/basic-chat")
sys.path.insert(0, str(folder.resolve()))
import model

prompt = model.get_prompt("next", [("first", "one")], "system")
assert "first" in prompt and "one" in prompt and "next" in prompt
with patch.object(model, "run", return_value=iter(["one", "two"])):
    app = runpy.run_path(str(folder / "app.py"))
    history = app["display_input"]("first", [])
    result = list(app["generate"]("first", history, "system", 8, 0.8, 0.9, 4))[-1]
    assert result[-1]["content"] == "two"
    assert app["chatbot"].postprocess(result)
    assert app["delete_prev_fn"](result) == ([], "first")
