"""Test de fumée de l'interface (ignoré si Gradio n'est pas installé)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

try:
    import gradio as gr
except ImportError:  # pragma: no cover
    gr = None


@unittest.skipIf(gr is None, "gradio non installé")
class TestUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_smoke import make_pipe
        cls.pipe = make_pipe()

    def test_build_app(self):
        from rag.app import build_app
        self.assertIsInstance(build_app(self.pipe), gr.Blocks)

    def test_sources_and_badge_html(self):
        from rag.app import _badge, _sources_html
        q = "متى يسقط حق الشفعة؟"
        html_ = _sources_html(self.pipe, q, self.pipe.retrieve(q, top_k=2))
        self.assertIn("class='folio'", html_)
        self.assertIn("b-none", _badge({"refused": True}))
        self.assertIn("b-high", _badge({"grounding": 0.9, "weak": []}))


if __name__ == "__main__":
    unittest.main()
