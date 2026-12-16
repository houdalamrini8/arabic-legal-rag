"""Tests de fumée sans GPU ni téléchargement : python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag import Config, RAGPipeline                      # noqa: E402
from rag.evaluation import evaluate_retrieval, generate_eval_set   # noqa: E402
from rag.text_utils import NO_ANSWER, analyze_word, fix_reversed_arabic, grounding, normalize_ar   # noqa: E402


def make_pipe():
    d = tempfile.mkdtemp()
    cfg = Config(corpora={"immo": os.path.join(ROOT, "sample_data/chambre_immobiliere"),
                          "famille": os.path.join(ROOT, "sample_data/statut_personnel_succession")},
                 embed_backend="mock", llm_backend="mock", index_dir=os.path.join(d, "idx"),
                 min_dense=0.0, chunk_size=300, chunk_overlap=60, min_chunk_chars=40)
    p = RAGPipeline(cfg)
    p.build_index()
    return p


class TestText(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_ar("أَحْوَالٌ"), "احوال")
        self.assertEqual(normalize_ar("١٢٣"), "123")

    def test_stem_and_stopwords(self):
        self.assertIn(analyze_word("المحكمة")[0], analyze_word("محكمة"))
        self.assertEqual(analyze_word("في من على"), [])

    def test_reversed(self):
        txt = " ".join(["نم يف ىلع نأ"] * 30)
        self.assertIn("من", fix_reversed_arabic(txt))

    def test_grounding(self):
        s, weak = grounding("التعرض يقدم إلى المحافظ [1]", ["التعرض يقدم كتابة إلى المحافظ العقاري"])
        self.assertGreater(s, 0.7)
        self.assertEqual(grounding(NO_ANSWER, ["x"])[0], None)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = make_pipe()

    def test_index(self):
        self.assertGreater(len(self.p.chunks), 0)

    def test_retrieval_modes(self):
        for m in ("dense", "tfidf", "hybrid"):
            hits = self.p.retrieve("متى يسقط حق الشفعة؟", mode=m, top_k=3)
            self.assertTrue(hits[0].chunk.source.endswith("demo_chefaa.txt"))

    def test_corpus_filter(self):
        hits = self.p.retrieve("الشفعة", corpus="famille", top_k=5)
        self.assertTrue(all(h.chunk.corpus == "famille" for h in hits))

    def test_answer_and_refusal(self):
        r = self.p.ask("ما هو أجل التعرض على مطلب التحفيظ؟")
        self.assertFalse(r["refused"])
        self.assertIn("[1]", r["answer"])
        r2 = self.p.ask("ما هو سعر الذهب اليوم؟")
        self.assertTrue(r2["refused"])

    def test_eval(self):
        items = generate_eval_set(self.p, 4)
        rows = evaluate_retrieval(self.p, items)
        self.assertEqual({r["mode"] for r in rows}, {"dense", "tfidf", "hybrid"})


if __name__ == "__main__":
    unittest.main()
