from __future__ import annotations

from .text_utils import NO_ANSWER

SYSTEM_PROMPT = f"""أنت مساعد قانوني متخصص، تجيب عن الأسئلة اعتماداً حصرياً على المقاطع المرفقة من الوثائق القانونية (قرارات، أحكام، نصوص).

القواعد الصارمة:
1. استعمل فقط المعلومات الموجودة في المقاطع المرقمة، ولا تضف أي معلومة من خارجها.
2. إذا لم تكن الإجابة موجودة في المقاطع فأجب حرفياً: «{NO_ANSWER}»
3. اذكر رقم المقطع الذي استندت إليه بين معقوفتين بعد كل معلومة، مثل [1] أو [2].
4. لا تخترع أرقام مواد أو قرارات أو تواريخ أو أسماء أطراف غير مذكورة في المقاطع.
5. أجب بلغة السؤال (العربية أو الفرنسية) بأسلوب واضح ومنظم ومختصر، مع الحفاظ على المصطلحات القانونية الدقيقة.
6. إذا كانت المقاطع متعارضة أو غير مكتملة فاذكر ذلك صراحة.
"""

QGEN_PROMPT = ("اقرأ المقطع القانوني التالي ثم اكتب سؤالاً واحداً واضحاً ومستقلاً (دون الإشارة إلى «المقطع» أو «النص») "
               "يمكن الإجابة عنه بالاعتماد على هذا المقطع فقط. اكتب السؤال فقط دون أي شرح.\n\nالمقطع:\n{passage}\n\nالسؤال:")


def build_context(hits, max_chars: int) -> str:
    blocks, used = [], 0
    for i, h in enumerate(hits, 1):
        c = h.chunk
        where = c.ref or f"ص {c.page}"
        block = f"[{i}] (المصدر: {c.source} — {where})\n{c.text}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def build_messages(question: str, hits, history: list[dict] | None, max_chars: int, turns: int = 2) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        msgs += [m for m in history[-2 * turns:] if m.get("content")]
    ctx = build_context(hits, max_chars)
    msgs.append({"role": "user", "content": f"المقاطع:\n{ctx}\n\nالسؤال: {question}\n\nالإجابة:"})
    return msgs
