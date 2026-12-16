"""Interface Gradio : Assistant (chat) | Recherche | Corpus | Évaluation | À propos."""
from __future__ import annotations

import html
import re

import gradio as gr
import pandas as pd

from .evaluation import MODES, evaluate_generation, evaluate_retrieval, generate_eval_set, load_eval_set, save_eval_set
from .pipeline import RAGPipeline

# ======================================================================================
#  DESIGN « Aurore » : nuit profonde, verre dépoli, lueurs émeraude / or, khatem animé
# ======================================================================================
HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Readex+Pro:wght@300;400;500;600&family=Reem+Kufi:wght@500;600;700&family=Noto+Naskh+Arabic:wght@400;500;600;700&display=swap" rel="stylesheet">
"""

# l'application est dessinée pour la nuit : on force le mode sombre de Gradio
FORCE_DARK_JS = "() => { document.body.classList.add('dark'); document.documentElement.style.colorScheme = 'dark'; }"

PALETTE = dict(nuit="#060912", nuit2="#0B1120", nuit3="#101830", texte="#EAF0FA", doux="#98A4BE",
               emeraude="#34D3A6", cyan="#38BDF8", or_="#F4CB7F", verre="rgba(255,255,255,.045)",
               verre_fort="rgba(255,255,255,.085)", filet="rgba(255,255,255,.10)", filet_fort="rgba(255,255,255,.18)")


def make_theme() -> gr.themes.Base:
    P = PALETTE
    grad = f"linear-gradient(135deg, {P['emeraude']}, {P['cyan']})"
    grad_hover = f"linear-gradient(135deg, #5BE3BC, #62CBFA)"
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.emerald, secondary_hue=gr.themes.colors.cyan, neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg, spacing_size=gr.themes.sizes.spacing_md,
        font=["Readex Pro", "IBM Plex Sans Arabic", "Noto Naskh Arabic", "Segoe UI", "sans-serif"],
    )
    dark = dict(
        body_background_fill=P["nuit"], body_text_color=P["texte"], body_text_color_subdued=P["doux"],
        background_fill_primary=P["nuit2"], background_fill_secondary=P["nuit3"],
        block_background_fill=P["verre"], block_border_color=P["filet"], block_border_width="1px",
        block_label_background_fill="rgba(255,255,255,.06)", block_label_text_color=P["doux"],
        block_title_text_color=P["texte"], block_shadow="none", border_color_primary=P["filet"],
        input_background_fill="rgba(6,9,18,.55)", input_border_color=P["filet"], input_border_color_focus=P["emeraude"],
        input_shadow="none", input_shadow_focus=f"0 0 0 3px {P['emeraude']}33",
        button_primary_background_fill=grad, button_primary_background_fill_hover=grad_hover,
        button_primary_text_color="#04141A", button_primary_border_color="transparent",
        button_secondary_background_fill="rgba(255,255,255,.06)", button_secondary_background_fill_hover="rgba(255,255,255,.13)",
        button_secondary_text_color=P["texte"], button_secondary_border_color=P["filet_fort"],
        slider_color=P["emeraude"], link_text_color=P["emeraude"],
        checkbox_border_width="1.5px",
        checkbox_background_color="rgba(6,9,18,.55)", checkbox_background_color_hover=P["verre_fort"],
        checkbox_background_color_focus="rgba(6,9,18,.55)", checkbox_background_color_selected=P["emeraude"],
        checkbox_border_color="rgba(255,255,255,.28)", checkbox_border_color_hover=P["emeraude"],
        checkbox_border_color_focus=P["emeraude"], checkbox_border_color_selected=P["emeraude"],
        checkbox_label_background_fill=P["verre"], checkbox_label_background_fill_hover=P["verre_fort"],
        checkbox_label_background_fill_selected="rgba(52,211,166,.14)", checkbox_label_border_color=P["filet"],
        checkbox_label_border_color_hover=P["emeraude"], checkbox_label_border_color_selected=P["emeraude"],
        checkbox_label_text_color=P["texte"], checkbox_label_text_color_selected="#FFFFFF",
        table_even_background_fill=P["nuit2"], table_odd_background_fill=P["nuit3"],
        table_border_color=P["filet"],
    )
    both = {**dark, **{f"{k}_dark": v for k, v in dark.items()}}
    try:
        return theme.set(**both)
    except Exception:  # noqa: BLE001  (version de Gradio différente : on garde le thème de base + CSS)
        return theme


HEADER_HTML = """
<header class="palais">
  <div class="hero-card">
    <svg class="khatem k1" viewBox="0 0 200 200" aria-hidden="true">
      <defs><linearGradient id="kg1" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#34D3A6"/><stop offset="1" stop-color="#F4CB7F"/></linearGradient></defs>
      <g fill="none" stroke="url(#kg1)" stroke-width="1">
        <rect x="40" y="40" width="120" height="120"/><rect x="40" y="40" width="120" height="120" transform="rotate(45 100 100)"/>
        <rect x="62" y="62" width="76" height="76"/><rect x="62" y="62" width="76" height="76" transform="rotate(45 100 100)"/>
        <circle cx="100" cy="100" r="22"/><circle cx="100" cy="100" r="92" stroke-dasharray="2 6"/>
      </g>
    </svg>
    <svg class="khatem k2" viewBox="0 0 200 200" aria-hidden="true">
      <defs><linearGradient id="kg2" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#38BDF8"/><stop offset="1" stop-color="#34D3A6"/></linearGradient></defs>
      <g fill="none" stroke="url(#kg2)" stroke-width="1">
        <rect x="40" y="40" width="120" height="120"/><rect x="40" y="40" width="120" height="120" transform="rotate(45 100 100)"/>
        <rect x="62" y="62" width="76" height="76"/><rect x="62" y="62" width="76" height="76" transform="rotate(45 100 100)"/>
        <circle cx="100" cy="100" r="92" stroke-dasharray="2 6"/>
      </g>
    </svg>
    <div class="titre">
      <p class="calligraphie" lang="ar" dir="rtl">المساعد القانوني</p>
      <h1>Jurisprudence de la Cour de cassation</h1>
      <p class="devise">Posez votre question en arabe ou en français. Chaque réponse cite les décisions
      sur lesquelles elle s’appuie, pour que vous puissiez les vérifier.</p>
    </div>
  </div>
  <ul class="piliers">
    <li><i class="ico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 3v4M17 5h4"/></svg></i>
        <strong>Le sens</strong><span>BGE-M3 comprend la question, même reformulée ou posée en français.</span></li>
    <li><i class="ico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.2-4.2"/></svg></i>
        <strong>Les mots exacts</strong><span>TF-IDF retrouve les termes précis : articles, numéros, expressions juridiques.</span></li>
    <li><i class="ico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20l4-1 11-11-3-3L5 16z"/><path d="M14 6l3 3"/></svg></i>
        <strong>La rédaction</strong><span>Qwen rédige la réponse à partir des seuls passages retrouvés.</span></li>
  </ul>
</header>
"""

FOOTER_HTML = """
<footer class="pied"><div class="frise" aria-hidden="true"></div>
<p>Outil pédagogique : les réponses ne constituent pas un avis juridique. Vérifiez toujours les décisions citées.</p></footer>
"""

CSS = """
:root{
  --nuit:#060912; --nuit2:#0B1120; --nuit3:#101830;
  --texte:#EAF0FA; --doux:#98A4BE; --emeraude:#34D3A6; --cyan:#38BDF8; --or:#F4CB7F; --indigo:#7C83FF;
  --verre:rgba(255,255,255,.045); --verre-fort:rgba(255,255,255,.085); --filet:rgba(255,255,255,.10); --filet-fort:rgba(255,255,255,.18);
  --grad:linear-gradient(135deg,#34D3A6,#38BDF8);
  --serif:'Noto Naskh Arabic','Amiri','Times New Roman',serif;
  --sans:'Readex Pro','IBM Plex Sans Arabic','Segoe UI',sans-serif;
  --kufi:'Reem Kufi','Readex Pro',sans-serif;
}
html{color-scheme:dark; background:var(--nuit)}
body, .gradio-container{background:transparent !important; color:var(--texte); font-family:var(--sans)}
.gradio-container{max-width:1180px !important; width:100% !important; margin-left:auto !important; margin-right:auto !important; padding-bottom:0 !important}
.gradio-container .prose, .gradio-container p, .gradio-container label span{font-family:var(--sans)}
:focus-visible{outline:2px solid var(--emeraude) !important; outline-offset:2px}
::selection{background:rgba(52,211,166,.35); color:#fff}
*{scrollbar-width:thin; scrollbar-color:rgba(255,255,255,.22) transparent}
.html-container{padding:0 !important}
@media (max-width:720px){.gradio-container{padding-left:10px !important; padding-right:10px !important}}

/* ---------- Fond : aurore animée + trame de points ---------- */
body::before{content:''; position:fixed; inset:-10%; z-index:-2; pointer-events:none;
  background:
    radial-gradient(48% 42% at 12% 6%, rgba(52,211,166,.24), transparent 62%),
    radial-gradient(44% 40% at 90% 10%, rgba(124,131,255,.26), transparent 64%),
    radial-gradient(50% 44% at 72% 98%, rgba(244,203,127,.12), transparent 62%),
    radial-gradient(40% 36% at 4% 80%, rgba(56,189,248,.14), transparent 64%);
  animation:derive 26s ease-in-out infinite alternate}
body::after{content:''; position:fixed; inset:0; z-index:-1; pointer-events:none; opacity:.55;
  background-image:radial-gradient(rgba(255,255,255,.16) 1px, transparent 1.2px); background-size:26px 26px;
  -webkit-mask-image:radial-gradient(ellipse at 50% 0%, #000 0%, transparent 72%); mask-image:radial-gradient(ellipse at 50% 0%, #000 0%, transparent 72%)}
@keyframes derive{from{transform:translate3d(-2%,-1%,0) scale(1)} to{transform:translate3d(2%,2%,0) scale(1.08)}}

/* ---------- En-tête : carte de verre + khatem en rotation ---------- */
.palais{margin:22px auto 14px; max-width:1100px; animation:monte .9s cubic-bezier(.2,.7,.2,1) both}
@keyframes monte{from{opacity:0; transform:translateY(18px)} to{opacity:1; transform:none}}
.hero-card{position:relative; overflow:hidden; text-align:center; border-radius:28px;
  padding:clamp(36px,6.5vw,76px) clamp(18px,5vw,64px) clamp(30px,5vw,58px);
  background:linear-gradient(160deg, rgba(255,255,255,.085), rgba(255,255,255,.02) 55%, rgba(52,211,166,.05));
  border:1px solid var(--filet);
  box-shadow:0 40px 90px -40px rgba(0,0,0,.9), 0 0 0 1px rgba(255,255,255,.02), inset 0 1px 0 rgba(255,255,255,.16);
  -webkit-backdrop-filter:blur(18px); backdrop-filter:blur(18px)}
.hero-card::before{content:''; position:absolute; left:50%; top:-40%; width:70%; height:90%; transform:translateX(-50%);
  background:radial-gradient(closest-side, rgba(52,211,166,.30), transparent); filter:blur(40px); pointer-events:none}
.hero-card::after{content:''; position:absolute; left:8%; right:8%; top:0; height:1px;
  background:linear-gradient(90deg, transparent, rgba(244,203,127,.85), rgba(52,211,166,.85), transparent)}
.khatem{position:absolute; pointer-events:none}
.k1{width:min(560px,72%); right:-10%; top:-34%; opacity:.55; animation:tourne 110s linear infinite}
.k2{width:min(340px,48%); left:-7%; bottom:-38%; opacity:.5; animation:tourne 80s linear infinite reverse}
@keyframes tourne{to{transform:rotate(360deg)}}
.titre{position:relative; display:flex; flex-direction:column; align-items:center}
.titre .calligraphie{font-family:var(--kufi); font-weight:700; font-size:clamp(46px,9.4vw,92px); line-height:1.35; margin:0 !important;
  background:linear-gradient(100deg,#FFFFFF 0%, #B9FBE7 30%, #F4CB7F 62%, #FFFFFF 100%); background-size:220% 100%;
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; color:transparent;
  filter:drop-shadow(0 10px 36px rgba(52,211,166,.38)); animation:brille 9s linear infinite}
@keyframes brille{from{background-position:0% 0} to{background-position:220% 0}}
.titre h1{font-family:var(--sans) !important; font-weight:300; font-size:clamp(15px,2.5vw,24px) !important; letter-spacing:.06em;
  color:#CFD9EE; margin:4px 0 14px !important; border:0 !important; padding:0 0 16px !important; position:relative}
.titre h1::after{content:''; position:absolute; left:50%; bottom:0; width:72px; height:2px; transform:translateX(-50%); border-radius:2px;
  background:linear-gradient(90deg, var(--emeraude), var(--or))}
.titre .devise{font-size:clamp(12.5px,1.7vw,15px); line-height:1.8; color:var(--doux); max-width:560px; margin:6px 0 0 !important}
.piliers{list-style:none; display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:14px 0 0 !important; padding:0 !important}
.piliers li{position:relative; padding:20px 20px 18px; text-align:start; display:flex; flex-direction:column; gap:6px; margin:0 !important;
  border-radius:20px; background:linear-gradient(170deg, rgba(255,255,255,.07), rgba(255,255,255,.02)); border:1px solid var(--filet);
  -webkit-backdrop-filter:blur(14px); backdrop-filter:blur(14px); transition:transform .35s cubic-bezier(.2,.7,.2,1), border-color .35s, box-shadow .35s;
  animation:monte .9s cubic-bezier(.2,.7,.2,1) both}
.piliers li:nth-child(1){animation-delay:.12s} .piliers li:nth-child(2){animation-delay:.22s} .piliers li:nth-child(3){animation-delay:.32s}
.piliers li:hover{transform:translateY(-4px); border-color:rgba(52,211,166,.55); box-shadow:0 22px 50px -24px rgba(52,211,166,.55)}
.piliers .ico{display:grid; place-items:center; width:42px; height:42px; border-radius:13px; margin-bottom:6px; color:var(--emeraude);
  background:linear-gradient(135deg, rgba(52,211,166,.22), rgba(56,189,248,.14)); box-shadow:inset 0 0 0 1px rgba(52,211,166,.35)}
.piliers .ico svg{width:22px; height:22px}
.piliers li:nth-child(2) .ico{color:var(--cyan); box-shadow:inset 0 0 0 1px rgba(56,189,248,.38)}
.piliers li:nth-child(3) .ico{color:var(--or); background:linear-gradient(135deg, rgba(244,203,127,.22), rgba(244,203,127,.08)); box-shadow:inset 0 0 0 1px rgba(244,203,127,.4)}
.piliers strong{font-family:var(--sans); font-weight:600; font-size:17px; color:#fff}
.piliers span{font-size:13px; line-height:1.7; color:var(--doux)}
@media (max-width:720px){ .piliers{grid-template-columns:1fr} .hero-card{border-radius:22px} }
@media (prefers-reduced-motion:reduce){ body::before, .khatem, .titre .calligraphie, .palais, .piliers li{animation:none} }

/* ---------- Onglets : capsule de verre ---------- */
.tab-wrapper{border-bottom:0 !important; height:auto !important; padding-bottom:0 !important}
.tab-container{background:var(--verre) !important; border:1px solid var(--filet); border-radius:999px; padding:5px !important; gap:4px;
  height:auto !important; -webkit-backdrop-filter:blur(14px); backdrop-filter:blur(14px)}
.tab-container::after{display:none !important}
button[role=tab]{font-family:var(--sans) !important; font-weight:500 !important; font-size:15px !important; color:var(--doux) !important;
  background:transparent !important; border:0 !important; border-radius:999px !important; padding:10px 20px !important; transition:all .25s ease}
button[role=tab]:hover{color:#fff !important; background:rgba(255,255,255,.06) !important}
button[role=tab].selected{color:#fff !important; font-weight:600 !important;
  background:linear-gradient(135deg, rgba(52,211,166,.28), rgba(56,189,248,.22)) !important;
  box-shadow:inset 0 0 0 1px rgba(52,211,166,.5), 0 8px 26px -10px rgba(52,211,166,.65) !important}
button[role=tab].selected::after{display:none !important}
.tabitem{background:transparent !important; border:0 !important; padding-top:18px !important}

/* ---------- Blocs, champs, boutons ---------- */
.block{border-radius:16px !important; box-shadow:none !important}
.form{border-radius:16px !important; box-shadow:none !important; border:1px solid var(--filet) !important; background:var(--verre) !important;
  -webkit-backdrop-filter:blur(14px); backdrop-filter:blur(14px); overflow:hidden}
label > span, .block-title, .block-label{font-family:var(--sans) !important; font-weight:500 !important; color:var(--doux) !important}
textarea, input[type=text], input[type=number], select{font-family:var(--sans) !important; font-size:15px !important; border-radius:12px !important; color:var(--texte) !important}
textarea{line-height:1.8 !important}
textarea::placeholder, input::placeholder{color:rgba(152,164,190,.7) !important}
button.primary, button.lg.primary{background:var(--grad) !important; color:#04141A !important; border:0 !important; font-family:var(--sans) !important;
  font-weight:600 !important; font-size:15.5px !important; letter-spacing:.01em; border-radius:14px !important;
  box-shadow:0 12px 30px -12px rgba(52,211,166,.8), inset 0 1px 0 rgba(255,255,255,.35) !important; transition:transform .2s ease, filter .2s ease, box-shadow .2s ease}
button.primary:hover{transform:translateY(-2px); filter:brightness(1.1); box-shadow:0 18px 38px -12px rgba(56,189,248,.85), inset 0 1px 0 rgba(255,255,255,.4) !important}
button.primary:active{transform:translateY(0) scale(.98)}
button.secondary{background:rgba(255,255,255,.06) !important; color:var(--texte) !important; border:1px solid var(--filet-fort) !important;
  font-family:var(--sans) !important; font-weight:500 !important; font-size:14.5px !important; border-radius:14px !important;
  -webkit-backdrop-filter:blur(10px); backdrop-filter:blur(10px); transition:all .2s ease}
button.secondary:hover{background:rgba(255,255,255,.13) !important; border-color:rgba(52,211,166,.55) !important; transform:translateY(-1px)}
input[type=range]{accent-color:var(--emeraude); --neutral-200:rgba(255,255,255,.16); --neutral-600:rgba(255,255,255,.16); --neutral-700:rgba(255,255,255,.16); border-radius:99px}
.form > .block, .form > div{border-radius:0 !important; background:transparent !important; box-shadow:none !important}
input[type=radio], input[type=checkbox]{accent-color:var(--emeraude)}
.gr-examples, .examples{font-family:var(--sans)}
.examples button, .examples td, .gallery-item, .table-wrap .tr-body{font-family:var(--serif) !important; font-size:15px !important; border-radius:999px !important;
  background:rgba(255,255,255,.05) !important; border:1px solid var(--filet) !important; color:#DCE4F2 !important; transition:all .2s ease}
.examples button:hover, .gallery-item:hover{background:rgba(52,211,166,.14) !important; border-color:rgba(52,211,166,.55) !important; transform:translateY(-1px)}
ul.options{background:var(--nuit3) !important; border:1px solid var(--filet-fort) !important; border-radius:14px !important;
  box-shadow:0 24px 60px -20px rgba(0,0,0,.9) !important; overflow:hidden}
ul.options li{color:var(--texte) !important}
ul.options li:hover, ul.options li.selected{background:rgba(52,211,166,.16) !important}
table{font-family:var(--sans)}
thead th{background:rgba(255,255,255,.07) !important; color:#fff !important; font-family:var(--sans); font-weight:600; font-size:14px}
tbody td{color:#DCE4F2}
h3, .prose h3{font-family:var(--sans) !important; font-size:20px !important; color:#fff !important; font-weight:600 !important; letter-spacing:.01em}
.prose, .prose p, .prose li{color:#C9D3E8}
.prose strong{color:#fff}

/* ---------- Conversation : fenêtre de verre ---------- */
#chatbot{background:linear-gradient(180deg, rgba(255,255,255,.05), rgba(255,255,255,.02)) !important; border:1px solid var(--filet) !important;
  border-radius:22px !important; box-shadow:0 30px 70px -40px rgba(0,0,0,.9), inset 0 1px 0 rgba(255,255,255,.08) !important;
  -webkit-backdrop-filter:blur(16px); backdrop-filter:blur(16px)}
#chatbot .wrapper{padding:10px}
#chatbot .message, .folio, .folio *, .apropos *{unicode-bidi:plaintext; text-align:start}
#chatbot .message{font-family:var(--serif) !important; font-size:19.5px !important; line-height:2.05 !important}
#chatbot .message *{font-family:var(--serif) !important}
#chatbot .user-row .user.message{background:linear-gradient(135deg, rgba(52,211,166,.30), rgba(56,189,248,.24)) !important; color:#F2FFFB !important;
  border:1px solid rgba(52,211,166,.45) !important; border-radius:20px 20px 6px 20px !important; box-shadow:0 12px 30px -16px rgba(52,211,166,.7)}
#chatbot .bot-row .bot.message{background:rgba(255,255,255,.05) !important; color:#EAF0FA !important; border:1px solid var(--filet) !important;
  border-inline-start:3px solid var(--emeraude) !important; border-radius:6px 20px 20px 20px !important; padding-left:16px !important}
#chatbot .message .message{background:transparent !important; border:0 !important; box-shadow:none !important; border-radius:0 !important}
#chatbot .message .prose, #chatbot .message p, #chatbot .message span, #chatbot .message li{color:inherit !important}
#chatbot .placeholder-content, #chatbot .placeholder{font-family:var(--sans) !important; color:var(--doux)}
#chatbot .placeholder h3, #chatbot .placeholder strong{font-size:26px; font-weight:600;
  background:linear-gradient(100deg,#fff,#B9FBE7 50%,#F4CB7F); -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent}
#chatbot button{color:var(--doux)}

/* ---------- Sources : cartes de verre numérotées ---------- */
.folio{position:relative; display:grid; grid-template-columns:42px 1fr; gap:14px; padding:16px 18px; margin:12px 0; border-radius:18px;
  background:linear-gradient(170deg, rgba(255,255,255,.07), rgba(255,255,255,.025)); border:1px solid var(--filet); overflow:hidden;
  -webkit-backdrop-filter:blur(12px); backdrop-filter:blur(12px); transition:transform .3s cubic-bezier(.2,.7,.2,1), border-color .3s, box-shadow .3s;
  animation:monte .6s cubic-bezier(.2,.7,.2,1) both}
.folio::before{content:''; position:absolute; inset:0 auto 0 0; width:3px; background:linear-gradient(180deg, var(--emeraude), var(--cyan))}
.folio:hover{transform:translateY(-3px); border-color:rgba(52,211,166,.5); box-shadow:0 24px 50px -26px rgba(52,211,166,.55)}
.sceau{width:36px; height:36px; border-radius:12px; background:var(--grad); color:#04141A; display:grid; place-items:center;
  font-family:var(--sans); font-weight:700; font-size:16px; margin-top:2px; box-shadow:0 10px 24px -10px rgba(52,211,166,.9)}
.folio-titre{font-family:var(--sans); font-weight:600; font-size:16.5px; color:#fff; line-height:1.55}
.folio-ref{font-size:12.5px; color:var(--doux); margin:1px 0 8px}
.folio-meta{display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px; font-size:12px; color:var(--doux); margin-bottom:10px}
.folio-meta > span{padding:3px 10px; border-radius:999px; background:rgba(255,255,255,.06); border:1px solid var(--filet)}
.folio-meta b{color:#fff; font-weight:600}
.mesure{display:inline-flex; align-items:center; gap:7px}
.mesure i{display:block; width:70px; height:5px; border-radius:99px; background:rgba(255,255,255,.12); position:relative; overflow:hidden}
.mesure i::after{content:''; position:absolute; inset:0 auto 0 0; width:var(--v); border-radius:99px; background:linear-gradient(90deg, var(--emeraude), var(--or))}
.extrait{margin:0 0 8px; font-family:var(--serif); font-size:16.5px; line-height:2; color:#DCE4F2}
.ev{background:linear-gradient(transparent 10%, rgba(244,203,127,.20) 10%); color:#FFEBC2; padding:0 4px; border-radius:4px;
  box-decoration-break:clone; -webkit-box-decoration-break:clone; border-bottom:1px solid rgba(244,203,127,.55)}
.folio details summary{cursor:pointer; font-size:12.5px; color:var(--emeraude); font-weight:500}
.folio details summary:hover{color:#7CF0CC}
.folio details > div{margin-top:8px; line-height:2; font-family:var(--serif); font-size:16.5px; color:#C9D3E8}
.vide{color:var(--doux); font-family:var(--sans); font-size:14.5px; padding:14px 16px; border:1px dashed var(--filet-fort); border-radius:16px; background:var(--verre)}

/* ---------- Indicateur d'ancrage ---------- */
.badge{display:inline-flex; align-items:center; gap:8px; padding:6px 14px; font-weight:500; font-size:13px; border:1px solid currentColor;
  border-radius:999px; background:rgba(255,255,255,.04); margin-top:8px}
.badge::before{content:''; width:8px; height:8px; border-radius:50%; background:currentColor; box-shadow:0 0 12px currentColor}
.b-high{color:#34D3A6; background:rgba(52,211,166,.10)} .b-mid{color:#F4CB7F; background:rgba(244,203,127,.10)}
.b-low{color:#FB7185; background:rgba(251,113,133,.10)} .b-none{color:#98A4BE; background:rgba(152,164,190,.10)}
.alerte summary{cursor:pointer; font-size:13px; color:var(--or); margin-top:10px; font-weight:500}
.alerte ul{margin:8px 0 0; padding-inline-start:20px; font-family:var(--serif); font-size:16px; line-height:1.9; color:#C9D3E8}

/* ---------- À propos ---------- */
.apropos{max-width:860px; margin:0 auto; font-size:15px; line-height:1.85; color:#C9D3E8}
.apropos h3{margin:26px 0 12px !important}
.etapes{list-style:none; margin:0; padding:0; counter-reset:e; border-inline-start:2px solid rgba(52,211,166,.35)}
.etapes li{counter-increment:e; padding:4px 0 16px 24px; position:relative}
.etapes li::before{content:counter(e); position:absolute; inset-inline-start:-16px; top:2px; width:30px; height:30px; border-radius:10px;
  background:var(--nuit2); border:1px solid rgba(52,211,166,.7); display:grid; place-items:center; font-family:var(--sans); font-weight:600; color:var(--emeraude);
  box-shadow:0 0 0 4px rgba(52,211,166,.08), 0 8px 22px -8px rgba(52,211,166,.7)}
.etapes b{font-family:var(--sans); font-weight:600; font-size:16.5px; color:#fff}
.fiche{display:grid; grid-template-columns:max-content 1fr; gap:8px 24px; margin:0; padding:18px 22px; border-radius:18px;
  background:linear-gradient(170deg, rgba(255,255,255,.07), rgba(255,255,255,.025)); border:1px solid var(--filet)}
.fiche dt{color:var(--doux)} .fiche dd{margin:0; font-weight:500; color:#fff}
.avert{margin-top:20px; padding:14px 18px; border-radius:14px; background:rgba(244,203,127,.07); border:1px solid rgba(244,203,127,.25);
  border-inline-start:3px solid var(--or); color:#E7D9B8}

/* ---------- Pied de page ---------- */
.pied{margin:34px 0 0; text-align:center}
.frise{height:1px; background:linear-gradient(90deg, transparent, rgba(52,211,166,.7), rgba(244,203,127,.7), transparent); position:relative}
.frise::after{content:''; position:absolute; left:50%; top:-3px; width:7px; height:7px; transform:translateX(-50%) rotate(45deg);
  background:var(--or); box-shadow:0 0 16px var(--or)}
.pied p{font-size:12.5px; color:var(--doux); margin:16px 0 20px}
footer:not(.pied){opacity:.5}
footer:not(.pied) *{color:var(--doux) !important}
"""

EXAMPLES = [
    "ما هو أجل التعرض على مطلب التحفيظ؟",
    "ما هي شروط الأخذ بالشفعة؟",
    "كيف يتم تقسيم التركة بين الورثة؟",
    "Quelles sont les conditions de la garde de l'enfant après le divorce ?",
]


def _sources_html(pipe: RAGPipeline, question: str, hits) -> str:
    if not hits:
        return "<p class='vide'>Aucune source pour le moment.</p>"
    cards = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        ev = " … ".join(html.escape(s) for s in pipe.evidence(question, h, 2))
        page = "" if c.page == 1 else f" — p.{c.page}"
        pct = max(0.0, min(1.0, h.score)) * 100
        cards.append(
            f"<article class='folio'><div class='sceau'>{i}</div><div>"
            f"<div class='folio-titre'>{html.escape(c.source)}{page}</div>"
            f"<div class='folio-ref'>{html.escape(c.ref)}</div>"
            f"<div class='folio-meta'><span>{html.escape(c.corpus)}</span>"
            f"<span class='mesure'>Pertinence <i style='--v:{pct:.0f}%'></i><b>{h.score:.2f}</b></span>"
            f"<span>Sens {h.dense:.2f}</span><span>Mots exacts {h.tfidf:.2f}</span></div>"
            f"<p class='extrait'><span class='ev'>{ev}</span></p>"
            f"<details><summary>Lire le passage complet</summary><div>{html.escape(c.text)}</div></details>"
            f"</div></article>")
    return "".join(cards)


def _badge(info: dict) -> str:
    if info.get("refused"):
        return "<span class='badge b-none'>Les documents ne contiennent pas assez d’information pour répondre</span>"
    g = info.get("grounding")
    if g is None:
        return ""
    cls, lab = ("b-high", "élevé") if g >= 0.75 else ("b-mid", "moyen") if g >= 0.5 else ("b-low", "faible")
    out = f"<span class='badge {cls}'>Appui sur les sources : {lab} ({g:.0%})</span>"
    if info.get("weak"):
        items = "".join(f"<li>{html.escape(s)}</li>" for s in info["weak"][:4])
        out += (f"<details class='alerte' open><summary>Phrases peu appuyées par les sources : à vérifier</summary>"
                f"<ul>{items}</ul></details>")
    return out


def build_app(pipe: RAGPipeline) -> gr.Blocks:
    cfg = pipe.cfg

    def corpus_choices():
        return ["Tous"] + list(cfg.corpora.keys())

    # ------------------------------------------------------------------ chat
    def chat_fn(message, history, corpus, mode, top_k, conf):
        message = (message or "").strip()
        history = list(history or [])
        if not message:
            yield history, gr.update(), gr.update(), ""
            return
        prior = [m for m in history if isinstance(m, dict)]
        history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": "…"}]
        yield history, "", gr.update(), ""
        try:
            for text, info in pipe.answer_stream(message, corpus=corpus, mode=mode, top_k=int(top_k),
                                                 history=prior, min_conf=conf):
                history[-1] = {"role": "assistant", "content": re.sub(r"\n{3,}", "\n\n", text)}
                if info is None:
                    yield history, "", gr.update(), gr.update()
                else:
                    yield history, "", _sources_html(pipe, message, info["hits"]), _badge(info)
        except Exception as e:  # noqa: BLE001
            history[-1] = {"role": "assistant", "content": f"Une erreur est survenue : {e}"}
            yield history, "", gr.update(), ""

    # ------------------------------------------------------------------ recherche
    def search_fn(query, corpus, k):
        if not (query or "").strip():
            return pd.DataFrame(), ""
        k = int(k)
        res = {m: pipe.retrieve(query, corpus=corpus, mode=m, top_k=k) for m in MODES}
        rows = []
        for r in range(k):
            row = {"Rang": r + 1}
            for m in MODES:
                row[{"dense": "Dense (BGE-M3)", "tfidf": "TF-IDF", "hybrid": "Hybride"}[m]] = (
                    f"{res[m][r].chunk.source} p.{res[m][r].chunk.page}  ({res[m][r].score:.2f})"
                    if r < len(res[m]) else "")
            rows.append(row)
        return pd.DataFrame(rows), _sources_html(pipe, query, res["hybrid"])

    # ------------------------------------------------------------------ corpus
    def stats_df():
        s = pipe.stats()["corpora"]
        return pd.DataFrame([{"Corpus": k, **v} for k, v in s.items()]) if s else pd.DataFrame(
            columns=["Corpus", "documents", "chunks", "caracteres"])

    def docs_df():
        return pd.DataFrame([{"Corpus": d.corpus, "Fichier": d.source, "Pages": len(d.pages)} for d in pipe.docs])

    def upload_fn(files, corpus):
        if not files:
            return "Aucun fichier sélectionné.", stats_df(), docs_df()
        if corpus == "Tous":
            return "Choisissez un corpus précis.", stats_df(), docs_df()
        st = pipe.add_files(corpus, [f if isinstance(f, str) else f.name for f in files])
        return f"Index mis à jour : {st['total_docs']} documents, {st['total_chunks']} chunks ({st['seconds']} s).", stats_df(), docs_df()

    def reindex_fn():
        st = pipe.build_index()
        return f"Ré-indexation terminée : {st['total_docs']} documents, {st['total_chunks']} chunks ({st['seconds']} s).", stats_df(), docs_df()

    # ------------------------------------------------------------------ évaluation
    def gen_eval_fn(n, corpus):
        items = generate_eval_set(pipe, int(n), corpus=corpus)
        save_eval_set(items, "eval_set.json")
        return pd.DataFrame(items), "eval_set.json", f"{len(items)} questions générées (sauvegardées dans eval_set.json)."

    def load_eval_fn(f):
        if f is None:
            return pd.DataFrame(), "Aucun fichier."
        pipe.eval_set = load_eval_set(f if isinstance(f, str) else f.name)
        return pd.DataFrame(pipe.eval_set), f"{len(pipe.eval_set)} questions chargées."

    def run_eval_fn(limit_gen, do_gen):
        if not pipe.eval_set:
            return pd.DataFrame(), "Générez ou chargez d'abord un jeu d'évaluation."
        rows = evaluate_retrieval(pipe, pipe.eval_set)
        msg = f"Évaluation de la recherche sur {len(pipe.eval_set)} questions."
        if do_gen:
            g = evaluate_generation(pipe, pipe.eval_set, limit=int(limit_gen))
            msg += f"  |  Génération ({g['n']} q.) : ancrage moyen = {g['grounding_moyen']}, taux de refus = {g['taux_refus']}"
        return pd.DataFrame(rows), msg

    # ------------------------------------------------------------------ UI
    def make_chatbot():
        invite = ("### Posez votre question\n"
                  "En arabe ou en français. La réponse s’appuie uniquement sur les décisions indexées "
                  "et chaque source est affichée à droite.")
        try:   # Gradio 4/5 : format « messages » ; Gradio 6 : c'est le seul format
            return gr.Chatbot(type="messages", height=500, elem_id="chatbot", show_copy_button=True,
                              placeholder=invite, show_label=False)
        except TypeError:
            return gr.Chatbot(height=500, elem_id="chatbot")

    with gr.Blocks(css=CSS, theme=make_theme(), head=HEAD, js=FORCE_DARK_JS,
                   title="المساعد القانوني — RAG juridique (BGE-M3 · Qwen · TF-IDF)") as demo:
        gr.HTML(HEADER_HTML)
        with gr.Tabs():
            # ---------------- Assistant
            with gr.Tab("Assistant"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chat = make_chatbot()
                        badge = gr.HTML()
                        with gr.Row():
                            box = gr.Textbox(placeholder="اطرح سؤالك القانوني هنا… / Posez votre question…",
                                             show_label=False, scale=6, lines=2, rtl=True)
                            send = gr.Button("Envoyer", variant="primary", scale=1)
                        gr.Examples(EXAMPLES, inputs=box, label="Questions d’exemple")
                        clear = gr.Button("Nouvelle conversation", size="sm")
                    with gr.Column(scale=2):
                        corpus = gr.Dropdown(corpus_choices(), value="Tous", label="Corpus consulté")
                        mode = gr.Radio([("Hybride : sens + mots exacts", "hybrid"), ("Sens seul (BGE-M3)", "dense"),
                                         ("Mots exacts seuls (TF-IDF)", "tfidf")], value=cfg.mode, label="Manière de chercher")
                        topk = gr.Slider(1, 10, value=cfg.top_k, step=1, label="Nombre de passages lus par Qwen")
                        conf = gr.Slider(0.0, 2.0, value=1.0, step=0.1,
                                         label="Prudence du filtre (1 = normal, 0 = désactivé)")
                        gr.Markdown("### Sources utilisées")
                        sources = gr.HTML("<p class='vide'>Les passages qui fondent la réponse apparaîtront ici.</p>")
                outs = [chat, box, sources, badge]
                ins = [box, chat, corpus, mode, topk, conf]
                box.submit(chat_fn, ins, outs)
                send.click(chat_fn, ins, outs)
                clear.click(lambda: ([], "", "", ""), None, [chat, box, sources, badge])

            # ---------------- Recherche
            with gr.Tab("Explorateur de recherche"):
                gr.Markdown("Compare, pour une même requête, la recherche par **sens** (dense), par **mots exacts** (TF-IDF) "
                            "et la méthode **hybride**. Aucune réponse n’est rédigée ici.")
                with gr.Row():
                    q = gr.Textbox(label="Requête", rtl=True, scale=4)
                    c2 = gr.Dropdown(corpus_choices(), value="Tous", label="Corpus", scale=2, min_width=160)
                    k2 = gr.Slider(1, 10, value=5, step=1, label="Résultats", scale=2, min_width=200)
                    go = gr.Button("Rechercher", variant="primary", scale=1, min_width=120)
                cmp_df = gr.Dataframe(label="Classement selon chaque méthode", interactive=False, wrap=True)
                det = gr.HTML()
                go.click(search_fn, [q, c2, k2], [cmp_df, det])
                q.submit(search_fn, [q, c2, k2], [cmp_df, det])

            # ---------------- Corpus
            with gr.Tab("Corpus"):
                st = gr.Dataframe(stats_df(), label="Contenu de l’index", interactive=False)
                dd = gr.Dataframe(docs_df(), label="Documents indexés", interactive=False)
                with gr.Row():
                    up = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".docx", ".md"], label="Ajouter des documents")
                    with gr.Column():
                        c3 = gr.Dropdown(corpus_choices()[1:] or ["Tous"], label="Ajouter au corpus",
                                         value=(corpus_choices()[1:] or ["Tous"])[0], allow_custom_value=True)
                        add = gr.Button("Ajouter et ré-indexer", variant="primary")
                        re_b = gr.Button("Ré-indexer tout")
                        msg = gr.Markdown()
                add.click(upload_fn, [up, c3], [msg, st, dd])
                re_b.click(reindex_fn, None, [msg, st, dd])

            # ---------------- Évaluation
            with gr.Tab("Évaluation"):
                gr.Markdown("**1.** Générer (ou charger) un jeu de questions. **2.** Lancer l’évaluation : "
                            "*sens* contre *mots exacts* contre *hybride* (Hit@k, MRR), plus l’appui des réponses sur les sources.")
                with gr.Row():
                    n_q = gr.Slider(5, 60, value=20, step=5, label="Nombre de questions à générer")
                    c4 = gr.Dropdown(corpus_choices(), value="Tous", label="Corpus")
                    gen_b = gr.Button("Générer avec Qwen")
                    up_ev = gr.File(label="ou charger un fichier JSON", file_types=[".json"])
                ev_df = gr.Dataframe(label="Jeu d’évaluation", interactive=False, wrap=True)
                ev_file = gr.Textbox(visible=False)
                ev_msg = gr.Markdown()
                gen_b.click(gen_eval_fn, [n_q, c4], [ev_df, ev_file, ev_msg])
                up_ev.change(load_eval_fn, up_ev, [ev_df, ev_msg])
                with gr.Row():
                    do_gen = gr.Checkbox(label="Évaluer aussi la rédaction (lent)", value=False)
                    lim = gr.Slider(3, 30, value=8, step=1, label="Nombre de réponses évaluées")
                    run = gr.Button("Lancer l’évaluation", variant="primary")
                res_df = gr.Dataframe(label="Résultats", interactive=False)
                res_msg = gr.Markdown()
                run.click(run_eval_fn, [lim, do_gen], [res_df, res_msg])

            # ---------------- À propos
            with gr.Tab("Comment ça marche"):
                gr.HTML(f"""
<div class="apropos">
  <h3>Le trajet d’une question</h3>
  <ol class="etapes">
    <li><b>Lecture.</b> Les décisions (PDF, Word ou texte) sont lues et nettoyées : accents, variantes de lettres et texte arabe inversé sont corrigés.</li>
    <li><b>Découpage.</b> Chaque décision est coupée en passages d’environ {cfg.chunk_size} caractères, avec un recouvrement de {cfg.chunk_overlap} pour ne pas perdre le fil d’une phrase.</li>
    <li><b>Double recherche.</b> BGE-M3 cherche par le sens ; TF-IDF cherche par les mots exacts. Les deux classements sont fusionnés (poids du sens : {cfg.alpha}).</li>
    <li><b>Garde-fou.</b> Si aucun passage n’est assez proche de la question, le système répond qu’il ne sait pas plutôt que d’inventer.</li>
    <li><b>Rédaction.</b> Qwen écrit la réponse uniquement à partir des passages retenus et cite chaque source entre crochets.</li>
    <li><b>Contrôle.</b> TF-IDF mesure la part de la réponse qui se retrouve dans les sources et signale les phrases fragiles.</li>
  </ol>
  <h3>Configuration active</h3>
  <dl class="fiche">
    <dt>Embeddings</dt><dd>{html.escape(str(cfg.embed_model))} ({html.escape(str(cfg.embed_backend))})</dd>
    <dt>Modèle de langue</dt><dd>{html.escape(str(cfg.llm_model))} ({html.escape(str(cfg.llm_backend))}, 4 bits : {cfg.load_4bit})</dd>
    <dt>Découpage</dt><dd>{cfg.chunk_size} caractères, recouvrement {cfg.chunk_overlap}</dd>
    <dt>Fusion</dt><dd>{html.escape(str(cfg.fusion))}, poids du sens α = {cfg.alpha}</dd>
  </dl>
  <p class="avert">Outil pédagogique : les réponses ne constituent pas un avis juridique.</p>
</div>""")
        gr.HTML(FOOTER_HTML)
    return demo


def launch(pipe: RAGPipeline, share: bool = True, port: int = 7860):
    demo = build_app(pipe)
    demo.queue().launch(share=share, server_name="0.0.0.0", server_port=port, inline=False)
    return demo
