"""Look of the demo: dark navy, warm aurora, glass cards. Used by demo/app.py only."""
import base64
from pathlib import Path

_LOGO = base64.b64encode((Path(__file__).parent / "logo.png").read_bytes()).decode()

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Geist+Mono:wght@400;500&display=swap" rel="stylesheet">
<script>addEventListener("load", () => document.body.classList.add("dark"));</script>
"""

_GRAIN = "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>"

CSS = """
:root { --bg:#061222; --w:#ffffff; --mute:#9c9c9d; --line:rgba(120,180,230,.14); --glass:rgba(12,32,56,.55);
        --crim:#ff2f3a; --coral:#ff6b4a; --amber:#ffb347; --logo:#FAA41E; }
html, body { background:var(--bg) !important; }
body, .gradio-container { color:var(--w) !important; font-family:Inter, system-ui, sans-serif !important; }
.gradio-container, .main, .wrap, .contain, gradio-app { background:transparent !important; }
.gradio-container { width:100% !important; max-width:1120px !important; margin:0 auto !important; padding-top:18px !important; position:relative; z-index:1; }
footer { display:none !important; }
.block, .form, .gr-group { border:0 !important; box-shadow:none !important; background:transparent !important; }
.prose, .prose * { color:inherit; }

/* aurora */
.aurora { position:fixed; inset:0; z-index:0; pointer-events:none; overflow:hidden; background:var(--bg); }
.blade { position:absolute; width:70vw; height:22vh; border-radius:50%; filter:blur(70px); mix-blend-mode:screen; opacity:.55;
         background:linear-gradient(90deg, transparent, var(--crim) 30%, var(--coral) 55%, var(--amber) 80%, transparent); }
.b1 { top:-6vh; left:-12vw; transform:rotate(-18deg); animation:d1 17s ease-in-out infinite alternate; }
.b2 { top:18vh; right:-20vw; transform:rotate(-24deg); opacity:.4; animation:d2 21s ease-in-out infinite alternate; }
.b3 { bottom:-8vh; left:10vw; transform:rotate(-12deg); opacity:.3; height:16vh; animation:d3 15s ease-in-out infinite alternate; }
@keyframes d1 { 0%{transform:translate(0,0) rotate(-18deg) scale(1.05); opacity:.6} 100%{transform:translate(8vw,6vh) rotate(-14deg) scale(.95); opacity:.38} }
@keyframes d2 { 0%{transform:translate(0,0) rotate(-24deg) scale(1.05); opacity:.45} 100%{transform:translate(-10vw,4vh) rotate(-19deg) scale(.9); opacity:.25} }
@keyframes d3 { 0%{transform:translate(0,0) rotate(-12deg); opacity:.32} 100%{transform:translate(6vw,-5vh) rotate(-16deg); opacity:.18} }
.blue { position:absolute; width:60vw; height:60vh; left:20vw; top:30vh; border-radius:50%; filter:blur(90px); background:radial-gradient(circle, rgba(20,120,180,.35), transparent 70%); }
.grain { position:absolute; inset:0; opacity:.09; mix-blend-mode:overlay; background-image:url("GRAIN"); }
.vig { position:absolute; inset:0; background:radial-gradient(ellipse at 50% 35%, transparent 30%, rgba(6,18,34,.88) 100%); }

/* nav */
.nav { display:flex; align-items:center; gap:24px; margin:0 auto; width:fit-content; max-width:100%; padding:8px 8px 8px 20px;
       border-radius:999px; background:var(--glass); backdrop-filter:blur(14px); border:1px solid var(--line);
       box-shadow:inset 0 1px 0 rgba(255,255,255,.06); }
.nav img { height:24px; display:block; }

/* hero */
@keyframes up { from{opacity:0;transform:translateY(22px)} to{opacity:1;transform:none} }
.hero { text-align:center; padding:56px 0 36px; animation:up .8s cubic-bezier(.22,1,.36,1) both; }
.chip-eyebrow { display:inline-block; font:500 12px 'Geist Mono', monospace; color:var(--mute); border:1px solid var(--line); background:rgba(255,255,255,.03); padding:5px 12px; border-radius:999px; }
.hero .h1 { margin:18px 0 0; font-size:64px !important; font-weight:600 !important; line-height:1.1 !important; letter-spacing:-.03em; color:var(--w) !important; }
.hero .grad { display:inline-block; background-image:linear-gradient(90deg, #ffb347, #ff6b4a, #ff2f3a) !important; -webkit-background-clip:text !important; background-clip:text !important; -webkit-text-fill-color:transparent !important; color:transparent !important; padding-bottom:.08em; }

/* keycap */
.key, .key button { background:#e6e6e6 !important; color:#2f3031 !important; border:0 !important; border-radius:8px !important; font:500 14px Inter, sans-serif !important; min-height:42px;
  box-shadow:0 0 0 2px #000, 0 0 14px rgba(255,255,255,.19), inset 0 1px 0 #fff, inset 0 -2px 0 rgba(0,0,0,.18) !important; transition:transform .15s ease; }
.key:hover { transform:translateY(-1px); }
.key:active { transform:translateY(1px); }

/* alarm */
.alarm { background:rgba(255,47,58,.07) !important; border:1px solid rgba(255,107,74,.25) !important; border-radius:14px !important; padding:8px 8px 8px 18px !important; align-items:center !important; margin-bottom:14px; }
@keyframes pulse { 0%,100%{opacity:1; box-shadow:0 0 0 0 rgba(255,47,58,.6)} 50%{opacity:.6; box-shadow:0 0 0 6px rgba(255,47,58,0)} }
.alarm .txt { display:flex; align-items:center; gap:12px; font-size:15px; color:var(--w); }
.alarm .dot { flex:none; width:8px; height:8px; border-radius:50%; background:var(--crim); animation:pulse 1.6s ease-in-out infinite; }
.alarm .t { color:var(--mute); font:400 12px 'Geist Mono', monospace; }

/* command bar */
.cmd { background:var(--glass) !important; backdrop-filter:blur(16px); border:1px solid var(--line) !important; border-radius:14px !important;
       box-shadow:0 30px 80px -20px rgba(255,75,58,.18) !important; padding:8px 8px 8px 12px !important; align-items:center !important; }
.cmd textarea, .cmd input { font:400 17px Inter, sans-serif !important; border:0 !important; box-shadow:none !important; background:transparent !important; color:var(--w) !important; caret-color:var(--coral); }
.cmd .wrap, .cmd .secondary-wrap { border:0 !important; background:rgba(255,255,255,.05) !important; border-radius:8px !important; color:var(--w) !important; }
.cmd input::placeholder, .cmd textarea::placeholder { color:var(--mute) !important; }
.tries { gap:8px !important; margin:4px 0 8px !important; justify-content:center; }
.chip { background:transparent !important; color:var(--mute) !important; border:1px solid var(--line) !important; border-radius:999px !important; font:400 12px 'Geist Mono', monospace !important; white-space:nowrap; min-width:max-content !important; }
.chip:hover { color:var(--w) !important; border-color:rgba(255,107,74,.45) !important; }

/* progress */
.status { height:2px; border-radius:2px; background:var(--line); overflow:hidden; margin-bottom:10px; }
.status i { display:block; height:100%; background:linear-gradient(90deg, var(--amber), var(--crim)); transition:width .4s ease; }
.step { font:400 13px 'Geist Mono', monospace; color:var(--mute); }

/* answer */
.ans { animation:up .8s cubic-bezier(.22,1,.36,1) both; background:var(--glass); backdrop-filter:blur(16px); border:1px solid var(--line); border-radius:16px; padding:28px; }
.ans h2 { margin:10px 0 22px; font-size:28px !important; font-weight:600 !important; line-height:1.25; letter-spacing:-.02em; color:var(--w) !important; }
.skel { height:12px; border-radius:6px; background:rgba(255,255,255,.05); margin:14px 0; }
.trace { margin-top:16px !important; border:1px solid var(--line) !important; border-radius:14px !important; background:var(--glass) !important; }
.trace button, .trace span { color:var(--mute) !important; }
.trace .lines { font:400 12.5px/1.9 'Geist Mono', monospace; color:var(--mute); }

.pagewrap { animation:up .8s .12s cubic-bezier(.22,1,.36,1) both; }
.cap { margin-top:12px; font:400 12px 'Geist Mono', monospace; color:var(--mute); text-align:center; }

/* top bar: logo left of the tabs */
.nav { margin-bottom:0; padding:8px 20px; }
.nav .count { color:var(--mute); font:400 12px 'Geist Mono', monospace; }
.nav .count * { font:inherit; color:inherit; margin:0; }
.tabs > .tab-wrapper, .tab-container { justify-content:center; border:0 !important; background:transparent !important; }
.tab-container::after { display:none !important; }
.tab-container button { color:var(--mute) !important; background:transparent !important; border:0 !important; font:500 14px Inter, sans-serif !important; }
.tab-container button::after { background:var(--coral) !important; }
.tab-container button.selected, .tab-container button:hover { color:var(--w) !important; }
.hero { padding:36px 0 28px; }
.statusline, .statusline * { text-align:center; color:var(--mute) !important; font:400 12px 'Geist Mono', monospace !important; }

/* fields outside the command bar */
.glass { background:var(--glass) !important; backdrop-filter:blur(16px); border:1px solid var(--line) !important; border-radius:14px !important; padding:14px !important; }
.alarm .txt { white-space:nowrap; padding-left:8px; }
.alarm input, .cmd input { font:400 14px Inter, sans-serif !important; }
.opt { margin:0 auto !important; width:fit-content !important; }
.opt input:checked { background-color:var(--coral) !important; border-color:var(--coral) !important; }
.shots .caption-label { background:#0b1c33 !important; color:#fff !important; border:0 !important; font:400 12px 'Geist Mono', monospace !important; }
.alarm .wrap, .alarm .secondary-wrap { border:0 !important; background:transparent !important; }
.alarm input, .glass input, .glass textarea { color:var(--w) !important; background:transparent !important; }
.glass label span, .opt label span { color:var(--mute) !important; background:transparent !important; }
ul.options { background:#0c2038 !important; border:1px solid var(--line) !important; }
ul.options li { color:var(--w) !important; }
ul.options li:hover, ul.options li.active { background:rgba(255,107,74,.18) !important; }
.gradio-container :focus-visible { outline:2px solid var(--coral) !important; outline-offset:2px; }

/* answer is Markdown from the agent */
.ans h3 { margin:0 0 14px !important; font-size:24px !important; font-weight:600 !important; letter-spacing:-.02em; color:var(--w) !important; }
.ans h4 { margin:18px 0 8px !important; color:var(--w) !important; }
.ans, .ans p, .ans li { color:#d6d6d7 !important; line-height:1.75; }
.ans strong { color:var(--w) !important; }
.ans em { color:var(--mute) !important; font:400 12px 'Geist Mono', monospace; }
.ans blockquote { border-left:3px solid var(--amber) !important; background:rgba(255,179,71,.08); padding:8px 14px; color:var(--w) !important; }
.ans code { background:rgba(255,255,255,.08) !important; color:var(--w) !important; }
.trace textarea { font:400 12.5px/1.8 'Geist Mono', monospace !important; color:var(--mute) !important; background:transparent !important; border:0 !important; box-shadow:none !important; }
.shots, .shots .grid-wrap, .shots .preview { background:transparent !important; }
.shots img { border-radius:10px; }

/* catalog table */
.cat .table-wrap { border-color:var(--line) !important; overflow-x:auto !important; }
.glass .prose code { background:rgba(255,255,255,.08) !important; color:var(--w) !important; }
.cat table { font-size:13px !important; }
.cat th, .cat td, .cat .cell-wrap, .cat tr { background:#0b1c33 !important; color:#d6d6d7 !important; border-color:var(--line) !important; }
.cat th { color:var(--mute) !important; }

@keyframes slide { from { transform:translateX(-100%); } to { transform:translateX(320%); } }
.status i { width:30%; animation:slide 1.6s ease-in-out infinite; }
@media (max-width:700px) { .hero .h1 { font-size:38px !important; } .hero { padding:24px 0 18px; } .alarm, .cmd, .tries { flex-wrap:wrap !important; } .alarm > *, .cmd > * { flex:1 1 100% !important; max-width:100% !important; } .chip { flex:0 0 auto !important; } }
@media (prefers-reduced-motion: reduce) { .blade, .hero, .ans, .status i, .alarm .dot { animation:none !important; } }
""".replace("GRAIN", _GRAIN)

BACKGROUND = ('<div class="aurora"><div class="blade b1"></div><div class="blade b2"></div><div class="blade b3"></div>'
              '<div class="blue"></div><div class="grain"></div><div class="vig"></div></div>')


def top(n_manuals: int) -> str:
    return (f'{BACKGROUND}<nav class="nav"><img alt="DocAgent" src="data:image/png;base64,{_LOGO}">'
            f'<span class="count">{n_manuals} manual{"" if n_manuals == 1 else "s"} loaded</span></nav>')


HERO = ('<div class="hero"><span class="chip-eyebrow">reads the page, then checks itself</span>'
        '<div class="h1">Every fault, answered<br>from the <span class="grad">page.</span></div></div>')
ALARM = '<div class="txt"><span class="dot"></span><b>Simulated alert</b></div>'
IDLE = '<div class="step" style="text-align:center">ask a question, or pick an alert and press Diagnose</div>'
BUSY = ('<div class="status"><i></i></div><div class="step">searching the manuals and reading pages...</div>'
        '<div class="ans"><div class="skel" style="width:30%"></div><div class="skel" style="width:75%;height:20px"></div>'
        '<div class="skel"></div><div class="skel" style="width:85%"></div></div>')
