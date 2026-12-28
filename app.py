"""
Farm Agent — Gradio UI
HuggingFace Spaces ready

Two screens in one Blocks app: a portal-style welcome screen and a chat screen,
toggled by show/hide (no server-side routing needed).
"""

import logging
import os
import threading

import gradio as gr
from dotenv import load_dotenv

from farm_agent.agent.graph import user_texts
from farm_agent.agent.language import resolve_language

load_dotenv()
# Logging is configured here, at the entry point — library modules only create loggers.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("farm-app")

# Requests handled at the same time. Each one mostly waits on the Groq API, so
# a few in parallel keep the Space responsive; the tools lock their own models.
CONCURRENCY_LIMIT = int(os.getenv("FARM_CONCURRENCY") or 4)

# ── Load Agent ─────────────────────────────────────────────────────────────────
# Not loaded at import time: importing app.py (tests, `gradio app.py` reload mode)
# must not read secrets, download models or call the network. __main__ loads it at
# start-up; otherwise the first chat message does.

agent = None
_agent_load_failed = False
_agent_lock = threading.Lock()


def load_agent():
    """Create the agent once (thread-safe) and warm its models up in the background."""
    global agent, _agent_load_failed
    with _agent_lock:
        if agent is not None:
            return agent
        try:
            groq_api_key = os.getenv("GROQ_API_KEY", "")
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY not set. Add it to your .env or HF Space secrets.")
            from farm_agent.agent import FarmAgent
            agent = FarmAgent(groq_api_key=groq_api_key)
        except Exception:
            _agent_load_failed = True
            raise
        _agent_load_failed = False
    # Load the RAG models and the fallback LLM now, in the background, so the UI
    # starts immediately and no farmer's question has to wait for a model download.
    threading.Thread(target=agent.warm_up, name="warm-up", daemon=True).start()
    return agent


def _is_rate_limit(error: Exception) -> bool:
    try:
        import groq
    except ImportError:
        return False
    return isinstance(error, groq.RateLimitError)


# ── Chat Function ──────────────────────────────────────────────────────────────

EMPTY_COMPOSER = {"text": "", "files": []}

# The app's own lines, in the chat's language. A photo sent without text gets a
# question in the language of the farmer's earlier messages, so the reply stays
# in that language too. Romanized Hindi/Marathi chats get English.
APP_TEXT = {
    "en": {
        "photo_only": "Please analyse this image and tell me what's wrong with this plant.",
        "unavailable": "The assistant isn't available right now. Please try again later.",
        "rate_limited": "Too many requests right now — please wait a moment and try again.",
        "failed": "Something went wrong. Please try again.",
    },
    "hi": {
        "photo_only": "कृपया इस फ़ोटो को देखकर बताइए कि इस पौधे में क्या समस्या है।",
        "unavailable": "सहायक अभी उपलब्ध नहीं है। कृपया थोड़ी देर बाद फिर कोशिश करें।",
        "rate_limited": "अभी बहुत सारे सवाल आ रहे हैं — कृपया थोड़ा रुककर फिर कोशिश करें।",
        "failed": "कुछ गड़बड़ हो गई। कृपया फिर से कोशिश करें।",
    },
    "mr": {
        "photo_only": "कृपया हा फोटो पाहून या रोपाला काय झाले आहे ते सांगा.",
        "unavailable": "सहाय्यक सध्या उपलब्ध नाही. कृपया थोड्या वेळाने पुन्हा प्रयत्न करा.",
        "rate_limited": "सध्या खूप प्रश्न येत आहेत — कृपया थोडे थांबून पुन्हा प्रयत्न करा.",
        "failed": "काहीतरी चूक झाली. कृपया पुन्हा प्रयत्न करा.",
    },
}


def app_text(message: str, history: list) -> dict:
    language = resolve_language(message, user_texts(history))
    return APP_TEXT["en"] if language.latin else APP_TEXT.get(language.code, APP_TEXT["en"])


def _turn(history: list, message: str, answer: str) -> list:
    return history + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]


def chat(payload: dict, history: list):
    """Streams the reply: outputs are (chatbot, history_state, composer). While the
    answer is being written only the chatbot changes; history_state is updated once,
    with the final answer, so a half-written reply never becomes conversation history."""
    message = (payload.get("text") or "").strip()
    files = payload.get("files") or []
    image_path = files[0] if files else None

    text = app_text(message, history)
    if not message and image_path:
        message = text["photo_only"]

    if not message:
        yield history, history, EMPTY_COMPOSER
        return

    # Show the farmer's message (and clear the composer) straight away.
    yield _turn(history, message, "_…_"), gr.skip(), EMPTY_COMPOSER

    try:
        farm_agent = load_agent()
    except Exception:
        # Details go to the server log only: error text can name config, paths or keys.
        logger.exception("Could not load the agent")
        final = _turn(history, message, text["unavailable"])
        yield final, final, gr.skip()
        return

    answer = ""
    try:
        # FarmAgent.stream() already falls back to the local fine-tuned model when
        # one is configured, so reaching this except means no answer was possible.
        for answer in farm_agent.stream(message=message, image_path=image_path, history=history):
            yield _turn(history, message, answer), gr.skip(), gr.skip()
    except Exception as e:
        logger.exception("Chat request failed")
        if _is_rate_limit(e):
            answer = text["rate_limited"]
        else:
            answer = text["failed"]

    final = _turn(history, message, answer)
    yield final, final, gr.skip()


def clear_chat():
    return [], [], EMPTY_COMPOSER


def enter_chat():
    return gr.update(visible=False), gr.update(visible=True)


def go_home():
    return gr.update(visible=True), gr.update(visible=False)


# ── Content ──────────────────────────────────────────────────────────────────

FEATURES = [
    ("📚", "Knowledge base", "Cultivation, soil health, fertilizers and government schemes — grounded in real farm documents."),
    ("👁️", "Photo diagnosis", "Upload a leaf or pest photo and get an instant disease or pest identification."),
    ("🔍", "Live market info", "Current mandi prices, crop laws, and scheme updates, pulled from the web."),
    ("📊", "Yield estimator", "Expected yield and water use from your crop, soil, and irrigation details."),
]

CROPS = ["Wheat", "Rice", "Tomato", "Potato", "Cotton", "Corn", "Sugarcane", "Onion", "+more"]

def status_html() -> str:
    """Re-evaluated on every page load (demo.load below), so the pill reflects the
    agent's state now, not at import time. The is-ok / is-bad class sits inside
    the HTML so it updates together with the text."""
    if agent is not None:
        return '<span class="is-ok"><span class="status-dot"></span> Assistant online</span>'
    if not os.getenv("GROQ_API_KEY"):
        return '<span class="is-bad"><span class="status-dot"></span> Assistant offline — set GROQ_API_KEY</span>'
    if _agent_load_failed:
        return '<span class="is-bad"><span class="status-dot"></span> Assistant offline — see server log</span>'
    return '<span class="is-ok"><span class="status-dot"></span> Assistant starting…</span>'

HERO_HTML = """
<div class="hero">
  <span class="eyebrow">Farm Assistant</span>
  <h1>Smarter farming decisions,<br>one question away.</h1>
  <p class="dek">
    Ask about crops, soil, pests, government schemes or market prices —
    get grounded, well-structured answers, not guesses.
    Ask in English, हिंदी or मराठी.
  </p>
</div>
"""

def feature_card_html(icon: str, title: str, desc: str) -> str:
    return f"""
    <div class="feature-card">
      <div class="feature-icon">{icon}</div>
      <div class="feature-title">{title}</div>
      <div class="feature-desc">{desc}</div>
    </div>
    """

CROPS_HTML = "".join(f'<span class="crop-chip">{c}</span>' for c in CROPS)

FOOTER_TEXT = "Farm Assistant · LangGraph + YOLOv8 + hybrid RAG + Groq · Not a substitute for advice from your local KVK"


# ── Styling ──────────────────────────────────────────────────────────────────

THEME = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="amber",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#f5f7f2",
    background_fill_primary="#ffffff",
    background_fill_secondary="#f0f3ec",
    block_background_fill="#ffffff",
    block_border_color="#e1e7d9",
    block_border_width="1px",
    block_radius="16px",
    block_shadow="0 1px 2px rgba(20,30,20,.04), 0 6px 20px rgba(20,30,20,.05)",
    block_label_text_color="#5b6455",
    input_background_fill="#ffffff",
    input_border_color="#e1e7d9",
    input_radius="12px",
    button_primary_background_fill="#1f7a4d",
    button_primary_background_fill_hover="#186139",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_border_color="#e1e7d9",
    button_secondary_text_color="#3a453a",
    body_background_fill_dark="#10140d",
    background_fill_primary_dark="#171c13",
    background_fill_secondary_dark="#1c2217",
    block_background_fill_dark="#171c13",
    block_border_color_dark="#2a3322",
    button_secondary_background_fill_dark="#1c2217",
    button_secondary_border_color_dark="#2a3322",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&display=swap');

.gradio-container {
    max-width: 1320px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding-left: clamp(16px, 4vw, 48px) !important;
    padding-right: clamp(16px, 4vw, 48px) !important;
    box-sizing: border-box !important;
}

/* ── Top bar (brand + status grouped at the left) ──────────── */
.topbar {
    display: flex !important;
    flex-wrap: nowrap !important;
    align-items: center;
    justify-content: flex-start;
    width: 100% !important;
    gap: 14px !important;
    padding: 6px 2px 10px !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}
/* Gradio gives each block width: 100%, so the title filled the row and left the badge no space. */
.topbar .brand, .topbar .status-pill {
    flex: 0 0 auto !important; width: auto !important; min-width: max-content !important;
}
.topbar .status-pill { overflow: visible !important; }
.topbar .brand p { font-size: 18px !important; font-weight: 700; margin: 0 !important; }

.status-pill {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12px; font-weight: 600;
    padding: 5px 12px; border-radius: 999px;
    border: 1px solid #e1e7d9; background: #ffffff;
    white-space: nowrap;
}
.status-pill p { margin: 0 !important; display: flex; align-items: center; gap: 6px; }
.status-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; background: #d34a34; }
.is-ok .status-dot { background: #1f8a4c; }
.is-ok { color: #186139; }
.is-bad { color: #a1402c; }

/* ── Welcome screen ───────────────────────────────────────── */
.welcome-screen { border: none !important; background: transparent !important; box-shadow: none !important; }

.hero { text-align: center; padding: 36px 12px 8px; }
.hero .eyebrow {
    font-size: 12px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
    color: #1f8a4c;
}
.hero h1 {
    font-family: 'Fraunces', Georgia, serif;
    font-size: clamp(28px, 4.4vw, 42px);
    line-height: 1.15;
    margin: 10px 0 14px;
    color: #1c2318;
}
.hero .dek { font-size: 16px; color: #5b6455; max-width: 46ch; margin: 0 auto; }

.feature-grid {
    display: grid !important;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 14px !important;
    padding: 28px 4px 8px !important;
    border: none !important;
    background: transparent !important;
}
.feature-card {
    background: #ffffff;
    border: 1px solid #e1e7d9;
    border-radius: 16px;
    padding: 18px 16px;
    height: 100%;
    box-shadow: 0 1px 2px rgba(20,30,20,.04);
}
.feature-icon {
    width: 38px; height: 38px; border-radius: 10px;
    background: #e7f5ec; display: flex; align-items: center; justify-content: center;
    font-size: 18px; margin-bottom: 10px;
}
.feature-title { font-weight: 700; font-size: 14px; margin-bottom: 4px; color: #1c2318; }
.feature-desc { font-size: 13px; color: #5b6455; line-height: 1.5; }

.cta-row { display: flex !important; justify-content: center; padding: 8px 0 4px !important; border: none !important; background: transparent !important; }
.cta-btn { font-size: 15px !important; padding: 12px 28px !important; border-radius: 999px !important; }

.crops-line { text-align: center; padding: 18px 0 8px !important; border: none !important; background: transparent !important; }
.crop-chip {
    display: inline-block; font-size: 12px; color: #5b6455;
    background: #f0f3ec; border-radius: 999px; padding: 3px 11px; margin: 3px;
}

/* ── Chat screen: the messages scroll inside .claude-chat and the composer
   stays visible under them. --chat-height is set by FIT_CHAT_JS; the default
   fits a laptop. No vh, sticky or fixed here: HF Spaces embeds the app in an
   iframe that grows with its content, so inside it "the viewport" is the
   whole page and none of them know what is on screen. ── */
.chat-screen {
    border: none !important; background: transparent !important; box-shadow: none !important;
    max-width: 760px !important; margin: 0 auto !important;
}
.chat-topbar {
    display: flex !important; flex-wrap: nowrap !important; align-items: center; justify-content: space-between;
    padding: 0 2px !important; border: none !important; background: transparent !important; box-shadow: none !important;
}
.ghost-btn {
    background: transparent !important; border: 1px solid #e1e7d9 !important;
    box-shadow: none !important; font-size: 13px !important; padding: 6px 14px !important;
    flex: 0 0 auto !important; width: auto !important; min-width: max-content !important; white-space: nowrap;
}

.claude-chat {
    height: var(--chat-height, 340px) !important; min-height: 0 !important;
    border: none !important; background: transparent !important; box-shadow: none !important;
}
.claude-chat .message-wrap { padding: 0 2px !important; }

.composer {
    border-radius: 26px !important;
    box-shadow: 0 2px 6px rgba(20,30,20,.08), 0 10px 30px rgba(20,30,20,.1) !important;
}
.composer textarea { background: transparent !important; }

footer { display: none !important; }
.fa-footer { text-align: center; padding-top: 6px !important; border: none !important; background: transparent !important; box-shadow: none !important; }
.fa-footer p { color: #8a9282 !important; font-size: 12px !important; margin: 0 !important; }

/* ── Dark mode ────────────────────────────────────────────── */
.dark .status-pill { background: #171c13; border-color: #2a3322; }
.dark .hero h1 { color: #e9ece1; }
.dark .hero .dek { color: #9aa38f; }
.dark .feature-card { background: #171c13; border-color: #2a3322; }
.dark .feature-icon { background: #1e2b21; }
.dark .feature-title { color: #e9ece1; }
.dark .feature-desc, .dark .crop-chip { color: #9aa38f; }
.dark .crop-chip { background: #1c2217; }
.dark .fa-footer p { color: #6b7462 !important; }
.dark .ghost-btn { border-color: #2a3322 !important; }
"""

# Runs when the chat opens: gives the messages whatever height is left on screen after
# the bars and the composer, and again when the window or the composer changes size.
# On huggingface.co the app can't see the window it is in, so it asks the parent page
# (iframe-resizer's getPageInfo). Without an answer the CSS default height is used.
FIT_CHAT_JS = """
() => {
    const embedded = window.parent !== window;
    let visible = null;      // embedded: height of the parent window below the app's top edge
    const fit = () => {
        const chat = document.querySelector('.claude-chat');
        const composer = document.querySelector('.composer');
        const space = embedded ? visible : window.innerHeight;
        if (!chat || !composer || !chat.offsetHeight || space === null) return;
        const bottom = composer.getBoundingClientRect().bottom + window.scrollY;
        const others = bottom - chat.offsetHeight + 32;     // 32: the margin Gradio keeps below the page
        const height = Math.max(160, Math.floor(space - others));
        document.documentElement.style.setProperty('--chat-height', height + 'px');
        window.parentIFrame?.size?.(Math.ceil(others + height));   // shrink the frame to match
    };
    const start = (tries) => {
        const composer = document.querySelector('.composer');
        if (!composer || !composer.offsetHeight) {
            if (tries > 0) setTimeout(() => start(tries - 1), 50);
            return;
        }
        window.chatFitCleanup?.();
        const observer = new ResizeObserver(fit);
        observer.observe(composer);
        window.addEventListener('resize', fit);
        window.chatFitCleanup = () => { observer.disconnect(); window.removeEventListener('resize', fit); };
        if (embedded) {
            window.parentIFrame?.getPageInfo?.((page) => {
                visible = page.clientHeight - page.offsetTop;
                fit();
            });
        }
        fit();
    };
    start(60);
}
"""


# ── Gradio UI ──────────────────────────────────────────────────────────────────

with gr.Blocks(title="Farm Assistant") as demo:

    with gr.Row(elem_classes="topbar"):
        gr.Markdown("🌾 **Farm Assistant**", elem_classes="brand")
        status_pill = gr.Markdown(status_html(), elem_classes="status-pill", sanitize_html=False)

    # ── Screen 1: Welcome / portal ───────────────────────────────────────────
    with gr.Column(elem_classes="welcome-screen", visible=True) as welcome_screen:
        gr.Markdown(HERO_HTML, sanitize_html=False)

        with gr.Row(elem_classes="feature-grid"):
            for icon, title, desc in FEATURES:
                gr.Markdown(feature_card_html(icon, title, desc), sanitize_html=False)

        with gr.Row(elem_classes="cta-row"):
            start_btn = gr.Button("Start chatting →", variant="primary", elem_classes="cta-btn", scale=0)

        gr.Markdown(CROPS_HTML, elem_classes="crops-line", sanitize_html=False)
        gr.Markdown(FOOTER_TEXT, elem_classes="fa-footer")

    # ── Screen 2: Chat ────────────────────────────────────────────────────────
    with gr.Column(elem_classes="chat-screen", visible=False) as chat_screen:
        with gr.Row(elem_classes="chat-topbar"):
            back_btn = gr.Button("← Home", elem_classes="ghost-btn", scale=0)
            clear_btn = gr.Button("New chat", elem_classes="ghost-btn", scale=0)

        chatbot = gr.Chatbot(
            show_label=False,
            height="var(--chat-height, 340px)",     # set by FIT_CHAT_JS
            autoscroll=True,
            layout="panel",
            buttons=["copy"],
            placeholder="### 🌾 Farm Assistant\nAsk about crops, soil, pests, schemes or market prices — "
                        "in English, हिंदी or मराठी.",
            elem_classes="claude-chat",
        )

        msg_input = gr.MultimodalTextbox(
            placeholder="Message Farm Assistant… (English, हिंदी, मराठी)",
            show_label=False,
            sources=["upload"],
            file_types=["image"],
            file_count="single",
            submit_btn="↑",
            elem_classes="composer",
        )

    # ── State & wiring ───────────────────────────────────────────────────────
    history_state = gr.State([])

    start_btn.click(fn=enter_chat, outputs=[welcome_screen, chat_screen]).then(fn=None, js=FIT_CHAT_JS)
    back_btn.click(fn=go_home, outputs=[welcome_screen, chat_screen])

    demo.load(fn=status_html, outputs=status_pill)
    msg_input.submit(
        fn=chat,
        inputs=[msg_input, history_state],
        outputs=[chatbot, history_state, msg_input],
        concurrency_limit=CONCURRENCY_LIMIT,   # Gradio's default is 1: one farmer at a time
    )
    clear_btn.click(
        fn=clear_chat,
        outputs=[chatbot, history_state, msg_input],
    )


if __name__ == "__main__":
    try:
        load_agent()
    except Exception as e:
        logger.warning("Could not load the agent at start-up (will retry on the first message): %s", e)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=THEME,
        css=CSS,
    )
