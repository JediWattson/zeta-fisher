"""Interactive Textual TUI for local MLX Metal inference on trained ``jax_fsz`` LLMs.

Launch:
    .venv/bin/python -m zgng.jax_fsz.tui
    .venv/bin/python -m zgng.jax_fsz.tui --weights results/gpt124m_kfac/gpt124m_kfac_weights_fp16.npz
    .venv/bin/python -m zgng.jax_fsz.tui --once "The history of science shows that"
"""

from __future__ import annotations

import argparse
import os
import sys
import threading

import mlx.core as mx
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Footer, Input, Static

from .infer_mlx import MLXCausalLM, SamplingConfig

DEFAULT_WEIGHTS = "results/gpt124m_kfac/gpt124m_kfac_weights_fp16.npz"
DEFAULT_SFT_WEIGHTS = "results/gpt124m_kfac/gpt124m_kfac_sft_fp16.npz"

QA_PREFIX = (
    "Q: What causes ocean tides on Earth?\n"
    "A: Ocean tides are caused primarily by the gravitational pull of the Moon and the Sun "
    "acting on Earth's oceans as the planet rotates.\n\n"
    "Q: Why do plants appear green?\n"
    "A: Plants appear green because chlorophyll pigments in their leaves absorb red and blue "
    "light for photosynthesis while reflecting green wavelengths.\n\n"
    "Q: "
)

BASE_PRESETS = [
    "The history of science shows that",
    "In physics, general relativity explains gravity as",
    "During the Industrial Revolution, steam engines transformed",
    "A neural network learns representations by",
    "Deep beneath the ocean floor, hydrothermal vents support",
    "The ancient library of Alexandria was famous for",
]

CHAT_PRESETS = [
    "Hi there! Who are you?",
    "What causes ocean tides on Earth?",
    "Give me three practical tips for learning to code.",
    "Why do plants appear green?",
    "Can you recommend a few fun weekend hobbies?",
    "Explain how a neural network learns in simple terms.",
]

HELP_TEXT = (
    "Commands:\n"
    "  /temp <f>          Set sampling temperature (0 = greedy, default 0.70)\n"
    "  /topk <n>          Set top-k filter (0 = off, default 40)\n"
    "  /topp <f>          Set nucleus top-p (default 0.90)\n"
    "  /rep <f>           Set repetition penalty (1.0 = off, default 1.12)\n"
    "  /max <n>           Set max new tokens per turn (default 160)\n"
    "  /seed <n|off>      Set RNG seed for reproducible output\n"
    "  /mode chat|base|qa Switch between multi-turn CHAT, BASE completion, and few-shot Q&A\n"
    "  /continue          Continue generating from the previous output (Ctrl+G)\n"
    "  /preset            Load a showcase prompt into the input box (Ctrl+P)\n"
    "  /clear             Clear the transcript and chat history (Ctrl+L)\n"
    "  /help              Show this help\n"
    "  /quit              Exit (Ctrl+Q)\n"
    "\n"
    "Shortcuts: Enter=Send  Esc=Stop generation  Ctrl+T=Mode  Up/Down=Prompt history"
)


class PromptInput(Input):
    """Input widget with Up/Down prompt history navigation."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.history: list[str] = []
        self.hist_idx: int = 0

    def record(self, text: str) -> None:
        if text and (not self.history or self.history[-1] != text):
            self.history.append(text)
        self.hist_idx = len(self.history)

    def on_key(self, event: events.Key) -> None:
        if event.key == "up" and self.history:
            self.hist_idx = max(0, self.hist_idx - 1)
            self.value = self.history[self.hist_idx]
            self.cursor_position = len(self.value)
            event.prevent_default()
        elif event.key == "down" and self.history:
            self.hist_idx = min(len(self.history), self.hist_idx + 1)
            self.value = self.history[self.hist_idx] if self.hist_idx < len(self.history) else ""
            self.cursor_position = len(self.value)
            event.prevent_default()


class GenerationCard(Static):
    """Single prompt + live-streamed completion card."""

    def __init__(self, prompt: str, mode: str, is_continuation: bool = False):
        super().__init__(classes="gen-card")
        self.prompt = prompt
        self.mode = mode
        self.is_continuation = is_continuation
        self.completion = ""
        self.meta_line = "generating..."

    def render_card(self) -> Text:
        t = Text()
        if self.mode == "chat":
            t.append("You          ", style="bold #58a6ff")
            t.append(self.prompt, style="bold #e6edf3")
            t.append("\n")
            t.append("Zeta-Fisher  ", style="bold #3fb950")
            t.append(self.completion.lstrip(), style="#e6edf3")
        elif self.mode == "qa":
            t.append("Q  ", style="bold #58a6ff")
            t.append(self.prompt, style="bold #e6edf3")
            t.append("\n")
            t.append("A  ", style="bold #3fb950")
            t.append(self.completion, style="#e6edf3")
        else:
            if self.is_continuation:
                t.append("... ", style="dim #8b949e")
            else:
                t.append(self.prompt, style="bold #58a6ff")
            t.append(self.completion, style="#e6edf3")
        t.append("\n")
        t.append(self.meta_line, style="dim #8b949e")
        return t

    def on_mount(self) -> None:
        self.update(self.render_card())

    def append_delta(self, delta: str, stats: dict[str, float]) -> None:
        self.completion += delta
        self.meta_line = (
            f"{int(stats['gen_tokens'])} tok  |  "
            f"{stats['tok_per_sec']:.0f} tok/s  |  "
            f"{stats['elapsed_sec']:.2f}s  |  "
            f"prefill {stats['prefill_ms']:.0f}ms"
        )
        self.update(self.render_card())

    def finish(self, stopped: bool = False) -> None:
        if stopped:
            self.meta_line += "  [stopped]"
            self.update(self.render_card())


class ZetaFisherTUI(App):
    ENABLE_COMMAND_PALETTE = False

    CSS = """
    Screen {
        background: #0d1117;
        color: #e6edf3;
    }
    #title-bar {
        height: 3;
        background: #161b22;
        border-bottom: solid #30363d;
        padding: 1 2;
        content-align: left middle;
    }
    #telemetry {
        height: 2;
        background: #0d1117;
        border-bottom: solid #21262d;
        padding: 0 2;
        content-align: left middle;
    }
    #transcript {
        height: 1fr;
        padding: 1 2;
        background: #0d1117;
    }
    .gen-card {
        background: #161b22;
        border: round #30363d;
        padding: 1 2;
        margin-bottom: 1;
    }
    .sys-card {
        background: #121820;
        border: round #21262d;
        padding: 1 2;
        margin-bottom: 1;
        color: #8b949e;
    }
    #prompt-input {
        dock: bottom;
        margin: 0 2 1 2;
        background: #161b22;
        border: tall #58a6ff;
        color: #e6edf3;
    }
    #prompt-input:focus {
        border: tall #79c0ff;
    }
    Footer {
        background: #161b22;
        color: #8b949e;
    }
    """

    BINDINGS = [
        Binding("escape", "stop_generation", "Stop", show=True, priority=True),
        Binding("ctrl+g", "continue_last", "Continue", show=True, priority=True),
        Binding("ctrl+t", "toggle_mode", "Mode", show=True, priority=True),
        Binding("ctrl+p", "next_preset", "Preset", show=True, priority=True),
        Binding("ctrl+l", "clear_transcript", "Clear", show=True, priority=True),
        Binding("ctrl+q", "quit", "Quit", show=True, priority=True),
    ]

    def __init__(
        self,
        weights_path: str,
        preset: str = "gpt124m",
        dtype: str = "float16",
        default_mode: str | None = None,
    ):
        super().__init__()
        self.weights_path = weights_path
        self.preset = preset
        self.dtype_name = dtype
        self.is_sft = "sft" in os.path.basename(weights_path).lower()
        self.lm: MLXCausalLM | None = None
        self.sampling = SamplingConfig(temperature=0.65 if self.is_sft else 0.75, top_p=0.90)
        self.mode = default_mode or ("chat" if self.is_sft else "base")
        self.chat_history: list[tuple[str, str]] = []
        self.preset_idx = 0
        self.last_full_text = ""
        self.generating = False
        self.stop_event = threading.Event()
        self.last_tps = 0.0
        self.last_ctx = 0
        self.max_ctx = 1024

    def compose(self) -> ComposeResult:
        yield Static(id="title-bar")
        yield Static(id="telemetry")
        yield VerticalScroll(id="transcript")
        yield PromptInput(
            placeholder="Type a prompt to complete, or /help for commands...",
            id="prompt-input",
        )
        yield Footer()

    def on_mount(self) -> None:
        self._render_header()
        self._render_telemetry("LOADING")
        self.query_one("#prompt-input", PromptInput).focus()
        self._load_model()

    def _render_header(self) -> None:
        t = Text()
        t.append("ZETA-FISHER", style="bold #58a6ff")
        tag = f"{self.preset}-sft" if self.is_sft else self.preset
        t.append(f"  //  {tag}", style="bold #e6edf3")
        t.append("  |  K-FAC s=0.50  |  2.5B FineWeb-Edu  |  eval 3.075", style="#8b949e")
        t.append(f"  |  MLX Metal {self.dtype_name}", style="bold #3fb950")
        self.query_one("#title-bar", Static).update(t)

    def _render_telemetry(self, state: str = "READY") -> None:
        color = {"READY": "#3fb950", "STREAMING": "#f0883e", "LOADING": "#d29922", "STOPPED": "#f85149"}.get(
            state, "#8b949e"
        )
        t = Text()
        t.append(f" {state} ", style=f"bold #0d1117 on {color}")
        t.append(f"  mode={self.mode.upper()}", style="bold #79c0ff")
        t.append(f"  |  {self.last_tps:5.0f} tok/s", style="bold #e6edf3" if self.last_tps > 0 else "#8b949e")
        t.append(f"  |  ctx {self.last_ctx}/{self.max_ctx}", style="#8b949e")
        t.append(
            f"  |  temp={self.sampling.temperature:.2f}  top_k={self.sampling.top_k}  "
            f"top_p={self.sampling.top_p:.2f}  rep={self.sampling.repetition_penalty:.2f}  "
            f"max={self.sampling.max_new_tokens}",
            style="#8b949e",
        )
        if self.sampling.seed is not None:
            t.append(f"  seed={self.sampling.seed}", style="#8b949e")
        self.query_one("#telemetry", Static).update(t)

    def _add_system_msg(self, body: str) -> None:
        scroll = self.query_one("#transcript", VerticalScroll)
        card = Static(Text(body, style="#8b949e"), classes="sys-card")
        scroll.mount(card)
        scroll.scroll_end(animate=False)

    @work(thread=True)
    def _load_model(self) -> None:
        try:
            mx_dtype = mx.float32 if self.dtype_name == "float32" else mx.float16
            lm = MLXCausalLM(self.weights_path, preset=self.preset, dtype=mx_dtype)
            self.lm = lm
            self.max_ctx = lm.cfg.max_len
            self.call_from_thread(self._on_model_ready)
        except Exception as exc:
            self.call_from_thread(self._add_system_msg, f"Failed to load model: {exc}")
            self.call_from_thread(self._render_telemetry, "STOPPED")

    def _on_model_ready(self) -> None:
        self._render_telemetry("READY")
        mode_desc = (
            "CHAT mode remembers your conversation (Ctrl+L resets history)."
            if self.mode == "chat"
            else "BASE mode completes any opening sentence or paragraph directly."
        )
        self._add_system_msg(
            f"Loaded {self.weights_path} on Apple Silicon MLX Metal ({self.dtype_name}).\n"
            f"{mode_desc} Press Ctrl+T to switch CHAT/BASE/Q&A, "
            "Ctrl+P to cycle sample prompts, or type /help."
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        inp = self.query_one("#prompt-input", PromptInput)
        inp.value = ""
        if not text:
            return
        inp.record(text)

        if text.startswith("/"):
            self._handle_command(text)
            return

        if self.lm is None:
            self._add_system_msg("Model is still loading...")
            return
        if self.generating:
            self._add_system_msg("Already generating — press Esc to stop first.")
            return

        self._start_generation(text, is_continuation=False)

    def _handle_command(self, cmdline: str) -> None:
        parts = cmdline.split()
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else None

        try:
            if cmd == "/help":
                self._add_system_msg(HELP_TEXT)
            elif cmd == "/clear":
                self.action_clear_transcript()
            elif cmd == "/quit":
                self.exit()
            elif cmd == "/preset":
                self.action_next_preset()
            elif cmd == "/continue":
                self.action_continue_last()
            elif cmd == "/temp" and arg is not None:
                self.sampling.temperature = max(0.0, float(arg))
                self._render_telemetry("READY" if not self.generating else "STREAMING")
            elif cmd == "/topk" and arg is not None:
                self.sampling.top_k = max(0, int(arg))
                self._render_telemetry("READY" if not self.generating else "STREAMING")
            elif cmd == "/topp" and arg is not None:
                self.sampling.top_p = min(max(float(arg), 0.05), 1.0)
                self._render_telemetry("READY" if not self.generating else "STREAMING")
            elif cmd == "/rep" and arg is not None:
                self.sampling.repetition_penalty = max(1.0, float(arg))
                self._render_telemetry("READY" if not self.generating else "STREAMING")
            elif cmd == "/max" and arg is not None:
                self.sampling.max_new_tokens = max(1, min(int(arg), self.max_ctx))
                self._render_telemetry("READY" if not self.generating else "STREAMING")
            elif cmd == "/seed" and arg is not None:
                self.sampling.seed = None if arg.lower() in ("none", "off", "random") else int(arg)
                self._render_telemetry("READY" if not self.generating else "STREAMING")
            elif cmd == "/mode":
                if arg in ("chat", "base", "qa"):
                    self.mode = arg
                else:
                    order = ("chat", "base", "qa")
                    self.mode = order[(order.index(self.mode) + 1) % len(order)]
                self._render_telemetry("READY" if not self.generating else "STREAMING")
                self._add_system_msg(f"Switched mode to {self.mode.upper()}.")
            else:
                self._add_system_msg(f"Unknown command or missing argument: {cmdline}\nType /help for usage.")
        except ValueError:
            self._add_system_msg(f"Invalid value in command: {cmdline}")

    def action_stop_generation(self) -> None:
        if self.generating:
            self.stop_event.set()

    def action_toggle_mode(self) -> None:
        order = ("chat", "base", "qa")
        self.mode = order[(order.index(self.mode) + 1) % len(order)]
        self._render_telemetry("READY" if not self.generating else "STREAMING")
        self._add_system_msg(f"Switched mode to {self.mode.upper()}.")

    def action_next_preset(self) -> None:
        inp = self.query_one("#prompt-input", PromptInput)
        pool = CHAT_PRESETS if self.mode in ("chat", "qa") else BASE_PRESETS
        inp.value = pool[self.preset_idx % len(pool)]
        inp.cursor_position = len(inp.value)
        inp.focus()
        self.preset_idx += 1

    def action_clear_transcript(self) -> None:
        if self.generating:
            self.stop_event.set()
        scroll = self.query_one("#transcript", VerticalScroll)
        scroll.remove_children()
        self.chat_history.clear()
        self.last_full_text = ""
        self.last_ctx = 0
        self._render_telemetry("READY")

    def action_continue_last(self) -> None:
        if self.lm is None or self.generating:
            return
        if not self.last_full_text:
            self._add_system_msg("Nothing to continue yet — enter a prompt first.")
            return
        self._start_generation(self.last_full_text, is_continuation=True)

    def _build_chat_prompt(self, user_msg: str) -> str:
        assert self.lm is not None
        turns = list(self.chat_history)
        budget = max(self.max_ctx - self.sampling.max_new_tokens - 16, 128)
        while True:
            chunks = [f"User: {u}\nAssistant: {a}" for u, a in turns]
            chunks.append(f"User: {user_msg}\nAssistant:")
            candidate = "\n".join(chunks)
            if len(self.lm.enc.encode_ordinary(candidate)) <= budget or not turns:
                return candidate
            turns.pop(0)

    def _start_generation(self, prompt: str, *, is_continuation: bool) -> None:
        self.generating = True
        self.stop_event.clear()
        self._render_telemetry("STREAMING")
        scroll = self.query_one("#transcript", VerticalScroll)
        card = GenerationCard(prompt, mode=self.mode, is_continuation=is_continuation)
        scroll.mount(card)
        scroll.scroll_end(animate=False)

        if self.mode == "chat" and not is_continuation:
            model_prompt = self._build_chat_prompt(prompt)
            stop_strings = ("\nUser:", "\n\nUser:")
        elif self.mode == "qa" and not is_continuation:
            model_prompt = f"{QA_PREFIX}{prompt}\nA:"
            stop_strings = ("\nQ:", "\n\nQ:")
        else:
            model_prompt = prompt
            stop_strings = ()

        self._run_stream(card, prompt, model_prompt, stop_strings)

    @work(thread=True)
    def _run_stream(
        self,
        card: GenerationCard,
        display_prompt: str,
        model_prompt: str,
        stop_strings: tuple[str, ...],
    ) -> None:
        assert self.lm is not None
        stopped = False
        gen_acc = ""
        try:
            for delta, _tid, stats in self.lm.stream_generate(
                model_prompt, self.sampling, stop_strings=stop_strings
            ):
                if self.stop_event.is_set():
                    stopped = True
                    break
                gen_acc += delta
                self.last_tps = stats["tok_per_sec"]
                self.last_ctx = int(stats["ctx_tokens"])
                self.call_from_thread(self._on_stream_chunk, card, delta, stats)
        except Exception as exc:
            self.call_from_thread(self._add_system_msg, f"Generation error: {exc}")
        finally:
            if self.mode == "chat" and not card.is_continuation and gen_acc.strip():
                self.chat_history.append((display_prompt, gen_acc.strip()))
            self.last_full_text = (display_prompt + gen_acc) if self.mode == "base" else gen_acc.strip()
            self.generating = False
            self.call_from_thread(card.finish, stopped)
            self.call_from_thread(self._render_telemetry, "STOPPED" if stopped else "READY")

    def _on_stream_chunk(self, card: GenerationCard, delta: str, stats: dict[str, float]) -> None:
        card.append_delta(delta, stats)
        self._render_telemetry("STREAMING")
        self.query_one("#transcript", VerticalScroll).scroll_end(animate=False)


def _run_once(args: argparse.Namespace) -> None:
    mx_dtype = mx.float32 if args.dtype == "float32" else mx.float16
    lm = MLXCausalLM(args.weights, preset=args.preset, dtype=mx_dtype)
    cfg = SamplingConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
        seed=args.seed,
    )
    sys.stdout.write(args.once)
    sys.stdout.flush()
    last_stats: dict[str, float] = {}
    for delta, _tid, stats in lm.stream_generate(args.once, cfg):
        sys.stdout.write(delta)
        sys.stdout.flush()
        last_stats = stats
    if last_stats:
        sys.stdout.write(
            f"\n\n[{int(last_stats['gen_tokens'])} tok | {last_stats['tok_per_sec']:.0f} tok/s | "
            f"prefill {last_stats['prefill_ms']:.0f}ms]\n"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive MLX Metal TUI for trained jax_fsz LLMs")
    ap.add_argument("--weights", default=None, help="Path to *_weights_fp16.npz or ckpt_step_*.npz")
    ap.add_argument("--base", action="store_true", help="Load the pretrained base weights instead of SFT")
    ap.add_argument("--preset", default="gpt124m", help="Model preset name")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--mode", default=None, choices=["chat", "base", "qa"])
    ap.add_argument("--once", default=None, help="Run a single non-interactive streaming prompt in stdout")
    ap.add_argument("--max_tokens", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.90)
    ap.add_argument("--rep_penalty", type=float, default=1.12)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.weights is None:
        args.weights = (
            DEFAULT_SFT_WEIGHTS
            if (not args.base and os.path.exists(DEFAULT_SFT_WEIGHTS))
            else DEFAULT_WEIGHTS
        )

    if not os.path.exists(args.weights):
        raise SystemExit(f"Weights file not found: {args.weights}")

    if args.once is not None:
        _run_once(args)
        return

    app = ZetaFisherTUI(args.weights, preset=args.preset, dtype=args.dtype, default_mode=args.mode)
    app.run()


if __name__ == "__main__":
    main()
