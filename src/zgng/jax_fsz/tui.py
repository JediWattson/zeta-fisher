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
import time

import mlx.core as mx
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Footer, Input, Static

from .infer_mlx import (
    EOT_TOKEN,
    DiffusionConfig,
    DiffusionFrame,
    MLXCausalLM,
    MLXDiffusionLM,
    SamplingConfig,
    is_dllm_weights,
)

DEFAULT_WEIGHTS = "results/gpt124m_kfac/gpt124m_kfac_weights_fp16.npz"
DEFAULT_SFT_WEIGHTS = "results/gpt124m_kfac/gpt124m_kfac_sft_fp16.npz"
DEFAULT_DLLM_WEIGHTS = "results/dllm124m_pilot_kfac_s050/dllm124m_pilot_weights_fp16.npz"
DEFAULT_DLLM_SFT_WEIGHTS = "results/dllm124m_pilot_kfac_s050/dllm124m_sft_fp16.npz"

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

INFILL_PRESETS = [
    "Photosynthesis is the biological process by which green plants ___ and release oxygen into the atmosphere.",
    "In modern mathematics, the concept of symmetry ___ which allows researchers to classify geometric structures.",
    "During the Industrial Revolution in eighteenth-century Britain, ___ transforming agriculture, manufacturing, and daily life.",
    "A neural network learns useful representations by ___ until its predictions match the training data.",
]

HELP_TEXT = (
    "Commands:\n"
    "  /temp <f>          Set sampling temperature (0 = greedy, default 0.70)\n"
    "  /topk <n>          Set top-k filter (0 = off, default 40)\n"
    "  /topp <f>          Set nucleus top-p (default 0.90)\n"
    "  /rep <f>           Set repetition penalty (1.0 = off, default 1.12 / 1.18 dLLM)\n"
    "  /max <n>           Set max new tokens / dLLM canvas length\n"
    "  /steps <n>         [dLLM] Denoising steps per reply (default 32)\n"
    "  /block <n|full>    [dLLM] Semi-AR block size (0 or full = parallel whole span)\n"
    "  /delay <ms>        [dLLM] Animation pacing delay per step in ms (default 25, 0 = max speed)\n"
    "  /history <n>       Max prior chat turns kept in context (0 = fresh each turn; dLLM default 1)\n"
    "  /seed <n|off>      Set RNG seed for reproducible output\n"
    "  /mode chat|base|qa|infill  Switch mode (in dLLM, typing ___ anywhere auto-infills!)\n"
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
    """Single prompt + live-streamed or live-denoised completion card."""

    def __init__(
        self,
        prompt: str,
        mode: str,
        is_continuation: bool = False,
        *,
        is_dllm: bool = False,
        right_prompt: str | None = None,
    ):
        super().__init__(classes="gen-card")
        self.prompt = prompt
        self.right_prompt = right_prompt
        self.mode = mode
        self.is_continuation = is_continuation
        self.is_dllm = is_dllm
        self.completion = ""
        self.diffusion_body: Text | None = None
        self.meta_line = "denoising..." if is_dllm else "generating..."

    def render_card(self) -> Text:
        t = Text()
        if self.mode == "infill" and self.right_prompt is not None:
            t.append("Infill  ", style="bold #d2a8ff")
            t.append(self.prompt, style="bold #58a6ff")
            t.append(" ")
            if self.diffusion_body is not None:
                t.append_text(self.diffusion_body)
            else:
                t.append(self.completion.strip(), style="bold #3fb950")
            t.append(" ")
            t.append(self.right_prompt, style="bold #58a6ff")
        elif self.mode == "chat":
            t.append("You          ", style="bold #58a6ff")
            t.append(self.prompt, style="bold #e6edf3")
            t.append("\n")
            label = "Zeta-dLLM    " if self.is_dllm else "Zeta-Fisher  "
            t.append(label, style="bold #3fb950")
            if self.diffusion_body is not None:
                t.append_text(self.diffusion_body)
            else:
                t.append(self.completion.lstrip(), style="#e6edf3")
        elif self.mode == "qa":
            t.append("Q  ", style="bold #58a6ff")
            t.append(self.prompt, style="bold #e6edf3")
            t.append("\n")
            t.append("A  ", style="bold #3fb950")
            if self.diffusion_body is not None:
                t.append_text(self.diffusion_body)
            else:
                t.append(self.completion, style="#e6edf3")
        else:
            if self.is_continuation:
                t.append("... ", style="dim #8b949e")
            else:
                t.append(self.prompt, style="bold #58a6ff")
            if self.diffusion_body is not None:
                t.append_text(self.diffusion_body)
            else:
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

    def update_diffusion_frame(
        self, frame: DiffusionFrame, lm: MLXDiffusionLM, *, final: bool = False
    ) -> None:
        st = frame.stats
        step_i = int(st["step"])
        tot_steps = max(int(st["total_steps"]), 1)
        unmasked = int(st["unmasked"])
        tot_m = max(int(st["total_masked"]), 1)
        pct = min(100, int(round(100.0 * unmasked / tot_m)))
        bar_w = 20
        filled = int(round(bar_w * unmasked / tot_m))
        bar = "█" * filled + "░" * (bar_w - filled)

        if final:
            self.diffusion_body = None
            stop_s = ("\nUser:", "\n\nUser:") if self.mode == "chat" else ()
            self.completion = lm.decode_clean_span(frame.tokens, stop_strings=stop_s)
        else:
            body = Text()
            shimmer = ("░", "▒", "▓")
            hit_locked_eot = False
            for i, tok in enumerate(frame.tokens):
                if hit_locked_eot:
                    body.append("·", style="#21262d")
                    continue
                if tok == EOT_TOKEN:
                    hit_locked_eot = True
                    continue
                if tok != frame.mask_id:
                    piece = lm.decode_token_piece(tok)
                    if i == 0 and self.mode == "chat":
                        piece = piece.lstrip()
                    if i in frame.newly_unmasked:
                        body.append(piece, style="bold #3fb950")
                    else:
                        body.append(piece, style="#e6edf3")
                elif frame.active_start <= i < frame.active_end:
                    cf = frame.confidences[i]
                    pv = frame.preview_tokens[i]
                    if cf >= 0.25 and pv != frame.mask_id and pv != EOT_TOKEN:
                        piece = lm.decode_token_piece(pv)
                        if piece and piece.isprintable():
                            body.append(piece, style="italic #58a6ff" if cf >= 0.45 else "dim #6e7681")
                            continue
                    glyph = "▓" if cf >= 0.14 else shimmer[(step_i + i) % 3]
                    body.append(glyph, style="#388bfd" if cf >= 0.10 else "#484f58")
                else:
                    body.append("░", style="#30363d")
            self.diffusion_body = body

        blk_str = (
            f"  |  blk {int(st['active_block'])}/{int(st['total_blocks'])}"
            if int(st["total_blocks"]) > 1
            else ""
        )
        self.meta_line = (
            f"[{bar}]  step {step_i}/{tot_steps} ({pct}%)"
            f"{blk_str}  |  {st['tok_per_sec']:.0f} tok/s  |  {st['elapsed_sec']:.2f}s"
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
        self.is_dllm = is_dllm_weights(weights_path)
        self.lm: MLXCausalLM | MLXDiffusionLM | None = None
        self.sampling = SamplingConfig(temperature=0.65 if self.is_sft else 0.75, top_p=0.90)
        self.diffusion = DiffusionConfig(
            gen_len=64,
            num_steps=32,
            block_size=32,
            temperature=0.65 if self.is_sft else 0.80,
            top_p=0.92,
            repetition_penalty=1.18,
            step_delay_ms=25,
        )
        self.mode = default_mode or ("chat" if self.is_sft else ("infill" if self.is_dllm else "base"))
        self.chat_history: list[tuple[str, str]] = []
        self.max_history_turns: int | None = 1 if self.is_dllm else None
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
        if self.is_dllm:
            tag = f"{self.preset}-dllm-sft" if self.is_sft else f"{self.preset}-dllm"
            t.append(f"  //  {tag}", style="bold #d2a8ff")
            t.append("  |  Diffusion LM  |  K-FAC s=0.50  |  500M FineWeb-Edu", style="#8b949e")
        else:
            tag = f"{self.preset}-sft" if self.is_sft else self.preset
            t.append(f"  //  {tag}", style="bold #e6edf3")
            t.append("  |  K-FAC s=0.50  |  2.5B FineWeb-Edu  |  eval 3.075", style="#8b949e")
        t.append(f"  |  MLX Metal {self.dtype_name}", style="bold #3fb950")
        self.query_one("#title-bar", Static).update(t)

    def _render_telemetry(self, state: str = "READY") -> None:
        color = {
            "READY": "#3fb950",
            "STREAMING": "#f0883e",
            "DENOISING": "#d2a8ff",
            "LOADING": "#d29922",
            "STOPPED": "#f85149",
        }.get(state, "#8b949e")
        t = Text()
        t.append(f" {state} ", style=f"bold #0d1117 on {color}")
        t.append(f"  mode={self.mode.upper()}", style="bold #79c0ff")
        t.append(f"  |  {self.last_tps:5.0f} tok/s", style="bold #e6edf3" if self.last_tps > 0 else "#8b949e")
        t.append(f"  |  ctx {self.last_ctx}/{self.max_ctx}", style="#8b949e")
        if self.is_dllm:
            blk = "full" if self.diffusion.block_size <= 0 else str(self.diffusion.block_size)
            t.append(
                f"  |  steps={self.diffusion.num_steps}  blk={blk}  len={self.diffusion.gen_len}  "
                f"temp={self.diffusion.temperature:.2f}  rep={self.diffusion.repetition_penalty:.2f}  "
                f"delay={self.diffusion.step_delay_ms}ms",
                style="#8b949e",
            )
            if self.diffusion.seed is not None:
                t.append(f"  seed={self.diffusion.seed}", style="#8b949e")
        else:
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
            if self.is_dllm:
                lm: MLXCausalLM | MLXDiffusionLM = MLXDiffusionLM(
                    self.weights_path, preset=self.preset, dtype=mx_dtype
                )
            else:
                lm = MLXCausalLM(self.weights_path, preset=self.preset, dtype=mx_dtype)
            self.lm = lm
            self.max_ctx = lm.cfg.max_len
            self.call_from_thread(self._on_model_ready)
        except Exception as exc:
            self.call_from_thread(self._add_system_msg, f"Failed to load model: {exc}")
            self.call_from_thread(self._render_telemetry, "STOPPED")

    def _on_model_ready(self) -> None:
        self._render_telemetry("READY")
        if self.is_dllm:
            self._add_system_msg(
                f"Loaded dLLM {self.weights_path} on Apple Silicon MLX Metal ({self.dtype_name}).\n"
                "Watch tokens crystallize out of [MASK] noise in real time! "
                "Type ___ anywhere in a prompt for bidirectional INFILL, Ctrl+T to switch CHAT/INFILL/BASE, "
                "Ctrl+P for sample prompts, or /steps /block /delay /help."
            )
            return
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
                val = max(0.0, float(arg))
                self.sampling.temperature = val
                self.diffusion.temperature = val
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd == "/topk" and arg is not None:
                val_i = max(0, int(arg))
                self.sampling.top_k = val_i
                self.diffusion.top_k = val_i
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd == "/topp" and arg is not None:
                val = min(max(float(arg), 0.05), 1.0)
                self.sampling.top_p = val
                self.diffusion.top_p = val
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd == "/rep" and arg is not None:
                val = max(1.0, float(arg))
                self.sampling.repetition_penalty = val
                self.diffusion.repetition_penalty = val
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd in ("/max", "/len") and arg is not None:
                val_i = max(1, min(int(arg), self.max_ctx))
                self.sampling.max_new_tokens = val_i
                self.diffusion.gen_len = val_i
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd == "/steps" and arg is not None:
                self.diffusion.num_steps = max(1, min(int(arg), 256))
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd == "/block" and arg is not None:
                self.diffusion.block_size = 0 if arg.lower() in ("full", "all", "0") else max(1, int(arg))
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd == "/delay" and arg is not None:
                self.diffusion.step_delay_ms = max(0, min(int(arg), 500))
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd == "/history" and arg is not None:
                self.max_history_turns = None if arg.lower() in ("all", "on") else max(0, int(arg))
                self._add_system_msg(
                    f"Chat history window set to {'all' if self.max_history_turns is None else self.max_history_turns} turn(s)."
                )
            elif cmd == "/seed" and arg is not None:
                sval = None if arg.lower() in ("none", "off", "random") else int(arg)
                self.sampling.seed = sval
                self.diffusion.seed = sval
                self._render_telemetry("READY" if not self.generating else self._active_state())
            elif cmd == "/mode":
                modes = ("chat", "infill", "base") if self.is_dllm else ("chat", "base", "qa")
                if arg in modes:
                    self.mode = arg
                else:
                    cur = modes.index(self.mode) if self.mode in modes else 0
                    self.mode = modes[(cur + 1) % len(modes)]
                self._render_telemetry("READY" if not self.generating else self._active_state())
                self._add_system_msg(f"Switched mode to {self.mode.upper()}.")
            else:
                self._add_system_msg(f"Unknown command or missing argument: {cmdline}\nType /help for usage.")
        except ValueError:
            self._add_system_msg(f"Invalid value in command: {cmdline}")

    def _active_state(self) -> str:
        return "DENOISING" if self.is_dllm else "STREAMING"

    def action_stop_generation(self) -> None:
        if self.generating:
            self.stop_event.set()

    def action_toggle_mode(self) -> None:
        order = ("chat", "infill", "base") if self.is_dllm else ("chat", "base", "qa")
        cur = order.index(self.mode) if self.mode in order else 0
        self.mode = order[(cur + 1) % len(order)]
        self._render_telemetry("READY" if not self.generating else self._active_state())
        self._add_system_msg(f"Switched mode to {self.mode.upper()}.")

    def action_next_preset(self) -> None:
        inp = self.query_one("#prompt-input", PromptInput)
        if self.mode == "infill":
            pool = INFILL_PRESETS
        elif self.mode in ("chat", "qa"):
            pool = CHAT_PRESETS
        else:
            pool = BASE_PRESETS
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
        if self.max_history_turns is not None:
            turns = turns[-self.max_history_turns:] if self.max_history_turns > 0 else []
        gen_budget = self.diffusion.gen_len if self.is_dllm else self.sampling.max_new_tokens
        budget = max(self.max_ctx - gen_budget - 16, 128)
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
        self._render_telemetry(self._active_state())
        scroll = self.query_one("#transcript", VerticalScroll)

        if self.is_dllm:
            right_prompt: str | None = None
            eff_mode = self.mode
            display_left = prompt
            if "___" in prompt and not is_continuation:
                left_p, right_p = prompt.split("___", 1)
                display_left = left_p.rstrip()
                right_prompt = right_p.lstrip()
                eff_mode = "infill"
                model_prompt = display_left
            elif self.mode == "chat" and not is_continuation:
                model_prompt = self._build_chat_prompt(prompt)
            else:
                model_prompt = prompt

            card = GenerationCard(
                display_left,
                mode=eff_mode,
                is_continuation=is_continuation,
                is_dllm=True,
                right_prompt=right_prompt,
            )
            scroll.mount(card)
            scroll.scroll_end(animate=False)
            self._run_diffusion(card, prompt, model_prompt, right_prompt)
            return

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
    def _run_diffusion(
        self,
        card: GenerationCard,
        display_prompt: str,
        model_prompt: str,
        right_prompt: str | None,
    ) -> None:
        assert isinstance(self.lm, MLXDiffusionLM)
        stopped = False
        last_frame: DiffusionFrame | None = None
        diff_cfg = DiffusionConfig(**self.diffusion.__dict__)
        if right_prompt is not None:
            # Infill uses a crisp 20-token gap by default unless user shortened gen_len
            diff_cfg.gen_len = min(diff_cfg.gen_len, 24)
            diff_cfg.num_steps = min(diff_cfg.num_steps, diff_cfg.gen_len)
        try:
            for frame in self.lm.stream_diffuse(model_prompt, diff_cfg, right_prompt=right_prompt):
                if self.stop_event.is_set():
                    stopped = True
                    break
                last_frame = frame
                self.last_tps = frame.stats["tok_per_sec"]
                self.last_ctx = int(frame.stats["ctx_tokens"])
                self.call_from_thread(self._on_diffusion_frame, card, frame, False)
                if diff_cfg.step_delay_ms > 0 and frame.stats["step"] > 0:
                    time.sleep(diff_cfg.step_delay_ms / 1000.0)
        except Exception as exc:
            self.call_from_thread(self._add_system_msg, f"Diffusion error: {exc}")
        finally:
            final_text = ""
            if last_frame is not None:
                stop_s = ("\nUser:", "\n\nUser:") if card.mode == "chat" else ()
                final_text = self.lm.decode_clean_span(last_frame.tokens, stop_strings=stop_s)
                self.call_from_thread(self._on_diffusion_frame, card, last_frame, True)
            if card.mode == "chat" and not card.is_continuation and final_text.strip():
                self.chat_history.append((display_prompt, final_text.strip()))
            self.last_full_text = (display_prompt + final_text) if card.mode == "base" else final_text.strip()
            self.generating = False
            self.call_from_thread(card.finish, stopped)
            self.call_from_thread(self._render_telemetry, "STOPPED" if stopped else "READY")

    def _on_diffusion_frame(self, card: GenerationCard, frame: DiffusionFrame, final: bool) -> None:
        assert isinstance(self.lm, MLXDiffusionLM)
        card.update_diffusion_frame(frame, self.lm, final=final)
        self._render_telemetry("READY" if final else "DENOISING")
        self.query_one("#transcript", VerticalScroll).scroll_end(animate=False)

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
    if is_dllm_weights(args.weights):
        lm = MLXDiffusionLM(args.weights, preset=args.preset, dtype=mx_dtype)
        dcfg = DiffusionConfig(
            gen_len=args.max_tokens,
            num_steps=args.steps,
            block_size=args.block_size,
            temperature=args.temp,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.rep_penalty,
            seed=args.seed,
        )
        left_p, right_p = (args.once.split("___", 1) if "___" in args.once else (args.once, None))
        last_frame: DiffusionFrame | None = None
        for frame in lm.stream_diffuse(left_p, dcfg, right_prompt=right_p):
            last_frame = frame
        if last_frame is not None:
            out = lm.decode_clean_span(last_frame.tokens)
            full = f"{left_p}{out}{right_p}" if right_p is not None else f"{left_p}{out}"
            sys.stdout.write(full)
            st = last_frame.stats
            sys.stdout.write(
                f"\n\n[dLLM {int(st['step'])} steps | {int(st['unmasked'])} tok | "
                f"{st['tok_per_sec']:.0f} tok/s | {st['elapsed_sec']:.2f}s]\n"
            )
        return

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
    ap = argparse.ArgumentParser(description="Interactive MLX Metal TUI for trained jax_fsz LLMs & dLLMs")
    ap.add_argument("--weights", default=None, help="Path to *_weights_fp16.npz or ckpt_step_*.npz")
    ap.add_argument("--dllm", action="store_true", help="Load the 124M diffusion LM weights (SFT if present)")
    ap.add_argument("--base", action="store_true", help="Load the pretrained base weights instead of SFT")
    ap.add_argument("--preset", default="gpt124m", help="Model preset name")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--mode", default=None, choices=["chat", "base", "qa", "infill"])
    ap.add_argument("--once", default=None, help="Run a single non-interactive prompt in stdout")
    ap.add_argument("--max_tokens", type=int, default=64)
    ap.add_argument("--steps", type=int, default=32, help="[dLLM] denoising steps")
    ap.add_argument("--block_size", type=int, default=32, help="[dLLM] semi-AR block size (0 = full parallel)")
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.90)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.weights is None:
        if args.dllm:
            args.weights = (
                DEFAULT_DLLM_SFT_WEIGHTS
                if (not args.base and os.path.exists(DEFAULT_DLLM_SFT_WEIGHTS))
                else DEFAULT_DLLM_WEIGHTS
            )
        else:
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
