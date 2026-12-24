#!/usr/bin/env python3
"""Render the hand-written pages of the lmflow documentation site.

Usage::

    python docs/web/build.py [output-dir]      # default output dir: site

Turns the Markdown sources next to this script (plus the engineering deep dive
and design document) into standalone HTML pages using the shared template, and
lays out the directories that the *generated* API docs are copied into afterwards:

    <out>/            index.html + stylesheets      (this script)
    <out>/cpp/        C / C++ guide                 (this script)
    <out>/deep-dive/  engineering deep dive (EN)    (this script)
    <out>/design/     design document (Chinese)     (this script)
    <out>/rust/       redirect shell only           (this script)
                      ... then `cargo doc` output is copied in on top
    <out>/python/                                   (pdoc writes it directly)

Dependencies: ``markdown2`` and ``pygments``, both of which ship as pdoc
dependencies -- the docs workflow installs pdoc anyway, so this adds nothing.
"""

from __future__ import annotations

import html as html_lib
import re
import shutil
import sys
from pathlib import Path

import markdown2
from pygments.formatters import HtmlFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # docs/web -> docs -> repo root

REPO_URL = "https://github.com/lmflow-ai/lmflow"
SITE_VERSION = "v0.9.0"

# markdown2 扩展: 围栏代码块(带 pygments 高亮)、表格、标题锚点、目录。
# code-friendly 关掉 `_` 的强调语义 —— 这是代码密集文档的必需项(`snake_case`
# 里的下划线不该变成斜体)。
EXTRAS = {
    "fenced-code-blocks": {},
    "tables": None,
    "header-ids": None,
    "code-friendly": None,
    "cuddled-lists": None,
    "toc": {"depth": 3},
}

# 顶栏导航: (key, 显示名, 相对站点根的路径)
NAV = [
    ("home", "Home", ""),
    ("install", "Install", "install/"),
    ("rust", "Rust API", "rust/"),
    ("cpp", "C / C++", "cpp/"),
    ("python", "Python API", "python/"),
    ("deep-dive", "Deep Dive", "deep-dive/"),
    ("design", "Design (中文)", "design/"),
]

# 要渲染的页面: (源文件, 输出路径, <title>, 导航高亮 key, lang, 是否出目录, page_class, description)
PAGES = [
    (
        ROOT / "docs/web/index.md",
        "index.html",
        "lmflow — Bazel-free multimodal dataflow engine in Rust",
        "home",
        "en",
        False,
        "page-home",
        "A Bazel-free real-time multimodal and AI dataflow-graph engine: pure-Rust "
        "scheduler behind a frozen C ABI v6 and Plugin ABI v3, with kernels in Rust, "
        "C++, or Python.",
    ),
    (
        ROOT / "docs/installation.md",
        "install/index.html",
        "Installing LMFlow — lmflow",
        "install",
        "en",
        True,
        "page-doc",
        "Install LMFlow across Python (pylmflow), native CLI & C/C++ SDK, Rust, "
        "Android Prefab AAR, Apple XCFramework, and out-of-tree AI plugins.",
    ),
    (
        ROOT / "docs/web/cpp.md",
        "cpp/index.html",
        "C / C++ Guide — lmflow",
        "cpp",
        "en",
        True,
        "page-doc",
        "Using the lmflow engine from C and C++: Core ABI v6, Plugin ABI v3, "
        "flow.hpp kernel sugar, lmflow_add_plugin(), and mobile embedding.",
    ),
    (
        ROOT / "docs/kernel-plugins.md",
        "plugins/index.html",
        "Kernel Plugins (Plugin ABI v3) — lmflow",
        "cpp",
        "en",
        True,
        "page-doc",
        "Author, package, verify, and dynamically load out-of-tree Plugin ABI v3 "
        "native kernel plugins across CLI, Python, C/C++, Android, and Apple hosts.",
    ),
    (
        ROOT / "docs/runtime-control-plane.md",
        "control-plane/index.html",
        "Runtime Control Plane — lmflow",
        "deep-dive",
        "en",
        True,
        "page-doc",
        "Zero-downtime live node options, route switching, scheduled effective_ts "
        "updates, atomic rollback, and --ui-control Web Inspector.",
    ),
    (
        ROOT / "docs/gpu-buffer-contract.md",
        "gpu/index.html",
        "Cross-Plugin GPU Zero-Copy Contract — lmflow",
        "deep-dive",
        "en",
        True,
        "page-doc",
        "LMFlowGpuBuffer ownership, synchronization, and zero-copy interop across "
        "Vulkan, OpenCL, DMA-BUF, AHardwareBuffer, IOSurface, CUDA, and DLPack.",
    ),
    (
        ROOT / "docs/demos/voice-assistant.md",
        "voice-assistant/index.html",
        "Multimodal Voice Assistant Demo — lmflow",
        "deep-dive",
        "en",
        True,
        "page-doc",
        "Single-YAML See + Hear + Think + Speak real-time multimodal voice "
        "assistant combining Whisper, Llama VLM, Kokoro/Piper TTS, and barge-in.",
    ),
    (
        ROOT / "docs/qualification-report.md",
        "qualification/index.html",
        "Physical Hardware Qualification Report — lmflow",
        "deep-dive",
        "en",
        True,
        "page-doc",
        "Measured physical-GPU qualification across NVIDIA RTX 5080, Adreno 840, "
        "Mali-G625 MC2, and Mali-G610 MC2 plus fuzz and sanitizer gates.",
    ),
    (
        ROOT / "docs/launch-deep-dive.md",
        "deep-dive/index.html",
        "Engineering Deep Dive — lmflow",
        "deep-dive",
        "en",
        True,
        "page-doc",
        "Why we built a Bazel-free multimodal dataflow engine in Rust behind Core "
        "ABI v6: zero-copy forwarding, concurrency hardening, and same-YAML ONNX benchmarks.",
    ),
    (
        ROOT / "docs/design.md",
        "design/index.html",
        "设计方案 — lmflow",
        "design",
        "zh",
        True,
        "page-doc",
        "lmflow 引擎的权威设计文档(中文): 调度、时间戳、锁序、ADR 决策记录。",
    ),
]

# `cargo doc` 的产出根目录里没有 index.html(真入口是 lmflow/index.html),
# 所以这里放一个重定向壳。rustdoc 拷贝步骤只往这个目录里加文件,不会覆盖它。
RUST_REDIRECT = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Rust API — lmflow</title>
<meta http-equiv="refresh" content="0; url=lmflow/index.html">
<link rel="canonical" href="lmflow/index.html">
</head>
<body>
<p>Redirecting to the <a href="lmflow/index.html">lmflow crate documentation</a>&hellip;</p>
</body>
</html>
"""

_TABS_BLOCK_RE = re.compile(r"<!--\s*tabs\s*-->(.*?)<!--\s*/tabs\s*-->", re.DOTALL)
_TAB_HEADER_RE = re.compile(r"<!--\s*tab:\s*([^>]+?)\s*-->")
_MD_LINK_RE = re.compile(r"\]\(([^)\s]+)\)")


def render_nav(active: str, root: str) -> str:
    """Build the top-bar links, marking `active` and resolving paths against `root`."""
    out = []
    for key, label, path in NAV:
        cls = ' class="active" aria-current="page"' if key == active else ""
        out.append(f'<a href="{root}{path}"{cls}>{label}</a>')
    return "\n        ".join(out)


def highlight_css() -> str:
    """Pygments token colours synced with both OS preference and manual theme toggle.

    The bare `.codehilite` rule (which only sets a background) is dropped so the
    stylesheet's own `pre` background stays in charge -- otherwise the light
    theme's background would leak into dark mode.
    """

    def defs(style: str, prefix: str = ".codehilite") -> str:
        raw = HtmlFormatter(style=style).get_style_defs(prefix)
        keep = [
            ln
            for ln in raw.splitlines()
            if not ln.startswith(f"{prefix} {{")
        ]
        return "\n".join(keep)

    light = defs("default", ".codehilite")
    try:
        dark_style = "github-dark"
        HtmlFormatter(style=dark_style)
    except Exception:  # 老版本 pygments 没有 github-dark, 退回 monokai
        dark_style = "monokai"

    dark_manual = defs(dark_style, 'html[data-theme="dark"] .codehilite')
    dark_media_lines = defs(
        dark_style, 'html:not([data-theme="light"]) .codehilite'
    ).splitlines()
    dark_media = "\n".join("  " + ln for ln in dark_media_lines)

    return (
        "/* Generated by docs/web/build.py -- do not edit. */\n"
        f"{light}\n\n"
        f"@media (prefers-color-scheme: dark) {{\n{dark_media}\n}}\n\n"
        f"{dark_manual}\n"
    )


def rewrite_repo_links(md_text: str, src_path: Path, root: str) -> str:
    """Convert repo-relative Markdown links to intra-site pages or GitHub URLs.

    If a target resolves to another page rendered in PAGES, link directly to its
    static-site path (avoiding unnecessary hops out to GitHub). Otherwise
    rewrite valid repo-relative files and directories to GitHub blob/tree URLs.
    """
    src_dir = src_path.parent
    site_pages = {
        src.resolve(): ("" if rel_out == "index.html" else rel_out.removesuffix("index.html"))
        for src, rel_out, *_ in PAGES
    }

    def repl(match: re.Match[str]) -> str:
        target = match.group(1)
        if target.startswith(("http://", "https://", "#", "mailto:")):
            return match.group(0)
        path_part, _, frag = target.partition("#")
        if not path_part:
            return match.group(0)
        candidate = (src_dir / path_part).resolve()
        try:
            rel = candidate.relative_to(ROOT).as_posix()
        except ValueError:
            return match.group(0)
        if not candidate.exists():
            return match.group(0)
        suffix = f"#{frag}" if frag else ""
        if candidate in site_pages:
            return f"]({root}{site_pages[candidate]}{suffix})"
        kind = "tree" if candidate.is_dir() else "blob"
        return f"]({REPO_URL}/{kind}/main/{rel}{suffix})"

    return _MD_LINK_RE.sub(repl, md_text)


def extract_tab_groups(md_text: str) -> tuple[str, dict[str, str]]:
    """Pre-render `<!-- tabs --> <!-- tab: Name --> ... <!-- /tabs -->` blocks.

    Rendering each tab panel independently through markdown2 avoids `<p>` tag
    wrapping around HTML comments and prevents double-escaping of entities in
    tab labels, while preserving full Pygments highlighting inside every panel.
    """
    rendered: dict[str, str] = {}
    group_idx = 0

    def replace_group(match: re.Match[str]) -> str:
        nonlocal group_idx
        group_idx += 1
        body = match.group(1)
        parts = _TAB_HEADER_RE.split(body)
        if len(parts) < 3:
            return match.group(0)

        buttons = []
        panels = []
        panel_extras = {k: v for k, v in EXTRAS.items() if k != "toc"}
        for t_idx, i in enumerate(range(1, len(parts), 2)):
            label = html_lib.unescape(parts[i].strip())
            panel_md = parts[i + 1].strip()
            panel_html = str(markdown2.markdown(panel_md, extras=panel_extras)).strip()
            tab_id = f"tab-g{group_idx}-{t_idx}"
            panel_id = f"panel-g{group_idx}-{t_idx}"
            selected = "true" if t_idx == 0 else "false"
            active_cls = " is-active" if t_idx == 0 else ""
            hidden_attr = "" if t_idx == 0 else " hidden"
            tabindex = "0" if t_idx == 0 else "-1"
            safe_label = html_lib.escape(label)
            buttons.append(
                f'<button type="button" class="tab-btn{active_cls}" role="tab" '
                f'id="{tab_id}" aria-controls="{panel_id}" aria-selected="{selected}" '
                f'tabindex="{tabindex}" data-tab-target="{panel_id}">{safe_label}</button>'
            )
            panels.append(
                f'<div class="tab-panel{active_cls}" role="tabpanel" '
                f'id="{panel_id}" aria-labelledby="{tab_id}"{hidden_attr}>\n'
                f"{panel_html}\n</div>"
            )

        token = f"LMFLOW_TABS_PLACEHOLDER_{group_idx}"
        buttons_html = "\n    ".join(buttons)
        panels_html = "\n    ".join(panels)
        rendered[token] = (
            f'<div class="tabs" data-tabs="g{group_idx}">\n'
            f'  <div class="tab-list" role="tablist" aria-label="Quick start language">\n'
            f"    {buttons_html}\n"
            f"  </div>\n"
            f'  <div class="tab-panels">\n'
            f"    {panels_html}\n"
            f"  </div>\n"
            f"</div>"
        )
        return f"\n\n<div data-placeholder=\"{token}\"></div>\n\n"

    return _TABS_BLOCK_RE.sub(replace_group, md_text), rendered


def build(out_dir: Path) -> None:
    template = (HERE / "template.html").read_text(encoding="utf-8")

    # 全量重建: 否则本地反复跑时, 删掉的页面会以旧产物的形式留在站点里。
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "style.css", out_dir / "style.css")
    (out_dir / "highlight.css").write_text(highlight_css(), encoding="utf-8")
    plugins_src = HERE / "plugins.json"
    if not plugins_src.exists():
        raise SystemExit(f"build.py: missing plugin catalog: {plugins_src}")
    import json
    catalog = json.loads(plugins_src.read_text(encoding="utf-8"))
    if catalog.get("schema_version") != 1 or not isinstance(catalog.get("plugins"), list):
        raise SystemExit("build.py: docs/web/plugins.json failed schema_version=1 validation")
    shutil.copyfile(plugins_src, out_dir / "plugins.json")
    print(f"  {plugins_src.relative_to(ROOT)} -> {(out_dir / 'plugins.json').relative_to(out_dir.parent)}")

    for installer in ("install.sh", "install.ps1"):
        inst_src = ROOT / "scripts" / installer
        if not inst_src.exists():
            raise SystemExit(f"build.py: missing installer script: {inst_src}")
        shutil.copyfile(inst_src, out_dir / installer)
        print(f"  {inst_src.relative_to(ROOT)} -> {(out_dir / installer).relative_to(out_dir.parent)}")

    for src, rel_out, title, active, lang, want_toc, page_class, description in PAGES:
        if not src.exists():
            raise SystemExit(f"build.py: missing source page: {src}")

        # 深度 1 的页面(install/ cpp/ plugins/ deep-dive/ design/ 等)要用 ../ 回到站点根
        root = "../" if "/" in rel_out else "./"

        md_text = src.read_text(encoding="utf-8")
        if src.parent != HERE:
            md_text = rewrite_repo_links(md_text, src, root)

        md_text, tab_blocks = extract_tab_groups(md_text)
        html = markdown2.markdown(md_text, extras=EXTRAS)
        content_html = str(html)
        for token, block_html in tab_blocks.items():
            content_html = content_html.replace(
                f'<div data-placeholder="{token}"></div>', block_html
            )

        toc_mobile = ""
        toc_aside = ""
        toc_label = "本页目录" if lang == "zh" else "On this page"
        if want_toc and getattr(html, "toc_html", None):
            toc_mobile = (
                f'<details class="toc-mobile">\n'
                f"<summary>{toc_label}</summary>\n"
                f"{html.toc_html}</details>"
            )
            toc_aside = (
                f'<aside class="toc-sidebar" aria-label="{toc_label}">\n'
                f'  <div class="toc-sidebar-inner">\n'
                f'    <div class="toc-heading">{toc_label}</div>\n'
                f"    {html.toc_html}\n"
                f"  </div>\n"
                f"</aside>"
            )

        page = (
            template.replace("{{lang}}", lang)
            .replace("{{title}}", title)
            .replace("{{description}}", description)
            .replace("{{root}}", root)
            .replace("{{version}}", SITE_VERSION)
            .replace("{{repo_url}}", REPO_URL)
            .replace("{{page_class}}", page_class)
            .replace("{{nav}}", render_nav(active, root))
            .replace("{{toc_mobile}}", toc_mobile)
            .replace("{{toc_aside}}", toc_aside)
            .replace("{{content}}", content_html)
        )

        dest = out_dir / rel_out
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(page, encoding="utf-8")
        print(f"  {src.relative_to(ROOT)} -> {dest.relative_to(out_dir.parent)}")

    rust_dir = out_dir / "rust"
    rust_dir.mkdir(parents=True, exist_ok=True)
    (rust_dir / "index.html").write_text(RUST_REDIRECT, encoding="utf-8")
    print(
        f"  (redirect shell) -> {(rust_dir / 'index.html').relative_to(out_dir.parent)}"
    )


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "site").resolve()
    print(f"building lmflow docs site into {out_dir}")
    build(out_dir)
    print("done. `cargo doc` output goes into rust/, pdoc output into python/.")


if __name__ == "__main__":
    main()
