# -*- coding: utf-8 -*-
"""Build index.html from results.json.

The page is a static document; this script only fills in experiment numbers,
image paths and repeated cards so that the report and the measured data agree.
"""
from __future__ import annotations

import html
import json
import math
import statistics
from pathlib import Path
from typing import Iterable

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
RUNS = DATA["runs"]
RUN_BY_KEY = {(run["stage"], run["label"]): run for run in RUNS}
SOURCES = DATA["sources"]
CONTENTS = SOURCES["contents"]
STYLES = SOURCES["styles"]
CONTENT_NAMES = {x["id"]: x["name"] for x in CONTENTS}
STYLE_NAMES = {x["id"]: x["name"] for x in STYLES}

SITE_URL = "https://123456789awdrgy.github.io/ai-painting/"
REPO_URL = "https://github.com/123456789awdrgy/ai-painting"
PREVIOUS = [
    ("MLP 学 XOR", "https://123456789awdrgy.github.io/mlp-xor/"),
    ("语音识别", "https://123456789awdrgy.github.io/asr-demo/"),
]

CREDITS = {
    "tuebingen": {
        "display": "图宾根内卡河畔",
        "credit": "Rabe! / Wikimedia Commons / CC BY-SA 3.0",
        "short": "Rabe! · CC BY-SA 3.0",
        "url": "https://commons.wikimedia.org/wiki/File:T%C3%BCbingen_-_Neckarfront_01.JPG",
    },
    "cat": {
        "display": "雪地里的猫",
        "credit": "Von.grzanka / Wikimedia Commons / CC BY-SA 3.0",
        "short": "Von.grzanka · CC BY-SA 3.0",
        "url": "https://commons.wikimedia.org/wiki/File:Felis_catus-cat_on_snow.jpg",
    },
    "pearl": {
        "display": "戴珍珠耳环的少女",
        "credit": "Johannes Vermeer / Wikimedia Commons / 公有领域",
        "short": "Vermeer · 公有领域",
        "url": "https://commons.wikimedia.org/wiki/File:Girl_with_a_Pearl_Earring.jpg",
    },
    "earthrise": {
        "display": "地球升起",
        "credit": "NASA / Bill Anders, Apollo 8 / Wikimedia Commons / 公有领域",
        "short": "NASA / Bill Anders · 公有领域",
        "url": "https://commons.wikimedia.org/wiki/File:NASA-Apollo8-Dec24-Earthrise.jpg",
    },
    "starry": {
        "display": "《星夜》",
        "credit": "Vincent van Gogh, 1889 / Wikimedia Commons / 公有领域",
        "short": "梵高 · 1889 · 公有领域",
        "url": "https://commons.wikimedia.org/wiki/File:Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg",
    },
    "wave": {
        "display": "《神奈川冲浪里》",
        "credit": "Katsushika Hokusai, 1831 / Wikimedia Commons / 公有领域",
        "short": "葛饰北斋 · 1831 · 公有领域",
        "url": "https://commons.wikimedia.org/wiki/File:Great_Wave_off_Kanagawa2.jpg",
    },
    "scream": {
        "display": "《呐喊》",
        "credit": "Edvard Munch, 1893 / Wikimedia Commons / 公有领域",
        "short": "蒙克 · 1893 · 公有领域",
        "url": "https://commons.wikimedia.org/wiki/File:The_Scream.jpg",
    },
    "kandinsky": {
        "display": "《构成第八号》",
        "credit": "Wassily Kandinsky, 1923 / Wikimedia Commons / 公有领域",
        "short": "康定斯基 · 1923 · 公有领域",
        "url": "https://commons.wikimedia.org/wiki/File:Vassily_Kandinsky,_1923_-_Composition_8,_huile_sur_toile,_140_cm_x_201_cm,_Mus%C3%A9e_Guggenheim,_New_York.jpg",
    },
}

WEIGHT_RUNS = [RUN_BY_KEY[("weights", label)] for label in ("1e4", "1e5", "5e5", "2e6")]
CONTENT_LAYER_RUNS = [RUN_BY_KEY[("content_layers", x)] for x in ("relu2_2", "relu3_2", "relu4_2", "relu5_2")]
STYLE_LAYER_RUNS = [RUN_BY_KEY[("style_layers", x)] for x in ("shallow", "all", "deep")]
MIX_RUNS = [RUN_BY_KEY[("mix", f"{n:03d}")] for n in (0, 25, 50, 75, 100)]
TRACE = RUN_BY_KEY[("trace", "tuebingen_starry")]
HERO = RUN_BY_KEY[("hero", "tuebingen_starry")]
GALLERY = [RUN_BY_KEY[("gallery", f"{c['id']}_{s['id']}")] for c in CONTENTS for s in STYLES]

GALLERY_SECONDS = statistics.mean(float(r["seconds"]) for r in GALLERY)
LOW_RES_PEAK = max(
    float(r["peak_gpu_mb"] or 0) for r in RUNS
    if tuple(r["config"].get("image_size", ())) == (480, 360)
)
TRACE_FINAL = TRACE["final"]
TRACE_FIRST = TRACE["loss_history"][0]
STYLE_W = float(TRACE["config"]["style_weight"])


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def scientific(value: float) -> str:
    exponent = int(math.floor(math.log10(value)))
    mantissa = value / (10 ** exponent)
    if abs(mantissa - 1.0) < 1e-9:
        return f"10<sup>{exponent}</sup>"
    return f"{mantissa:g}×10<sup>{exponent}</sup>"


def chart_svg() -> str:
    history = TRACE["loss_history"]
    steps = [float(h["step"]) for h in history]
    content = [float(h["content"]) for h in history]
    style_c = [STYLE_W * float(h["style"]) for h in history]
    total = [float(h["total"]) for h in history]

    width, height = 620, 374
    left, right, top, bottom = 48, 18, 20, 42
    plot_w = width - left - right
    plot_h = height - top - bottom
    xmin, xmax = 0.0, max(steps)
    vmax = max(max(content), max(style_c), max(total))
    raw = vmax / 5.0
    magnitude = 10 ** math.floor(math.log10(raw))
    step = 1.0 * magnitude
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if mult * magnitude >= raw:
            step = mult * magnitude
            break
    ymax = math.ceil(vmax / step) * step
    if ymax <= 0:
        ymax = 1.0
    ticks = []
    value = 0.0
    while value <= ymax + step / 1000:
        ticks.append(value)
        value += step

    def sx(step_value: float) -> float:
        return left + (step_value - xmin) / (xmax - xmin) * plot_w

    def sy(value: float) -> float:
        return top + plot_h - (value / ymax) * plot_h

    def path(values: Iterable[float]) -> str:
        vals = list(values)
        return " ".join(
            ("M" if i == 0 else "L") + f"{sx(step):.1f},{sy(val):.1f}"
            for i, (step, val) in enumerate(zip(steps, vals))
        )

    y_ticks = "".join(
        f'<line class="grid" x1="{left}" y1="{sy(t):.1f}" x2="{left + plot_w}" y2="{sy(t):.1f}"/>'
        f'<text class="tick" x="{left - 9}" y="{sy(t) + 3.5:.1f}" text-anchor="end">{t:.1f}</text>'
        for t in ticks
    )
    x_ticks = []
    for t in (1, 100, 200, 300):
        if t > xmax:
            continue
        x_ticks.append(
            f'<line class="x-tick" x1="{sx(t):.1f}" y1="{top + plot_h}" x2="{sx(t):.1f}" y2="{top + plot_h + 4}"/>'
            f'<text class="tick" x="{sx(t):.1f}" y="{top + plot_h + 19}" text-anchor="middle">{t:g}</text>'
        )
    title_text = (
        f"从第 1 步到第 300 步，内容损失从 {content[0]:.2f} 变为 {content[-1]:.2f}，"
        f"β 倍风格损失从 {style_c[0]:.2f} 变为 {style_c[-1]:.2f}，"
        f"总损失从 {total[0]:.2f} 变为 {total[-1]:.2f}。"
    )
    return f'''<svg class="loss-chart" viewBox="0 0 {width} {height}" role="img" aria-labelledby="loss-title loss-desc">
  <title id="loss-title">图宾根 × 星夜的损失曲线</title>
  <desc id="loss-desc">{esc(title_text)}</desc>
  <g>{y_ticks}</g>
  <g>{''.join(x_ticks)}</g>
  <line class="axis-line" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>
  <text class="axis-label" x="{left}" y="12">损失</text>
  <text class="axis-label" x="{left}" y="{height - 7}">步数</text>
  <path class="line-total" d="{path(total)}"/>
  <path class="line-content" d="{path(content)}"/>
  <path class="line-style" d="{path(style_c)}"/>
  <circle class="dot-content" cx="{sx(steps[-1]):.1f}" cy="{sy(content[-1]):.1f}" r="3"/>
  <circle class="dot-style" cx="{sx(steps[-1]):.1f}" cy="{sy(style_c[-1]):.1f}" r="3"/>
  <circle class="dot-total" cx="{sx(steps[-1]):.1f}" cy="{sy(total[-1]):.1f}" r="3"/>
</svg>'''


def gallery_cards() -> str:
    cards = []
    for content in CONTENTS:
        for style in STYLES:
            run = RUN_BY_KEY[("gallery", f"{content['id']}_{style['id']}")]
            alt = f"{content['name']}，参照《{style['name']}》风格迁移后的结果"
            caption = f"内容：{content['name']}。风格：《{style['name']}》。480×360，L-BFGS 300 步。"
            cards.append(
                f'''<figure class="art-card" data-style="{esc(style['id'])}">
  <a class="art-link" href="{esc(run['out'])}" data-caption="{esc(caption)}">
    <div class="art-frame"><img src="{esc(run['out'])}" width="480" height="360" alt="{esc(alt)}" loading="lazy" decoding="async"></div>
  </a>
  <figcaption><span class="art-title">{esc(content['name'])}</span><span class="art-style">×《{esc(style['name'])}》</span></figcaption>
</figure>'''
            )
    return "\n".join(cards)


def filters_html() -> str:
    counts = {style["id"]: 4 for style in STYLES}
    buttons = [
        '<button class="filter-btn" type="button" data-filter="all" aria-pressed="true">全部 <span class="mono">16</span></button>'
    ]
    for style in STYLES:
        buttons.append(
            f'<button class="filter-btn" type="button" data-filter="{esc(style["id"])}" aria-pressed="false">'
            f'{esc(style["name"])} <span class="mono">{counts[style["id"]]}</span></button>'
        )
    return "\n".join(buttons)


def weight_strip() -> str:
    captions = {
        "1e4": ("几乎还是原图", "内容损失最低；只在树叶和天空上留了浅纹。"),
        "1e5": ("轻微上色", "线条仍是照片的线条，笔触开始出现。"),
        "5e5": ("本页默认", "房子、水面和倒影都还在，窗框和树冠被笔触改写。"),
        "2e6": ("风格更重", "蓝色和黄色压过来，窗户、树叶和河岸的细节更碎。"),
    }
    items = []
    for run in WEIGHT_RUNS:
        title, note = captions[run["label"]]
        beta = float(run["config"]["style_weight"])
        items.append(
            f'<figure><img src="{esc(run["out"])}" width="480" height="360" alt="β = {beta:,.0f} 的图宾根风格迁移结果" loading="lazy" decoding="async">'
            f'<figcaption><b>β = {scientific(beta)}　{esc(title)}</b>{esc(note)}</figcaption></figure>'
        )
    return "\n".join(items)


def weight_table() -> str:
    rows = []
    for run in WEIGHT_RUNS:
        cfg = run["config"]
        beta = float(cfg["style_weight"])
        style_part = beta * float(run["final"]["style"])
        cls = ' class="highlight"' if abs(beta - 5e5) < 1 else ""
        rows.append(
            f'<tr{cls}><td class="num">β = {scientific(beta)}</td>'
            f'<td class="num">{num(float(run["final"]["content"]), 3)}</td>'
            f'<td class="num">{float(run["final"]["style"]):.2e}</td>'
            f'<td class="num">{num(style_part, 3)}</td>'
            f'<td class="num">{num(float(run["final"]["total"]), 3)}</td></tr>'
        )
    return "\n".join(rows)


def content_layer_strip() -> str:
    captions = {
        "relu2_2": "最保守。窗框、树叶边缘和倒影都保留得多。",
        "relu3_2": "笔触比 relu2_2 多，整体仍然贴着原图。",
        "relu4_2": "本页默认。房子还在，屋顶、树冠和河面改成了短笔触。",
        "relu5_2": "构图还认得出，局部细节让给了纹理。",
    }
    items = []
    for run in CONTENT_LAYER_RUNS:
        layer = run["label"]
        items.append(
            f'<figure><img src="{esc(run["out"])}" width="480" height="360" alt="内容层 {esc(layer)} 的风格迁移结果" loading="lazy" decoding="async">'
            f'<figcaption><b><code>{esc(layer)}</code></b>{esc(captions[layer])}</figcaption></figure>'
        )
    return "\n".join(items)


def content_layer_table() -> str:
    rows = []
    for run in CONTENT_LAYER_RUNS:
        layer = run["label"]
        cls = ' class="highlight"' if layer == "relu4_2" else ""
        rows.append(
            f'<tr{cls}><td><code>{esc(layer)}</code></td>'
            f'<td class="num">{num(float(run["final"]["content"]), 3)}</td>'
            f'<td class="num">{float(run["final"]["style"]):.2e}</td>'
            f'<td class="num">{num(float(run["final"]["total"]), 3)}</td></tr>'
        )
    return "\n".join(rows)


def style_layer_strip() -> str:
    captions = {
        "shallow": ("relu1_1 + relu2_1", "蓝灰色覆盖更广，笔触细碎，建筑轮廓还在。"),
        "all": ("relu1_1 … relu5_1", "深蓝阴影、浅色屋顶和长笔触同时出现。"),
        "deep": ("relu4_1 + relu5_1", "颜色更接近原图，彩色碎笔触和天空的旋涡更醒目。"),
    }
    items = []
    for run in STYLE_LAYER_RUNS:
        label, note = captions[run["label"]]
        items.append(
            f'<figure><img src="{esc(run["out"])}" width="480" height="360" alt="{esc(label)} 的风格迁移结果" loading="lazy" decoding="async">'
            f'<figcaption><b>{esc(label)}</b>{esc(note)}</figcaption></figure>'
        )
    return "\n".join(items)


def trace_frames() -> list[dict]:
    steps = [1, 5, 20, 50, 100, 200, 300]
    notes = {
        1: "还几乎是一张照片，笔触先出现在树叶和天空的细小边缘。",
        5: "树冠和水面开始出现细纹，房子没有动。",
        20: "天空的短笔触成形，屋顶和窗框仍然清楚。",
        50: "水面的倒影、树梢和墙面的纹理都被改写。",
        100: "蓝色和黄色开始压到建筑上，细节变粗。",
        200: "轮廓稳定，笔触继续盖过窗户和树叶。",
        300: "最终结果。",
    }
    frames = [
        {
            "src": "assets/img/source/content_tuebingen.jpg",
            "label": "原图",
            "note": "优化从这个画面加少量噪声开始。",
            "alt": "图宾根内卡河畔，原始内容图",
        }
    ]
    for step in steps:
        path = f"assets/img/results/trace/frames/step_{step:04d}.jpg"
        frames.append(
            {
                "src": path,
                "label": f"第 {step} 步",
                "note": notes[step],
                "alt": f"图宾根 × 星夜，第 {step} 步",
            }
        )
    return frames


def mix_frames() -> list[dict]:
    frames = []
    for run in MIX_RUNS:
        lam = float(run["mix_lambda"])
        if abs(lam - 0) < 1e-9:
            note = "只有《星夜》的 Gram。"
        elif abs(lam - 0.25) < 1e-9:
            note = "75%《星夜》 + 25%《神奈川冲浪里》。"
        elif abs(lam - 0.5) < 1e-9:
            note = "两边各一半。"
        elif abs(lam - 0.75) < 1e-9:
            note = "25%《星夜》 + 75%《神奈川冲浪里》。"
        else:
            note = "只有《神奈川冲浪里》的 Gram。"
        frames.append(
            {
                "src": run["out"],
                "label": f"λ = {lam:.2f}",
                "note": note,
                "alt": f"图宾根 ×（星夜与神奈川冲浪里的 Gram 混合），λ={lam:.2f}",
            }
        )
    return frames


def source_cards(kind: str, items: list[dict]) -> str:
    cards = []
    for item in items:
        credit = CREDITS[item["id"]]
        image_src = f"assets/img/source/{kind}_{item['id']}.jpg"
        cards.append(
            f'''<figure class="source-card">
  <a href="{esc(credit['url'])}" target="_blank" rel="noopener"><img src="{esc(image_src)}" alt="{esc(credit['display'])}" loading="lazy" decoding="async"></a>
  <figcaption><b>{esc(credit['display'])}</b>{esc(credit['short'])}</figcaption>
</figure>'''
        )
    return "\n".join(cards)


def facts_html() -> str:
    peak_text = f"{LOW_RES_PEAK:.0f} MB"
    return f'''<div class="fact-grid">
  <div class="fact"><b>{len(RUNS)}</b><span>次独立优化（主页对比图、16 张结果、过程帧和全部对照都算在内）</span></div>
  <div class="fact"><b>{GALLERY_SECONDS:.1f} s</b><span>16 张结果图的平均耗时；300 步，含 VGG 权重加载</span></div>
  <div class="fact"><b>{peak_text}</b><span>480×360 单次运行的显存峰值（所有 480×360 运行里的最大值）</span></div>
  <div class="fact"><b>300</b><span>L-BFGS 步；每张图从内容图重新开始，不训练风格网络</span></div>
</div>'''


def code_runs_text() -> str:
    gpu = DATA["environment"].get("gpu_name") or "CPU"
    torch_version = DATA["environment"].get("torch")
    return (
        f"本页的结果由 {esc(gpu)} 生成，PyTorch {esc(torch_version)}，"
        f"Python 3.12，torchvision 0.24.1。每张图 {TRACE['config']['iterations']} 步，"
        f"种子 {TRACE['config']['seed']}。"
    )


def main() -> None:
    trace_slider = trace_frames()
    mix_slider = mix_frames()
    slider_data = {"traceFrames": trace_slider, "mixFrames": mix_slider}

    trace_final_src = 'assets/img/results/trace/frames/step_0300.jpg'
    trace_final_label = next(f["label"] for f in trace_slider if f["src"] == trace_final_src)
    trace_final_note = next(f["note"] for f in trace_slider if f["src"] == trace_final_src)
    mix_current = next(f for f in mix_slider if f["src"] == "assets/img/results/mix/mix_050.jpg")

    total_first = TRACE_FIRST["total"]
    content_first = TRACE_FIRST["content"]
    style_first_part = STYLE_W * TRACE_FIRST["style"]
    total_final = TRACE_FINAL["total"]
    content_final = TRACE_FINAL["content"]
    style_final_part = STYLE_W * TRACE_FINAL["style"]
    content_peak = max(float(h["content"]) for h in TRACE["loss_history"])

    page = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>让照片向一幅画靠近 | 风格迁移 · AI绘画大师</title>
<meta name="description" content="用预训练的 VGG-19 实现神经风格迁移：4 张内容图 × 4 种风格、风格权重与网络层的对照、训练过程、失败案例和代码。">
<meta name="theme-color" content="#f4f1ea">
<link rel="canonical" href="{SITE_URL}">
<meta property="og:type" content="website">
<meta property="og:title" content="让照片向一幅画靠近 | 风格迁移">
<meta property="og:description" content="用 VGG-19 的 Gram 矩阵做风格迁移，自己写损失和优化循环。">
<meta property="og:url" content="{SITE_URL}">
<meta property="og:image" content="{SITE_URL}assets/img/hero_tuebingen_starry.jpg">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="assets/img/favicon.svg" type="image/svg+xml">
<link rel="preload" as="image" href="assets/img/hero_tuebingen_starry.jpg">
<link rel="stylesheet" href="assets/css/site.css">
</head>
<body id="top">
<a class="skip-link" href="#main">跳到正文</a>

<nav class="topbar" aria-label="页内导航">
  <div class="wrap topbar-inner">
    <a class="brand" href="#top" aria-label="回到页首">
      <span class="brand-mark" aria-hidden="true">24</span>
      <span class="brand-name">AI绘画大师</span>
    </a>
    <ul class="nav-links">
      <li><a href="#method">方法</a></li>
      <li><a href="#results">结果</a></li>
      <li><a href="#process">过程</a></li>
      <li><a href="#ablation">对照</a></li>
      <li><a href="#mix">混合</a></li>
      <li><a href="#limits">边界</a></li>
      <li><a href="#code">复现</a></li>
      <li><a href="#refs">参考</a></li>
    </ul>
  </div>
</nav>

<header class="hero">
  <div class="wrap hero-grid">
    <div class="hero-copy">
      <div class="hero-kicker">
        <span>人工智能通识 · 选题研究</span><span class="sep" aria-hidden="true"></span><span>24 AI绘画大师</span>
      </div>
      <h1>让照片<br>向<em>一幅画</em>靠近</h1>
      <p class="hero-sub">用预训练的 VGG-19 做风格迁移。内容图提供物体和构图，风格图提供颜色、纹理与笔触。改的是输出图像的像素，不是网络权重。</p>
      <p class="hero-note">我按 Gatys 等人 2015 年的目标函数写了一遍，没有调用现成的风格迁移库，也没有训练风格网络。下面把 16 张结果、参数对照和失败的地方一起放出来。</p>
      <ul class="meta-row" aria-label="实验规模">
        <li>4 × 4 内容与风格</li>
        <li>300 步 / 张</li>
        <li>β = 5×10<sup>5</sup></li>
        <li>VGG-19 冻结</li>
      </ul>
    </div>
    <figure class="hero-figure">
      <div class="compare" style="--pos:45">
        <img class="after" src="assets/img/hero_tuebingen_starry.jpg" width="720" height="540" alt="图宾根内卡河畔，参照《星夜》风格迁移后的结果" fetchpriority="high">
        <img class="before" src="assets/img/source/content_tuebingen.jpg" width="800" height="600" alt="图宾根内卡河畔的原始内容图">
        <div class="compare-divider" aria-hidden="true"></div>
        <div class="compare-knob" aria-hidden="true">‹ ›</div>
        <span class="compare-tag left">原图</span>
        <span class="compare-tag right">星夜</span>
      </div>
      <div class="hero-controls">
        <div class="range-row">
          <span class="range-end">原图</span>
          <input class="range" id="compare-range" type="range" min="0" max="100" value="45" aria-label="原图与风格化结果的分界线位置">
          <span class="range-end">风格化</span>
        </div>
        <p class="hero-caption">拖动分界线。内容图：图宾根内卡河畔，Rabe!，CC BY-SA 3.0；风格图：梵高《星夜》，1889。输出 720×540。</p>
      </div>
    </figure>
  </div>
</header>

<main id="main" tabindex="-1">

<section class="section" id="method">
  <div class="wrap">
    <header class="section-head">
      <span class="section-num">01</span>
      <div>
        <p class="section-kicker">方法</p>
        <h2>它不画，它改一张图</h2>
        <p class="aside">唯一的网络是 VGG-19。它的权重来自 ImageNet 分类任务，训练完就被冻住。整页里被反复改的是输出图像 x。这一页只做优化式风格迁移，不涉及从零生成，也没有用扩散模型。</p>
      </div>
    </header>

    <div class="prose">
      <p class="lead">拿一张内容图 c 和一张风格图 s，再拿一张可训练的 x。把三张图送进同一个 VGG-19，取几层特征。内容损失要求 x 的深层特征接近 c；风格损失要求 x 的 Gram 矩阵接近 s。两个损失加权相加，算出梯度，只更新 x 的像素。</p>
      <p>内容层用 <code>relu4_2</code>。这一层已经丢掉了许多像素细节，留下的是物体、位置和整体布局。风格层用 <code>relu1_1</code>、<code>relu2_1</code>、<code>relu3_1</code>、<code>relu4_1</code>、<code>relu5_1</code> 各一层，共五层。每一层把特征图 reshape 成「通道 × 位置」，再乘自己的转置，得到通道与通道之间的相关矩阵。它不关心窗子具体在左还是在右，只记录哪些特征总是一起强。</p>
    </div>

    <div class="flow" role="list" aria-label="风格迁移的四步循环">
      <div class="flow-step" role="listitem"><span class="step-num">Step 01</span><b>三种图，一个网络</b><p>内容图 c、风格图 s、输出图 x 都过 VGG-19。x 从 c 加少量高斯噪声开始。</p></div>
      <div class="flow-arrow" aria-hidden="true">→</div>
      <div class="flow-step" role="listitem"><span class="step-num">Step 02</span><b>比较两种特征</b><p>relu4_2 的激活差算内容损失；五个层的 Gram 矩阵差算风格损失。</p></div>
      <div class="flow-arrow" aria-hidden="true">→</div>
      <div class="flow-step" role="listitem"><span class="step-num">Step 03</span><b>只改像素</b><p>把 α·内容 + β·风格 对 x 求梯度，用 L-BFGS 更新 x。VGG 的权重不动。</p></div>
      <div class="flow-arrow" aria-hidden="true">→</div>
      <div class="flow-step" role="listitem"><span class="step-num">Step 04</span><b>重复 300 次</b><p>每次改完 x，再送回网络读特征。每张输出图都要单独走完这 300 步。</p></div>
    </div>
    <p class="figure-note">流程示意。实现中内容权重 α = 1，风格权重 β = 5×10<sup>5</sup>；风格损失先对五个层取平均，再乘 β。</p>

    <div class="formula" role="math" aria-label="内容损失公式" data-scroll-label="内容损失公式">
      L<sub>content</sub> = 1 / (C·H·W) · Σ<sub>c,h,w</sub> ( F<sup>l</sup>(x)<sub>chw</sub> − F<sup>l</sup>(c)<sub>chw</sub> )<sup>2</sup>，l = relu4_2
      <span class="f-desc">内容损失：x 在 relu4_2 的激活与 c 的均方误差。</span>
    </div>
    <div class="formula" role="math" aria-label="风格损失公式" data-scroll-label="风格损失公式">
      G<sup>l</sup><sub>ij</sub>(x) = 1 / (C·H·W) · Σ<sub>h,w</sub> F<sup>l</sup><sub>ihw</sub>(x) · F<sup>l</sup><sub>jhw</sub>(x)<br>
      L<sub>style</sub> = 1/5 · Σ<sub>l∈S</sub> 1/C<sub>l</sub><sup>2</sup> · Σ<sub>i,j</sub> ( G<sup>l</sup><sub>ij</sub>(x) − G<sup>l</sup><sub>ij</sub>(s) )<sup>2</sup>
      <span class="f-desc">Gram 矩阵：通道之间的相关矩阵；S = {{relu1_1, relu2_1, relu3_1, relu4_1, relu5_1}}。</span>
    </div>
    <div class="formula" role="math" aria-label="总损失公式" data-scroll-label="总损失公式">
      L = L<sub>content</sub> + β · L<sub>style</sub>，α = 1，β = 5×10<sup>5</sup>
      <span class="f-desc">数值只在本实现内有比较意义；不同归一化会改变损失尺度，不能直接对照论文表格。</span>
    </div>

    <div class="table-wrap" data-scroll-label="VGG-19 层用途表">
      <table class="data">
        <thead><tr><th>用途</th><th>层</th><th>比较对象</th><th>通道数</th></tr></thead>
        <tbody>
          <tr><td>内容</td><td><code>relu4_2</code></td><td>特征激活 F</td><td>512</td></tr>
          <tr><td>风格</td><td><code>relu1_1</code>, <code>relu2_1</code>, <code>relu3_1</code>, <code>relu4_1</code>, <code>relu5_1</code></td><td>Gram 矩阵 G</td><td>64, 128, 256, 512, 512</td></tr>
        </tbody>
      </table>
    </div>
    <p class="t-note">VGG-19 的 features 部分有 20,024,384 个参数；后面的 123,642,856 参数分类器没有用到。权重来自 torchvision 的 <code>VGG19_Weights.IMAGENET1K_V1</code>。</p>

    <figure class="plate gram-plate">
      <div class="gram-pair">
        <div><img src="assets/img/figures/gram_target.jpg" width="512" height="512" alt="《星夜》在 relu3_1 的 Gram 矩阵热图" loading="lazy" decoding="async"><span>目标：风格图《星夜》在 relu3_1 的 Gram</span></div>
        <div><img src="assets/img/figures/gram_output.jpg" width="512" height="512" alt="图宾根 × 星夜输出图在 relu3_1 的 Gram 矩阵热图" loading="lazy" decoding="async"><span>输出：第 300 步结果在同一层的 Gram</span></div>
      </div>
      <figcaption><b>同一层、同一归一化尺度。</b> 横纵轴都是 256 个通道；颜色越深，两个通道的激活相关性越强。风格损失就是让右图接近左图，而不是让两张图片的像素接近。</figcaption>
    </figure>

    <p class="note">它的“风格”是一个操作定义：五层 Gram 矩阵的统计量。两幅不相干的图，Gram 也可能接近；反过来，Gram 接近，也不保证人看着舒服。下一节的图片会一直提醒这件事。</p>
  </div>
</section>

<section class="section" id="results">
  <div class="wrap">
    <header class="section-head">
      <span class="section-num">02</span>
      <div>
        <p class="section-kicker">结果</p>
        <h2>四张内容图，四种风格</h2>
        <p class="aside">点开任意一张看大图。筛选只是按风格收起其它列，图片没有重跑。</p>
      </div>
    </header>

    <p class="lead">16 张图用完全相同的设置：内容层 relu4_2，风格层 relu1_1–relu5_1，α = 1，β = 5×10<sup>5</sup>，L-BFGS 300 步，随机种子 0，输出 480×360。只换内容图和风格图。</p>

    <div class="filters" role="group" aria-label="按风格筛选">
      {filters_html()}
    </div>
    <div class="gallery" id="gallery">
      {gallery_cards()}
    </div>
    <div class="gallery-foot">
      <span>当前显示 <b data-visible-count>16</b> 张</span>
      <span>内容图居中裁成 4:3；风格图缩放到同一尺寸后取 Gram。</span>
    </div>
  </div>
</section>

<section class="section" id="process">
  <div class="wrap">
    <header class="section-head">
      <span class="section-num">03</span>
      <div>
        <p class="section-kicker">过程</p>
        <h2>第 1 步到第 300 步</h2>
        <p class="aside">只留了图宾根 × 星夜这一张的中间帧。拖动看它怎样从照片变成笔触。</p>
      </div>
    </header>

    <p class="lead">从内容图加上标准差 0.005 的高斯噪声开始。第 1 步时内容损失只有 {content_first:.2f}，第 5 步被风格项推到 {content_peak:.2f}，之后回落到 {content_final:.2f}。与此同时，风格项从 {style_first_part:.2f} 降到 {style_final_part:.2f}，把总损失从 {total_first:.2f} 拉到了 {total_final:.2f}。内容项就是被牺牲的那部分。</p>

    <div class="process-grid">
      <div class="slider-panel" data-frame-slider="traceFrames">
        <div class="slider-stage">
          <img src="{trace_final_src}" width="480" height="360" alt="图宾根 × 星夜，第 300 步" loading="lazy" decoding="async">
        </div>
        <div class="slider-controls">
          <div class="range-row">
            <span class="range-end">原图</span>
            <input class="range" type="range" min="0" max="7" value="7" aria-label="训练步数">
            <span class="range-end">300 步</span>
          </div>
        </div>
        <div class="slider-meta"><strong data-slider-label>{esc(trace_final_label)}</strong><span data-slider-note>{esc(trace_final_note)}</span></div>
      </div>

      <figure class="chart-card">
        {chart_svg()}
        <div class="legend" aria-hidden="true">
          <span><i></i>内容损失</span>
          <span><i class="rust"></i>β × 风格损失</span>
          <span><i class="dash"></i>总损失</span>
        </div>
        <figcaption>同一次运行，每 5 步记录一次。第 1 步：内容 {content_first:.2f}，β×风格 {style_first_part:.2f}，总损失 {total_first:.2f}；第 300 步：内容 {content_final:.2f}，β×风格 {style_final_part:.2f}，总损失 {total_final:.2f}。</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="section" id="ablation">
  <div class="wrap">
    <header class="section-head">
      <span class="section-num">04</span>
      <div>
        <p class="section-kicker">对照</p>
        <h2>固定其余，只改一处</h2>
        <p class="aside">所有对照都用图宾根 × 星夜、480×360、300 步、种子 0。每次只改一个设定。</p>
      </div>
    </header>

    <h3>风格权重 β<span class="h3-note">内容层 relu4_2，风格层五层</span></h3>
    <p>β 控制风格项的分量。β=1×10<sup>4</sup> 时，画面几乎还是原图；β=2×10<sup>6</sup> 时，内容损失明显变大，窗户和树叶也开始被纹理吃掉。5×10<sup>5</sup> 是看图选的折中，不是算出来的最优解。</p>
    <div class="strip" data-scroll-label="风格权重 β 的四张对照图">
      {weight_strip()}
    </div>
    <div class="table-wrap" data-scroll-label="风格权重对照表">
      <table class="data compact">
        <thead><tr><th>风格权重</th><th>内容损失</th><th>风格损失</th><th>β × 风格</th><th>合计</th></tr></thead>
        <tbody>
          {weight_table()}
        </tbody>
      </table>
    </div>
    <p class="t-note">这是训练目标里的三项，不是独立的图像质量分数。风格损失本身非常小，所以表里保留了科学计数法；β×风格损失才是它进入总损失的份量。</p>

    <h3>内容层<span class="h3-note">β = 5×10<sup>5</sup>，风格层五层</span></h3>
    <p>把内容约束放在更浅的层，x 被允许改动的范围更小，窗框、树叶边缘保留得多；放到更深的层，网络只看高层布局，局部细节就更容易交给风格。</p>
    <div class="strip" data-scroll-label="内容层的四张对照图">
      {content_layer_strip()}
    </div>
    <p class="t-note">四个内容层的损失定义不同，数值不可横向比较，所以这里只放图。浅层的图更贴着原图，不等于它们“更好看”。</p>

    <h3>风格层<span class="h3-note">β = 5×10<sup>5</sup>，内容层 relu4_2</span></h3>
    <p>五层 Gram 的份量在实现里是平均的。只留浅两层时，蓝灰色覆盖更广，笔触细；只留深两层时，绿色和米色保留得更多，碎笔触和天空的旋涡更明显；五层一起用，长笔触、暗部蓝色和亮色屋顶同时出现。</p>
    <p class="t-note">注意：五层一起用时每层占 1/5，只留两层时每层占 1/2。这不只是“去掉几层”，也改变了每层的份量。</p>
    <div class="strip three" data-scroll-label="风格层的三张对照图">
      {style_layer_strip()}
    </div>
    <p class="t-note">这三组不是同一目标函数，各自的损失数值不可直接比较，所以这里只放图。</p>

    <div class="callout blue">
      <strong>这些“损失”不是审美评分。</strong> 它们就是优化时用的目标，图变好看了、变怪了，都可能让它们下降。要比较方法，课程里提到的是 LPIPS、FID、ArtFID 这些独立指标，通常还需要一批图和一套固定协议。这里没有算。
    </div>
  </div>
</section>

<section class="section" id="mix">
  <div class="wrap">
    <header class="section-head">
      <span class="section-num">05</span>
      <div>
        <p class="section-kicker">混合</p>
        <h2>两种风格的 Gram，按 λ 混合</h2>
        <p class="aside">内容仍然是图宾根。只把《星夜》和《神奈川冲浪里》的五层 Gram 目标按比例加权。</p>
      </div>
    </header>

    <p class="lead">λ=0 时目标只有《星夜》，λ=1 时只有《神奈川冲浪里》。中间值里，G 是线性混合的，生成图不是把两张成品叠在一起。</p>

    <div class="process-grid mix-grid">
      <div class="slider-panel" data-frame-slider="mixFrames">
        <div class="slider-stage">
          <img src="{mix_current['src']}" width="480" height="360" alt="{esc(mix_current['alt'])}" loading="lazy" decoding="async">
        </div>
        <div class="slider-controls">
          <div class="range-row">
            <span class="range-end">星夜</span>
            <input class="range" type="range" min="0" max="4" value="2" aria-label="星夜与神奈川冲浪里的 Gram 混合比例">
            <span class="range-end">神奈川</span>
          </div>
        </div>
        <div class="slider-meta"><strong data-slider-label>{esc(mix_current['label'])}</strong><span data-slider-note>{esc(mix_current['note'])}</span></div>
      </div>
      <div class="prose mix-copy">
        <p>中间值没有变成“左半张星夜、右半张浪里”的拼接，也没有出现一幅完整的《神奈川冲浪里》。它只是把两边的颜色和纹理统计混在同一张照片里；λ 越大，天空和水面的白线、浅色就越明显。</p>
        <p>这也说明 Gram 里没有“海浪应该在水里”这种约束。它把两边的通道相关性平均起来，剩下的事情交给内容项和优化过程。</p>
        <div class="callout">λ=0、λ=1 与结果区的「图宾根 × 星夜」「图宾根 × 神奈川冲浪里」使用同一组参数；五个取值都是单独重跑的。</div>
      </div>
    </div>
  </div>
</section>

<section class="section" id="limits">
  <div class="wrap">
    <header class="section-head">
      <span class="section-num">06</span>
      <div>
        <p class="section-kicker">边界</p>
        <h2>丢了什么</h2>
        <p class="aside">把图放大看，变化不只是“笔触”。下面的小图左边是原图，右边是生成图。</p>
      </div>
    </header>

    <p class="lead">内容项保的是 relu4_2 的激活，不是像素；风格项保的是五层 Gram，不是语义。窗户框、胡须、眼睛高光这些细结构，既不在内容项的严格约束里，也不在风格项的约束里。</p>

    <div class="pair-grid">
      <figure class="pair">
        <div class="pair-row">
          <img src="assets/img/results/crops/cat_original.jpg" width="160" height="160" alt="雪地里的猫的头部，原图局部" loading="lazy">
          <img src="assets/img/results/crops/cat_wave.jpg" width="160" height="160" alt="雪地里的猫在神奈川冲浪里风格下的头部" loading="lazy">
        </div>
        <figcaption><span class="tagline">Crop 01</span><b>猫的脸 × 神奈川冲浪里。</b> 轮廓还在，眼睛里原来的高光和胡须被浪花状的纹理改写。</figcaption>
      </figure>
      <figure class="pair">
        <div class="pair-row">
          <img src="assets/img/results/crops/pearl_original.jpg" width="220" height="220" alt="戴珍珠耳环的少女的面部，原图局部" loading="lazy">
          <img src="assets/img/results/crops/pearl_kandinsky.jpg" width="220" height="220" alt="戴珍珠耳环的少女在构成第八号风格下的面部" loading="lazy">
        </div>
        <figcaption><span class="tagline">Crop 02</span><b>少女的脸 × 构成第八号。</b> 五官仍能认出来，但脸上的阴影被黑色直线切开，结构被重新组织。</figcaption>
      </figure>
    </div>

    <div class="prose">
      <h3>它没有理解的东西</h3>
      <p>Gram 是特征通道的二阶统计。它不知道哪些通道属于眼睛、哪些属于海浪，也没有对象、区域或因果的概念。<a href="https://zhumy.github.io/Introduction_to_Artificial_Intelligence/#chapter-24" target="_blank" rel="noopener">课程第 24 章</a>提到的 StyleGallery 这类工作会额外做语义对应，减少把画风错贴到不该贴的地方；我没有实现。</p>
      <p>它也不是一个通用的“风格”评分器。参考图选得偏、内容裁得紧、β 一大，结果就会变。换一张训练集之外的参考画，VGG 特征靠不靠得住，需要另测。</p>

      <h3>我没有做的评估</h3>
      <p>没有算 LPIPS、FID 或 ArtFID，也没有做人工评分。单张图的 FID 需要参考分布，几张图的统计更说明不了什么。前文用来比较的数字只有训练目标的损失和运行时间；它们能说明优化有没有按目标走，不能证明结果好看。</p>

      <h3>版权与用途</h3>
      <p>这个实验用的都是公有领域作品或 CC BY-SA 3.0 照片，逐张署名放在下一节。风格迁移本身不区分这些：拿在世画家的作品做参考，或者把某个人的脸改到认不出，涉及的问题不在代码里。课程作业能做的展示，不等于可以这样公开用别人的作品或身份。</p>
    </div>
  </div>
</section>

<section class="section" id="code">
  <div class="wrap">
    <header class="section-head">
      <span class="section-num">07</span>
      <div>
        <p class="section-kicker">代价与复现</p>
        <h2>300 步，一次只优化一张图</h2>
        <p class="aside">不用训练风格模型，代价是每次生成都要反复调用 VGG-19 做前向和反向，优化 300 个 L-BFGS 外层步骤。下面是本页的实测数字。</p>
      </div>
    </header>

    {facts_html()}
    <p class="t-note">数字来自本页 {len(RUNS)} 次生成的记录；单张耗时含 VGG-19 权重加载（约 1 秒）。首页那幅 720×540 的图单独跑了一次，耗时 {float(HERO['seconds']):.1f} 秒，峰值显存 {float(HERO['peak_gpu_mb'] or 0):.0f} MB。CPU 也能运行同一份代码，只是明显更慢。</p>

    <div class="prose">
      <p>实现只在两个地方用了外部库：torchvision 提供 VGG-19 的结构和 ImageNet 预训练权重，PyTorch 提供自动微分和 L-BFGS。损失、Gram 矩阵、图像准备和实验脚本都在本仓库里。</p>
    </div>

    <pre class="code" data-scroll-label="Gram 矩阵与风格损失代码"><span class="c"># Gram 矩阵与风格损失（style_transfer.py）</span>
<span class="k">def</span> gram_matrix(features):
    b, c, h, w = features.shape
    flat = features.view(b, c, h * w)
    <span class="k">return</span> torch.bmm(flat, flat.transpose(1, 2)) / (c * h * w)

<span class="k">def</span> style_loss(generated, target):
    <span class="k">return</span> torch.nn.functional.mse_loss(gram_matrix(generated), target)

<span class="c"># 总损失：内容项来自 relu4_2，风格项是五层 Gram 损失的平均</span>
total = content_weight * content_loss(feats[<span class="s">"relu4_2"</span>], content_feats) \\
        + style_weight * sum(style_losses) / len(style_losses)</pre>

    <p class="note">运行一次（内容图、风格图和输出路径换成你自己的）：</p>
    <pre class="code" data-scroll-label="单张图运行命令">python style_transfer.py --content source/tuebingen.jpg --style source/starry.jpg --out output.jpg --iterations 300 --style-weight 500000</pre>
    <p class="note">重跑本页全部实验：</p>
    <pre class="code" data-scroll-label="重跑全部实验命令">python experiments.py --stage all</pre>

    <p class="note">{code_runs_text()}</p>

    <div class="link-row">
      <a class="pill-link" href="style_transfer.py">style_transfer.py <span class="mono">核心实现</span></a>
      <a class="pill-link" href="experiments.py">experiments.py <span class="mono">全部实验</span></a>
      <a class="pill-link" href="results.json">results.json <span class="mono">原始记录</span></a>
      <a class="pill-link" href="README.md">README.md <span class="mono">说明</span></a>
      <a class="pill-link" href="{REPO_URL}" target="_blank" rel="noopener">GitHub <span class="mono">仓库</span></a>
    </div>
  </div>
</section>

<section class="section" id="refs">
  <div class="wrap">
    <header class="section-head">
      <span class="section-num">08</span>
      <div>
        <p class="section-kicker">来源与参考</p>
        <h2>素材、论文和课程</h2>
        <p class="aside">图片来自 Wikimedia Commons；论文列在最后。处理在本地完成，输入图没有交给任何在线风格迁移服务。</p>
      </div>
    </header>

    <div class="ref-section">
      <h3>内容图</h3>
      <div class="source-grid">
        {source_cards("content", CONTENTS)}
      </div>
    </div>
    <div class="ref-section">
      <h3>风格图</h3>
      <div class="source-grid">
        {source_cards("style", STYLES)}
      </div>
    </div>
    <p class="credit-note">内容图居中裁成 4:3，风格图缩放到 480×360 后送入 VGG；网页缩略图另做了缩放。Tübingen 与猫的照片按 <a href="https://creativecommons.org/licenses/by-sa/3.0/" target="_blank" rel="noopener">CC BY-SA 3.0</a> 署名；其余素材为公有领域。含 CC BY-SA 输入的生成图按其许可提供，其余生成图仅用于本课程作业展示。</p>

    <div class="ref-section">
      <h3>参考</h3>
      <ol class="refs">
        <li>课程页面：<a href="https://zhumy.github.io/Introduction_to_Artificial_Intelligence/#chapter-24" target="_blank" rel="noopener">《人工智能通识》第 24 章「AI绘画大师」</a>。<span class="ref-note">本页的选题来源。</span></li>
        <li>Gatys, Ecker &amp; Bethge (2015). <i>A Neural Algorithm of Artistic Style</i>. arXiv:1508.06576. <a href="https://arxiv.org/abs/1508.06576" target="_blank" rel="noopener">arxiv.org/abs/1508.06576</a></li>
        <li>Gatys, Ecker &amp; Bethge (2016). <i>Image Style Transfer Using Convolutional Neural Networks</i>. CVPR 2016.</li>
        <li>Johnson, Alahi &amp; Fei-Fei (2016). <i>Perceptual Losses for Real-Time Style Transfer and Super-Resolution</i>. ECCV 2016. <a href="https://arxiv.org/abs/1603.08155" target="_blank" rel="noopener">arxiv.org/abs/1603.08155</a></li>
        <li>Ulyanov et al. (2016). <i>Texture Networks: Feed-forward Synthesis of Textures and Stylized Images</i>. ICML 2016. <a href="https://arxiv.org/abs/1603.03417" target="_blank" rel="noopener">arxiv.org/abs/1603.03417</a></li>
        <li>Huang &amp; Belongie (2017). <i>Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization</i>. ICCV 2017. <a href="https://arxiv.org/abs/1703.06868" target="_blank" rel="noopener">arxiv.org/abs/1703.06868</a></li>
        <li>Deng et al. (2022). <i>StyTr2: Image Style Transfer with Transformers</i>. CVPR 2022. <a href="https://arxiv.org/abs/2105.14576" target="_blank" rel="noopener">arxiv.org/abs/2105.14576</a></li>
        <li>Zhang et al. (2018). <i>The Unreasonable Effectiveness of Deep Features as a Perceptual Metric</i>. CVPR 2018. <a href="https://arxiv.org/abs/1801.03924" target="_blank" rel="noopener">arxiv.org/abs/1801.03924</a></li>
        <li>Wright &amp; Ommer (2022). <i>ArtFID: Quantitative Evaluation of Neural Style Transfer</i>. <a href="https://arxiv.org/abs/2207.12280" target="_blank" rel="noopener">arxiv.org/abs/2207.12280</a></li>
        <li>Chung et al. (2024). <i>Style Injection in Diffusion: A Training-free Approach for Adapting Large-scale Diffusion Models for Style Transfer</i>. CVPR 2024. <a href="https://openaccess.thecvf.com/content/CVPR2024/papers/Chung_Style_Injection_in_Diffusion_A_Training-free_Approach_for_Adapting_Large-scale_CVPR_2024_paper.pdf" target="_blank" rel="noopener">CVPR 2024 论文</a></li>
      </ol>
    </div>
  </div>
</section>

</main>

<footer class="site-footer">
  <div class="wrap footer-grid">
    <div class="footer-col">
      <p class="footer-title">人工智能通识 · 选题研究</p>
      <p>第 24 个选题「AI绘画大师」。2026 年 12 月。</p>
    </div>
    <div class="footer-col">
      <p class="footer-title">这个页面</p>
      <p>无外部字体、分析脚本或第三方图片请求。代码与记录在本仓库。</p>
    </div>
    <div class="footer-col">
      <p class="footer-title">其他作业</p>
      <ul class="footer-links">
        <li><a href="{PREVIOUS[0][1]}" target="_blank" rel="noopener">MLP 学 XOR</a></li>
        <li><a href="{PREVIOUS[1][1]}" target="_blank" rel="noopener">语音识别</a></li>
        <li><a href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a></li>
      </ul>
    </div>
  </div>
</footer>

<dialog class="lightbox" id="lightbox" aria-label="查看大图">
  <div class="lightbox-inner">
    <button class="icon-btn lightbox-close" type="button" aria-label="关闭">×</button>
    <div class="lightbox-media"><img alt=""></div>
    <div class="lightbox-bar">
      <div class="lightbox-caption" aria-live="polite"><strong></strong><span></span></div>
      <div class="lightbox-nav">
        <span class="lightbox-count"></span>
        <button class="icon-btn lightbox-prev" type="button" aria-label="上一张">←</button>
        <button class="icon-btn lightbox-next" type="button" aria-label="下一张">→</button>
      </div>
    </div>
  </div>
</dialog>

<script type="application/json" id="slider-data">{json.dumps(slider_data, ensure_ascii=False)}</script>
<script src="assets/js/site.js" defer></script>
</body>
</html>'''

    (ROOT / "index.html").write_text(page, encoding="utf-8")
    print("index.html written", len(page), "characters")


if __name__ == "__main__":
    main()
