import difflib, gc, re, subprocess, tempfile
from pathlib import Path
import numpy as np
import requests

CJK = r"\u4e00-\u9fff"
SR = 16000
SHAPE_TH = 0.55  # độ giống hình để coi là OCR nhìn nhầm
MODEL = "qwen3.5:4b"  # card 4GB: đổi thành qwen3.5:2b


def norm(t):
    return "".join(c for c in t if c.isalnum()).lower()


def read_srt(path, junk):
    b = Path(path).read_bytes()
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        s = b.decode("utf-16")
    else:
        try:
            s = b.decode("utf-8-sig")
        except UnicodeDecodeError:
            s = b.decode("gb18030", errors="replace")
    rows = []
    tm = r"(\d+):(\d+):(\d+)[,.](\d+)"
    for block in re.split(r"\n\s*\n", s.replace("\r", "")):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = re.search(tm + r"\s*-->\s*" + tm, line)
            if m:
                g = m.groups()
                sec = lambda h, mi, se, ms: int(h) * 3600 + int(mi) * 60 + int(se) + float("0." + ms)
                raw = " ".join(lines[i + 1:]).strip()
                text = clean(raw, junk)
                if norm(text):
                    note = "đã xoá ký tự rác" if norm(raw) != norm(text) else ""
                    rows.append(dict(start=sec(*g[:4]), end=sec(*g[4:]), raw=raw,
                                     text=text, heard="", spk="", note=note))
                break
    return rows


def clean(t, junk):
    t = re.sub(r"<[^>]*>|\{[^}]*\}", "", t)
    for j in junk:
        t = t.replace(j, "")
    t = re.sub(r"[|\\/_~^*#@=<>\[\]`]", "", t)
    t = re.sub(rf"(?<=[{CJK}])[A-Za-z](?![A-Za-z])|(?<![A-Za-z])[A-Za-z](?=[{CJK}])", "", t)
    t = re.sub(rf"(?<=[{CJK}，。！？])\s+(?=[{CJK}])", "", t)
    return t.strip()


def extract_audio(media):
    import imageio_ffmpeg, soundfile
    wav = str(Path(tempfile.mkdtemp()) / "audio.wav")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", media, "-vn", "-ac", "1",
                    "-ar", str(SR), wav], check=True, capture_output=True)
    audio, _ = soundfile.read(wav, dtype="float32")
    return wav, audio


def cut(audio, start, end, pad=0.1):
    return audio[max(0, int((start - pad) * SR)):int((end + pad) * SR)]


def dedupe(rows, hear):
    out = []
    for r in rows:
        if out:
            p = out[-1]
            a, b = norm(p["text"]), norm(r["text"])
            short, long = sorted([a, b], key=len)
            similar = difflib.SequenceMatcher(None, a, b).ratio() >= 0.75 or (
                len(short) >= 2 and len(short) >= 0.4 * len(long) and short in long)
            if similar and r["start"] - p["end"] < 1.0:
                heard = norm(hear(p["start"], r["end"]))
                if len(heard) < 1.5 * len(long):  # chỉ nghe thấy nói một lần
                    if len(b) > len(a):
                        p["text"] = r["text"]
                    p["end"] = max(p["end"], r["end"])
                    p["raw"] += " + " + r["raw"]
                    p["note"] = "đã gộp câu đúp"
                    continue
        out.append(r)
    return out


def pitch(seg):
    import librosa
    if len(seg) < 2048:
        return np.nan
    f0 = librosa.yin(seg, fmin=60, fmax=400, sr=SR, frame_length=2048, hop_length=512)
    rms = librosa.feature.rms(y=seg, frame_length=2048, hop_length=512)[0]
    n = min(len(f0), len(rms))
    voiced = f0[:n][rms[:n] > 0.5 * rms[:n].mean()]
    return float(np.median(voiced)) if len(voiced) else np.nan


def assign_speakers(rows, embs, f0):
    """Chia đúng 2 nhóm giọng; nhóm trầm hơn là A (nam)."""
    ok = [i for i, e in enumerate(embs) if e is not None]
    if len(ok) < 2:
        return
    E = np.stack([embs[i] / (np.linalg.norm(embs[i]) + 1e-9) for i in ok])
    p = np.array([f0[i] for i in ok])
    p = np.where(np.isnan(p), np.nanmedian(p) if not np.all(np.isnan(p)) else 160, p)
    dur = np.array([rows[i]["end"] - rows[i]["start"] for i in ok])
    good = np.where(dur >= 0.8)[0]
    if len(good) < 4:
        good = np.arange(len(ok))
    order = good[np.argsort(p[good])]
    k = max(1, len(order) // 3)
    C = np.stack([E[order[:k]].mean(0), E[order[-k:]].mean(0)])
    for _ in range(20):
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        lab = (E[good] @ C.T).argmax(1)
        for j in (0, 1):
            if (lab == j).any():
                C[j] = E[good][lab == j].mean(0)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    sim = E @ C.T
    lab = sim.argmax(1)
    if (lab == 0).any() and (lab == 1).any() and np.median(p[lab == 0]) > np.median(p[lab == 1]):
        lab = 1 - lab
    for n, i in enumerate(ok):
        rows[i]["spk"] = "AB"[lab[n]]
        if abs(sim[n, 0] - sim[n, 1]) < 0.08 or dur[n] < 0.8:
            add_note(rows[i], "kiểm người nói")


def add_note(row, note):
    row["note"] = "; ".join(x for x in (row["note"], note) if x)


def glyph(c):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("L", (64, 64), 0)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 56)
    ImageDraw.Draw(im).text((32, 32), c, font=font, fill=255, anchor="mm")
    v = np.array(im.resize((20, 20), Image.BILINEAR), dtype=float).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-9)


def ask_llm(prev, a, b, nxt):
    prompt = (f"这是一段中文对白字幕。\n上一句：{prev}\n下一句：{nxt}\n"
              f"当前句哪个版本更正确、通顺？只回答一个字母。\nA: {a}\nB: {b}")
    r = requests.post("http://127.0.0.1:11434/api/generate", timeout=180, json={
        "model": MODEL, "prompt": prompt, "stream": False, "think": False,
        "options": {"temperature": 0}})
    r.raise_for_status()
    return r.json()["response"].strip().upper()[:1]


def correct(rows, i, use_llm):
    from pypinyin import lazy_pinyin
    r = rows[i]
    text, heard = r["text"], norm(r["heard"])
    m = re.search(rf"([{CJK}]{{3,}})\1", text)
    if m and heard.count(m.group(1)) == 1:
        text = text.replace(m.group(0), m.group(1))
        add_note(r, "đã bỏ cụm lặp")
    if not heard:
        r["text"] = text
        return add_note(r, "máy không nghe được")
    idx = [k for k, c in enumerate(text) if c.isalnum()]
    o = norm(text)
    sm = difflib.SequenceMatcher(None, o, heard, autojunk=False)
    fixed, alt, ambiguous = list(text), {}, False
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if op != "replace" or i2 - i1 != j2 - j1:
            add_note(r, "thừa/thiếu chữ so với âm thanh")
            continue
        for k, y in zip(range(i1, i2), heard[j1:j2]):
            x = o[k]
            same_py = lazy_pinyin(x) == lazy_pinyin(y)
            looks = float(glyph(x) @ glyph(y)) >= SHAPE_TH
            if looks and not same_py:
                fixed[idx[k]] = y
                add_note(r, f"sửa {x}→{y}")
            elif not (same_py and not looks):
                alt[idx[k]] = y
                ambiguous = True
    result = "".join(fixed)
    if ambiguous:
        cand = "".join(alt.get(k, c) for k, c in enumerate(fixed))
        choice = ""
        if use_llm:
            try:
                choice = ask_llm(rows[i - 1]["text"] if i else "", result, cand,
                                 rows[i + 1]["text"] if i + 1 < len(rows) else "")
            except Exception:
                add_note(r, "không gọi được Ollama")
        if choice == "B":
            result = cand
            add_note(r, "AI chọn theo âm thanh")
        else:
            add_note(r, "chưa chắc, nghe lại")
    r["text"] = result


def process(media, srt, junk, use_llm, log):
    import torch
    from funasr import AutoModel
    rows = read_srt(srt, junk)
    if not rows:
        raise ValueError("Không đọc được câu nào trong file SRT.")
    log("Tách âm thanh...")
    wav, audio = extract_audio(media)
    log("Nạp mô hình nghe...")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    asr = AutoModel(model="paraformer-zh", device=dev, disable_update=True)
    spk = AutoModel(model="cam++", device=dev, disable_update=True)

    def hear(s, e):
        seg = cut(audio, s, e)
        if len(seg) < SR * 0.2:
            return ""
        try:
            return asr.generate(input=seg, fs=SR)[0]["text"].replace(" ", "")
        except Exception:
            return ""

    rows = dedupe(rows, hear)
    embs, f0 = [], []
    for n, r in enumerate(rows, 1):
        log(f"Nghe câu {n}/{len(rows)}")
        r["heard"] = hear(r["start"], r["end"])
        seg = cut(audio, r["start"], r["end"], 0)
        try:
            e = spk.generate(input=seg)[0]["spk_embedding"]
            embs.append(e.detach().cpu().numpy().ravel())
        except Exception:
            embs.append(None)
            add_note(r, "kiểm người nói")
        f0.append(pitch(seg))
    assign_speakers(rows, embs, f0)
    del asr, spk
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for i in range(len(rows)):
        log(f"Sửa câu {i + 1}/{len(rows)}")
        correct(rows, i, use_llm)
    return rows, wav


def write_srt(path, rows):
    def ts(x):
        ms = round(x * 1000)
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
    out = [f"{n}\n{ts(r['start'])} --> {ts(r['end'])}\n"
           f"{r['spk'] + ': ' if r['spk'] else ''}{r['text']}\n" for n, r in enumerate(rows, 1)]
    Path(path).write_text("\n".join(out), encoding="utf-8-sig")
