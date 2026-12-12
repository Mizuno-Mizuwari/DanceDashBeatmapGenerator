#!/usr/bin/env python3
"""
ddgen.py - YouTube URL (or local audio) -> Dance Dash custom song folder

  ダブルクリック(引数なしで起動)するとGUIが開きます。
  コマンドラインからも使えます:
  python ddgen.py "https://www.youtube.com/watch?v=XXXX" --start 0:03 --end 1:44
  python ddgen.py song.mp3 --title "My Song" --artist "Me"

出力フォルダ(info.json / 各難易度.json / song.ogg / cover.png)を
Dance Dash_Data/StreamingAssets/NewDLC/<アルバム>/ 以下などに置いて使います。

依存: Python 3.9+, numpy, scipy, ffmpeg, (URL指定時のみ) yt-dlp
"""
import argparse
import base64
import glob
import json
import os
import re
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
import struct

import numpy as np
from scipy.signal import find_peaks

try:
    import librosa
except Exception:      # 未導入ならscipy版で動く
    librosa = None

# ----------------------------------------------------------------------------
# 定数(提供されたサンプル譜面から読み取った値)
# ----------------------------------------------------------------------------
ORDERS_PER_BEAT = 24          # data.orderCountPerBeat
CELL = 0.918                  # position -> position2D の1マス幅
X0, Y0 = -3.1, -4.33          # position (0,0) の position2D

NT_HAND_L, NT_HAND_R = 6, 7   # 手ノーツ (y>0)
NT_FOOT_L, NT_FOOT_R = 8, 9   # 足ノーツ (y=0)
NT_LINE_L, NT_LINE_R = 12, 13 # 足ロングノーツ
NT_BLOCK = 14                 # 障害物(y=10:頭上 / y=0:床)

SR, N_FFT, HOP = 22050, 1024, 256
FPS = SR / HOP

# 難易度ごとの設定。【方針変更】NPS目標は廃止した。密度は目標値ではなく、
# min_score(候補の閾値)を超えた音楽的な音を置いた結果として曲ごとに決まる (NPSは実測値として出力のみ)。
# hand = 手ノーツの割合の目安, hold = ロングノーツ量, triple = 3本同時の確率,
# jump_events = 「破裂音のあと静かになる」箇所のジャンプブロック数の上限, series = そこでの連続ジャンプ数の上限,
# duck_events = 静かな区間の頭上ブロック数の上限, deep_ys = 深くかがむ頭上ブロック(y<=8)に使う高さ,
# reach = 足の1回の横移動の上限, min_score = これより音の弱い候補は使わない, rep_sim = 繰り返し判定の類似度
DIFFS = {
    "Easy":   dict(key="DD_Easy",   hand=0.00, hold=0.10, triple=0.0,  jump_events=3,  duck_events=1,  tight=0, long_jump=False, duck_multi=False, deep_ys=[],     reach=2, min_score=0.54, rep_sim=0.88),
    "Normal": dict(key="DD_Normal", hand=0.08, hold=0.12, triple=0.0,  jump_events=5,  duck_events=3,  tight=0, long_jump=False, duck_multi=False, deep_ys=[],     reach=2, min_score=0.48, rep_sim=0.88),
    "Hard":   dict(key="DD_Hard",   hand=0.15, hold=0.14, triple=0.0,  jump_events=7,  duck_events=4,  tight=2, long_jump=False, duck_multi=True,  deep_ys=[],     reach=3, min_score=0.36, rep_sim=0.88),
    "Expert": dict(key="DD_Expert", hand=0.22, hold=0.16, triple=0.05, jump_events=9,  duck_events=6,  tight=3, long_jump=True,  duck_multi=True,  deep_ys=[],     reach=3, min_score=0.29, rep_sim=0.88),
    "Master": dict(key="DD_Master", hand=0.30, hold=0.16, triple=0.10, jump_events=12, duck_events=8,  tight=4, long_jump=True,  duck_multi=True,  deep_ys=[8],    reach=4, min_score=0.215, rep_sim=0.88),
    "Legend": dict(key="DD_Legend", hand=0.35, hold=0.18, triple=0.15, jump_events=14, duck_events=10, tight=6, long_jump=True,  duck_multi=True,  deep_ys=[8, 7], reach=4, min_score=0.07, rep_sim=0.88),
}
DIFF_ORDER = ["Easy", "Normal", "Hard", "Expert", "Master", "Legend"]     # 難しい順の逆
# [NPS撤廃] 難易度ごとの「8分裏 (o % 24 == 12) を使うためのスコア下限 (全体最大比)」。
# 閾値 (min_score) だけでは、音の多い曲で全難易度が飽和して差が付かないため、
# 下位難易度ほど裏拍を「音楽的に強い音だけ」に絞ることで、リズムの単純さで差を付ける。
# Easy は裏拍を使わない (4分音符のみ)。いずれも拍頭は min_score の閾値だけで決まる入れ子構造。
OFFBEAT_MIN = {"Easy": 9.9, "Normal": 9.9, "Hard": 0.68, "Expert": 0.46, "Master": 0.20, "Legend": 0.0}
# [足主体] 手は補助: 手ノーツ総数の上限 = 足ノーツ数 × この比率 (+序盤の猶予3)。
# 本作はシャッフルダンス着想のため、足のステップが主役で手は添えるだけにする
HAND_RATIO = {"Easy": 0.0, "Normal": 0.30, "Hard": 0.40, "Expert": 0.50, "Master": 0.60, "Legend": 0.70}
# 同時押しの採用率: 音楽ゲートを通った同時押し候補のうち、実際に同時押しにする割合。
# 低難易度ほど両足同時のような大きな動きを減らし、単発のステップ中心にする
DBL_RATE = {"Easy": 0.30, "Normal": 0.45, "Hard": 0.65, "Expert": 0.80, "Master": 0.90, "Legend": 1.0}
ALL_DIFFS = "Easy,Normal,Hard,Expert,Master,Legend"


# ----------------------------------------------------------------------------
# 入力: YouTube取得 / 音声変換
# ----------------------------------------------------------------------------
def parse_time(s):
    if s is None:
        return None
    parts = [float(p) for p in str(s).split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


# 【exe化対応】sys.executable -m yt_dlp は使わないこと。
# 通常の .py 実行時は sys.executable = python.exe なので動きますが、
# PyInstaller で凍結すると sys.executable = 自分自身の .exe になるため、
# 自分自身に「-m yt_dlp ...」が渡され、argparse が
# "unrecognized arguments: -m --no-playlist --dump-json ..." で落ちます。
# そのため yt_dlp はサブプロセスではなく、ライブラリとして直接呼びます (fetch_youtube 参照)。

_NOWIN = {"creationflags": 0x08000000} if os.name == "nt" else {}   # コンソール窓を出さない


def _app_dir():
    """exe / スクリプト本体のあるフォルダ。
    PyInstaller --onefile では __file__ が AppData/Local/Temp の一時展開先 (_MEIPASS)
    を指してしまうため、凍結時は必ず sys.executable のフォルダを使う。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def default_out_base():
    """出力先未指定時の親フォルダ: 本体のある階層の DDBMGen-out"""
    return os.path.join(_app_dir(), "DDBMGen-out")


def _tool(name):
    """ffmpeg/ffprobe を探す: exe と同じフォルダ → _MEIPASS → PATH の順"""
    bases = []
    if getattr(sys, "frozen", False):
        bases.append(os.path.dirname(os.path.abspath(sys.executable)))
    if hasattr(sys, "_MEIPASS"):
        bases.append(sys._MEIPASS)
    bases.append(os.path.dirname(os.path.abspath(__file__)))
    for b in bases:
        for cand in (os.path.join(b, name + ".exe"), os.path.join(b, name)):
            if os.path.isfile(cand):
                return cand
    return shutil.which(name)


def _resolve_tool(cmd):
    if cmd and cmd[0] in ("ffmpeg", "ffprobe"):
        found = _tool(cmd[0])
        if found:
            return [found] + list(cmd[1:])
    return cmd


def preflight(need_ytdlp):
    missing = []
    for tool in ("ffmpeg", "ffprobe"):
        if _tool(tool) is None:
            missing.append(tool)
    if missing:
        raise RuntimeError("%s が見つかりません。ffmpegをインストールしてPATHに追加してください。\n"
                 "  Windows: winget install ffmpeg  (その後ターミナルを開き直す)" % ", ".join(missing))
    if need_ytdlp:
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            raise RuntimeError("yt-dlp が見つかりません。次を実行してください:\n"
                     "  python -m pip install -U yt-dlp")


def run(cmd, **kw):
    cmd = _resolve_tool(list(cmd))
    p = subprocess.run(cmd, capture_output=True, **_NOWIN, **kw)
    if p.returncode != 0:
        tail = (p.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-8:]
        raise RuntimeError("コマンドが失敗しました: %s\n%s"
                           % (" ".join(str(c) for c in cmd[:5]), "\n".join(tail)))
    return p


def run_stream(cmd, on_line):
    """標準出力を1行ずつ on_line に渡しながら実行する(進捗取得用)"""
    cmd = _resolve_tool(list(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", **_NOWIN)
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-8:]
        on_line(line)
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("コマンドが失敗しました: %s\n%s"
                           % (" ".join(str(c) for c in cmd[:5]), "\n".join(tail)))


def fetch_youtube(url, workdir, on_progress=None):
    """音声・サムネ・メタ情報を取得して (audio_path, thumb_path|None, meta) を返す。
    【exe化対応】yt_dlp を YoutubeDL クラスで直接呼ぶ (サブプロセス化しない)。"""
    from yt_dlp import YoutubeDL

    on_progress = on_progress or (lambda f, t="": None)
    on_progress(0.0, "動画情報を取得中...")
    with YoutubeDL({"noplaylist": True, "quiet": True, "no_warnings": True}) as ydl:
        meta = ydl.extract_info(url, download=False)
    on_progress(0.05, "音声をダウンロード中...")
    best = [0.0]

    def hook(d):
        if d.get("status") != "downloading":
            return
        total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
        done = d.get("downloaded_bytes") or 0
        frac = (done / total) if total else 0.0
        m = re.search(r"(\d+(?:\.\d+)?)%", d.get("_percent_str", "") or "")
        if m:
            frac = max(frac, float(m.group(1)) / 100.0)
        best[0] = max(best[0], min(1.0, frac))   # 単調増加にする
        on_progress(0.05 + 0.85 * best[0], "音声をダウンロード中... %d%%" % (best[0] * 100))

    with YoutubeDL({"noplaylist": True, "format": "bestaudio",
                    "outtmpl": os.path.join(workdir, "raw.%(ext)s"),
                    "progress_hooks": [hook], "quiet": True, "no_warnings": True}) as ydl:
        ydl.download([url])
    on_progress(0.9, "サムネイルを取得中...")
    audio = [p for p in glob.glob(os.path.join(workdir, "raw.*"))][0]
    thumb = None
    try:
        with YoutubeDL({"noplaylist": True, "skip_download": True, "writethumbnail": True,
                        "outtmpl": os.path.join(workdir, "thumb"),
                        "postprocessors": [{"key": "FFmpegThumbnailsConvertor", "format": "png"}],
                        "quiet": True, "no_warnings": True}) as ydl:
            ydl.download([url])
        cands = glob.glob(os.path.join(workdir, "thumb*.png"))
        thumb = cands[0] if cands else None
    except Exception:
        pass
    on_progress(1.0, "取得完了")
    return audio, thumb, meta


def trim_to_ogg(src, dst, start, end):
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", src]
    if end is not None:
        cmd += ["-t", str(end - (start or 0.0))]
    cmd += ["-vn", "-ac", "2", "-c:a", "libvorbis", "-q:a", "6", dst]
    run(cmd)


def audio_duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "csv=p=0", path]).stdout
    return float(out.decode().strip())


def decode_mono(path):
    p = run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
             "-f", "f32le", "-"])
    y = np.frombuffer(p.stdout, dtype=np.float32).copy()
    m = np.abs(y).max()
    return y / m if m > 0 else y


def trim_to_wav(src, dst, start, end):
    """指定区間を、劣化のないwavに切り出す(整形前の作業用)"""
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", src]
    if end is not None:
        cmd += ["-t", str(end - (start or 0.0))]
    cmd += ["-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", dst]
    run(cmd)


def sound_bounds(y, sr=SR, db=-45.0):
    """音のある区間 (開始秒, 終了秒)。ピーク付近の音量から -45dB より小さい部分は無音とみなす"""
    hop = int(sr * 0.02)
    n = len(y) // hop
    if n < 2:
        return 0.0, len(y) / sr
    rms = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1))
    ref = np.percentile(rms, 95)
    if ref <= 0:
        return 0.0, len(y) / sr
    idx = np.flatnonzero(rms >= ref * 10 ** (db / 20))
    if len(idx) == 0:
        return 0.0, len(y) / sr
    return idx[0] * 0.02, (idx[-1] + 1) * 0.02


def shape_audio(wav, dst, t_first, t_last, dur, lead=1.0, tail=1.0):
    """最初の音の前と最後の音の後の無音が、それぞれ約 lead/tail 秒になるよう整形してoggにする。
    足りなければ無音を足し、長すぎれば削る。切り口のプチ音を防ぐため、音の端に短いフェードを入れる。
    戻り値: (削った先頭の秒数, 足した先頭無音, 足した末尾無音)"""
    cut_s = max(0.0, t_first - lead)
    cut_e = min(dur, t_last + tail)
    pad_l = max(0.0, lead - t_first)
    pad_t = max(0.0, tail - (dur - t_last))
    m0, m1 = t_first - cut_s, t_last - cut_s
    f = [f"atrim=start={cut_s:.4f}:end={cut_e:.4f}", "asetpts=PTS-STARTPTS",
         f"afade=t=in:st={m0:.4f}:d=0.005",
         f"afade=t=out:st={max(m0, m1 - 0.03):.4f}:d=0.03"]
    if pad_l > 0:
        ms = int(round(pad_l * 1000))
        f.append(f"adelay={ms}|{ms}")
    if pad_t > 0:
        f.append(f"apad=pad_dur={pad_t:.4f}")
    run(["ffmpeg", "-y", "-v", "error", "-i", wav, "-af", ",".join(f),
         "-c:a", "libvorbis", "-q:a", "6", dst])
    return cut_s, pad_l, pad_t


def detect_fades(y, t_first, t_last, sr=SR):
    """曲頭のフェードイン / 曲末のフェードアウトを検出する。
    判定: 音量が1.5秒以上かけて、ほぼ一方向に、曲の本体の音量の75%まで変化する。
    (ドラムが急に入ってくる「盛り上がり」は、音量の急な段差があるのでフェードとみなさない)
    戻り値: {"in": (開始秒, 全開秒) or None, "out": (全開秒, 終了秒) or None}"""
    res = {"in": None, "out": None}
    hop = int(sr * 0.25)
    n = len(y) // hop
    if n < 12:
        return res
    env = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1))
    i0, i1 = int(t_first / 0.25), min(n, int(np.ceil(t_last / 0.25)))
    if i1 - i0 < 12:
        return res
    cut = int(0.2 * (i1 - i0))
    body = np.median(env[i0 + cut:i1 - cut])
    if body <= 0:
        return res
    maxlen = min(int(40 / 0.25), int(0.4 * (i1 - i0)))

    def scan(seg):
        sm = np.convolve(np.pad(seg, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        up = np.flatnonzero(sm >= 0.75 * body)
        if len(up) == 0:
            return None
        j = int(up[0])
        if j * 0.25 < 1.5 or seg[:2].mean() > 0.3 * body:
            return None
        r = np.corrcoef(np.arange(j + 1), sm[:j + 1])[0, 1]
        if not r >= 0.85 or np.max(np.diff(seg[:j + 1])) > 0.35 * body:
            return None
        return j
    j_in = scan(env[i0:i0 + maxlen])
    if j_in is not None:
        res["in"] = (t_first, t_first + j_in * 0.25)
    j_out = scan(env[max(i0, i1 - maxlen):i1][::-1])
    if j_out is not None:
        res["out"] = (t_last - j_out * 0.25, t_last)
    return res


def write_placeholder_png(path, size=512, rgb=(40, 40, 60)):
    row = b"\x00" + bytes(rgb) * size
    raw = row * size

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


# ----------------------------------------------------------------------------
# 音楽解析 (librosa主体 / 未導入ならscipyで同等処理)
# ----------------------------------------------------------------------------
# 設計: 音源を「打楽器成分(ドラム)」と「和音・旋律成分」に分け、
#   ・ドラム → キック(K) / スネア等(S) の打点
#   ・旋律成分 → 旋律・和音の音の立ち上がり(M)、持続音の長さ(ロングノーツ用)
# だけをノーツの材料にする。どちらにも属さない音(ノイズ/ハイハット/残響)は使わない。
# 全フレームは librosa.stft(center=True) と同じ時間軸: フレーム i の時刻 = i / FPS
ONSET_LAG = 0.0      # 検出ピーク時刻の遅れ補正(秒)。実測で較正した値


class Analysis:
    pass


def _stft_np(y):
    """librosa.stft(center=True, hann) 互換のSTFT。戻り値 (周波数, 時間)"""
    from scipy.signal import get_window
    win = get_window("hann", N_FFT, fftbins=True).astype(np.float32)
    yp = np.pad(y, N_FFT // 2, mode="reflect")
    n = 1 + (len(yp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.fft.rfft(yp[idx] * win, axis=1).T


def _softmask(x, ref, power=2.0):
    xp, rp = x ** power, ref ** power
    return xp / (xp + rp + 1e-12)


def _hpss_np(S, kernel=17, margin=2.0):
    """メディアンフィルタ式HPSS (librosa.decompose.hpss と同じ原理)。(調波, 打楽器)の振幅を返す"""
    from scipy.ndimage import median_filter
    mag = np.abs(S).astype(np.float32)
    h = median_filter(mag, size=(1, kernel), mode="reflect")
    p = median_filter(mag, size=(kernel, 1), mode="reflect")
    return mag * _softmask(h, p * margin), mag * _softmask(p, h * margin)


def _chroma_np(Hm):
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    sel = (freqs >= 100) & (freqs < 5000)
    pc = np.round(12 * np.log2(freqs[sel] / 440.0) + 69).astype(int) % 12
    P2 = Hm[sel] ** 2
    C = np.zeros((12, Hm.shape[1]), np.float32)
    for k in range(12):
        C[k] = P2[pc == k].sum(0)
    return C


def _spectra(y, backend, log):
    """(調波振幅, 打楽器振幅, クロマ, 使用バックエンド名) を返す"""
    want_lb = backend in ("auto", "librosa")
    if backend == "librosa" and librosa is None:
        raise RuntimeError("librosa が見つかりません: python -m pip install -U librosa")
    if want_lb and librosa is not None:
        try:
            S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP)
            H, P = librosa.decompose.hpss(S, kernel_size=17, margin=2.0)
            Hm, Pm = np.abs(H), np.abs(P)
            C = librosa.feature.chroma_stft(S=Hm ** 2, sr=SR, tuning=0.0)
            return Hm, Pm, C, "librosa"
        except Exception as e:   # noqa: BLE001
            if backend == "librosa":
                raise
            log("      (librosaでの解析に失敗したためscipy版で続行: %s)" % e)
    elif want_lb and librosa is None:
        log("      (librosa未導入のためscipy版で解析します。"
            "精度向上には python -m pip install -U librosa)")
    S = _stft_np(y)
    Hm, Pm = _hpss_np(S)
    return Hm, Pm, _chroma_np(Hm), "scipy"


def _norm95(e):
    return e / (np.percentile(e, 95) + 1e-9)


def _band_flux(M, freqs, lo, hi):
    sel = (freqs >= lo) & (freqs < hi)
    L = np.log1p(M[sel] * 50)
    d = np.maximum(0, np.diff(L, axis=1, prepend=L[:, :1]))
    return d.sum(0)


def analyze(y, backend="auto", log=print):
    a = Analysis()
    Hm, Pm, C, a.backend = _spectra(y, backend, log)
    n = Hm.shape[1]
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    a.n, a.fps = n, FPS

    # --- 打楽器: キック(低域) / スネア・クラップ等(中域)。ハイハット帯(>4kHz)は使わない ---
    a.perc_k = _norm95(_band_flux(Pm, freqs, 30, 250))
    a.perc_s = _norm95(_band_flux(Pm, freqs, 250, 4000))
    a.rhythm_env = a.perc_k + a.perc_s

    # --- 旋律・和音: 新しい音の立ち上がり + 音高(クロマ)の変化 ---
    mid = (freqs >= 200) & (freqs < 4000)
    hs = Hm[mid].sum(0)
    a.hs = np.convolve(hs, np.ones(5) / 5, mode="same")           # 調波エネルギー
    a.hs = a.hs / (np.percentile(a.hs, 95) + 1e-9)
    Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    Cs = np.apply_along_axis(lambda r: np.convolve(r, np.ones(3) / 3, mode="same"), 1, Cn)
    Cs = Cs / (np.linalg.norm(Cs, axis=0, keepdims=True) + 1e-9)
    a.chroma = Cs
    k = 3
    nov = np.zeros(n)
    nov[k:-k] = 1 - (Cs[:, 2 * k:] * Cs[:, :-2 * k]).sum(0)         # 前後で和声がどれだけ変わったか
    gate = np.clip(a.hs / 0.25, 0, 1)
    a.harm_o = _norm95(_band_flux(Hm, freqs, 200, 4000)) + 0.7 * _norm95(np.clip(nov, 0, None) * gate)
    a.bass_o = _norm95(_band_flux(Hm, freqs, 60, 250))   # [メロディ本格版] 第二声: 低音 (ベース) の立ち上がり

    # 調波エネルギーの急な立ち上がり(同じ音高の弾き直しや新しい音)。ドラムの混入に強いようエネルギー基準で見る
    from scipy.ndimage import minimum_filter1d
    prev_min = np.concatenate([np.full(6, np.inf), minimum_filter1d(a.hs, 5)[:-6]])[:n]
    a.hs_rise = np.where(np.isfinite(prev_min), a.hs - prev_min, 0.0)

    # --- 旋律の高さ(スペクトル重心) ---
    Hmid = Hm[mid]
    a.cent_h = (Hmid * freqs[mid][:, None]).sum(0) / (Hmid.sum(0) + 1e-9)

    # --- 全体の音量(ブロックを置く場所の判定用): librosa.stft(center=True) と同じフレームのRMS ---
    yp = np.pad(y, N_FFT // 2, mode="reflect")
    fr = np.lib.stride_tricks.sliding_window_view(yp, N_FFT)[::HOP][:n]
    rms = np.sqrt((fr.astype(np.float64) ** 2).mean(1))
    a.loud = rms / (np.percentile(rms, 95) + 1e-9)

    # --- 全帯域・高域を含む急激な立ち上がり(破裂音/クラッシュ/爆発音の検出用) ---
    Sb = np.abs(np.fft.rfft(fr * np.hanning(N_FFT), axis=1)).T
    Lb = np.log1p(30 * Sb)
    fb = np.maximum(0, np.diff(Lb, axis=1, prepend=Lb[:, :1])).sum(0)
    a.burst = fb / (np.percentile(fb, 95) + 1e-9)

    # --- [メロディ本格版] 音高トラッキング: 調波スペクトルから旋律の音符列を取り出す ---
    a.mel_midi, a.melody_notes = _track_melody(Hm, freqs, a.hs, a.hs_rise)
    return a


def _track_melody(Hm, freqs, hs, hs_rise):
    """pYIN と同じ考え方 (候補ピッチごとに倍音の証拠を集め、最も整合するピッチを選ぶ) を
    調波振幅スペクトル Hm 上で実装した音高トラッキング。
    戻り値: (フレーム毎の MIDI 音高 (無声=0), 音符のリスト [{t, midi, dur, strength, rise, interval, phrase_start}])"""
    n = Hm.shape[1]
    midis = np.arange(36, 89)                       # C2..E6
    f0s = 440.0 * 2 ** ((midis - 69) / 12.0)
    harm_w = np.array([1.0, 0.6, 0.4, 0.25])
    bins = np.zeros((len(midis), 4), dtype=int)
    for j, f0 in enumerate(f0s):
        for h in range(4):
            bins[j, h] = int(np.argmin(np.abs(freqs - f0 * (h + 1))))
    S = np.zeros((len(midis), n), dtype=np.float32)  # 倍音和スコア
    for h in range(4):
        S += harm_w[h] * Hm[bins[:, h], :]
    band = (freqs >= 60) & (freqs <= 5000)
    tot = Hm[band].sum(0) + 1e-9
    idx = np.arange(n)
    best = np.argmax(S, axis=0)
    for _ in range(2):   # オクターブ誤りの抑制: 1オクターブ下がほぼ同等なら低い方を採る
        lower = best - 12
        ok = (lower >= 0) & (S[np.clip(lower, 0, len(midis) - 1), idx] >= 0.9 * S[best, idx])
        best = np.where(ok, np.clip(lower, 0, len(midis) - 1), best)
    conf = S[best, idx] / tot
    voiced = (conf >= 0.18) & (hs >= 0.12)
    from scipy.ndimage import median_filter
    midi_sm = median_filter(midis[best].astype(float), size=5, mode="nearest")
    midi_out = np.where(voiced, midi_sm, 0.0)
    # --- 音符分割: 同じ半音が続く区間を1音符とし、同音の再アタック (hs_rise のピーク) で分割 ---
    notes = []
    min_len = max(3, int(0.07 * FPS))               # 約70ms未満は装飾として扱う
    i = 0
    while i < n:
        if midi_out[i] <= 0:
            i += 1
            continue
        j = i
        while j < n and midi_out[j] == midi_out[i]:
            j += 1
        cuts = [i]
        pk, _ = find_peaks(hs_rise[i:j], prominence=0.25, distance=max(3, int(0.09 * FPS)))
        for c in pk:
            cc = i + int(c)
            if cc - cuts[-1] >= min_len and j - cc >= min_len:
                cuts.append(cc)
        cuts.append(j)
        for c0, c1 in zip(cuts, cuts[1:]):
            if c1 - c0 < min_len:
                continue
            notes.append(dict(t=c0 / FPS, midi=int(midi_out[i]), dur=(c1 - c0) / FPS,
                              strength=float(hs[c0:c1].max()),
                              rise=float(hs_rise[c0:c0 + 3].max())))
        i = j
    prev_end = prev_midi = None
    for nt in notes:
        nt["interval"] = 0 if prev_midi is None else nt["midi"] - prev_midi
        nt["phrase_start"] = prev_end is None or (nt["t"] - prev_end) >= 0.35
        prev_end, prev_midi = nt["t"] + nt["dur"], nt["midi"]
    return midi_out, notes


def estimate_tempo(env, bpm_lo=90, bpm_hi=215):
    """コムフィルタで固定BPMと拍位相を推定。(bpm, phase_sec) を返す"""
    flux = env
    env = flux - np.convolve(flux, np.ones(43) / 43, mode="same")
    env = np.maximum(env, 0)
    pos_all = np.arange(len(env))

    def score(bpm, nph=None):
        P = FPS * 60 / bpm
        nph = nph or max(8, int(P))
        phases = np.linspace(0, P, nph, endpoint=False)
        nb = int((len(env) - P) // P)
        k = np.arange(nb)[None, :] * P + phases[:, None]
        v = np.interp(k, pos_all, env)
        v2 = np.interp(k + P / 2, pos_all, env)
        s = (v + 0.5 * v2).mean(1)
        j = int(np.argmax(s))
        return s[j], phases[j]

    best = None
    for bpm in np.arange(bpm_lo, bpm_hi, 0.5):
        s, ph = score(bpm)
        if best is None or s > best[0]:
            best = (s, bpm, ph)
    _, b0, _ = best
    for bpm in np.arange(b0 - 0.6, b0 + 0.6, 0.02):
        s, ph = score(bpm, nph=int(FPS * 60 / bpm * 4))
        if s > best[0]:
            best = (s, bpm, ph)
    # --- [修正] 倍/分数テンポの検証: コムフィルタは 2/3 や 1/2 のテンポに倒れることがある
    # (例: 本来192の曲を128と誤る)。強いオンセットが拍グリッドにどれだけ一致するかで候補を比べ、
    # 一致率とコムスコアがほぼ同等なら速い方を採る ---
    try:
        pk, pr = find_peaks(env, prominence=float(np.percentile(env[env > 0], 60)), distance=4)
    except Exception:
        pk = np.array([])
    if len(pk) >= 8:
        tt = pk / FPS
        w = pr["prominences"]

        def align(bpm):
            P = 60.0 / bpm
            best_a = 0.0
            for ph in np.linspace(0, P, 48):
                d = np.abs((tt - ph) % P)
                d = np.minimum(d, P - d)
                best_a = max(best_a, float(w[d < 0.045].sum() / w.sum()))
            return best_a

        cands = {round(float(best[1]), 2)}
        for f in (1.5, 2.0, 2.0 / 3.0, 0.5):
            c = float(best[1]) * f
            if bpm_lo <= c <= bpm_hi:
                cands.add(round(c, 2))
        scored = {c: (align(c), score(c)[0]) for c in cands}
        amax = max(v[0] for v in scored.values())
        scmax = max(v[1] for v in scored.values())
        ok = [c for c, (al, sc) in scored.items() if al >= 0.9 * amax and sc >= 0.8 * scmax]
        if ok:
            chosen_bpm = max(ok)
            if abs(chosen_bpm - best[1]) > 0.01:
                s2, ph2 = score(chosen_bpm, nph=int(FPS * 60 / chosen_bpm * 4))
                best = (s2, chosen_bpm, ph2)
    return float(best[1]), float(best[2] / FPS)


def pos2d(x, y):
    return {"x": round(X0 + CELL * x, 3), "y": round(Y0 + CELL * y, 3)}


class Builder:
    def __init__(self, total_orders, ticks_base):
        self.total = total_orders
        self.ticks = ticks_base
        self.gid = 100

    def _base(self, order, x, y, nt):
        return {
            "noteOrder": int(order),
            "time": order / self.total,
            "position": {"x": int(x), "y": int(y)},
            "position2D": pos2d(x, y),
            "size": {"x": 1.0, "y": 1.0, "z": 1.0},
            "noteType": nt,
            "positionOffset": {"x": 0.0, "y": 0.0, "z": 0.0},
            "isPlayAudio": False,
        }

    def sphere(self, order, x, y, nt):
        return self._base(order, x, y, nt)

    def line_group(self, o0, o1, x, nt):
        self.gid += 7
        out = []
        for i, o in enumerate((o0, o1)):
            n = self._base(o, x, 0, nt)
            n = {"lineGroupId": self.gid, "indexInLine": i, "isSliding": False, **n,
                 "Ticks": self.ticks + o * 1000}
            out.append(n)
        return out

    def block(self, order, x, y):
        n = self._base(order, x, y, NT_BLOCK)
        n = {"length": 1, "duration": 1 / self.total,
             "startPosSelctOrder": -1, "endPosSelctOrder": -1, **n}
        return n


# ----------------------------------------------------------------------------
# 拍グリッド(位相)と songStartOffset
# ----------------------------------------------------------------------------
# 検出ピーク時刻の遅れ(ピーク時刻 - 真の時刻)。サンプル譜面で実測した値
LAGS = {"K": 0.0, "S": -0.0147, "M": 0.002}


def _peak_points(a, prom):
    pts = []
    for env, k, w in ((a.perc_k, "K", 1.0), (a.perc_s, "S", 0.8), (a.harm_o, "M", 0.8)):
        pk, pr = find_peaks(env, prominence=prom, distance=3)
        pts += [(i / FPS - LAGS[k], p * w) for i, p in zip(pk, pr["prominences"])]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def refine_phase(a, bpm):
    """最初の拍の位置(秒, 元音声基準)を数ms精度で推定する。
    16分音符グリッド上での円周平均で位相を精密化し、4候補から拍頭を選ぶ。"""
    P = 60.0 / bpm
    q = P / 4
    t, w = _peak_points(a, 0.6)
    ang = 2 * np.pi * (t % q) / q
    phi = (np.angle((w * np.exp(1j * ang)).sum()) % (2 * np.pi)) / (2 * np.pi) * q

    def at(env, times):
        i = np.clip(np.round(times * FPS).astype(int), 1, len(env) - 2)
        return np.maximum(np.maximum(env[i - 1], env[i]), env[i + 1])
    best, best_s = phi, -1
    for j in range(4):
        ph = (phi + j * q) % P
        tb = np.arange(ph, a.n / FPS - P, P)
        s = at(a.perc_k, tb).sum() + at(a.perc_s, tb).sum() + 0.5 * at(a.harm_o, tb).sum()
        if s > best_s:
            best, best_s = ph, s
    return float(best)


def song_start_offset(phi, bpm):
    """元音声の最初の拍(phi秒)が noteOrder の拍頭(24の倍数)に来るようにするオフセット"""
    P = 60.0 / bpm
    return (P - phi) % P


# ----------------------------------------------------------------------------
# 譜面生成
# ----------------------------------------------------------------------------
def _metric_weight(o):
    m = o % (ORDERS_PER_BEAT * 4)
    if m == 0:
        return 1.0
    if m == 48:
        return 0.9
    if m % 24 == 0:
        return 0.85
    if m % 12 == 0:
        return 0.65
    if m % 6 == 0:
        return 0.45
    return 0.3


def sustain_len(a, f0, bpm, max_beats=4):
    """フレームf0で始まる音が、何 order 持続するかと安定度を返す。
    持続の条件: 調波エネルギーが保たれる / 音高(クロマ)が変わらない / 新しい旋律の音が始まらない"""
    ops = ORDERS_PER_BEAT * bpm / 60.0
    if f0 < 2 or f0 + 40 >= a.n:
        return 0, 0.0
    lvl = a.hs[f0 + 1:f0 + 8].max()
    if lvl < 0.25:
        return 0, 0.0
    f1 = min(a.n - 1, f0 + int((max_beats * 60 / bpm + 0.1) * FPS))
    seg = np.arange(f0 + 8, f1)
    c0 = a.chroma[:, f0 + 5]
    cos = (a.chroma[:, seg] * c0[:, None]).sum(0)
    pitch_bad = np.convolve((cos < 0.85).astype(float), np.ones(3), mode="same") >= 3
    bad = (a.hs[seg] < 0.5 * lvl) | pitch_bad | (a.hs_rise[seg] > 0.35 * lvl)
    stop = seg[np.argmax(bad)] if bad.any() else f1
    L = int(round((stop - f0) / FPS * ops / 12.0)) * 12
    stab = float(cos[:max(1, stop - f0 - 8)].mean())
    return min(L, max_beats * ORDERS_PER_BEAT), stab


# 重みはサンプル人手譜面(1曲)との一致度で調整した値(拍上の位置を重視する)
SCORE_W = dict(metric_pow=2.0, support_lo=0.6, support_k=0.8, s_w=0.95, m_w=0.7, rest=0.45)


def candidate_scores(a, bpm, length, off, g, W=None):
    """ドラム(K/S)と旋律(M)のピークだけを候補にし、拍上の位置・反復性でスコアを付ける"""
    W = {**SCORE_W, **(W or {})}
    ops = ORDERS_PER_BEAT * bpm / 60.0
    BAR = ORDERS_PER_BEAT * 4
    last_ok = (length - 1.0 + off) * ops
    # ---- 1) 候補: ドラム(K/S)と旋律(M)のピークだけを拾い、拍グリッドに載るものに限る ----
    cand = {}
    for env, kind in ((a.perc_k, "K"), (a.perc_s, "S"), (a.harm_o, "M")):
        pk, pr = find_peaks(env, prominence=0.3, distance=3)
        for i, p in zip(pk, pr["prominences"]):
            of = (i / FPS - LAGS[kind] + off) * ops
            o = int(round(of / g)) * g
            dev = abs(of - o) / g
            if dev > 0.45 or o < 24 or o > last_ok:
                continue
            d = cand.setdefault(o, {"K": 0.0, "S": 0.0, "M": 0.0})
            d[kind] = max(d[kind], p * (1 - dev))
    if not cand:
        return {}, {}

    # ---- 2) 反復支持: 前後の小節の同じ位置にも音があるか(単発の不規則な音を除外) ----
    offs = {}
    for o in cand:
        offs.setdefault(o // BAR, set()).add(o % BAR)
    nb = int(last_ok // BAR) + 1

    def support(o):
        b, off_in = divmod(o, BAR)
        hit = cnt = 0
        for db in (-4, -2, -1, 1, 2, 4):
            bb = b + db
            if 0 <= bb < nb:
                cnt += 1
                hit += off_in in offs.get(bb, ())
        return hit / cnt if cnt else 0.5

    score = {}
    for o, d in cand.items():
        v = sorted((d["K"], d["S"] * W["s_w"], d["M"] * W["m_w"]), reverse=True)
        base = v[0] + W["rest"] * (v[1] + v[2])
        score[o] = base * _metric_weight(o) ** W["metric_pow"] * (W["support_lo"] + W["support_k"] * support(o))
    return cand, score


def candidate_scores_melody(a, bpm, length, off, g):
    """[メロディ本格版] 候補生成: 主役はトラッキングした旋律の音符。
    ベース (低音の立ち上がり) と和音 (harm_o) は第二声で、旋律の近くでは成分として乗り、
    旋律の無い区間では強い音だけが補完候補になる。
    cand のキーは下流の互換のため {"K": ベース, "S": 和音, "M": 旋律} と読み替える。"""
    ops = ORDERS_PER_BEAT * bpm / 60.0
    BAR = ORDERS_PER_BEAT * 4
    last_ok = (length - 1.0 + off) * ops
    cand = {}
    mel_info = {}

    def snap(t):
        of = (t + off) * ops
        o = int(round(of / g)) * g
        return o, abs(of - o) / 12.0   # ずれの単位はグリッドではなく8分音符に統一する

    # ---- 1) 旋律ノートが主役 ----
    for nt in getattr(a, "melody_notes", []):
        o, dev = snap(nt["t"])
        if dev > 0.45 or o < 24 or o > last_ok:
            continue
        d = cand.setdefault(o, {"K": 0.0, "S": 0.0, "M": 0.0})
        d["M"] = max(d["M"], (0.35 + 0.65 * nt["strength"] + 0.35 * max(0.0, nt["rise"])) * (1 - dev))
        inf = mel_info.setdefault(o, dict(interval=0, phrase=False, dur=0.0))
        inf["interval"] = max(inf["interval"], abs(nt["interval"]))
        inf["phrase"] = inf["phrase"] or nt["phrase_start"]
        inf["dur"] = max(inf["dur"], nt["dur"])

    # ---- 2) 第二声 (ベース/和音) ----
    for env, kind, w in ((a.bass_o, "K", 0.8), (a.harm_o, "S", 0.7)):
        pk, pr = find_peaks(env, prominence=0.3, distance=3)
        for i, p in zip(pk, pr["prominences"]):
            o, dev = snap(i / FPS)
            if dev > 0.45 or o < 24 or o > last_ok:
                continue
            val = p * w * (1 - dev)
            if o in cand and p >= 0.45:
                # 旋律と同じタイミングに成分として乗るのは、伴奏側もはっきり強い時だけにする
                # (弱い伴奏まで数えると同時押しゲートの「重なり」判定が常時成立してしまうため)
                cand[o][kind] = max(cand[o][kind], val)
            elif p >= 0.55:
                d = cand.setdefault(o, {"K": 0.0, "S": 0.0, "M": 0.0})
                d[kind] = max(d[kind], val)                        # 旋律の無い区間の強い音だけ補完する
    # ---- 3) 打楽器の強いヒット (配置の補助) ----
    # 旋律が休む区間のドラムリフなど、明確な音があるのに候補が無い場所を埋める。
    # cand の種類 (K/S/M) には入れないので、同時押しゲートの根拠にはならず、
    # スコアへの加算 (置く根拠) にだけ使う。
    aux = {}
    for env, kind in ((a.perc_k, "K"), (a.perc_s, "S")):
        pk, pr = find_peaks(env, prominence=0.5, distance=3)
        for i, p in zip(pk, pr["prominences"]):
            o, dev = snap(i / FPS - LAGS[kind])
            if dev > 0.45 or o < 24 or o > last_ok:
                continue
            aux[o] = max(aux.get(o, 0.0), p * (1 - dev))
            if p >= 0.8:
                cand.setdefault(o, {"K": 0.0, "S": 0.0, "M": 0.0})
    if not cand:
        return {}, {}

    # ---- 4) 反復支持 (従来方式と同じ) ----
    offs = {}
    for o in cand:
        offs.setdefault(o // BAR, set()).add(o % BAR)
    nb = int(last_ok // BAR) + 1

    def support(o):
        b, off_in = divmod(o, BAR)
        hit = cnt = 0
        for db in (-4, -2, -1, 1, 2, 4):
            bb = b + db
            if 0 <= bb < nb:
                cnt += 1
                hit += off_in in offs.get(bb, ())
        return hit / cnt if cnt else 0.5

    beat_sec = 60.0 / bpm
    score = {}
    for o, d in cand.items():
        v = sorted((d["M"], d["K"], d["S"]), reverse=True)
        base = v[0] + 0.5 * v[1] + 0.3 * v[2] + 0.55 * aux.get(o, 0.0)   # ドラムヒットは置く根拠として加算
        accent = 1.0
        inf = mel_info.get(o)
        if d["M"] > 0 and inf:
            # 旋律のアクセント: 音程の跳躍 / フレーズの頭 / 長い音
            accent = (1.0 + 0.12 * min(inf["interval"], 8)
                      + (0.18 if inf["phrase"] else 0.0)
                      + (0.15 if inf["dur"] >= beat_sec else 0.0))
        elif d["M"] <= 0:
            base *= 0.8      # 第二声だけの候補は控えめにする
        score[o] = base * accent * _metric_weight(o) ** SCORE_W["metric_pow"] \
            * (SCORE_W["support_lo"] + SCORE_W["support_k"] * support(o))
    return cand, score


# ----------------------------------------------------------------------------
# 譜面生成(手足4本それぞれの動きの制約を守る方式)
# ----------------------------------------------------------------------------
LIMB_OF = {6: "LH", 7: "RH", 8: "LF", 9: "RF", 12: "LF", 13: "RF"}
LEAD_TAIL = 1.0          # 最初の音の前/最後の音の後に設ける無音(秒)


def validate_chart(chart, limb_gap=ORDERS_PER_BEAT):
    """追加ルールの違反を洗い出す。戻り値: 違反内容の文字列リスト(空なら違反なし)
    limb_gap: 同じ手足の最小間隔 (4分=24)"""
    d = chart["data"]
    v = []
    heads = {"LF": [], "RF": [], "LH": [], "RH": []}
    for n in d["sphereNodes"]:
        heads[LIMB_OF[n["noteType"]]].append(n["noteOrder"])
    groups = {}
    for n in d["lineNodes"]:
        groups.setdefault(n["lineGroupId"], []).append(n)
    holds = []
    for pts in groups.values():
        o0 = min(p["noteOrder"] for p in pts)
        o1 = max(p["noteOrder"] for p in pts)
        limb = LIMB_OF[pts[0]["noteType"]]
        holds.append((limb, o0, o1))
        heads[limb].append(o0)
    for limb, L in heads.items():
        L.sort()
        for x, y in zip(L, L[1:]):
            if y - x < limb_gap:
                v.append(f"{limb}: {x}->{y} が最小間隔より速い")
    for limb, o0, o1 in holds:
        for o in heads[limb]:
            if o0 < o <= o1:
                v.append(f"{limb}: ロング({o0}-{o1})中に同じ足のノーツ {o}")
    all_heads = sorted(o for L in heads.values() for o in L)
    for b in d["roadBlockNodes"]:
        o, y = b["noteOrder"], b["position"]["y"]
        if y == 0:      # ジャンプブロック: 前後8分の範囲は足ノーツのみ禁止 (手ノーツは可)
            feet_heads = heads["LF"] + heads["RF"]
            if any(o - 12 <= h <= o + 12 for h in feet_heads):
                v.append(f"ジャンプブロック {o} の前後8分以内に足ノーツ")
            if any(not (e < o - 12 or s > o + 12) for _, s, e in holds):
                v.append(f"ジャンプブロック {o} の前後8分以内にロングノーツ")
        elif 6 <= y <= 10:
            span = 12 if y >= 9 else 24
            hs = heads["LH"] + heads["RH"] if y >= 9 else all_heads
            if any(o - span <= h <= o + span for h in hs):
                v.append(f"頭上ブロック(y={y}) {o} の近くにノーツ")
        else:
            v.append(f"頭上ブロックの高さが範囲外 y={y}")
    return v


def make_ramp(fades, ops, off):
    """フェードイン/アウト区間でノーツ密度に掛ける係数(0.12〜1)を返す関数 r(order)"""
    f_in = fades.get("in") if fades else None
    f_out = fades.get("out") if fades else None

    def ramp(o):
        t = o / ops - off
        r = 1.0
        if f_in and t < f_in[1]:
            r = min(r, 0.12 + 0.88 * max(0.0, (t - f_in[0]) / (f_in[1] - f_in[0])))
        if f_out and t > f_out[0]:
            r = min(r, 0.12 + 0.88 * max(0.0, (f_out[1] - t) / (f_out[1] - f_out[0])))
        return r
    return ramp


def _detect_burst_events(a, off, ops, last_ok):
    """全帯域の鋭い立ち上がり(破裂音/クラッシュ/爆発音)を見つけ、直後の変化で種類を分ける。
      sparse: 直後に音が少なくなる(持続音が65%以下 or 全体音量が80%以下) → 大ジャンプ(連続ジャンプ)向き
      drop  : 直後に音が増える(音量1.25倍以上)                          → 盛り上がりの頭のジャンプ向き
      accent: 小節の頭で鳴る一撃(または非常に強い一撃)                    → 単発ジャンプ向き
    戻り値: [dict(kind, order(拍頭), strength, dur(sparseの静かな状態が続く秒数, 最大6秒))]"""
    pk, _ = find_peaks(a.burst, height=1.4, distance=int(0.4 * FPS))
    out = []
    for i in pk:
        t = i / FPS
        strength = float(a.burst[i])
        o = int(round((t + off) * ops / ORDERS_PER_BEAT)) * ORDERS_PER_BEAT
        if o < 192 or o > last_ok - 96:
            continue
        p0, p1 = int((t - 1.0) * FPS), int((t - 0.05) * FPS)
        q0, q1 = int((t + 0.15) * FPS), int((t + 1.15) * FPS)
        d0, e0, e1 = int((t - 1.5) * FPS), int((t + 0.2) * FPS), min(a.n, int((t + 2.2) * FPS))
        if d0 < 0 or q1 >= a.n:
            continue
        pre_h, post_h = a.hs[p0:p1].mean(), a.hs[q0:q1].mean()
        pre_l, post_l = a.loud[p0:p1].mean(), a.loud[q0:q1].mean()
        pre2, post2 = a.loud[d0:p1].mean(), a.loud[e0:e1].mean()
        kind, dur = None, 0.0
        if pre_l >= 0.25 and (post_h <= 0.65 * pre_h or post_l <= 0.8 * pre_l):
            kind = "sparse"
            seg = a.hs[q0:min(a.n, int((t + 6.0) * FPS))]
            sm = np.convolve(np.pad(seg, 4, mode="edge"), np.ones(9) / 9, mode="valid")
            rec = np.flatnonzero(sm >= 0.6 * pre_h)
            dur = (rec[0] if len(rec) else len(seg)) / FPS + 0.15
        elif strength >= 2.0 and pre2 >= 0.1 and post2 >= 1.25 * pre2:
            kind = "drop"
        elif (strength >= 1.4 and o % (ORDERS_PER_BEAT * 4) == 0) or strength >= 2.4:
            kind = "accent"
        if kind:
            out.append(dict(kind=kind, order=o, strength=strength, dur=dur))
    return out


def _detect_calm(a, off, ops, last_ok):
    """音量が落ちて静かだが、和音・旋律はまだ鳴っている区間(頭上ブロック向き)。
    戻り値: [(区間の頭のorder, 長さ(秒), 静かさ(0..1, 小さいほど静か))] 長い順"""
    w = int(FPS)
    sm = np.convolve(np.pad(a.loud, w // 2, mode="edge"), np.ones(w) / w, mode="valid")[:a.n]
    hs = np.convolve(np.pad(a.hs, w // 2, mode="edge"), np.ones(w) / w, mode="valid")[:a.n]
    lo, hi = int(0.2 * a.n), int(0.8 * a.n)
    med = np.median(sm[lo:hi])
    if med <= 0:
        return []
    calm = (sm < 0.8 * med) & (hs > 0.25)
    out, i = [], 0
    while i < a.n:
        if calm[i]:
            j = i
            while j < a.n and calm[j]:
                j += 1
            dur = (j - i) / FPS
            if dur >= 1.0:
                o = int(round((i / FPS + off) * ops / ORDERS_PER_BEAT)) * ORDERS_PER_BEAT
                if 192 <= o <= last_ok - 96:
                    out.append((o, dur, float(sm[i:j].mean() / med)))
            i = j
        else:
            i += 1
    out.sort(key=lambda x: -x[1])
    return out


def build_difficulty(name, cfg, a, bpm, length, off, shift, ticks_base, seed, fades=None):
    ops = ORDERS_PER_BEAT * bpm / 60.0               # orders / sec
    total = ops * length                             # time = order / total (サンプルと同じ式)
    # [タイミング改定] 候補グリッド: Legend 以外は8分グリッド、Legend は
    # 12分 (8分3連) と16分も拾えるよう 2 order グリッドにする (使うタイミングは chosen で制限)
    g = 2 if name == "Legend" else 12
    BAR = ORDERS_PER_BEAT * 4
    last_ok = (length - LEAD_TAIL + off) * ops
    to_frame = lambda o: (o / ops - off) * FPS       # 譜面order -> 音声のフレーム
    ramp = make_ramp(fades, ops, off)

    cand, score = candidate_scores_melody(a, bpm, length, off, g)   # [メロディ本格版] 旋律主役の候補生成
    if len(getattr(a, "melody_notes", [])) < 8 or not cand:
        cand, score = candidate_scores(a, bpm, length, off, 12)   # 旋律が取れない曲は従来方式にフォールバック (候補は8分グリッド)
    if not cand:
        return None, {}
    # [修正] 閾値の基準は最大値ではなく98パーセンタイルにする。突出した1音が基準を
    # 吊り上げると、明確な音まで軒並み閾値未満になって落ちてしまうため
    smax = float(np.percentile(list(score.values()), 98)) if score else 0.0

    # ---- 持続音(長く伸びる旋律音): ロングノーツ候補・頭上ブロックの契機 ----
    sus_all = []
    for o, d in cand.items():
        if d["M"] >= 0.45 and o % 12 == 0:
            L, stab = sustain_len(a, int(round(to_frame(o))), bpm)
            if L >= 24:
                sus_all.append((o, L, stab))

    # ---- 障害物: 音楽上の出来事に結びつけて置く(該当する出来事が無ければ置かない) ----
    #  ジャンプ: 破裂音のあとに音が少なくなる(連続ジャンプ。数の上限なし) / 盛り上がりの頭 / 小節頭の強い一撃
    #  頭上   : 静かになる区間 / 長く伸びる旋律音の頭
    zones_all, zones_hand, zones_jump, blocks_plan, spans = [], [], [], [], []
    step1 = ORDERS_PER_BEAT                                         # 1拍ごと
    step2 = ORDERS_PER_BEAT * int(np.ceil(0.55 * bpm / 60))         # 0.55秒以上を拍単位で
    music_events = []
    for e in _detect_burst_events(a, off, ops, last_ok):
        w = {"sparse": 3.0, "drop": 2.2, "accent": 1.2}[e["kind"]]
        music_events.append((w * e["strength"] / 2.0, "jump", e))
    for o, dur, level in _detect_calm(a, off, ops, last_ok):
        music_events.append((min(dur, 6.0) / 3.0, "duck",
                             dict(kind="calm", order=o, dur=dur, level=level)))
    for o, L, stab in sus_all:
        if L >= 72 and stab >= 0.9 and o <= last_ok - 96 and o >= 192:
            music_events.append((0.8 * stab, "duck",
                                 dict(kind="sustain", order=o, dur=L / ops, level=1.0)))
    music_events.sort(key=lambda x: -x[0])
    n_jump = n_duck = 0
    deep = list(cfg["deep_ys"])
    for _, typ, e in music_events:
        o0 = e["order"]
        if ramp(o0) < 0.999 or (typ == "jump" and n_jump >= cfg["jump_events"]) \
                or (typ == "duck" and n_duck >= cfg["duck_events"]):
            continue
        if typ == "jump":
            if e["kind"] == "sparse":
                end_o = o0 + int(min(e["dur"], 6.0) * ops)
                plan, o, tight_left = [], o0, cfg["tight"]
                if cfg["long_jump"] and e["strength"] >= 2.0 and e["dur"] >= 1.5:
                    # 足を着けられない約0.5秒の大ジャンプ: 8分音符間隔の密な連続
                    plan = [o0 + 12 * j for j in range(int(0.5 * ops // 12) + 1)]
                    o, tight_left = plan[-1] + step2, 0
                while o <= end_o and o <= last_ok - 96:
                    plan.append(o)
                    o += step1 if tight_left > 0 else step2
                    tight_left -= 1
            elif e["kind"] == "drop":
                plan = [o0] + ([o0 + step1] if cfg["tight"] >= 3 and e["strength"] >= 2.5 else [])
            else:
                plan = [o0]
            ys = [0] * len(plan)
        else:
            plan = [o0]
            y0 = 10
            if e["level"] < 0.55:
                y0 = 9
            if deep and e["level"] < 0.4 and e["dur"] >= 2.5:
                y0 = deep.pop(0)                    # y<=8 は深くかがむので、とても静かな区間だけ
            ys = [y0]
            if e["kind"] == "calm" and e["dur"] >= 4.0 and cfg["duck_multi"]:
                o = o0 + 2 * BAR
                while o <= o0 + int(e["dur"] * ops) - BAR and o <= last_ok - 96:
                    plan.append(o)
                    ys.append(10)
                    o += 2 * BAR
        lo_, hi_ = min(plan), max(plan)
        if hi_ > last_ok - 96 or any(not (hi_ + BAR < s_ or lo_ - BAR > e_) for s_, e_ in spans):
            if typ == "duck" and ys and ys[0] <= 8:
                deep.insert(0, ys[0])
            continue
        spans.append((lo_, hi_))
        for o, y in zip(plan, ys):
            blocks_plan.append((o, 5, y))
            if y == 0:
                # [タイミング改定] ジャンプブロック前後8分は「足のみ禁止・手は可」なので専用ゾーンに分ける
                zones_jump.append((o - 12, o + 12))
            elif y <= 8:
                zones_all.append((o - 24, o + 24))
            else:
                zones_hand.append((o - 12, o + 12))
        if typ == "jump":
            n_jump += 1
        else:
            n_duck += 1

    in_all = lambda o: any(lo <= o <= hi for lo, hi in zones_all)
    in_jump = lambda o: any(lo <= o <= hi for lo, hi in zones_jump)   # ジャンプブロック前後8分 (足禁止ゾーン)
    in_hand = lambda o: any(lo <= o <= hi for lo, hi in zones_hand)
    hits_all = lambda s, e: any(not (e < lo or s > hi) for lo, hi in zones_all + zones_jump)

    hold_cands = []
    for o, L, stab in sus_all:
        d = cand[o]
        if in_all(o) or in_jump(o) or d["M"] < 0.45 or ramp(o) < 0.6:
            continue
        hold_cands.append((L * stab * _metric_weight(o), o, L))
    hold_cands.sort(reverse=True)

    # 旋律の高さの順位(0..1) -> レーン・手の高さ
    m_idx = [int(round(to_frame(o))) for o, d in cand.items() if d["M"] > 0.3]
    cent_ref = np.sort(a.cent_h[np.clip(m_idx, 0, a.n - 1)]) if m_idx else np.array([0.0, 1.0])
    _mv = a.mel_midi[a.mel_midi > 0] if hasattr(a, "mel_midi") else np.array([])
    mel_ref = np.sort(_mv) if len(_mv) >= 8 else None   # [メロディ本格版] 音高の分布 (高さ判定の基準)

    def height(o):
        f = int(np.clip(round(to_frame(o)), 0, a.n - 1))
        if mel_ref is not None and a.mel_midi[f] > 0:   # [メロディ本格版] 旋律の音高そのもので高さを決める
            return float(np.searchsorted(mel_ref, a.mel_midi[f]) / max(1, len(mel_ref)))
        return float(np.searchsorted(cent_ref, a.cent_h[f]) / max(1, len(cent_ref)))

    # 音の弱い候補は使わない(NPSの目安に届かなくてもよい。自然さを優先)
    ranked = [o for o in sorted(score, key=lambda o: -score[o])
              if score[o] >= cfg["min_score"] * smax and not in_all(o)]
    k_max = len(ranked)
    if k_max == 0:
        return None, {}

    # ---- 繰り返し(1番と2番の同じ旋律など)の検出: 似た小節には同じ動きをさせる ----
    nbar = int(last_ok // BAR) + 1

    def bar_vec(b):
        v = []
        for j in range(4):
            f0 = max(0, int(round(to_frame(b * BAR + 24 * j))))
            f1 = min(a.n, max(f0 + 1, int(round(to_frame(b * BAR + 24 * (j + 1))))))
            c = a.chroma[:, f0:f1].mean(1) if f0 < a.n else np.zeros(12)
            v.append(c / (np.linalg.norm(c) + 1e-9))
        v = np.concatenate(v)
        return v / (np.linalg.norm(v) + 1e-9)
    slots = {b: set() for b in range(nbar + 1)}
    for o in cand:
        if score[o] >= 0.2 * smax:
            slots[o // BAR].add(o % BAR)
    vecs = [bar_vec(b) for b in range(nbar)]
    repeat_src = {}
    for b in range(1, nbar):
        if len(slots[b]) < 3:
            continue
        best = None
        for b2 in range(b):
            if len(slots[b2]) < 3 or b2 in repeat_src:
                continue
            sim = float(vecs[b] @ vecs[b2])
            jac = len(slots[b] & slots[b2]) / len(slots[b] | slots[b2])
            if sim >= cfg["rep_sim"] and jac >= 0.7:
                if best is None or sim + jac > best[0] + 0.02:
                    best = (sim + jac, b2)
        if best:
            repeat_src[b] = best[1]

    # ---- [改善] セクション解析: 小節ごとのエネルギーと、フレーズ(4小節)ごとの移動目標 ----
    # 静かな小節と盛り上がる小節で密度と振り付けを変えるための材料。
    bar_energy = []
    for b in range(nbar + 1):
        f0 = int(np.clip(round(to_frame(b * BAR)), 0, a.n - 1))
        f1 = int(np.clip(round(to_frame(b * BAR + BAR)), f0 + 1, a.n))
        bar_energy.append(float((0.6 * a.loud[f0:f1] + 0.4 * a.hs[f0:f1]).mean()) if f1 > f0 else 0.0)
    if bar_energy and max(bar_energy) - min(bar_energy) >= 0.08:
        _lo, _hi = min(bar_energy), max(bar_energy)
        bar_energy = [float(np.clip((e - _lo) / (_hi - _lo), 0.0, 1.0)) for e in bar_energy]
    else:
        bar_energy = [0.55] * len(bar_energy)
    # フレーズごとの移動目標: 旋律の重心が高いフレーズは外側へ、低いフレーズは内側へ
    phrase_shift = {}
    _ph_cent = {}
    for b in range(nbar + 1):
        f0 = int(np.clip(round(to_frame(b * BAR)), 0, a.n - 1))
        f1 = int(np.clip(round(to_frame(b * BAR + BAR)), f0 + 1, a.n))
        if f1 > f0:
            _seg = a.mel_midi[f0:f1] if hasattr(a, "mel_midi") else np.array([])
            _seg = _seg[_seg > 0]
            _ph_cent.setdefault(b // 4, []).append(
                float(_seg.mean()) if len(_seg) else float(a.cent_h[f0:f1].mean()))   # [メロディ本格版] 旋律の音高で移動計画
    for ph, vals in _ph_cent.items():
        phrase_shift[ph] = float(np.mean(vals))
    if len(phrase_shift) >= 3:
        _vals = sorted(phrase_shift.values())
        _t1, _t2 = _vals[len(_vals) // 3], _vals[(2 * len(_vals)) // 3]
        phrase_shift = {ph: (-1 if v < _t1 else (1 if v > _t2 else 0)) for ph, v in phrase_shift.items()}
    else:
        phrase_shift = {ph: 0 for ph in phrase_shift}

    def motif_for_bar(b):
        """小節のエネルギーとフレーズ内の位置から足の型(モチーフ)を決定的に選ぶ"""
        if b % 4 == 3:
            return "march"          # フレーズ末はホームに戻る
        e = bar_energy[b] if b < len(bar_energy) else 0.5
        rr = random.Random(seed * 1000003 + b * 7919)
        if e < 0.38:
            return rr.choice(["march", "sidetap", "march"])
        if e > 0.72:
            return rr.choice(["travel_r", "travel_l", "vstep", "box"])
        return rr.choice(["vstep", "box", "march", "sidetap"])

    # ---- [方針] 同時押しの音楽ゲート: 同時押しは「音楽が正当化する音」だけに許可する ----
    # 許可条件 (いずれか): (a) 音の重なり — K/S/M のうち2種類以上がそれぞれ十分に強い
    #   (b) 局所的な突出 — 同じ小節の候補の中央値の1.6倍以上かつ全体でも一定以上のスコア
    #   (c) バースト近傍 — 破裂音イベント (ジャンプブロック位置) の前後8分以内
    # 小節頭という「位置」だけでは許可しない (旧アクセント確定条件の欠陥の修正)。
    kind_max = {k: max((d[k] for d in cand.values()), default=0.0) for k in ("K", "S", "M")}
    _bar_scores = {}
    for _o in cand:
        _bar_scores.setdefault(_o // BAR, []).append(score[_o])
    bar_med = {b: (float(np.median(v)) if len(v) >= 3 else float("inf")) for b, v in _bar_scores.items()}
    burst_orders = sorted(o for o, _x, y in blocks_plan if y == 0)

    def layered_kinds(d, frac=0.4):
        return sum(1 for k in ("K", "S", "M") if kind_max[k] > 0 and d[k] >= frac * kind_max[k])

    def musical_double_ok(o, d):
        # [メロディ本格版] 同時押しの根拠は旋律のアクセントに置く。伴奏同士 (ベース+和音) の
        # 重なりだけでは許可せず、3要素すべてが重なるクライマックスか、旋律自体が強く
        # 他の要素と重なる場合、または旋律が局所的に際立つ場合だけを許可する
        if layered_kinds(d) >= 3:
            return True
        # 旋律が鳴っているタイミングで伴奏の要素も重なっていれば、それは音楽的な重なりとして認める
        # (旋律不在の伴奏同士の重なりだけは引き続き不可)
        if layered_kinds(d) >= 2 and d["M"] > 0:
            return True
        if score.get(o, 0) >= 0.35 * smax and score.get(o, 0) >= 1.7 * bar_med.get(o // BAR, float("inf")):
            return True
        return any(abs(o - b) <= 12 for b in burst_orders)

    def build():
        rng = random.Random(seed)
        # [NPS撤廃] ranked は min_score 閾値で絞り込み済み。拍頭はその全てを置き、
        # 8分裏は難易度ごとの下限 (OFFBEAT_MIN) を超えた音だけを置く
        # [修正] 下限は全体最大ではなく裏拍候補の最大を基準にする。拍頭の突出した
        # アクセント (旋律の跳躍など) が全体最大を吊り上げると、裏拍が軒並み届かなくなるため
        _off_vals = [score[o] for o in ranked if o % 24 == 12]
        _smax_off = float(np.percentile(_off_vals, 90)) if _off_vals else 0.0   # 裏拍の基準も外れ値に強くする
        _off_min = OFFBEAT_MIN[name] * _smax_off if _smax_off > 0 else float("inf")
        # [タイミング改定] 難易度別の使用タイミング: Easy・Normal=4分のみ /
        # Hard・Expert・Master=4分+8分 / Legend=制限なし (12分・16分も可)。
        # 8分裏には難易度ごとのスコア下限 (OFFBEAT_MIN) を課し、Legend は下限なしで使う
        def timing_ok(o):
            if name in ("Easy", "Normal"):
                return o % 24 == 0
            if name in ("Hard", "Expert", "Master"):
                return o % 12 == 0
            return o % 6 == 0 or o % 8 == 0
        chosen = {o for o in ranked if timing_ok(o)
                  and (o % 24 == 0 or name == "Legend" or score[o] >= _off_min)}
        holds, occ = {}, []
        for _, o, L in hold_cands:
            if not timing_ok(o):
                continue            # [タイミング改定] その難易度で使わないタイミングのロングは置かない
            if name in ("Hard", "Expert", "Master") and o % 24 == 12 and score.get(o, 0) < _off_min:
                continue            # 裏拍始まりのロングも、難易度の下限を超えた音だけ
            if len(holds) >= int(cfg["hold"] * 0.6 * max(len(chosen), 20)):
                break
            if hits_all(o, o + L) or any(not (o + L + 12 <= s or o >= e + 12) for s, e in occ):
                continue
            holds[o] = L
            occ.append((o, o + L))
            chosen.add(o)
        events = sorted(chosen)
        thinned, acc = [], 0.0          # フェード区間は係数に比例して間引く(誤差拡散)
        for o in events:
            r = ramp(o)
            if r >= 0.999:
                thinned.append(o)
                acc = 0.0
                continue
            acc += r
            if acc >= 1.0:
                acc -= 1.0
                thinned.append(o)
            else:
                holds.pop(o, None)
        events = thinned
        # ---- [改善] セクション別密度とフレーズ末の息継ぎ ----
        # 静かな小節では8分裏を間引いて4分中心にし、盛り上がり小節との対比を作る。
        # フレーズ末(4小節目)の最後の1拍は、強い拍頭以外を抜いて「抜き」を作る。
        # [NPS撤廃] 落とした音はどこかで補填しない。その場の音楽的な間引きとして完結させる。
        sectioned = []
        for o in events:
            b = o // BAR
            e = bar_energy[b] if b < len(bar_energy) else 0.5
            if e < 0.38 and o % 24 == 12:
                holds.pop(o, None)
                continue
            if b % 4 == 3 and (o % BAR) >= BAR - ORDERS_PER_BEAT and o % 24 != 0 \
                    and score.get(o, 0) < 0.75 * smax:
                holds.pop(o, None)
                continue
            sectioned.append(o)
        events = sectioned
        by_bar = {}
        for o in events:
            by_bar.setdefault(o // BAR, []).append(o)

        B = Builder(total, ticks_base)
        spheres, lines = [], []
        placements = {}
        last_head = {"LF": -999, "RF": -999, "LH": -999, "RH": -999}
        busy_until = {"LF": -999, "RF": -999}
        last_x = {"LF": 4, "RF": 6}
        st = {"foot": "RF", "hand": "RH", "dropped": 0,
              "motif_bar": -1, "motif": "march", "motif_idx": 0, "hn": 0, "fn": 0}

        def hand_budget_ok():
            # [足主体] 手ノーツが足に対して増えすぎないよう総量で抑える
            return st["hn"] < HAND_RATIO[name] * st["fn"] + 3

        def free(limb, o):
            if o - last_head[limb] < ORDERS_PER_BEAT:        # 同じ手足の最小間隔 (4分)
                return False
            if limb in busy_until and o <= busy_until[limb] + 11:   # ロング中/直後は使わない
                return False
            if limb in ("LH", "RH") and in_hand(o):
                return False
            return True

        # [改善] 足の型(モチーフ): 小節ごとに型を選び、その型の x 列で踏む。
        # march=その場 / vstep=中央→外→中央 / box=四角 / sidetap=片足固定+タップ /
        # travel_r/l=横へ移動して戻る。いずれも LF は 2..5、RF は 5..8 に収め交差させない。
        MOTIF_PATTERNS = {
            "march":    [(4, 6), (4, 6), (4, 6), (4, 6), (4, 6), (4, 6), (4, 6), (4, 6)],
            "vstep":    [(4, 6), (4, 6), (3, 7), (3, 7), (3, 7), (3, 7), (4, 6), (4, 6)],
            "box":      [(3, 7), (4, 8), (3, 7), (4, 8), (4, 8), (3, 7), (4, 8), (3, 7)],
            "sidetap":  [(4, 6), (4, 8), (4, 6), (4, 7), (4, 6), (3, 6), (4, 6), (4, 6)],
            "travel_r": [(3, 5), (3, 6), (4, 6), (4, 7), (5, 7), (5, 8), (4, 7), (4, 6)],
            "travel_l": [(5, 7), (4, 7), (4, 6), (3, 6), (3, 5), (2, 5), (3, 6), (4, 6)],
        }

        def foot_x(limb, o, d):
            b = o // BAR
            if st["motif_bar"] != b:
                st["motif_bar"] = b
                st["motif"] = motif_for_bar(b)
                st["motif_idx"] = 0
            pat = MOTIF_PATTERNS[st["motif"]]
            lx, rx = pat[st["motif_idx"] % len(pat)]
            st["motif_idx"] += 1
            # フレーズの移動目標は march/vstep にだけ重ねる (travel 系は型自体が移動)
            shift = phrase_shift.get(b // 4, 0) if st["motif"] in ("march", "vstep") else 0
            wide = 1 if d["S"] > d["K"] else 0      # [改善] 和音優勢の音はワイドに踏む
            if limb == "LF":
                x = int(np.clip(lx + shift - wide, 2, 5))
            else:
                x = int(np.clip(rx + shift + wide, 5, 8))
            if o - last_head[limb] <= 24 and last_head[limb] > 0:
                x = int(np.clip(x, last_x[limb] - cfg["reach"], last_x[limb] + cfg["reach"]))
            return x

        def hand_xy(limb, o):
            u = height(o)
            y = 6 + int(round(4 * u))
            x = 2 + int(round(2 * u)) if limb == "LH" else 8 - int(round(2 * (1 - u)))
            return x, y

        def place(limb, o, d, hold_len=0, xy=None):
            if limb in ("LF", "RF"):
                x, y = (xy if xy else (foot_x(limb, o, d), 0))
                if hold_len:
                    lines.extend(B.line_group(o, o + hold_len, x,
                                              NT_LINE_L if limb == "LF" else NT_LINE_R))
                    busy_until[limb] = o + hold_len
                else:
                    spheres.append(B.sphere(o, x, 0, NT_FOOT_L if limb == "LF" else NT_FOOT_R))
                last_x[limb] = x
                st["foot"] = limb
            else:
                x, y = xy if xy else hand_xy(limb, o)
                spheres.append(B.sphere(o, x, y, NT_HAND_L if limb == "LH" else NT_HAND_R))
                st["hand"] = limb
            last_head[limb] = o
            if limb in ("LH", "RH"):
                st["hn"] += 1
            else:
                st["fn"] += 1
            placements.setdefault(o // BAR, []).append(
                dict(rel=o % BAR, limb=limb, x=x, y=y, hold=hold_len))

        repeat_use = {}

        def try_copy(b, src):
            """繰り返し小節: 基本は元の小節と同じ動きだが、回数で変化を付ける。
            1回目=そのまま / 2回目=足を左右反転 / 3回目以降=もう1本手足を追加。置けない音だけ飛ばす"""
            pl = placements.get(src)
            if not pl or min(ramp(b * BAR), ramp(b * BAR + BAR - 1), ramp(src * BAR)) < 0.999:
                return False
            todo = [(b * BAR + p["rel"], p) for p in pl if (b * BAR + p["rel"]) in cand]
            if len(todo) < 0.7 * len(pl):
                return False                     # この小節は元と音が違う → 通常どおり置く
            # [修正] コピーすると対象小節で選択済みの音が落ちる場合は、コピーをやめて通常配置にする
            # (繰り返しと判定されても、実際に鳴っている音を消す方が損失が大きいため)
            _cov = {o for o, _p in todo}
            _tgt = by_bar.get(b, [])
            if _tgt and sum(1 for o in _tgt if o in _cov) < 0.8 * len(_tgt):
                return False
            lvl = repeat_use.get(src, 0)
            repeat_use[src] = lvl + 1
            # [原因2対策] 3回目以降の追加は、音楽ゲートを通った音だけに、強い音から順に、
            # 小節内の半分までとする (小節まるごと同時押しにはしない)
            _add_eligible = set()
            if lvl >= 2:
                _ok = [o for o, _p in todo if musical_double_ok(o, cand[o])]
                _ok.sort(key=lambda o: -score.get(o, 0))
                _add_eligible = set(_ok[:max(1, len(todo) // 2)])
            for o, p in sorted(todo, key=lambda x: x[0]):
                limb_p, x_p, y_p = p["limb"], p["x"], p["y"]
                if lvl == 1 and limb_p in ("LF", "RF"):   # 2回目: 左右反転
                    limb_p = "RF" if limb_p == "LF" else "LF"
                    x_p = int(np.clip(10 - x_p, 2, 5)) if limb_p == "LF" else int(np.clip(10 - x_p, 5, 8))
                if in_all(o) or (limb_p in ("LF", "RF") and in_jump(o)) \
                        or (limb_p in ("LH", "RH") and in_jump(o) and name not in ("Master", "Legend")) \
                        or (limb_p in ("LH", "RH") and not hand_budget_ok()) \
                        or not free(limb_p, o):
                    continue
                hl = p["hold"] if limb_p in ("LF", "RF") else 0
                if hl and (hits_all(o, o + hl) or o + hl > last_ok):
                    hl = 0
                place(limb_p, o, cand[o], hl, (x_p, y_p))
                if lvl >= 2 and not hl and o in _add_eligible:
                    # 追加する手足は assign と同じ方針 [足主体]: 足を優先し、両足同時は
                    # 伴奏が実際に重なっている (ベースと和音が両方強い) 場合だけ許可する
                    _d = cand[o]
                    _extras = ["LF", "RF"] + (["LH", "RH"] if cfg["hand"] > 0 and o >= 288 else [])
                    for extra in _extras:
                        if extra == limb_p or not free(extra, o):
                            continue
                        if extra in ("LF", "RF") and in_jump(o):
                            continue   # [タイミング改定] ジャンプゾーンでは足の追加もしない
                        if extra in ("LH", "RH") and in_jump(o) and name not in ("Master", "Legend"):
                            continue   # ジャンプ中の手の追加もMaster以上だけ
                        if extra in ("LH", "RH") and not hand_budget_ok():
                            continue   # [足主体] 追加も手は予算内だけ
                        if extra in ("LF", "RF") and limb_p in ("LF", "RF") and \
                                not (_d["K"] >= 0.4 * kind_max["K"] and _d["S"] >= 0.4 * kind_max["S"]):
                            continue
                        place(extra, o, _d)
                        break
            return True

        _ev_idx = {o: i for i, o in enumerate(events)}

        def assign(o):
            d = cand[o]
            r = ramp(o)
            hand_ok = (cfg["hand"] > 0 and o >= 288 and r >= 0.6)
            foot_pref = "LF" if st["foot"] == "RF" else "RF"
            hand_pref = "LH" if st["hand"] == "RH" else "RH"
            other_f = "RF" if foot_pref == "LF" else "LF"
            other_h = "RH" if hand_pref == "LH" else "LH"
            # [タイミング改定] ジャンプブロック前後8分の範囲は足を置けない。
            # 手は Master 以上でのみ配置可能で、それ未満は手足とも置けない
            feet_banned = in_jump(o)
            hands_banned = feet_banned and name not in ("Master", "Legend")
            # [足主体] 1本目は常に足。手が1本目になるのは、ジャンプ中 (Master以上) か、
            # 両足とも塞がっていて足では置けない時だけ (補助的な拾い)
            if o in holds and not feet_banned:
                opts = [foot_pref, other_f]
            elif hands_banned:
                opts = []
            elif feet_banned:
                opts = [hand_pref, other_h] if (hand_ok and hand_budget_ok()) else []
            else:
                opts = [foot_pref, other_f]
                if not any(free(l, o) for l in opts) and hand_ok and hand_budget_ok():
                    opts = [hand_pref, other_h]
            primary = next((l for l in opts if free(l, o)), None)
            if primary is None:
                st["dropped"] += 1
                return
            hold_len = 0
            if o in holds and primary in ("LF", "RF"):
                hold_len = holds[o]
                inside = [e for e in events if o < e <= o + hold_len]
                for t0, t1 in zip(inside, inside[1:]):      # 中が詰まる(8分連続)ならロングを短くする
                    if t1 - t0 < ORDERS_PER_BEAT:
                        hold_len = min(hold_len, (t0 - o) // 12 * 12)
                        break
                if hits_all(o, o + hold_len) or hold_len < 24:
                    hold_len = 0
            place(primary, o, d, hold_len)
            # [①対策] 同時押しは音楽ゲートを通った音だけ。拍頭は確定、8分裏は半分の確率。
            # [足主体] 2本目も足を優先する。両足同時は直後の足イベントを消しやすいため、
            # 「次の足イベントまで4分以上空く」か「ベースと和音が両方強い」時だけにし、
            # それ以外の同時押しは手が補助として添える (手の総量は予算で制限)。
            if not hold_len and r >= 0.6 and musical_double_ok(o, d):
                _p_dbl = DBL_RATE[name] if o % 24 == 0 else 0.5 * DBL_RATE[name]
                if rng.random() < _p_dbl:
                    second = None
                    if primary in ("LF", "RF"):
                        _of = "RF" if primary == "LF" else "LF"
                        _i = _ev_idx.get(o, -1)
                        _nxt = events[_i + 1] if 0 <= _i + 1 < len(events) else None
                        _ff_ok = (_nxt is None or _nxt - o >= 24) or \
                            (d["K"] >= 0.4 * kind_max["K"] and d["S"] >= 0.4 * kind_max["S"])
                        if _ff_ok and free(_of, o):
                            second = _of
                        elif hand_ok and hand_budget_ok():
                            second = hand_pref if free(hand_pref, o) else \
                                (other_h if free(other_h, o) else None)
                    else:
                        # 1本目が手 (足が置けなかった) の場合、2本目はもう一方の手だけ
                        # (足はその時点で塞がっている。ジャンプ中も同様)
                        if hand_ok and hand_budget_ok():
                            second = other_h if free(other_h, o) else None
                    if second:
                        place(second, o, d)
                        # 3本同時は、音が3種類とも重なる特に強い音だけに限る
                        if cfg["triple"] > 0 and o % 24 == 0 and layered_kinds(d, 0.4) >= 3 \
                                and rng.random() < cfg["triple"]:
                            third = next((l for l in ("LF", "RF", "LH", "RH")
                                          if l not in (primary, second) and free(l, o)
                                          and not (feet_banned and l in ("LF", "RF"))
                                          and not (l in ("LH", "RH") and not (hand_ok and hand_budget_ok()))), None)
                            if third:
                                place(third, o, d)

        for b in range(nbar + 1):
            if b in repeat_src and try_copy(b, repeat_src[b]):
                continue
            for o in by_bar.get(b, []):
                assign(o)

        by_o = {}                        # 同時に置いた左右の足が交差していたら直す
        for n in spheres:
            if n["noteType"] in (NT_FOOT_L, NT_FOOT_R):
                by_o.setdefault(n["noteOrder"], {})[n["noteType"]] = n
        for dd in by_o.values():
            if NT_FOOT_L in dd and NT_FOOT_R in dd:
                l, r_ = dd[NT_FOOT_L], dd[NT_FOOT_R]
                if l["position"]["x"] >= r_["position"]["x"]:
                    l["position"]["x"], r_["position"]["x"] = 4, 6
                    l["position2D"], r_["position2D"] = pos2d(4, 0), pos2d(6, 0)
        spheres.sort(key=lambda n: (n["noteOrder"], n["noteType"]))
        lines.sort(key=lambda n: (n["noteOrder"], n["lineGroupId"], n["indexInLine"]))
        return spheres, lines, st["dropped"]

    # ---- [NPS撤廃] 目標値への二分探索はしない。閾値を超えた候補を置いた結果がその曲の密度になる ----
    spheres, lines, dropped = build()

    B = Builder(total, ticks_base)
    blocks = sorted((B.block(o, x, y) for o, x, y in blocks_plan), key=lambda n: n["noteOrder"])
    nps = (len(spheres) + len(lines)) / length
    chart = {
        "data": {
            "name": "default",
            "intervalPerSecond": round(bpm / 10, 3),
            "gridSize": {"x": 0, "y": 0},
            "planeSize": {"x": 0.0, "y": 0.0},
            "orderCountPerBeat": ORDERS_PER_BEAT,
            "sphereNodes": spheres,
            "lineNodes": lines,
            "effectNodes": [],
            "roadBlockNodes": blocks,
            "trapNodes": [],
        },
        "beatSubs": 0,
        "BPM": round(bpm, 2),
        "songStartOffset": round(off + shift, 3),
        "NPS": f"{nps:.2f}",
        "developerMode": False,
        "noteSpeed": 1.0,
        "noteJumpOffset": 0.0,
        "interval": 1.0,
        "info": "",
    }
    return chart, {"nps": nps, "dropped": dropped,
                   "repeat_bars": len(repeat_src), "repeat_map": dict(repeat_src)}


# ----------------------------------------------------------------------------
# メイン
# ----------------------------------------------------------------------------
def dotnet_ticks(unix=None):
    return int((unix or time.time()) * 10_000_000) + 621355968000000000


# このプロセスで既に発行した BeatMapId (連続出力時の重複を確実に防ぐための記録)
_USED_BEATMAP_IDS = set()


def _new_beatmap_id():
    """出力ごとに新しい BeatMapId を返す (符号付き32ビット整数の範囲)。

    以前は random.Random(args.seed) から生成していたため、seed が固定
    (CLI の既定値 1 / GUI では常に 1) だと毎回同じ値になっていた。
    ここでは seed を使わず、OS の乱数源 (secrets) から毎回生成する。
    これにより --seed による譜面生成の再現性はそのまま保たれる。
    さらに、このプロセス内で発行済みの値とは重ならないよう記録し、
    万一同じ値が出たら引き直す (32ビット空間では完全な唯一性は
    保証できないが、連続出力での重複はこの仕組みで防げる)。
    """
    while True:
        v = secrets.randbits(32)
        if v >= 2 ** 31:
            v -= 2 ** 32
        if v not in _USED_BEATMAP_IDS:
            _USED_BEATMAP_IDS.add(v)
            return v


def generate(args, log=print, progress=None):
    """譜面を生成して出力フォルダのパスを返す。argsはargparse.Namespace互換。"""
    work = tempfile.mkdtemp(prefix="ddgen_")
    start, end = parse_time(args.start), parse_time(args.end)
    is_url = args.source.startswith(("http://", "https://"))
    preflight(is_url)
    progress = progress or (lambda f, t="": None)
    base = 0.45 if is_url else 0.0          # URL時はダウンロードが全体の45%
    rem = 1.0 - base
    t_trim, t_ana = base + 0.15 * rem, base + 0.40 * rem
    log("--- 開始 ---")
    progress(0.0, "準備中...")
    meta, thumb = {}, None
    try:
        if is_url:
            log("[1/4] YouTubeから取得中...")
            src, thumb, meta = fetch_youtube(
                args.source, work, lambda f, t="": progress(f * base, t))
        else:
            src = args.source
        title = args.title or meta.get("track") or meta.get("title") or \
            os.path.splitext(os.path.basename(src))[0]
        artist = args.artist or meta.get("artist") or meta.get("uploader") or "Unknown"
        safe = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in title).strip() or "song"
        _out = getattr(args, "out", None)
        if _out and str(_out).strip():
            # 指定あり: そのフォルダの直下に SongName のフォルダを作る
            out_base = os.path.abspath(os.path.expanduser(str(_out).strip()))
        else:
            # 未指定: exe (凍結時) / スクリプトのある階層に out を作り、その下に出力する
            # ※ __file__ を使うと --onefile では AppData の一時フォルダになってしまう
            out_base = default_out_base()
        outdir = os.path.join(out_base, safe)
        os.makedirs(outdir, exist_ok=True)

        log("[2/4] 音声を切り出し/整形中...")
        progress(base, "音声を切り出し/整形中...")
        ogg = os.path.join(outdir, "song.ogg")
        wav = os.path.join(work, "cut.wav")
        trim_to_wav(src, wav, start, end)
        dur0 = audio_duration(wav)
        t_first, t_last = sound_bounds(decode_mono(wav))
        cut_s, pad_l, pad_t = shape_audio(wav, ogg, t_first, t_last, dur0)
        length = audio_duration(ogg)

        if thumb:
            shutil.copy(thumb, os.path.join(outdir, "cover.png"))
        else:
            write_placeholder_png(os.path.join(outdir, "cover.png"))

        progress(t_trim, "音楽を解析中 (BPM・オンセット)...")
        log("[3/4] 解析中 (ドラム/旋律の分離・BPM・拍の位置)...")
        y = decode_mono(ogg)
        tf, tl = sound_bounds(y)
        log(f"      無音区間: 前 {tf:.2f}s / 後 {length - tl:.2f}s")
        fades = detect_fades(y, tf, tl)
        if fades["in"]:
            log("      フェードイン検出: %.1f〜%.1f秒 → ノーツを徐々に増やします" % fades["in"])
        if fades["out"]:
            log("      フェードアウト検出: %.1f〜%.1f秒 → ノーツを徐々に減らします" % fades["out"])
        a = analyze(y, getattr(args, "backend", None) or "auto", log)
        log(f"      解析バックエンド: {a.backend}")
        log(f"      旋律ノート検出: {len(getattr(a, 'melody_notes', []))}個")
        if args.bpm:
            bpm = float(args.bpm)
        else:
            bpm, _ = estimate_tempo(a.rhythm_env)
        bpm = round(bpm, 2)
        phi = args.phase if args.phase is not None else refine_phase(a, bpm)
        # 元音声の最初の拍が noteOrder の拍頭に来るよう songStartOffset を決める。
        # (音声は削らない。サンプル譜面と同じ方式: 譜面時刻 = 音声時刻 + songStartOffset)
        off = song_start_offset(phi, bpm)
        shift = float(args.shift or 0.0)
        log(f"      BPM={bpm}  最初の拍={phi:.3f}s  songStartOffset={off + shift:.3f}  曲長={length:.3f}s")

        progress(t_ana, "譜面を生成中...")
        log("[4/4] 譜面を生成中...")
        ticks = dotnet_ticks()
        info = {
            "EditorVersion": "1.6.0",
            "BeatMapId": _new_beatmap_id(),
            "OstId": -1, "OstName": None,
            "CreateTicks": ticks, "CreateTime": str(ticks),
            "SongName": title, "SongLength": f"{length:.3f}",
            "SongAuthorName": artist, "LevelAuthorName": args.level_author,
            "SongPreviewSection": 0.0, "Bpm": str(int(round(bpm))),
            "SongPath": "song.ogg", "CoverPath": "cover.png",
            "DDVR_Easy": None, "DDVR_Normal": None, "DDVR_Hard": None, "DDVR_Env": None,
            "DD_Easy": None, "DD_Normal": None, "DD_Hard": None, "DD_Expert": None,
            "DD_Master": None, "DD_Legend": None, "DD_Env": None,
            "HandNoteHitSound": None, "FootNoteHitSound": None, "FootNoteMissSound": None,
            "LongNoteSlideSound": None, "ObstacleTrapHitSound": None, "GameFailedSound": None,
            "GameEndSound": None, "HandNoteMissSound": None, "GamePauseSound": None,
            "NewHighScoreSound": None,
            "YouTubeVideos": [],
        }
        if is_url:
            yt_off = (start or 0.0) + cut_s - pad_l      # 曲の先頭に対応する動画内の時刻
            if yt_off < 0:
                log("      (動画の開始位置が負になるため0に丸めました。動画は %.2f秒ずれます)" % -yt_off)
                yt_off = 0.0
            info["YouTubeVideos"] = [{"videoUrl": args.source, "offset": round(yt_off, 3),
                                      "isMirror": False}]
        wanted = {d.strip() for d in args.diffs.split(",") if d.strip()}
        dlist = [d for d in DIFF_ORDER if d in wanted]
        # [NPS撤廃] 難易度は閾値 (min_score) の段階で差を付ける入れ子構造:
        # 上位難易度ほど閾値が低く、候補集合は下位の上位集合になるため、密度の順序は構造的に保たれる。
        # NPSによる上限連鎖や作り直しは行わない (NPSは実測値として記録するだけ)。
        built = {}
        prev_nps = None          # [NPS逆転防止] Easy〜Master は実測NPSが下位難易度を下回らないようにする
        prev_dname = None
        for di, dname in enumerate(dlist):
            progress(t_ana + (1.0 - t_ana) * di / len(dlist), f"譜面を生成中... {dname}")
            chart, st = build_difficulty(dname, DIFFS[dname], a, bpm, length, off, shift,
                                         ticks, args.seed, fades)
            if chart is None:
                continue
            if prev_nps is not None and dname != "Legend" and float(chart["NPS"]) < prev_nps:
                # 逆転していたら、その難易度の閾値だけを下げて候補を増やしながら作り直す
                best_chart, best_st = chart, st
                for k in range(1, 9):
                    cfg2 = dict(DIFFS[dname])
                    cfg2["min_score"] = DIFFS[dname]["min_score"] * (0.82 ** k)
                    # 上位難易度ほどブロック数が多く、その前後ゾーンで置ける位置が減って
                    # NPSが頭打ちになる曲があるため、ブロック数も下位難易度側へ寄せていく
                    if prev_dname is not None:
                        cfg2["jump_events"] = max(3, round(DIFFS[dname]["jump_events"] * (0.75 ** k)))
                        cfg2["duck_events"] = max(2, round(DIFFS[dname]["duck_events"] * (0.7 ** k)))
                        # ロングノーツは保持中その手足を塞ぎ、上位難易度ほど数が増えて
                        # タップ数を食うため、ホールド率とトリプル率も下げていく
                        cfg2["hold"] = DIFFS[dname]["hold"] * (0.5 ** k)
                        cfg2["triple"] = max(DIFFS[prev_dname]["triple"],
                                              DIFFS[dname]["triple"] - 0.04 * k)
                    # 閾値を下げても候補が増えない曲 (音数が少ない曲) では、シードも変えて
                    # 同時押し・ロングの抽選結果の違うビルドを試す
                    chart2, st2 = build_difficulty(dname, cfg2, a, bpm, length, off, shift,
                                                   ticks, args.seed + k, fades)
                    if chart2 is None:
                        continue
                    if float(chart2["NPS"]) > float(best_chart["NPS"]):
                        best_chart, best_st = chart2, st2
                    if float(chart2["NPS"]) >= prev_nps:
                        break
                if float(best_chart["NPS"]) > float(chart["NPS"]):
                    log(f"      {dname}: NPS逆転防止のため閾値を下げて再生成 "
                        f"({chart['NPS']} → {best_chart['NPS']})")
                if float(best_chart["NPS"]) < prev_nps:
                    log(f"      {dname}: ⚠ 閾値を下げてもNPS {prev_nps:.2f} に届きませんでした "
                        f"(最良 {best_chart['NPS']})")
                chart, st = best_chart, best_st
            if dname != "Legend":
                prev_nps = float(chart["NPS"]) if prev_nps is None else max(prev_nps, float(chart["NPS"]))
                prev_dname = dname
            built[dname] = (chart, st)

        rows = {}
        for dname in dlist:
            if dname in built:
                d_ = built[dname][0]["data"]
                rows[dname] = (str(len(d_["sphereNodes"])), str(len(d_["lineNodes"])),
                               str(len(d_["roadBlockNodes"])), built[dname][0]["NPS"])
        # 各項目の幅 = 全難易度での最大桁数 + 2 (常に同じ位置で揃う)
        widths = [max(len(r[k]) for r in rows.values()) + 2 for k in range(4)] if rows else [0] * 4
        for dname in dlist:
            if dname not in built:
                continue
            chart, st = built[dname]
            cfg = DIFFS[dname]
            fn = f"{dname}.json"
            with open(os.path.join(outdir, fn), "w", encoding="utf-8") as f:
                json.dump(chart, f, ensure_ascii=False, separators=(",", ":"))
            info[cfg["key"]] = fn
            sp_, ln_, bl_, np_ = rows[dname]
            log(f"      {dname:7s} spheres={sp_.ljust(widths[0])}lines={ln_.ljust(widths[1])}"
                f"blocks={bl_.ljust(widths[2])}NPS={np_.ljust(widths[3])}")
            viol = validate_chart(chart)
            if viol:
                log(f"        ⚠ ルール違反 {len(viol)}件: " + " / ".join(viol[:3]))
        with open(os.path.join(outdir, "info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, separators=(",", ":"))
        progress(1.0, "完了")
        log(f"出力先: {outdir}")
        log("--- 完了 ---")
        return outdir
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="YouTube -> Dance Dash 譜面生成")
    ap.add_argument("source", nargs="?", help="YouTube URL もしくはローカル音声ファイル(省略でGUI起動)")
    ap.add_argument("--start", help="切り出し開始 (例 0:03)")
    ap.add_argument("--end", help="切り出し終了 (例 1:44)")
    ap.add_argument("--out", default=None, help="出力先の親フォルダ(省略時はexe/スクリプトと同じ階層の DDBMGen-out)")
    ap.add_argument("--title")
    ap.add_argument("--artist")
    ap.add_argument("--level-author", default="DDBMGen")
    ap.add_argument("--bpm", type=float, help="BPMを手動指定(自動推定が倍/半分になる場合)")
    ap.add_argument("--phase", type=float,
                    help="最初の拍の位置(秒, 切り出し後の音声基準)を手動指定")
    ap.add_argument("--shift", type=float, default=None,
                    help="songStartOffsetへ加算する微調整(秒)。正で音楽が遅れる=ノーツが相対的に早く見える。通常は不要")
    ap.add_argument("--backend", choices=["auto", "librosa", "scipy"], default="auto",
                    help="音声解析: auto=librosaがあれば使用 / librosa / scipy")
    ap.add_argument("--diffs", default=ALL_DIFFS,
                    help="生成する難易度(カンマ区切り): " + ",".join(DIFFS))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if not args.source:
        gui()
        return
    try:
        generate(args)
    except RuntimeError as e:
        sys.exit("エラー: %s" % e)



# ----------------------------------------------------------------------------
# GUIのウィンドウアイコン (添付の ddgen.ico を埋め込み)
# ----------------------------------------------------------------------------
# exe化(--onefile)しても単体で効くよう、ddgen.ico の中身をそのまま埋め込んでいます。
# 外部ファイルの ddgen.ico は exe 自体のアイコン(PyInstaller --icon 用)として使います。
_DDGEN_ICON_B64 = (
    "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"
    "YII="
)


def _largest_png_from_ico(data):
    """ICO内にPNG形式のフレームがあれば、最も大きいものを返す (iconphoto用)"""
    if len(data) < 6:
        return None
    count = struct.unpack_from("<H", data, 4)[0]
    best = None
    for i in range(count):
        off = 6 + 16 * i
        if off + 16 > len(data):
            break
        w = data[off] or 256
        size, img_off = struct.unpack_from("<II", data, off + 8)
        frame = data[img_off:img_off + size]
        if frame[:8] == b"\x89PNG\r\n\x1a\n" and (best is None or w > best[0]):
            best = (w, frame)
    return best[1] if best else None


def _set_window_icon(root):
    """ウィンドウ左上(タイトルバー)とタスクバーのアイコンを ddgen.ico にする"""
    data = None
    try:
        data = base64.b64decode(_DDGEN_ICON_B64)
    except Exception:  # noqa: BLE001
        data = None
    if not data:
        # 埋め込みが読めない場合だけ、スクリプト/exeと同じ場所の ddgen.ico を探す
        bases = []
        if getattr(sys, "frozen", False):
            bases.append(os.path.dirname(os.path.abspath(sys.executable)))
        if hasattr(sys, "_MEIPASS"):
            bases.append(sys._MEIPASS)
        try:
            bases.append(os.path.dirname(os.path.abspath(__file__)))
        except Exception:  # noqa: BLE001
            pass
        bases.append(os.getcwd())
        for base in bases:
            cand = os.path.join(base, "ddgen.ico")
            if os.path.isfile(cand):
                try:
                    with open(cand, "rb") as f:
                        data = f.read()
                    break
                except Exception:  # noqa: BLE001
                    pass
    if not data:
        return
    # Windows: .ico を一時ファイルに書き出して iconbitmap で設定するのが確実
    if os.name == "nt":
        try:
            fd, tmp = tempfile.mkstemp(prefix="ddgen_", suffix=".ico")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            root._ddgen_icon_path = tmp  # ウィンドウ表示中は消さない
            try:
                root.iconbitmap(default=tmp)
            except Exception:  # noqa: BLE001
                root.iconbitmap(tmp)
            return
        except Exception:  # noqa: BLE001
            pass
    # Windows以外 / iconbitmap失敗時: ICO内のPNGで iconphoto を使う
    try:
        png = _largest_png_from_ico(data)
        if png:
            import tkinter as tk
            photo = tk.PhotoImage(data=base64.b64encode(png))
            root._ddgen_icon_photo = photo  # 参照を残さないと消えてしまう
            root.iconphoto(True, photo)
    except Exception:  # noqa: BLE001
        pass


def gui():
    import queue
    import threading
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk

    # ドラッグ&ドロップは標準tkinterに無いため、tkinterdnd2(推奨)かwindnd(Windows)があれば使う
    dnd_kind = None
    try:
        from tkinterdnd2 import DND_FILES, TkinterDnD
        root = TkinterDnD.Tk()
        dnd_kind = "tkinterdnd2"
    except Exception:   # noqa: BLE001
        root = tk.Tk()
        try:
            import windnd
            dnd_kind = "windnd"
        except Exception:   # noqa: BLE001
            pass
    _set_window_icon(root)
    root.title("Dance Dash 譜面ジェネレーター")
    root.geometry("700x600")
    root.minsize(580, 480)

    frm = ttk.Frame(root, padding=12)
    frm.pack(fill="both", expand=True)
    frm.columnconfigure(1, weight=1)

    v_src, v_title = tk.StringVar(), tk.StringVar()
    v_out = tk.StringVar()
    v_start, v_end = tk.StringVar(), tk.StringVar()
    last_out = {"path": None}
    state = {"busy": False}

    # --- 入力欄 ---
    ttk.Label(frm, text="YouTube URL / ファイルパス").grid(row=0, column=0, sticky="w", pady=4)
    ent_src = ttk.Entry(frm, textvariable=v_src)
    ent_src.grid(row=0, column=1, sticky="ew", padx=6)

    def browse():
        f = filedialog.askopenfilename(
            title="音声ファイルを選択",
            filetypes=[("音声/動画", "*.mp3 *.wav *.ogg *.flac *.m4a *.aac *.opus *.webm *.mp4"),
                       ("すべて", "*.*")])
        if f:
            v_src.set(f)
    btn_browse = ttk.Button(frm, text="参照...", command=browse)
    btn_browse.grid(row=0, column=2)

    v_hint = tk.StringVar()
    ttk.Label(frm, textvariable=v_hint, foreground="#666666").grid(
        row=1, column=1, columnspan=2, sticky="w", padx=6)

    ttk.Label(frm, text="SongName").grid(row=2, column=0, sticky="w", pady=4)
    ent_title = ttk.Entry(frm, textvariable=v_title)
    ent_title.grid(row=2, column=1, columnspan=2, sticky="ew", padx=6)
    ttk.Label(frm, text="出力フォルダ名とinfo.jsonのSongNameになります (空欄 = 動画タイトル/ファイル名)",
              foreground="#666666").grid(row=3, column=1, columnspan=2, sticky="w", padx=6)

    ttk.Label(frm, text="出力先ディレクトリ").grid(row=4, column=0, sticky="w", pady=4)
    ent_out = ttk.Entry(frm, textvariable=v_out)
    ent_out.grid(row=4, column=1, sticky="ew", padx=6)

    def browse_out():
        d = filedialog.askdirectory(
            title="出力先ディレクトリを選択",
            initialdir=(v_out.get().strip() or _app_dir()))
        if d:
            v_out.set(d)
    btn_browse_out = ttk.Button(frm, text="参照...", command=browse_out)
    btn_browse_out.grid(row=4, column=2)
    ttk.Label(frm, text="このフォルダの下にSongNameのフォルダを作って出力します (空欄 = exeと同じ階層の DDBMGen-out フォルダ)",
              foreground="#666666").grid(row=5, column=1, columnspan=2, sticky="w", padx=6)

    ttk.Label(frm, text="開始位置 (start)").grid(row=6, column=0, sticky="w", pady=4)
    row1 = ttk.Frame(frm)
    row1.grid(row=6, column=1, columnspan=2, sticky="w", padx=6)
    ent_start = ttk.Entry(row1, textvariable=v_start, width=12)
    ent_start.pack(side="left")
    ttk.Label(row1, text="  例: 0:03 /   3   (空欄 = 先頭から)").pack(side="left")

    ttk.Label(frm, text="終了位置 (end)").grid(row=7, column=0, sticky="w", pady=4)
    row2 = ttk.Frame(frm)
    row2.grid(row=7, column=1, columnspan=2, sticky="w", padx=6)
    ent_end = ttk.Entry(row2, textvariable=v_end, width=12)
    ent_end.pack(side="left")
    ttk.Label(row2, text="  例: 1:44 / 104   (空欄 = 最後まで)").pack(side="left")

    row3 = ttk.Frame(frm)
    row3.grid(row=8, column=0, columnspan=3, sticky="ew", pady=8)
    btn_run = ttk.Button(row3, text="譜面を生成")
    btn_run.pack(side="left")
    btn_open = ttk.Button(row3, text="出力フォルダを開く", state="disabled")
    btn_open.pack(side="left", padx=8)

    bar = ttk.Progressbar(frm, mode="determinate", maximum=100, value=0)
    bar.grid(row=9, column=0, columnspan=2, sticky="ew")
    v_prog = tk.StringVar(value="0%")
    ttk.Label(frm, textvariable=v_prog, width=6, anchor="e").grid(row=9, column=2, sticky="e")
    v_status = tk.StringVar(value="待機中")
    ttk.Label(frm, textvariable=v_status).grid(row=10, column=0, columnspan=3, sticky="nw", pady=(2, 0))

    logbox = scrolledtext.ScrolledText(frm, height=12, state="disabled", wrap="word")
    logbox.grid(row=11, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
    frm.rowconfigure(10, weight=0)
    frm.rowconfigure(11, weight=1)

    q = queue.Queue()

    # --- ログ(先頭にタイムスタンプ。空行はそのまま) ---
    def append(msg):
        if msg != "":
            msg = time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg
        logbox.configure(state="normal")
        logbox.insert("end", msg + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")

    # --- 処理中は入力欄・ボタンを操作不能にする ---
    locked = [ent_src, btn_browse, ent_title, ent_out, btn_browse_out, ent_start, ent_end, btn_run]

    def set_busy(busy):
        state["busy"] = busy
        for w in locked:
            w.configure(state="disabled" if busy else "normal")
        btn_open.configure(
            state="normal" if (not busy and last_out["path"]) else "disabled")

    def open_out():
        if last_out["path"] and os.path.isdir(last_out["path"]):
            if os.name == "nt":
                os.startfile(last_out["path"])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", last_out["path"]])
            else:
                subprocess.Popen(["xdg-open", last_out["path"]])
    btn_open.configure(command=open_out)

    # --- ドラッグ&ドロップ ---
    def set_source_from_drop(paths):
        if state["busy"] or not paths:
            return
        path = str(paths[0]).strip().strip('"')
        if os.path.isdir(path):
            messagebox.showwarning("ファイルを指定してください",
                                   "フォルダではなく音源ファイルをドロップしてください。")
            return
        v_src.set(path)

    if dnd_kind == "tkinterdnd2":
        def on_drop(ev):
            set_source_from_drop(root.tk.splitlist(ev.data))
        for w in (root, ent_src):
            w.drop_target_register(DND_FILES)
            w.dnd_bind("<<Drop>>", on_drop)
    elif dnd_kind == "windnd":
        def on_drop_w(files):
            set_source_from_drop([f.decode("mbcs", "replace") if isinstance(f, bytes) else f
                                  for f in files])
        try:
            try:
                windnd.hook_dropfiles(root, func=on_drop_w, force_unicode=True)
            except TypeError:       # 古いwindndにはforce_unicodeが無い
                windnd.hook_dropfiles(root, func=on_drop_w)
        except Exception:   # noqa: BLE001
            dnd_kind = None
    if dnd_kind:
        v_hint.set("音源ファイルは、この画面へのドラッグ&ドロップでも指定できます")
    else:
        v_hint.set("ドラッグ&ドロップを使うには: python -m pip install tkinterdnd2 "
                   "(未導入でも「参照...」で選べます)")

    # --- 実行 ---
    def worker(ns):
        try:
            out = generate(ns, lambda m: q.put(("log", m)),
                           lambda f, t="": q.put(("prog", (f, t))))
            q.put(("ok", out))
        except Exception as e:   # noqa: BLE001 - 画面に表示する
            q.put(("err", str(e) or repr(e)))

    def set_progress(frac, text):
        frac = min(max(frac, 0.0), 1.0)
        bar["value"] = frac * 100
        v_prog.set("%d%%" % round(frac * 100))
        if text:
            v_status.set(text)

    def start_run():
        src = v_src.get().strip().strip('"')
        if not src:
            messagebox.showwarning("入力が必要です", "YouTube URL かファイルパスを入力してください。")
            return
        try:
            st, en = parse_time(v_start.get().strip() or None), parse_time(v_end.get().strip() or None)
        except ValueError:
            messagebox.showwarning("時間の形式が不正です", "開始/終了は 1:44 や 104 のように入力してください。")
            return
        if st is not None and en is not None and en <= st:
            messagebox.showwarning("時間の指定が不正です", "終了位置は開始位置より後にしてください。")
            return
        if not src.startswith(("http://", "https://")) and not os.path.isfile(src):
            messagebox.showwarning("ファイルが見つかりません", src)
            return
        ns = argparse.Namespace(
            source=src, start=v_start.get().strip() or None, end=v_end.get().strip() or None,
            out=v_out.get().strip() or None, title=v_title.get().strip() or None, artist=None, level_author="DDBMGen",
            bpm=None, phase=None, shift=None, diffs=ALL_DIFFS, seed=1,
            backend="auto")
        last_out["path"] = None
        set_busy(True)
        set_progress(0.0, "開始...")
        threading.Thread(target=worker, args=(ns,), daemon=True).start()
        root.after(100, poll)

    def poll():
        finished = False
        while True:
            try:
                kind, val = q.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                append(val)
            elif kind == "prog":
                set_progress(*val)
            elif kind == "ok":
                last_out["path"] = val
                append("")          # 正常完了後は空行を2行入れて、連続実行時に見やすくする
                append("")
                finished = True
            elif kind == "err":
                append("エラー: " + val)
                v_status.set("エラーで中断しました")
                finished = True
        if finished:
            set_busy(False)
        else:
            root.after(100, poll)

    # --- 右クリックメニュー(切り取り/コピー/貼り付け/すべて選択) ---
    def attach_context_menu(w, editable=True):
        menu = tk.Menu(root, tearoff=0)

        def has_selection():
            try:
                return bool(w.selection_present()) if editable else bool(w.tag_ranges("sel"))
            except tk.TclError:
                return False

        def clipboard_has_text():
            try:
                return bool(root.clipboard_get())
            except tk.TclError:
                return False

        def select_all():
            w.focus_set()
            if editable:
                w.select_range(0, "end")
                w.icursor("end")
            else:
                w.tag_add("sel", "1.0", "end")

        if editable:
            menu.add_command(label="切り取り", command=lambda: w.event_generate("<<Cut>>"))
        menu.add_command(label="コピー", command=lambda: w.event_generate("<<Copy>>"))
        if editable:
            menu.add_command(label="貼り付け", command=lambda: w.event_generate("<<Paste>>"))
        menu.add_separator()
        menu.add_command(label="すべて選択", command=select_all)

        def popup(ev):
            if editable and str(w.cget("state")) == "disabled":     # 処理中は操作できない
                return "break"
            w.focus_set()
            sel = "normal" if has_selection() else "disabled"
            if editable:
                menu.entryconfigure("切り取り", state=sel)
                menu.entryconfigure("貼り付け", state="normal" if clipboard_has_text() else "disabled")
            menu.entryconfigure("コピー", state=sel)
            try:
                menu.tk_popup(ev.x_root, ev.y_root)
            finally:
                menu.grab_release()
            return "break"

        w.bind("<Button-3>", popup)
        if sys.platform == "darwin":            # macOSは右クリックの割り当てが異なる
            w.bind("<Button-2>", popup)
            w.bind("<Control-Button-1>", popup)

    for _w in (ent_src, ent_title, ent_out, ent_start, ent_end):
        attach_context_menu(_w, editable=True)
    attach_context_menu(logbox, editable=False)

    btn_run.configure(command=start_run)
    ent_src.focus_set()
    root.mainloop()


if __name__ == "__main__":
    main()
