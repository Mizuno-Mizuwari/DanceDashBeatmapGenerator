# Third-Party Notices

本ソフトウェアは、以下のサードパーティ製ライブラリ・ツールを利用しています。
各コンポーネントの著作権およびライセンス条件は、それぞれの権利者および
ライセンスに従います。本ソフトウェア本体のライセンスは `LICENSE.md` を
参照してください。

## 直接利用しているもの

| 名前 | 用途 | ライセンス |
|---|---|---|
| Python | 実行環境 (exe 配布時は PyInstaller により同梱) | PSF License |
| NumPy | 数値計算 | BSD-3-Clause |
| SciPy | 信号処理 (ピーク検出等) | BSD-3-Clause |
| librosa | 音声解析 (任意。未導入時は SciPy 版で動作) | ISC |
| yt-dlp | YouTube からの音声・情報の取得 | Unlicense |
| FFmpeg / ffprobe | 音声の変換・切り出し・情報取得 (外部ツール。本体には同梱されません) | LGPL-2.1-or-later (ビルド構成により GPL-2.0-or-later / GPL-3.0-or-later になる場合があります) |
| PyInstaller | exe のビルドに使用 (ビルドツール) | GPL-2.0-or-later with exception (生成した exe には任意のライセンスを適用できます) |
| tkinter (Tcl/Tk) | GUI | Tcl/Tk License (BSD-style) |
| tkinterdnd2 | GUI のドラッグ＆ドロップ (任意。未導入時はドラッグ＆ドロップなしで動作) | MIT (ただし同梱の tkdnd 本体は Tcl/Tk License (BSD-style)) |
| windnd | GUI のドラッグ＆ドロップ (Windows 向けの任意依存。tkinterdnd2 が無い場合に使用) | MIT |

## 注意事項

- **tkinterdnd2 について**: ラッパー自体は MIT License ですが、同梱される
  tkdnd 本体は Tcl/Tk と同じライセンス (BSD-style) です。exe に同梱する
  場合は両方の表示が必要です。なお tkinterdnd2 / windnd はどちらも任意
  依存であり、同梱されなくてもドラッグ＆ドロップが無効になるだけで
  本体の動作に影響はありません。
- **exe を配布する場合**: PyInstaller が同梱するのは上記の直接依存だけでは
  ありません。librosa の依存 (numba、soundfile / libsndfile、soxr 等) を含め、
  実際に同梱された全パッケージの著作権表示とライセンス全文を配布物に
  含める必要があります。ビルド環境で `pip-licenses` 等を使って一覧を
  生成し、内容を確認してください (LGPL のライブラリが含まれる場合が
  あります)。
- **FFmpeg を一緒に配布する場合**: FFmpeg 本体のライセンス表示に加え、
  使用したビルドのライセンス (LGPL か GPL か) を確認し、その条件に従って
  ください。特に GPL ビルドを同梱する場合はソースコード提供等の義務が
  発生します。同梱せず、利用者に別途インストールしてもらう形であれば、
  本ソフトウェア側の義務は生じません。
- 各ライブラリのライセンス全文は、それぞれの公式リポジトリ / 配布物に
  含まれています。
