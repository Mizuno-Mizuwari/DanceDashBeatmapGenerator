# [DanceDashBeatmapGenerator](https://github.com/Mizuno-Mizuwari/DanceDashBeatmapGenerator)

バージョン: v1.0.0

YouTube の URL またはローカル音声ファイルから、DanceDash 用の譜面セットを自動生成するツールです。
シャッフルダンス的な自然さは流石に出せませんが、リズムに合わせて体を動かして遊べる程度の譜面が生成されます。

EXE DL: https://github.com/Mizuno-Mizuwari/DanceDashBeatmapGenerator/releases

[Transelated this guide for EN-players](#for_en)

## 出力されるもの

`<出力先>/<SongName>/` の中に、以下が生成されます。

- `info.json` — 楽曲情報と各難易度の対応表
- `Easy.json` / `Normal.json` / `Hard.json` / `Expert.json` / `Master.json` / `Legend.json` — 各難易度の譜面
- `song.ogg` — 切り出した音声
- `cover.png` — サムネイル画像（取得できない場合はプレースホルダー）

出力先を指定しない場合、exe / スクリプトと同じ階層の `DDBMGen-out` フォルダの下に出力されます。

## 生成の仕様 (v1.0.0)

- **旋律ベースの配置**: 曲から旋律（メロディ）を検出し、その音の並びを中心にノーツを配置します。ベースと和音は第2の声として補助的に使われます。
- **足が主役、手は補助**: 本作のモチーフであるシャッフルダンスに合わせ、足のステップが配置の中心です。手ノーツは、同時押しの添えや、両足が塞がっている箇所の補助としてのみ置かれます。
- **同時押しは音楽に合う音だけ**: 同時押しは、音が実際に重なっている・際立っているタイミングにだけ置かれます。数や間隔ではなく、音楽的な必然性で判断します。
- **難易度ごとのタイミング**:
  - Easy / Normal: 4分音符のみ
  - Hard / Expert / Master: 4分音符と8分音符まで
  - Legend: 制限なし（12分音符・16分音符も使用）
- **ジャンプブロック周辺**: ジャンプブロックの前後8分音符の範囲には足ノーツを置きません。手ノーツは Master 以上でのみ置かれます。
- **密度は曲に追従**: 目標 NPS のような固定の密度目標はありません。ノーツの密度は曲そのものの音の量と盛り上がりに従って決まります。各譜面 JSON に記録される `NPS` は実測値です。なお Easy から Master の間では、実測 NPS が難易度の逆転を起こさないようになっています。
- **その他**: 曲の前後に約1秒の無音を確保、同じ手足は4分音符より速く動かさない、ロングノーツの開始・終了は4分音符の位置、フェードイン / フェードアウトに合わせた密度の増減など、実際に踊って遊べることを優先したルールで生成します。

CUI実行の場合は`--diffs` で生成する難易度を絞ることもできます。

## 依存ライブラリ
- 必須（exe実行）
  - FFmpeg / ffprobe（音声の変換・切り出しに必須）
    - PowerShellで以下のコマンドを実行、または以下のURLからダウンロードしてパスを通してください
      - コマンド: `winget install ffmpeg`（インストール後にターミナルを開き直してください）
      - URL：https://ffmpeg.org/download.html

- CUI実行（上級者向け）、またはpyファイルを直接実行したい場合（奇特な方向け）
  - Python 3.9 以上
  - NumPy、SciPy
  - yt-dlp（YouTube の URL を指定する場合のみ）
  - librosa（任意。未導入の場合は SciPy 版の解析で動作します）
  - tkinterdnd2（任意。GUI のドラッグ＆ドロップ用。Windows では windnd でも可。未導入でもドラッグ＆ドロップが無効になるだけで動作します）

## 使い方（Windows exe）

```
1. 「YouTube URL / 音声ファイル」に URL またはローカル音声ファイルを指定します
2. 「SongName」に出力フォルダ名を入力します（空欄の場合は動画タイトル / ファイル名になります）
3. 「出力先ディレクトリ」を指定します（空欄の場合は exe / スクリプトと同じ階層の `DDBMGen-out` フォルダになります）
4. 必要に応じて開始位置・終了位置（例: `0:03`）を指定します
```

## 使い方（GUI）

pyファイルを引数なしで実行すると GUI が開きます。
GUI起動後の使い方はexeと同じです。

## 使い方（コマンドライン・上級者向け）

```
python DDBMGen.py "https://www.youtube.com/watch?v=..." --start 0:03 --end 1:44
python DDBMGen.py ./music.mp3 --title "曲名" --artist "アーティスト名"
```

主なオプション：`--start` / `--end`（切り出し範囲）、`--out`（出力先の親フォルダ）、`--title` / `--artist`、`--level-author`（譜面作者名）、`--bpm`（BPM を手動指定）、`--phase`（最初の拍の位置を手動指定）、`--shift`（譜面全体のタイミング微調整）、`--backend`（解析バックエンド: auto / librosa / scipy）、`--diffs`（生成する難易度、カンマ区切り）、`--seed`

## 注意事項

- 本ツールは DanceDash 公式とは関係のない、非公式のファンメイドツールです。
- 生成した音声・画像・譜面データの権利は、元の楽曲・動画等の権利者に帰属します。生成物の利用・再配布は、利用者自身の責任において、権利者の許諾および各サービスの利用規約の範囲内で行ってください。
- YouTube からの取得は、YouTube の利用規約および対象動画の権利に注意してください。

## ライセンス

本ソフトウェア自体のライセンスは `LICENSE.md`（MIT License）を、利用しているライブラリ・ツールのライセンスは `THIRD_PARTY_NOTICES.md` を参照してください。


# for_EN

Version: v1.0.0

A tool that automatically generates a set of charts (beatmaps) for DanceDash from a YouTube URL or a local audio file.
While it can’t quite replicate the natural flow of a shuffle dance, it does generate charts that allow you to have fun moving your body to the rhythm.
However, the GUI does not support English.

EXE DL: https://github.com/Mizuno-Mizuwari/DanceDashBeatmapGenerator/releases

## Output

The following files are generated inside `<output destination>/<SongName>/`:

- `info.json` — Song information and the index of difficulties
- `Easy.json` / `Normal.json` / `Hard.json` / `Expert.json` / `Master.json` / `Legend.json` — The chart for each difficulty
- `song.ogg` — The trimmed audio
- `cover.png` — The thumbnail image (a placeholder is used if it cannot be obtained)

If no output destination is specified, the files are output under the `DDBMGen-out` folder, located next to the exe / script.

## Generation Specification (v1.0.0)

- **Melody-based placement**: The melody is detected from the song, and notes are placed around its sequence of notes. The bass and harmony are used as a secondary voice to support it.
- **Feet lead, hands support**: In line with the shuffle dance that inspired this game, foot steps are the center of placement. Hand notes are placed only as an accompaniment in simultaneous presses, or as support where both feet are occupied.
- **Simultaneous presses only where the music calls for them**: Simultaneous presses are placed only at timings where sounds actually overlap or stand out. They are judged by musical necessity, not by count or spacing.
- **Timing by difficulty**:
  - Easy / Normal: Quarter notes only
  - Hard / Expert / Master: Up to quarter notes and eighth notes
  - Legend: No restrictions (12th notes and 16th notes are also used)
- **Around jump blocks**: No foot notes are placed within an eighth note before or after a jump block. Hand notes are placed there only on Master and above.
- **Density follows the song**: There is no fixed density target such as a target NPS. Note density is determined by the amount of sound in the song itself and how it builds up. The `NPS` recorded in each chart JSON is a measured value. In addition, between Easy and Master, the measured NPS is kept from inverting across difficulties.
- **Other rules**: About 1 second of silence is kept before and after the song, the same hand or foot is never moved faster than a quarter note, long notes start and end on quarter-note positions, and density rises and falls with fade-ins and fade-outs — rules that prioritize being able to actually dance and play.

When running from the CLI, you can also limit which difficulties are generated with `--diffs`.

## Dependencies
- Required (to run the exe)
  - FFmpeg / ffprobe (required for audio conversion and trimming)
    - Run the following command in PowerShell, or download it from the URL below and add it to your PATH
      - Command: `winget install ffmpeg` (reopen the terminal after installing)
      - URL: https://ffmpeg.org/download.html

- For CLI use (advanced users), or if you want to run the py file directly (for the curious)
  - Python 3.9 or later
  - NumPy, SciPy
  - yt-dlp (only when specifying a YouTube URL)
  - librosa (optional. If not installed, analysis runs on the SciPy-based version)
  - tkinterdnd2 (optional. For drag & drop in the GUI. On Windows, windnd can be used instead. If not installed, the tool still works, with drag & drop disabled)

## Usage (Windows exe)

```
1. Specify a URL or a local audio file in "YouTube URL / Audio file"
2. Enter the output folder name in "SongName" (if left blank, the video title / file name is used)
3. Specify the "Output directory" (if left blank, the `DDBMGen-out` folder next to the exe / script is used)
4. If needed, specify the start and end positions (e.g. `0:03`)
```

## Usage (GUI)

Running the py file with no arguments opens the GUI.
Once the GUI is open, usage is the same as with the exe.

## Usage (Command Line, Advanced)

```
python DDBMGen.py "https://www.youtube.com/watch?v=..." --start 0:03 --end 1:44
python DDBMGen.py ./music.mp3 --title "Song Title" --artist "Artist Name"
```

Main options: `--start` / `--end` (trim range), `--out` (parent folder of the output), `--title` / `--artist`, `--level-author` (chart author name), `--bpm` (specify the BPM manually), `--phase` (specify the position of the first beat manually), `--shift` (fine adjustment of the timing of the whole chart), `--backend` (analysis backend: auto / librosa / scipy), `--diffs` (difficulties to generate, comma-separated), `--seed`

## Notes

- This tool is an unofficial fan-made tool and is not affiliated with the official DanceDash.
- The rights to the audio, images, and chart data generated belong to the rights holders of the original songs, videos, etc. Any use or redistribution of generated content is at your own responsibility, within the scope of the rights holders' permission and the terms of service of each service.
- When fetching from YouTube, please be mindful of YouTube's terms of service and the rights of the target video.

## License

For the license of this software itself, see `LICENSE.md` (MIT License). For the licenses of the libraries and tools it uses, see `THIRD_PARTY_NOTICES.md`.
