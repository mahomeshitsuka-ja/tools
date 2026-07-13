# -*- coding: utf-8 -*-
"""音声ファイルをローカルで文字起こしする (faster-whisper / large-v3)
 
Usage:
    python transcribe.py <audio_file>
 
入力と同じ場所に .txt(本文)と .srt(字幕)を出力する。
処理はすべてローカルで完結し、音声を外部に送信しない。
 
Requires: pip install faster-whisper
"""
 
import sys
import os
from faster_whisper import WhisperModel
 
 
def format_timestamp(seconds: float) -> str:
    """秒数を SRT 形式 (HH:MM:SS,mmm) に変換"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
 
 
def main():
    if len(sys.argv) < 2:
        print("使い方: python transcribe.py 音声ファイル.mp3")
        sys.exit(1)
 
    audio_path = sys.argv[1]
    # モデルのロードは重いので、ファイルの存在確認を先に済ませる
    if not os.path.exists(audio_path):
        print(f"ファイルが見つかりません: {audio_path}")
        sys.exit(1)
 
    # CUDA が使えなければ CPU + int8 にフォールバック
    try:
        model = WhisperModel("large-v3", device="cuda", compute_type="float16")
        print("GPUモードで実行します")
    except Exception:
        model = WhisperModel("large-v3", device="cpu", compute_type="int8")
        print("CPUモードで実行します(実時間の数倍かかる場合あり)")
 
    segments, info = model.transcribe(
        audio_path,
        language="ja",   # 自動判定は冒頭が無音だと外すことがあるため固定
        beam_size=5,
        vad_filter=True,  # 無音区間での繰り返し出力(Whisperの既知の癖)対策
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=True,
        # 固有名詞が多い音声では initial_prompt にヒントを与えると精度が上がる
        # initial_prompt="会議の録音。株式会社〇〇、△△プロジェクトについての議論。",
    )
 
    print(f"検出言語: {info.language} (確度 {info.language_probability:.0%})")
    print(f"音声の長さ: {info.duration:.1f} 秒\n")
 
    base, _ = os.path.splitext(audio_path)
    txt_path = base + ".txt"
    srt_path = base + ".srt"
 
    # segments は遅延評価。ループで取り出しながら逐次書き込むことで
    # 長時間音声でもメモリを食わない
    with open(txt_path, "w", encoding="utf-8") as txt, \
         open(srt_path, "w", encoding="utf-8") as srt:
        for i, seg in enumerate(segments, start=1):  # SRT の通し番号は 1 始まり
            text = seg.text.strip()
            print(f"[{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}] {text}")
 
            txt.write(text + "\n")
 
            srt.write(f"{i}\n")
            srt.write(f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n")
            srt.write(text + "\n\n")
 
    print(f"\n完了: {txt_path} / {srt_path}")
 
 
if __name__ == "__main__":
    main()
