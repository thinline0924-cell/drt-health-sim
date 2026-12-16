# CLAUDE.md

このリポジトリは、卒業論文「過疎地域へのDRT導入による閉じこもりの減少と医療費抑制効果の推計」のシミュレーターである。

## 最初に読むもの
- `docs/SPEC.md`：仕様のすべて。ここに書かれていないことは決めずに質問する。
- `configs/params.yaml`：全パラメータ。値・単位・出典・状態・範囲を持つ。

## 守ること
1. 数値をコードに直接書かない。必ず params.yaml から読む。新しい数値が必要になったら、params.yaml に出典と状態つきで追加を提案し、勝手に値を決めない。
2. 出典のない値を作らない。出典が分からない値は `status: tbd` または `source: "調査中"` とし、その旨を報告する。
3. 共通乱数法を壊さない。町・住民・希望はシナリオに依存してはならない（SPEC 4.2節）。
4. 交通の計算（simulate.py まで）と健康の計算（health.py）を混ぜない。
5. テストを先に書く。手計算の例は、テストのコメントに計算の過程を書く。
6. 仕様書の段階（SPEC 15章）を飛ばさない。前の段階のテストがすべて通ってから次へ進む。
7. 作らないもの（SPEC 1.3節）を作らない。費用・回収率、OSMnx など。画面（`src/drtsim/app/`）は本体を呼ぶだけにし、計算の中身を画面に書かない。
8. 結果の数字を報告するときは、master_seed、シナリオ、上書きしたパラメータを必ず添える。
9. 数値や手順の出典は SPEC 18章の資料に限る。19章の資料は使わない。ほかの資料が必要になったら、使う前に提案して確認を待つ。
10. 結果の表と図は、住民像（ペルソナ）ごとに出すことを基本にする（SPEC 6.3節）。
11. 配車は論文の手順（SPEC 9.2節）をそのまま実装する。独自の改良を加えない。
12. シナリオは SPEC 12.1節の四つ（S0 現状、S1 DRT全面〔比較用〕、S2 フィーダー型、S3 補完型）。主な比較は S2・S3 である。

## コマンド
- 画面の起動（Windows）：`start.bat` をダブルクリック。または `uv run python -m drtsim.app`
- テスト：`uv run pytest`
- 1回の実行：`uv run python -m drtsim.simulate --scenario S0 --seed 1`
- 実験：`uv run python -m drtsim.experiment run`（止めても同じコマンドで続きから。見積もりは `estimate`、表と図だけは `figures`）
- 画面：`uv run python -m drtsim.app`（Windows は start.bat。http://127.0.0.1:8765/）
- キャリブレーション：`uv run python -m drtsim.calibrate configs/experiments/calibrate.yaml`
- パラメータ一覧：`uv run python -m drtsim.params --list`

## コードの書き方
- 型ヒントをつける。関数は短く、一つの仕事だけをさせる。
- 時刻は分（float）、距離はメートル（float）。単位の変換は params.py だけで行う。
- 乱数は `numpy.random.Generator` を引数で受け取る。グローバルな乱数は使わない。
- 出力は parquet（表）と csv（要約）。図は PNG（300dpi）と PDF。
- コメントと docstring は日本語でよい。関数名・変数名は英語。

## 報告の仕方
- 作業の終わりに、変更したファイル、通ったテスト、出た数字、仕様書との違い、未解決の点を書く。
- 仕様書と違うことをした場合は、理由を書き、仕様書の修正案を出す。
