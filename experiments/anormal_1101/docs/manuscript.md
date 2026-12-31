# 修論に挿入する節

[本文](thesis-1101.tex)は合成生活ログ1101-v1の主比較と、2034年の2経路を生成する前に定めた補助比較を扱う。追試1101-k1とID1002の成績を合算していない。旧稿の[開発経過](thesis-development.tex)は開発途中の記録であり、最終評価の節には挿入しない。

## 節だけを組版する

LaTeXのソースはUTF-8。LuaLaTeX、LuaTeX-ja、biblatex、Biber、Noto Serif CJK JPとNoto Sans CJK JPを使用した。Hiragino Mincho ProNとHiragino Kaku Gothic ProNも選択できる。次のコマンドを配布用ZIPの展開先、またはリポジトリの `experiments/anormal_1101/docs/` を複製した作業用ディレクトリで実行する。リポジトリから複製する場合は `../reports/figures/` の相対位置も維持する。

```bash
lualatex -interaction=nonstopmode -halt-on-error preview-1101.tex
biber preview-1101
lualatex -interaction=nonstopmode -halt-on-error preview-1101.tex
lualatex -interaction=nonstopmode -halt-on-error preview-1101.tex
```

[単独確認用の前文](preview-1101.tex)は論文の現行の節・表番号を初期値に使う。図は `figures/anormal-1101/` のベクトルPDFを優先し、その場所にない場合はリポジトリのPNGを使う。いずれも表5.3〜5.7、図5.1〜5.3、式(5.1)〜(5.3)に相当する。章全体の組版ではLaTeXに番号を任せる。

## 論文に組み込む場合

対象は [master_paper の第5章](https://github.com/shunsuke-tanaka-creator/master_paper/blob/8543039be90e951b384b08faf5a30b7ada630702/chapters/05-evaluation.tex)。元の論文や参考文献は変更していない。

1. 論文用の作業コピーに `chapters/thesis-1101.tex` を置く。図は論文のルートから `figures/anormal-1101/` に `participants`、`transitions`、`ablations` の3点を置く。ファイルごとにPDFかPNGのいずれかを使う。
2. [related.bib](related.bib) から `koutnik2014clockwork` と `chung2017hmrnn` を既存の参考文献に追記する。既に同じ文献があるときは引用キーをそろえ、重複登録を避ける。
3. 「時間窓と状態継承の比較計画」の後、「実験2」の直前で `\input{chapters/thesis-1101}` とする。第4章への参照は既存の `chap:model` を用いる。論文の前文と文献一覧はそのまま使い、`preview-1101.tex` のカウンターは持ち込まない。
4. 論文全体にLuaLaTeXとBiberを適用して相互参照を確認する。論文中の「共有」と本実験の時間尺度間の共有には[定義の違い](position.md)がある。挿入先で表現を統一する際もこの違いを残す。

## 数値を照合する

[5表の原稿](../reports/evaluation/results-1101.tex) は `paper_tables` が生成する。[主な数表](../reports/evaluation/results-1101.md)と同じ入力を使用した。5個の表環境を本文にそのまま挿入済みなので、両方のファイルを同時に読み込まない。差は丸める前のF1から求める。主比較の採点表は [intervals.csv](../reports/evaluation/intervals.csv)、要素別の比較は [contrasts.csv](../reports/evaluation/contrasts.csv)、検出期限と遅延は [timing_intervals.csv](../reports/evaluation/timing_intervals.csv) にある。より詳しい検算手順は [review.md](review.md) を参照する。

[実験のREADME](../README.md) から `paper_tables` と `figures` を実行できる。表・本文・引用・図版の対応は `tests/test_manuscript.py` で照合する。PDFの組版にだけ必要なパッケージは、モデルの学習・評価には不要である。
