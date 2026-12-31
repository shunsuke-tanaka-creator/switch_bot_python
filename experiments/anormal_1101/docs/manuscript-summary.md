# 修論用の実験結果と考察

[初回の節](thesis-1101.tex)、[報告頻度の追試](thesis-k1.tex)、[比較のまとめと考察](thesis-summary.tex)の順に、第5章の「時間窓と状態継承の比較計画」の後に置く想定で作成した。最終評価を終えた3実験の異なる人物は合成24人。学習途中で終了した1301-u1は比較表から除いた。修論本体は変更していない。

## まとめの節だけを組版する

配布用ZIPの展開先か、実験ディレクトリを複製した作業用の `docs` で実行する。LuaLaTeX、LuaTeX-ja、Noto Serif CJK JPとNoto Sans CJK JPを用いる。リポジトリでは `../reports/figures/three-studies.png`、配布版では `figures/anormal-summary/three-studies.pdf` を読む。

```sh
lualatex -halt-on-error preview-summary.tex
lualatex -halt-on-error preview-summary.tex
lualatex -halt-on-error preview-summary.tex
```

## 修論に入れる場合

[初回の図と文献](manuscript.md)と[追試の図](manuscript-k1.md)を準備する。最後の節の図は論文ルートから `figures/anormal-summary/three-studies.pdf` または同名のPNGとする。論文では確認用の前文やカウンターを使わず、本文用の3ファイルを `chapters` に置く。

```tex
\input{chapters/thesis-1101}
\input{chapters/thesis-k1}
\input{chapters/thesis-summary}
```

[数値の出典と限界](experiments.md)を参照。リポジトリのルートで `python -m experiments.anormal_1101.overview` を実行すると、採点表から各実験の主判定と第2経路を表示できる。描画には `requirements-figures.txt` の依存を入れ、末尾に `--figures 保存先` を付ける。
