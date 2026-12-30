# 追試1101-k1を修論に追加する

[本文](thesis-k1.tex)は、端末から届く状態報告の頻度を変える追試をまとめた。初回の[1101-v1の節](manuscript.md)に続けて使う。追試の事前指定条件と、変動学習の効果を分けて報告する。同じ12人を用いた二つの実験であり、人数やF1を合算しない。

## 単独で組版する

配布ZIPにあるテキストと図を同じディレクトリ構成のまま展開し、次のコマンドを実行する。LuaLaTeX、LuaTeX-ja、Noto Serif CJK JPとNoto Sans CJK JPを使用した。Hiragino Mincho ProNとHiragino Kaku Gothic ProNも選択できる。追加の文献処理は必要ない。

```bash
lualatex -interaction=nonstopmode -halt-on-error preview-k1.tex
lualatex -interaction=nonstopmode -halt-on-error preview-k1.tex
lualatex -interaction=nonstopmode -halt-on-error preview-k1.tex
```

[単独確認用の前文](preview-k1.tex)は、初回の節が直前にある場合の章番号と図表番号を初期値に用いる。リポジトリから組版するときは、作業用のコピーで `docs/` から `../reports/cadence/` を参照できる位置関係を維持すればPNGを利用できる。

## 論文に組み込む

[master_paperの第5章](https://github.com/shunsuke-tanaka-creator/master_paper/blob/8543039be90e951b384b08faf5a30b7ada630702/chapters/05-evaluation.tex)で初回の節の直後に置く。組み込み用の作業コピーに `chapters/thesis-k1.tex` と、論文ルート直下の `figures/anormal-k1/k1-frequency.pdf`、`figures/anormal-k1/k1-readout.pdf` を用意する。

```tex
\input{chapters/thesis-1101}
\input{chapters/thesis-k1}
```

本文では図表の番号をLaTeXに任せる。本文中のラベルは初回と区別している。元の修論リポジトリは変更していない。

## 数値の出所

[事前計画](../cadence/PLAN.md) ／ [データと設定の固定](../cadence/DATA.md) ／ [4方式と診断結果](../cadence/RESULTS.md) ／ [条件間の差](../reports/cadence/effects.csv) ／ [個別区間](../reports/cadence/intervals.csv) ／ [予測の再実行](../reports/cadence/replay.json)

表の値は各指標の丸め前の集計から直接求める。表中の得点の差を引き算すると末尾の数字が異なることがある。モデルや閾値を追試の評価成績で選択し直していない。
