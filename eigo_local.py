#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
訪日者数分析スクリプト（ローカル実行用）
Google Colab用のコードをローカル実行用に変更
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import os

# カレントディレクトリのパスを取得
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATAFILE = os.path.join(CURRENT_DIR, "ki.xlsx")

print(f"データファイルのパス: {DATAFILE}")
print(f"ファイルが存在するか: {os.path.exists(DATAFILE)}")

# ---------- 1) データ読み込み ----------
print("\n--- データ読み込み中 ---")
df = pd.read_excel(DATAFILE)

# 列名の前後の空白を除去
df.columns = df.columns.str.strip()

print(f"データ形状: {df.shape}")
print(f"列名: {df.columns.tolist()}")

# 年月列がある場合は日付型に変換
if '年月' in df.columns:
    df["年月"] = pd.to_datetime(df["年月"])

# 年数値を数値に変換
if '年数値' in df.columns:
    df['年数値'] = pd.to_numeric(df['年数値'], errors='coerce')

# ---------- 2) 回帰分析 ----------
print("\n--- 回帰分析実行中 ---")

# 説明変数のリスト（データに合わせて調整）
cols_x = []
for col in ['月_2', '月_3', '月_4', '月_5', '月_6', '月_7', '月_8',
            '月_9', '月_10', '月_11', '月_12',
            '年数値', '震災', 'リーマン', '円安', '円高',
            'コロナの反動', '万博開催', '日韓関係悪化']:
    if col in df.columns:
        cols_x.append(col)

print(f"使用する説明変数: {cols_x}")

# 目的変数の確認
if '訪日者数' not in df.columns:
    print("エラー: '訪日者数' 列が見つかりません。")
    print(f"利用可能な列: {df.columns.tolist()}")
    exit(1)

# 説明変数と目的変数の設定
X = df[cols_x]
X = sm.add_constant(X)  # 定数項を追加
y = df['訪日者数']

# 回帰分析の実行
model = sm.OLS(y, X).fit()

# 結果の表示
print("\n" + "="*80)
print("回帰分析の結果")
print("="*80)
print(model.summary())

# ---------- 3) グラフ作成 ----------
print("\n--- グラフ作成中 ---")

# 予測値を計算
df["予測値"] = model.fittedvalues

# プロットを作成
if '年月' in df.columns:
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # 実測値と予測値をプロット
    ax.plot(df['年月'], df['訪日者数'], 
            label='実測値 (Actual)', color='royalblue', lw=2)
    ax.plot(df['年月'], df['予測値'], 
            label='予測値 (Predicted)', color='darkorange', lw=2, ls='--')
    
    # イベント期間を表示（データに応じて）
    if df['年月'].min() <= pd.Timestamp("2008-09-01") <= df['年月'].max():
        ax.axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-12-31"),
                   alpha=0.15, color="lightcoral", label="リーマンショック")
    
    # グリッド設定
    ax.xaxis.set_minor_locator(AutoMinorLocator(12))
    ax.grid(which='major', color='gray', linewidth=0.8)
    ax.grid(which='minor', color='lightgray', linewidth=0.4, linestyle=':')
    
    # 装飾
    ax.set_title("訪日者数：実測値 vs 予測値", fontsize=16)
    ax.set_xlabel("年月")
    ax.set_ylabel("訪日者数")
    ax.set_ylim(bottom=0)
    fig.autofmt_xdate(rotation=45)
    ax.legend()
    plt.tight_layout()
    
    # グラフを保存
    output_file = os.path.join(CURRENT_DIR, "訪日者数_分析結果.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nグラフを保存しました: {output_file}")
    
    plt.show()

print("\n--- 分析完了 ---")
