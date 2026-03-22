# Ensemble Learning for EEG Classification (アンサンブル学習によるEEG分類)

このプロジェクトは、脳波（EEG）信号を用いた機械学習モデルのアンサンブル手法を研究・実装するものです。特に、教師なし学習に基づくアブレーション研究に焦点を当てています。

## 概要

本プロジェクトでは、複数の深層学習モデルを組み合わせてEEG信号の分類精度を向上させるためのアンサンブル手法を検討しています。主な目的は、以下の通りです：

- 複数のCNNモデルを統合したアンサンブル学習の実装
- 平均化予測法とコンセンサスクラスタリング法の比較
- 教師なし学習に基づくアブレーション分析

## 主なファイル

### `ablation_unsupervised.py`
- アブレーション研究の中心となるファイル
- 複数モデルの平均化予測と直接クラスタリング手法を実装
- K-meansクラスタリングと階層的クラスタリングを使用

### `normal_CNN.py`
- CNNベースの分類モデルの定義
- Shallow CNN、Deep CNN、EEGNetなどのアーキテクチャを含む
- 脳波信号処理向けに最適化された畳み込み層構造

### `read_data.py`
- EEGデータの読み込みと前処理を行うクラス
- BCI Competition IV Dataset 2aのデータ形式に対応
- 試行単位での信号抽出機能

### `preprocessing.py`
- EEG信号の前処理パイプライン
- ベースライン補正、Zスコア正規化、ダウンサンプリングを実装

### その他の重要なファイル
- `AdaBN.py` - AdaBN（Adaptive Batch Normalization）の実装
- `MEMO.py` - MEMO（Meta-Optimization）手法の実装
- `SHOT.py` - SHOT（Source Hypothesis Transfer）手法の実装
- `EOG_removal_ICA.py` - ICAによるEOGアーチファクト除去
- `EOG_removal_regression.py` - 回帰ベースのEOGアーチファクト除去

## 使用方法

1. **データ準備**: BCI Competition IV Dataset 2aを準備し、適切なフォーマットで保存します。
2. **モデル学習**: `normal_CNN.py`を使用して個別のCNNモデルを学習させます。
3. **アンサンブル評価**: `ablation_unsupervised.py`で複数モデルのアンサンブル結果を評価します。

## 実験結果

現在の実装では、以下の2つの手法を比較しています：

- **平均化法（Averaging Method）**: 各モデルの出力確率を平均化
- **クラスタリング法（Clustering Method）**: K-meansクラスタリングと階層的クラスタリングを用いたコンセンサス法

## 必要条件

- Python 3.x
- TensorFlow
- NumPy
- SciPy
- scikit-learn
- MNE-Python（オプション）

## データセット

BCI Competition IV Dataset 2aを使用しています。このデータセットには以下の特徴があります：

- 9名の被験者
- 4クラスの運動想起タスク（左手、右手、足、舌）
- EEGチャンネル数：22
- サンプリング周波数：250Hz

## 著作権およびライセンス

このプロジェクトは研究目的で開発されています。詳細については、LICENSEファイルをご参照ください。

## 引用情報

このプロジェクトが研究などで使用される場合は、以下のように引用してください：

```
Ensemble Learning for EEG Classification, 2026
```

## 連絡先

質問やフィードバックがある場合は、プルリクエストまたはイシューを作成してください。