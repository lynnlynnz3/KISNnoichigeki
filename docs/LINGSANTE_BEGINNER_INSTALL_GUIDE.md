# 🩺 LingSante（リンサンテ）かんたんインストールガイド
### — パソコンやコマンド操作が苦手な方向け・ステップ別マニュアル —

> **技術者向けの詳しい仕組み・ベンチマーク仕様を見たい方はこちら：**
> [LingSante 560B マルチモーダル構成＆技術仕様書](LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md)

![LingSante-3.1 構成ポスター](KISNnoichigeki_LingSante_560B_Architecture_Poster.jpg)

> [!CAUTION]
> **大切なお約束（医療利用に関するご注意）**
> このソフトは **研究・学習・読影の補助** を目的としたツールです。医療機器としての認証は受けていないため、**単独での診断や治療方針の決定には使えません**。出力された内容は、必ず医師が確認してください。

---

## 1. LingSante ってなに？ どんな仕組みなの？

病院や研究室のパソコンの中だけで動く、**医療に特化した AI アシスタント**です。
インターネット上の外部クラウドへ**患者さんの画像やカルテを一切送らない**ため、プライバシーを守りながら使えます。

しくみは人間の「**目**」と「**大きな脳**」のコンビになっています：

```mermaid
flowchart LR
    YOU["あなた（ブラウザ・チャット画面）<br/>レントゲン画像や質問を入力"] --> EYE
    EYE["👀 目と素早い手（手元の Mac など）<br/>LingSante Air-VL (125B)<br/>画像を観察し、気になる部分を自動ズームして下書きを作成"] --> BRAIN
    BRAIN["🧠 大きな脳（DGX Spark 1台）<br/>LingSante Flash (560B)<br/>下書きの数値・薬の禁忌・矛盾を丸ごと点検し、誤りがあれば修正"] --> OUT["✅ 点検済みの回答<br/>文字がリアルタイムで画面に流れます"]
```

- **コース A（まずは Mac 1台だけ）**：手元の Mac だけで「👀 目（Air-VL）」を動かします。これだけでもレントゲン・CT 画像の観察や医療相談ができます。
- **コース B（Mac ＋ DGX Spark のフル構成）**：「🧠 大きな脳（560B Flash）」を繋ぐことで、薬の禁忌や数値の間違いを 560B 規模の AI が厳しくチェックしてくれます（最大 100万トークン分の長文カルテにも対応）。

---

## 2. 事前に用意するものチェックリスト

### コース A：Mac 1台だけで始める場合
- **Apple Silicon 搭載の Mac**（M1 / M2 / M3 / M4 の Max または Ultra）
- **メモリ（ユニファイドメモリ）**：
  - **64 GB の Mac**：軽量版（約 37 GB のファイル）が使えます
  - **96 GB〜128 GB の Mac**：中量版（約 70 GB のファイル）が使えます
  - **192 GB 以上の Mac Studio**：最高画質版（約 124 GB のファイル）が使えます
- **空きディスク容量**：モデル容量の 1.5 倍ほど（目安：60〜200 GB 以上）
- **インターネット回線**（最初のモデルダウンロード時のみ使用。動かし始めたらオフラインでも動作します）

### コース B：フル 560B 構成まで組む場合（上記に追加）
- **NVIDIA DGX Spark（128 GB）または ThinkStation PGX** × 1台
- Mac と DGX Spark をつなぐ普通の社内 LAN（有線 LAN や Tailscale で OK）

> [!TIP]
> **よくある心配：「巨大な AI を動かすと SSD がすぐ壊れませんか？」**
> この仕組みはモデルファイルを**読み込むだけ（書き込みをしない）**なので、通常の使用で SSD の寿命を縮めることはありません。
> ただし Linux 側（DGX Spark）でメモリが不足したときに OS が自動で SSD へ書き込む「スワップ（Swap）」という機能が働くと SSD に負荷がかかるため、手順の中で最初に `sudo swapoff -a` を実行してスワップを切っておきます（これで安心です）。

---

## 3. コース A：手元の Mac に「👀 目（Air-VL）」を入れる（4ステップ）

Mac の画面右上（虫眼鏡マーク）から **「ターミナル（Terminal）」** と検索して開き、以下の灰色の枠の中を **1ブロックずつコピー＆ペーストして Enter キー** を押してください。

### ステップ 1：必要な道具を入れる
*(最初の 1 回だけです。少し待ちます)*

```bash
brew install cmake huggingface-cli
```

> **※ `brew: command not found` と出た場合：**
> Mac の道具箱（Homebrew）がまだ入っていません。先に下の 1 行を貼り付けて Enter を押し、画面の案内に従ってください（パスワードを聞かれたら Mac のログインパスワードを入力します。画面に文字は出ませんがそのまま Enter で大丈夫です）。
> ```bash
> /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
> ```

---

### ステップ 2：AI を動かすエンジン（llama.cpp）を準備する
*(数分かかります。画面に文字が流れ終わって入力待ちに戻るまで待ちます)*

```bash
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp-lingsante
cd ~/llama.cpp-lingsante
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

---

### ステップ 3：LingSante の「目（Air-VL）」データをダウンロードする
お使いの Mac のメモリに合わせて、**どちらか 1 つ**を選んで実行してください（数十分かかります）。

**▼ メモリ 64 GB の Mac の場合（おすすめ・約 37 GB）：**
```bash
mkdir -p ~/models/LingSante-3.1-air-VL
huggingface-cli download bartowski/LingSante-3.1-air-VL-GGUF \
  LingSante-3.1-air-VL-IQ2_XS.gguf \
  mmproj-LingSante-3.1-air-VL-f16.gguf \
  --local-dir ~/models/LingSante-3.1-air-VL
```

**▼ メモリ 192 GB 以上の Mac Studio の場合（最高精度・約 124 GB）：**
```bash
mkdir -p ~/models/LingSante-3.1-air-VL/Q8_0
huggingface-cli download bartowski/LingSante-3.1-air-VL-GGUF \
  --include "LingSante-3.1-air-VL-Q8_0/*" \
  --local-dir ~/models/LingSante-3.1-air-VL/Q8_0
huggingface-cli download bartowski/LingSante-3.1-air-VL-GGUF \
  mmproj-LingSante-3.1-air-VL-f16.gguf \
  --local-dir ~/models/LingSante-3.1-air-VL
```

---

### ステップ 4：起動して、ブラウザで開く！

**▼ メモリ 64 GB の Mac の場合：**
```bash
~/llama.cpp-lingsante/build/bin/llama-server \
  -m ~/models/LingSante-3.1-air-VL/LingSante-3.1-air-VL-IQ2_XS.gguf \
  --mmproj ~/models/LingSante-3.1-air-VL/mmproj-LingSante-3.1-air-VL-f16.gguf \
  --image-min-tokens 1024 \
  -ngl 99 -fa on -c 65536 -b 1024 -ub 512 -np 1 --jinja --no-warmup \
  --alias lingsante-3.1-air-vl \
  --host 0.0.0.0 --port 18402
```

*(192 GB Mac Studio の場合は `-m` の後ろを `~/models/LingSante-3.1-air-VL/Q8_0/LingSante-3.1-air-VL-Q8_0-00001-of-00004.gguf`、`-c` を `131072` に変えてください)*

**起動できたら確認しましょう：**
1. ターミナルに `server is listening on http://0.0.0.0:18402` のような文字が出たら準備完了です！（このターミナルは開いたままにしておきます）
2. Safari や Chrome を開いて、アドレス欄に **`http://127.0.0.1:18402`** と入力します。
3. チャット画面が開きます！クリップマーク（添付）から医療画像を載せて日本語で質問してみてください。

> **終了したいとき：** 開いたままにしていたターミナルをクリックして、キーボードの **`Control` + `C`** を押すと安全に止まります。

---

## 4. コース B：DGX Spark の「🧠 560B 大きな脳」とつなぐ（3ステップ）

手元の Mac の「目（`:18402`）」が動いた状態で、DGX Spark 側で 560B の検証エンジンを立ち上げます。

### ステップ 1：SSD 保護のためスワップを切る（DGX Spark のターミナルで実行）
```bash
sudo swapoff -a
free -h
```
一番下の `Swap:` が **`0B`** になっていれば OK です。

### ステップ 2：専用インストーラで 560B エンジンを準備する
このリポジトリに入っている対話式インストーラを使うと、必要なプログラムを自動で作ってくれます（実行前に中身を確認できます）。

```bash
cd benchmarks/kisn-v6-kit
python3 kisn_v6_installer.py --interactive --emit-bundle --install-dir ./my-kisn-v6
bash ./my-kisn-v6/install_kisn_v6.sh
```

### ステップ 3：Mac の「目」と 560B の「脳」を合体して起動する
下の `<MACのIPアドレス>` の部分を、Mac のネットワーク設定に表示される番号（例：社内 LAN の IP アドレスや Tailscale IP）に書き換えて実行します。

```bash
KISN_LINGSANTE_CTX=1048576 \
KISN_LINGSANTE_UBATCH=512 \
KISN_LINGSANTE_MAX_DRAFT_TOKENS=16384 \
KISN_LINGSANTE_IMAGE_DRAFT_MAX_TOKENS=3072 \
python3 -u serve_lingsante_gb10_crossword_proxy.py \
  --host 127.0.0.1 \
  --port 18430 \
  --drafter-url http://<MACのIPアドレス>:18402 \
  --cache-gb 56
```

**合体できたかチェック：**
別のターミナルで次の 1 行を実行します：
```bash
curl -s http://127.0.0.1:18430/health
```
`"gb10_flash_560b": true` と `"drafter_air_vl_ok": true` の両方が **`true`** になっていれば大成功です！

---

## 5. どのモードを選べばいい？（4つの使い分け）

フル構成（`:18430`）では、チャット画面のモデル選択から 4 つのモードをいつでも切り替えられます。

| 画面での名前 | 何をしてくれる？ | おすすめの場面 |
|---|---|---|
| **`lingsante-3.1-flash`** | 普段使いの標準モード（素早い下書き ＋ 560B 検証・修正） | 毎日の臨床質問・一般的な画像確認 |
| **`lingsante-3.1-medical-set`** | 「画像の見たままの所見」と「560B による診断考察」を分けて出力 | 観察事実と考察をはっきり区別したいとき |
| **`lingsante-3.1-medical-deep`** | **細かい病変を自動で拡大（ズーム）して再読影** ＋ 560B 検証 | 小さな結節・淡い陰影などをじっくり見たいとき |
| **`lingsante-3.1-air-vl`** | 560B の点検を通さず、Mac 側の「目」だけで即答 | とにかく最速でざっくり見たいとき |

---

## 6. うまくいかないときの Q&A

- **Q1. ダウンロードが途中で止まってしまいました。最初からやり直しですか？**
  - いいえ！同じ `huggingface-cli download ...` のコマンドをもう一度そのまま実行すれば、**途中から自動で再開**します。
- **Q2. Mac で起動しようとすると「メモリ不足」のようなエラーで落ちます。**
  - 他に開いている大きなアプリ（ブラウザのタブ大量開き、動画編集ソフトなど）を閉じてからもう一度試してください。
  - 96 GB〜192 GB の Mac では、起動前に次の 1 行を打つと Mac が AI 用に使えるメモリ上限が広がります：
    ```bash
    sudo sysctl iogpu.wired_limit_mb=153600
    ```
- **Q3. 画像の文字や細かい病変がぼやけて読めていない気がします。**
  - 起動コマンドに **`--image-min-tokens 1024`** が入っているか確認してください。これが入っていないと画像が小さく縮小されてしまいます。
- **Q4. DGX Spark の初回回答だけ 30 秒ほど待ち時間が長いです。壊れましたか？**
  - 壊れていません！起動直後の 1 回目だけ 560B の知識パーツをメモリへ読み込むため少し時間がかかりますが、2 回目以降はメモリに乗ったパーツを使い回すので速くなります。
- **Q5. 回答が途中で止まったり、同じ言葉をずっと繰り返してしまいます。**
  - `serve_lingsante_gb10_crossword_proxy.py` 経由で使っている場合は、自動で繰り返しを検知して止める安全装置が働きます。Mac 単体で使う場合はチャット画面の設定で `Repeat Penalty` を `1.08` 付近にしてみてください。
- **Q6. もっと詳しい技術解説や内部パラメータを知りたいです。**
  - 開発者・研究者向けの解説ページ [LingSante 560B マルチモーダル構成＆技術仕様書](LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md) をご覧ください。
