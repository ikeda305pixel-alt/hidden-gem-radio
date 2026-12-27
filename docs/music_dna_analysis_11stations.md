# 全 11 局 音楽理論 DNA 横断分析 ＆ チューニング設計書

本ドキュメントは `hidden-gem-radio` の全 11 局のシード曲・履歴ルーティング・`bpm_zones`・`target_theory_vector`（T1〜T5）・4 レイヤー MIR ウェイト（Layer A〜D）を横断分析し、**「全ジャンル共通 DNA（User Core Taste）」と「各局固有の差別化パラメータ」の両立**を設計・検証するための正本リファレンスです。

---

## 1. 全ジャンル共通 DNA（User Core Taste）

11 局すべてのシード曲（PES 2011 / Emily in Paris / US・邦楽ラップ / 4 つ打ち / UKG / 90s ブームバップ / Lo-Fi 元ネタ / ワイスピ・ドライブ）に通底する共通項は、以下の **4 軸構造** です。

1. **明確なリズムポケット ＆ 裏拍・跳ね（T2 + `a2_beat_clarity` / `a3_syncopation_index`）**
   - 機械的なベタ打ちではなく、3-3-2 トレシーヨ、2-step の裏拍、90s 生ドラムのスウィング、ファンクベースの食い込みなど「首が自然に揺れる推進力」を全ジャンルで好む。
2. **1〜2 小節で記憶に残る即効シグネチャーフック（T5）**
   - イントロ 15 秒以内・1〜2 小節のリフ／コード／掛け声で輪郭が立つ曲（`lofi_jazz_sampling` のみドロップ非依存のため意図的に抑制し `0.70`）。
3. **クール／哀愁から開放感へ向かう明暗コントラスト ＆ 和声推進（T3 / T4）**
   - ただ明るいだけ・ただ暗いだけを避け、短調や不在トニック（maj7/m9/ドリアン）の陰影・緊張感からサビで抜ける高揚感を重視。
4. **音の余白と太い低域・ボーカル帯域の両立（`a4_sub_bass` / `c3_loudness_dynamic_punch` / `c4_vocal_band_presence`）**
   - 音圧競争で飽和した過密サウンドよりも、低域の輪郭とボーカル／主旋律の分離感が保たれたプロダクションを好む。

---

## 2. 11 局それぞれの固有軸 ＆ パラメータ一覧

| `station_id` | 表示名 | 地域ポリシー | BPM 最適帯 | T1 不在トニック | T2 トレシーロ跳ね | T3 和声推進 | T4 明暗爆発 | T5 即効フック | 4 レイヤー MIR 主軸（重み優先順） |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pes_passion_groove` | PES パッション | `western_only` | `108-130`, `160-172` | 0.85 | 0.86 | 0.82 | 0.87 | 0.90 | D(カルト) > A(リズム) > C(音色) > B(和声) |
| `parisian_chic_disco` | フランスおしゃん | `western_only` | `102-124` | 0.94 | 0.85 | 0.88 | 0.72 | 0.81 | D(カルト) > B(和声) > A(リズム) > C(音色) |
| `us_hiphop_bouncy` | US バウンス | `western_only` | `95-115`, `125-160` | 0.55 | 0.91 | 0.74 | 0.54 | 0.90 | A(リズム) > C(音色) > D(シーン) > B(和声) |
| `japan_hiphop_street` | 邦ラップ ストリート | `japanese_only` | `85-105`, `130-158` | 0.64 | 0.76 | 0.85 | 0.75 | 0.86 | C(声/音圧) > A(リズム) > B(和声) > D(シーン) |
| `edm_dance_party` | ブチ上げ 4つ打ち | `western_only` | `120-132` | 0.93 | 0.76 | 0.74 | 0.91 | 0.96 | C(音圧/解放) > A(4つ打ち) > B(和声) > D(シーン) |
| `ukg_bass_bounce` | 跳ねUKG ＆ ベース | `western_only` | `128-140` | 0.83 | 0.97 | 0.79 | 0.72 | 0.93 | A(2-step跳ね) > C(音色) > D(シーン) > B(和声) |
| `melodic_rap_alt` | エモ切な メロディック | `western_only` | `130-170` | 0.76 | 0.64 | 0.72 | 0.97 | 0.86 | C(声/対比) > B(和声) > A(リズム) > D(シーン) |
| `jpop_citypop_groove` | 邦楽シティ＆グルーヴ | `japanese_only` | `98-124` | 0.86 | 0.82 | 0.93 | 0.80 | 0.85 | B(和声洗練) > A(グルーヴ) > C(声/余白) > D(シーン) |
| `old_school_hiphop` | 90s オールドスクール | `western_only` | `86-98` | 0.80 | 0.95 | 0.78 | 0.70 | 0.86 | A(生ドラム首振り) > C(質感) > B(ジャズ和声) > D(シーン) |
| `lofi_jazz_sampling` | チル・Lo-Fi ＆ 元ネタ | `mixed` | `72-94` | 0.96 | 0.83 | 0.92 | 0.66 | 0.70 | B(maj7/哀愁和声) > D(発掘度) > A(後ノリ) > C(音色) |
| `fast_furious_drive` | ワイスピ・ドライブ | `mixed` | `90-108` | 0.64 | 0.97 | 0.78 | 0.88 | 0.96 | A(1.40x) > C(1.25x) > B(0.95x) > D(0.90x) |
| `modern_country_crossover` | モダン・カントリー融合 | `western_only` | `94-106`, `122-136` | 0.58 | 0.93 | 0.86 | 0.95 | 0.97 | A(1.35x) > C(1.30x) > B(1.10x) > D(0.90x) |

---

## 3. 隣接局との境界ルール（混ざらない差別化軸）

| 隣接クラスタ | 明確な差分軸 |
| :--- | :--- |
| `edm_dance_party` vs `ukg_bass_bounce` | **4 つ打ちフェス多幸感（120–132 BPM, 高 T1=0.93 / T4=0.91 / C 軸重視）** vs **2-step 裏拍＆跳ねベース（128–140 BPM, 極高 T2=0.97 / `a3_syncopation` 最重 / 抑えめ T4=0.72）**。UKG キーワードは `edm_dance_party` のネガティブ制約でも明示的に減点。 |
| `edm_dance_party` vs `modern_country_crossover` | **純シンセ4つ打ち（高 T1=0.93）** vs **アコギ・バンジョー・ハーモニカ生楽器リフ×4つ打ち／808 デュアル BPM（94–106 & 122–136 / 68 half-time, 極高 T5=0.97 / T4=0.95 / 抑えめ T1=0.58）**。Avicii の Folktronica 曲・Timber・Vigiland・Old Town Road・The Git Up 系を新局へ集約。 |
| `us_hiphop_bouncy` vs `old_school_hiphop` vs `fast_furious_drive` | **US バウンス**は遊び心と 808 軽快跳ね（T1=0.55 / T4=0.54 で低め）。**90s オールドスクール**は 86–98 BPM の生ドラム×ジャズ循環ループ（T1=0.80 / B 軸高め）。**ワイスピ・ドライブ**は 90–108 BPM（許容上限 116 BPM）のタイトなデンボウ／ストリートドライブ（T2=0.97 / T5=0.96 / T4=0.88）＋英語ストリート系とクール・ラテン系の **5:5 バランス制御**。 |
| `japan_hiphop_street` vs `lofi_jazz_sampling` vs `jpop_citypop_groove` | **邦ラップ**は `japanese_only` で声の存在感・現場感（`c4_vocal_band_presence` 高）を重視。**Lo-Fi ＆ 元ネタ**は `mixed` で純インストを許可しつつ、極高 T1=0.96・T3=0.92・低 T5=0.70（ドロップ非依存）へ分離。**シティ＆グルーヴ**は `japanese_only` で T3=0.93（王道進行×V/vi・スラッシュベース）を最重視。 |
| `pes_passion_groove` vs `parisian_chic_disco` | **PES パッション**は青臭い疾走感と明暗高揚（T4=0.87 / T5=0.90）。**フランスおしゃん**は甘く洒脱な不在トニック＆和声浮遊（T1=0.94 / T3=0.88 / 抑えめ T4=0.72）。 |
| `melodic_rap_alt` の独立性 | 全 12 局中最高の **T4=0.97（明るいコード×切ない歌唱の明暗対比）** と 130–170 BPM ハーフタイム・ギター／トラップ帯で他ラップ局と明確に分離。 |

---

## 4. 各局のネガティブ制約（汎用スコアリング減点）

`config/music_theory_profile.yaml` の各局に `negative_style_keywords` を定義し、`src/recommender/bandit.py` の `rank_candidates` でメタデータ一致時に **-0.45 ペナルティ** を汎用適用します。

| `station_id` | 主なネガティブスタイルキーワード |
| :--- | :--- |
| `pes_passion_groove` | `heavy metal`, `death metal`, `hardstyle`, `drill`, `dubstep`, `gabber`, `enka`, `lullaby`, `chicano oldies` |
| `parisian_chic_disco` | `heavy metal`, `death metal`, `hardstyle`, `drill`, `dubstep`, `screamo`, `gangsta rap`, `enka`, `mariachi` |
| `us_hiphop_bouncy` | `hardstyle`, `heavy metal`, `death metal`, `drill`, `lullaby`, `ambient`, `classical`, `enka`, `opera`, `salsa`, `mariachi` |
| `japan_hiphop_street` | `enka`, `lullaby`, `idol`, `anime opening`, `hardstyle`, `heavy metal`, `death metal`, `classical`, `mariachi` |
| `edm_dance_party` | `ukg`, `uk garage`, `2-step`, `speed garage`, `bassline`, `lo-fi`, `lofi`, `boom bap`, `acoustic ballad`, `ballad`, `drill`, `heavy metal`, `death metal`, `enka`, `lullaby` |
| `ukg_bass_bounce` | `big room`, `hardstyle`, `trance`, `dubstep`, `riddim`, `lo-fi`, `lofi`, `acoustic ballad`, `ballad`, `heavy metal`, `enka`, `salsa`, `mariachi` |
| `melodic_rap_alt` | `hardstyle`, `salsa`, `merengue`, `bachata`, `cumbia`, `mariachi`, `enka`, `happy hardcore`, `gabber`, `classical` |
| `jpop_citypop_groove` | `heavy metal`, `death metal`, `hardstyle`, `drill`, `dubstep`, `screamo`, `enka`, `gabber`, `chicano oldies` |
| `old_school_hiphop` | `hyperpop`, `rage trap`, `drill`, `hardstyle`, `dubstep`, `edm`, `big room`, `trance`, `salsa`, `mariachi`, `enka`, `lullaby` |
| `lofi_jazz_sampling` | `hardstyle`, `dubstep`, `big room`, `edm`, `drill`, `heavy metal`, `death metal`, `screamo`, `gabber`, `happy hardcore`, `riddim` |
| `fast_furious_drive` | `salsa`, `merengue`, `bachata`, `cumbia`, `mariachi`, `oldies`, `chicano oldies`, `hardstyle`, `drill` |
| `modern_country_crossover` | `classic country`, `traditional country`, `honky tonk`, `bluegrass`, `country ballad`, `oldies`, `gospel`, `acoustic lullaby`, `slow country`, `unplugged ballad` |

---

## 5. `fast_furious_drive`（ワイスピ・ドライブ）重点チューニング要約

- **BPM 最適帯:** `90-108` BPM（最高加点 `+0.22`）、`108-116` BPM（許容 `+0.06`）、`120` BPM 超（EDM 寄り `-0.26`〜`-0.34`）、`82` BPM 未満（Lo-Fi 寄り `-0.26`）。
- **理論ベクトル:** `T2: 0.97`, `T5: 0.96`, `T4: 0.88`, `T3: 0.78`, `T1: 0.64`。
- **4 レイヤー MIR ウェイト:** リズム＆グルーヴ `1.40x`、音色＆音圧 `1.25x`、和声＆調性 `0.95x`、カルト＆シック `0.90x`（平均 `1.0` に正規化）。
- **5:5 バランス:** 英語ストリートビート系（`Good Life`, `Tokyo Drift`, `My Life Be Like` 等）とクール・ラテンビート系（`Mamacita`, `Ay Vamos`, `Oye` 等）をシード計画・Stage 3 バッチ選定の両方で均等配分。

---

## 6. オフライン退避時の同局限定保証（Phase 3）

- `src/radio_server.py` の `_mpv_cached_fallback_tracks` および `src/adapters/mpv_player.py` の `_pick_offline_fallback_track` は、**現在選択中の `station_id` のキャッシュ済み未聴曲のみ** を返却・再生し、他局キャッシュへの強制退避・勝手な局変更を禁止しています。
- オンライン解決失敗時は、同一局内の別候補を最大 2 曲リトライし、それでも失敗かつ現在局キャッシュが 0 曲の場合は `station_id` を維持したまま安全停止（`error_message` 表示）します。
