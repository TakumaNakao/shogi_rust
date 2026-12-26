# USI エンジンの設定と読み筋

将棋 GUI に `usi_engine` を登録し、エンジン設定で `EvalFile` に評価ファイルの絶対パスを指定します。設定を反映するには `isready` が必要です。パスには空白を含められます。

## ShogiHome での持将棋

ShogiHome v1.30.0 のローカル対局では、対局ダイアログで持将棋のルールを選べます。この選択はエンジンのオプションに自動反映されません。USI に対局規定を問い合わせる標準コマンドはありません。手元の盤面から現在の宣言点を計算できます。

**対局設定と各エンジンの設定を合わせてください。** 本エンジンでは `EnteringKingRule`（入玉ルール）を使います。初期状態は `NoEnteringKing` です。無効な宣言は反則負けになります。

| ShogiHome の持将棋 | EnteringKingRule | このエンジンの動作 |
|---|---|---|
| なし | `NoEnteringKing` | 宣言しない |
| 24点法 | `ShogiHome24` | 31点以上で勝ちを宣言。24〜30点では探索結果が互角以下の場合に引き分けを選ぶ |
| 27点法 | `CSARule27` | 先手28点以上、後手27点以上で勝ちを宣言 |
| トライ | `TryRule` | 先手玉が５一、後手玉が５九に合法的に移動できればその手を返す |

宣言法では自分の手番で、自玉が敵陣３段以内にあり、王手を受けておらず、敵陣に玉以外の自駒が10枚以上あることも確認します。敵陣の自駒と持ち駒について飛角・龍馬を５点、その他の玉以外の駒を１点で数えます。ShogiHome の駒落ちの扱いに合わせ、盤と両者の持ち駒から欠けた駒の点数は後手に加算します。駒を省略した問題図ではこの扱いに注意してください。時間切れは対局を管理する側で判定します。

`ShogiHome24` は ShogiHome のローカル対局向けです。勝ちと引き分けのどちらでもエンジンが `bestmove win` を送信し、GUI が局面に基づいて裁定します。引き分けの場合、探索結果を得る前に中断すると宣言を見送ります。ほかの GUI や通信対局では相手側の規定を確認してください。

判定は対局で手を返す時に行います。探索途中で将来の宣言を勝敗として読む機能や、500手での自動終局は含みません。無制限の検討中は宣言とトライの即決を抑止します。検証用の `usi_benchmark` も `--entering-king-rule` で同じ値を指定できます。旧エンジンがオプションを無視する場合、そのエンジンは宣言しません。

## 探索表示

- `depth` は完了した反復の深さです。読み筋の長さは局面により変わります。置換表の参照で手順が切れた場合は、確定値が一致する新しいエントリを使い、合法性と千日手を確認しながら復元します。追加探索は行いません。
- `nodes` は静止探索を含む探索ノード数、`nps` は開始からの平均ノード数毎秒です。１ミリ秒未満は計算上１ミリ秒とします。並列時は補助スレッドも約1,024ノードごとに進捗を共有し、終了時に集計します。
- `hashfull` は主置換表の使用済み枠の割合を千分率で表します。500 は50%です。静止探索用の表や評価キャッシュは含みません。ShogiHome v1.30.0 は値が０の間、ハッシュ欄を「---」と表示します。ハッシュ容量は実装内で決まり、`USI_Hash` による変更には対応していません。
- `score mate` は探索で得た詰みまでの手数です。負値は自分が詰まされる側を表します。静止探索の手順はすべて保存していないため、読み筋が詰み手数より短い場合があります。
- 深さの更新が１秒以上途切れると、`nodes`、`nps`、`hashfull` のみを途中報告します。ShogiHome の読み筋履歴に空行が入るのを防ぐため、経過時間（`time`）は読み筋（`pv`）と一緒に送ります。

## コマンドと確認方法

次の例では各応答を待ってから次へ進めます。`usiok` の後に設定を送り、`readyok` の後に対局を開始します。

```text
usi
setoption name EvalFile value /path/to/policy_weights_halfkp64_tactical_v2.8.2.binary
setoption name EnteringKingRule value CSARule27
setoption name Threads value 1
isready
usinewgame
position startpos
go depth 10
```

`go infinite` では `stop` まで最終応答を保留します。`go nodes N` ではノード予算を守るため１スレッドで探索します。時間・深さの上限も適用されます。フィッシャー方式の `binc` と `winc` は手番側の加算時間を参照します。`go mate` には `checkmate notimplemented` を返します。

## 仕様を確認した箇所

- [将棋所の USI プロトコル](https://shogidokoro2.stars.ne.jp/usi.html)
- [ShogiHome の対局設定](https://github.com/sunfish-shogi/shogihome/blob/v1.30.0/src/renderer/view/dialog/GameDialog.vue#L230-L235) と [エンジン設定の送信](https://github.com/sunfish-shogi/shogihome/blob/v1.30.0/src/background/usi/engine.ts#L748-L756)
- [ShogiHome の宣言判定](https://github.com/sunfish-shogi/shogihome/blob/v1.30.0/src/renderer/game/game.ts#L436-L469) と [tsshogi の点数計算](https://github.com/sunfish-shogi/tsshogi/blob/d164645f1980270112219a2a470ff3a145c7d9f8/src/position.ts#L847-L936)
- [ShogiHome の読み筋履歴と統計表示の更新処理](https://github.com/sunfish-shogi/shogihome/blob/v1.30.0/src/renderer/store/usi.ts#L109-L169)
