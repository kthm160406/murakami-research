# Legacy implementation

このディレクトリには、現行の `modules_basic/` 実装を作る際に参照した橋口版を
保存しています。現行の `scripts/` からは読み込まれません。

参照実装を単独で実行する場合は、リポジトリルートから次を使用します。

```powershell
uv run python c-SPSA\legacy\hashiguchi_code.py
```

新しい機能や修正は、原則として `modules_basic/` と `scripts/` に実装してください。
