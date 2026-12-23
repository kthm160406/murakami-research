# Legacy implementation

このディレクトリには、現行の `scripts/lib/` 実装を作る際に参照した橋口版を
保存しています。現行の `scripts/` からは読み込まれません。

参照実装を単独で実行する場合は、リポジトリルートから次を使用します。

```powershell
uv run python c-SPSA\legacy\src\hashiguchi_code.py
```

構成は現行と同じく、`src/` に main スクリプト（`hashiguchi_code.py`）、`lib/` に橋口版のモジュール（パッケージ名 `lib`）を置いています。

新しい機能や修正は、原則として `scripts/lib/`（モジュール）と `scripts/src/`（mainスクリプト）に実装してください。
