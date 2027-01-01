# Model settings

Each model has one file here with its training settings, and one in
[`armor-gen/config`](../armor-gen/config) with its picture settings.

| Model | Reads | Training settings | Picture settings |
| --- | --- | --- | --- |
| v4 | Old stickers: 1, 2, 3, sentry | [armor-v4-stickers.yaml](armor-v4-stickers.yaml) | [armor-v4-stickers.toml](../armor-gen/config/armor-v4-stickers.toml) |
| v5 | LED: 1, 4, 3, 7 | [armor-v5-led.yaml](armor-v5-led.yaml) | [armor-v5-led.toml](../armor-gen/config/armor-v5-led.toml) |
| [v6](../docs/armor-v6.md), still training | Both | [armor-v6-mixed.yaml](armor-v6-mixed.yaml) | [armor-v5-led.toml](../armor-gen/config/armor-v5-led.toml) and [armor-v6-stickers.toml](../armor-gen/config/armor-v6-stickers.toml) |

- The `.yaml` files are records, and no script loads them.
- `armor-gen` reads the `.toml` files. v6's sticker file builds on v5's file, so keep them in the same folder.
- The older [26-mid-season-model.yaml](26-mid-season-model.yaml) is the 640 px model described in
  [its own page](../docs/26-mid-season-model.md).
