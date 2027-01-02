# Armor Panels

Shows armor panels on a laptop screen in real size, so we can test a detector with a real camera and no robot.
It has the dot matrix panels 1, 3, 4 and 7, the stickers 1, 2, 3, 4 and sentry, and the wide sticker 1, all in red and blue.

## Install

Needs Rust, curl and SDL2 (`sdl2-compat` on Arch, `libsdl2-dev` on Ubuntu, `brew install sdl2` on macOS).

```bash
./install.sh        # into ~/.local; on Linux it's also in the menu as "Armor Panels"
armor-panels
```

On macOS with Homebrew, run `export LIBRARY_PATH=$(brew --prefix)/lib` first.

## Keys

| Key | Does |
| --- | --- |
| Left, Right | other number |
| C, Space | red or blue |
| S | dot matrix or sticker |
| H | real, half or quarter size; Shift+H goes the other way |
| F | full screen or window |
| Q, Esc | quit |

At half size, a panel 2 m from the camera looks as big as a real one at 4 m. At quarter size it looks like one at 8 m.
The program says so in a corner for 2 seconds when the size changes.

## Check the size once

Hold a ruler to the screen: a small panel's housing is 141 mm across and 125 mm high, a wide one's is 236 mm across.

The program works out the scale from the size in mm that the screen reports. Some screens report none or a wrong one, and
with several screens it can't always tell which one it's on. Then give it the pixels per mm, which is the width in pixels
divided by the width in mm. A 1920 px wide screen that measures 344 mm has 5.581:

```bash
armor-panels --px-per-mm 5.581
PX_PER_MM=5.581 ./install.sh      # the same for the menu entry
```

## Where the panels come from

- The program draws every panel for the screen's own scale, so nothing gets resized. `--save FOLDER` writes them as PNG files.
- The dot patterns are the ones in [`armor-v5-led.toml`](../armor-gen/config/armor-v5-led.toml).
- `install.sh` downloads the stickers from [armor_module](https://github.com/jiushipanta/armor_module) (MIT), always the
  same version. They aren't in this repository.

## Tests

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```
