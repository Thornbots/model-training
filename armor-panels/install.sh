#!/bin/sh
# Installs Armor Panels for this user: the program, the stickers' pictures and, on Linux, a menu entry.
set -eu
cd "$(dirname "$0")"
bin=${BIN_DIR:-$HOME/.local/bin}
share=${XDG_DATA_HOME:-$HOME/.local/share}
data=$share/armor-panels
from=https://raw.githubusercontent.com/jiushipanta/armor_module/c97ee7cf42c8792b9bc473e6de4a1ef1fb3c5833

cargo build --release --locked

mkdir -p "$bin" "$data/decals"
fetch() { # FILE SHA256
    sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
    to=$data/decals/$1
    [ -f "$to" ] && [ "$(sum "$to")" = "$2" ] && return
    curl -fsSL -o "$to.new" "$from/image/$1"
    [ "$(sum "$to.new")" = "$2" ] || { rm "$to.new"; echo "$1 isn't the file we expected" >&2; exit 1; }
    mv "$to.new" "$to"
}
fetch 1.png 3d3a62fadd8013eacf58cecab6bcc702f7e5b35a5a926c3ef26c25718e8e68db
fetch 2.png 587b97f301d8823b90a3370212c34579593f7ccd3f97c619b4331fd0a777cd0d
fetch 3.png c9685e89341a8e554eb8e76ced0683e042a0c20230c6525e82acdd24d941cf75
fetch 4.png c4ca3bf2e5d7cd7723a400457103b1341f5db0516c590f2491361949060af6ff
fetch Sentry.png 945f3f7745392b1081e2f79237a4acdb6210e8cb858b8c3182babd9943344e04
curl -fsSL -o "$data/decals/LICENSE" "$from/LICENSE"

# A new file, because the old one can't be written while it runs.
cp "${CARGO_TARGET_DIR:-target}/release/armor-panels" "$bin/armor-panels.new"
mv "$bin/armor-panels.new" "$bin/armor-panels"

if [ "$(uname)" = Linux ]; then
    icons=$(mktemp -d)
    "$bin/armor-panels" --decals "$data/decals" --px-per-mm 1.8 --save "$icons"
    mv "$icons/dot-matrix-3-red.png" "$data/icon.png"
    rm -r "$icons"
    mkdir -p "$share/applications"
    cat > "$share/applications/armor-panels.desktop" <<END
[Desktop Entry]
Type=Application
Name=Armor Panels
GenericName=Real-size panel pictures
Comment=C: red or blue. Arrows: number. S: dot matrix or sticker. H: real, half or quarter size. Q: quit.
Exec="$bin/armor-panels" --decals "$data/decals"${PX_PER_MM:+ --px-per-mm $PX_PER_MM}
Icon=$data/icon.png
Terminal=false
Categories=Graphics;
Keywords=armor;panel;real size;dot matrix;sticker;
StartupWMClass=armor-panels
END
fi
echo "installed $bin/armor-panels"
