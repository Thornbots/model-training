# farm

Renders chunks on several machines at once. Blender stays Python (`blender/`, called through each kind's `gen/`);
everything around it is here, so that Blender never waits for noise, checks or a slow network.

```
farm check lib-led.npz CHUNK...   # records, labels, masks, depth, and the number and color each clear panel shows
farm work --help                  # claim, render, check and send until the list is done
```

`farm check` says what `scripts/check_record.py` and then `scripts/check_faces.py` say, word for word. Those stay for drawing
sheets and for making the panel library (`check_faces.py learn`). Change both when a rule changes, and compare their
output on good and bad chunks.

`farm work` keeps one thread per Blender, one for noise and checks, and one for copies:

- **Claims** are folders in one place for all machines. A claim is never given back: a machine writes what it has not
  finished to `unfinished.txt` and does that first after a restart.
- **Copies** go to `incoming/` at low priority, are compared by checksum, then moved to `ready/` or `held/`. A failed copy
  is tried again and never stops a Blender. Without `--send` chunks stay in `out/` for another machine to fetch.
- **Stop** after the current chunks with a file `STOP` in `--root`. Nothing restarts by itself.

Build: `cargo build --release`. Add `RUSTFLAGS="-C target-feature=+crt-static" --target x86_64-unknown-linux-gnu` for a
program that runs on every Linux machine.
