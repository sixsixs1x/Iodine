# Iodine

Xbox 360 web runtime for Gears of War 3.

Proof of concept. Expect issues. Status: Act I is playable at a stable 29-30 FPS.

You'll need your own copy of Gears of War 3 (4D5308AB) + TU6.

## Build

You'll need Windows, Node, Git, Python, and a modern browser with WebGPU enabled.

| Get | Put it in |
| --- | --- |
| Your disc image (media ID 58122AD6) | `disc.iso` |
| Title Update 6 | `TUs/` |
| [shiftglue-kit](https://github.com/arcanite24/pinyon-shift/releases/download/v0.9.5/shiftglue-kit-0c2187cbdc18-windows-x64.zip) | `.toolchains/shiftglue-kit/shiftglue-kit/` |
| [shiftglue-sdk](https://github.com/arcanite24/shiftglue-sdk/archive/b28f96409d67d67b7b25d298596b8f572cf73fa2.zip) | `.toolchains/shiftglue-sdk/` |
| [FFmpeg 7.1.1](https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz) | `.toolchains/ffmpeg-7.1.1/` |
| [gow3_manifest_tu6.toml](https://gitlab.com/shagg88/cogbox/-/blob/ce4e6e2c0682cdb7fa30946062c84630983f143e/Gears3-Native/gow3_manifest_tu6.toml) | `.toolchains/cogbox/Gears3-Native/` |

The double `shiftglue-kit` is not a typo.

```
git clone -b 6.0.13 https://github.com/emscripten-core/emsdk .toolchains/emsdk-main
.toolchains\emsdk-main\emsdk.bat install 6.0.13

npm ci
npm run stage
npm run codegen
npm run compile
npm run audio
npm run link
npm run play
```

`compile` takes a while. Then open http://127.0.0.1:4174.

## Screenshots

![Gears of War 3 running in Edge: a street fight](screenshots/street.jpg)

![Gears of War 3 running in Edge: a path between giant stalks](screenshots/stalks.jpg)
