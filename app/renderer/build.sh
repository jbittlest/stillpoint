#!/bin/sh
# Build the Stillpoint renderer CLI -> app/renderer/.build/sprender
# (Metal shaders are compiled at runtime from shaders/warp.metal and app/renderer/post.metal: Xcode 26 ships without
# the offline Metal compiler.) ExportShared.swift is also compiled into Stillpoint.app.
set -e
cd "$(dirname "$0")"
OUT="${SPRENDER_OUT:-.build/sprender}"
mkdir -p "$(dirname "$OUT")"
swiftc -O -swift-version 5 -suppress-warnings main.swift ExportShared.swift DJIMeta.swift -o "$OUT"
echo "built $(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
