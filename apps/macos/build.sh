#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
app="Проверка речи.app/Contents"
mkdir -p "$app/MacOS"
swiftc -parse-as-library -O -target arm64-apple-macos14.0 -module-cache-path "${TMPDIR:-/tmp}/speechcheck-swift-cache" apps/macos/*.swift -o "$app/MacOS/SpeechCheck"
cp apps/macos/Info.plist "$app/Info.plist"
codesign --force --sign - "Проверка речи.app"
