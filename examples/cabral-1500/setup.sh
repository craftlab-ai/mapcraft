#!/usr/bin/env bash
# Download the fonts (Google Fonts, OFL/Apache-2.0) and Natural Earth
# geojson (public domain) that this example needs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p assets/fonts assets/geo

dl() { # retry: raw.githubusercontent.com hiccups are common
  for i in 1 2 3 4 5; do curl -sfL -o "$1" "$2" && return 0; sleep 2; done
  echo "download failed: $2" >&2; return 1
}

F=https://raw.githubusercontent.com/google/fonts/main
dl assets/fonts/caslon.ttf   "$F/ofl/librecaslontext/LibreCaslonText%5Bwght%5D.ttf"
dl assets/fonts/caslon_i.ttf "$F/ofl/librecaslontext/LibreCaslonText-Italic%5Bwght%5D.ttf"
dl assets/fonts/marker.ttf   "$F/apache/permanentmarker/PermanentMarker-Regular.ttf"
dl assets/fonts/elite.ttf    "$F/apache/specialelite/SpecialElite-Regular.ttf"
dl assets/fonts/anton.ttf    "$F/ofl/anton/Anton-Regular.ttf"

G=https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson
for f in ne_50m_land ne_50m_admin_0_countries ne_50m_admin_0_boundary_lines_land; do
  dl "assets/geo/$f.geojson" "$G/$f.geojson"
done
echo "assets ready"
