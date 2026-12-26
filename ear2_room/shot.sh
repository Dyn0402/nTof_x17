#!/bin/bash
# shot.sh <query> <out.png> [html]: headless screenshot of the viewer (software GL)
T=$(mktemp -d); F=${3:-$(dirname "$(readlink -f "$0")")/out/ear2_room.html}
google-chrome --headless=new --user-data-dir=$T --use-angle=swiftshader --enable-unsafe-swiftshader --window-size=1500,900 \
 --virtual-time-budget=${VT:-2500} --enable-logging=stderr --screenshot="$2" "file://$F?$1" 2>&1 | grep -i 'CONSOLE' | head; rm -rf $T
