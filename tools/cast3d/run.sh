#!/bin/bash
# /w/run.sh NAME ARGS... : run gen.py inside the container, log to /w/work/NAME.log
. /w/venv/bin/activate
cd /w/src/Hunyuan3D-2
name=$1; shift
python /w/gen.py "$name" "$@" > /w/work/$name.log 2>&1
echo "exit $?"
grep -v -E "it/s|s/it" /w/work/$name.log | tail -6 | cut -c1-400
