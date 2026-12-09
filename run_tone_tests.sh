#!/bin/bash
set -e
cd /d/depression-speech
echo "PWD:"; pwd
echo "LIST tests:"; ls -la tests
echo "HEAD tests/test_tone.py:"; head -n 3 tests/test_tone.py
echo "RUN TEST TONE:"
.venv/Scripts/python.exe -m pytest tests/test_tone.py -q
