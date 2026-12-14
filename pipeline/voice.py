"""python pipeline/voice.py shorts/<slug>   (needs pipeline/setup.sh run first)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
for s in lib.make_voice(sys.argv[1].rstrip('/')): print(s)
