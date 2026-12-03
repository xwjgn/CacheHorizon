"""Capture actual stdout and render a legible terminal replay with shortened idle gaps."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

demo = Path(__file__).resolve().parent
rec = []
base = time.monotonic()
with subprocess.Popen([sys.executable,'-u',str(demo/'terminal.py')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
    for line in proc.stdout:
        rec.append((round(time.monotonic()-base,3),line.rstrip('\n')))
    if proc.wait():
        raise RuntimeError('terminal verification failed: '+str(rec[-4:]))
(demo/'stdout.json').write_text(json.dumps(rec,indent=2)+'\n')
pages=[]
for at,line in rec:
    if not line:
        continue
    if len(line)>3 and line[0].isdigit() and line[1:3]=='. ':
        pages.append([])
    if not pages:
        pages.append([])
    pages[-1].append((at,line))
size=(1500,800)
font='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
face=ImageFont.truetype(font,24)
bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',32)
small=ImageFont.truetype(font,20)
target=demo/'CacheHorizon-3090.webm'
fps=5
writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'VP80'),fps,size)
if not writer.isOpened():
    raise RuntimeError('VP8 encoder unavailable')
frames=0
try:
    for page in pages:
        for n,(at,line) in enumerate(page):
            im=Image.new('RGB',size,'#101a25')
            d=ImageDraw.Draw(im)
            d.text((44,35),'CacheHorizon   /   RTX 3090',font=bold,fill='#f5f5f0')
            d.text((44,95),'Server terminal recording   |   timestamps show wall time; idle gaps shortened',font=small,fill='#a1b1c2')
            d.line((44,146,1456,146),fill='#546574',width=2)
            for i,(stamp,s) in enumerate(page[:n+1]):
                d.text((44,188+i*49),f'{stamp:6.1f}s',font=small,fill='#93a4bb')
                d.text((165,182+i*49),s,font=face,fill='#b7efcb' if i==0 else '#e2e7ec')
                if d.textlength(s,font=face)>size[0]-190: raise ValueError('text exceeds frame: '+s)
            img=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
            delay=5 if n==len(page)-1 else 1.15
            for _ in range(math.ceil(fps*delay)):
                writer.write(img)
                frames+=1
finally:
    writer.release()
cap=cv2.VideoCapture(str(target))
count=0
while True:
    ok,frame=cap.read()
    if not ok:
        break
    if frame.shape[:2]!=(size[1],size[0]):
        raise ValueError('wrong frame dimensions')
    count+=1
cap.release()
assert count==frames and count>0
print(f'{count} frames, {count/fps:.1f}s, {target.stat().st_size:,} bytes')
