"""Render video.html to docs/explainer.mp4 and docs/explainer.gif. Needs Chrome, ffmpeg and internet (for the font).

    uv run --no-project --with playwright --with numpy python docs/video/build.py
    uv run --no-project --with playwright --with numpy python docs/video/build.py --still 5 17.5    only check these seconds
"""
import subprocess, sys, wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; W = HERE/'work'; OUT = HERE.parent; FPS, DUR, POSTER, PARTS = 30, 52, 50.5, 3
def page(p):
    pg = p.chromium.launch(channel='chrome').new_page(viewport={'width': 1920, 'height': 1080}); pg.goto((HERE/'video.html').as_uri())
    pg.evaluate("Promise.all([500,600,700].map(w=>document.fonts.load(w+' 60px Fredoka'))).then(()=>document.fonts.ready)")
    assert pg.evaluate("document.fonts.check('700 60px Fredoka')"); return pg
def part(k):
    from playwright.sync_api import sync_playwright
    n = FPS*DUR; a, b = n*k//PARTS, n*(k+1)//PARTS; f = W/f'part{k}.mp4'
    enc = subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-framerate',str(FPS),'-c:v','png','-i','-','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-video_track_timescale','15360',str(f)], stdin=subprocess.PIPE)
    with sync_playwright() as p:
        pg = page(p)
        for i in range(a, b):
            pg.evaluate('t=>renderAt(t)', POSTER if i == 0 else i/FPS); enc.stdin.write(pg.screenshot(type='png'))
    enc.stdin.close(); assert enc.wait() == 0
def sound(path, sr=44100):
    n = DUR*sr; mix = np.zeros(n); hz = lambda m: 440*2**((m-69)/12); rnd = np.random.default_rng(1)
    def add(at, s, gain):
        i = int(at*sr)
        if i < n: s = s[:n-i]; mix[i:i+len(s)] += s*gain
    def mar(m, d=.5):  # marimba
        k = np.arange(int(d*sr))/sr; f = hz(m); return (np.sin(2*np.pi*f*k)*np.exp(-k*9)+.35*np.sin(2*np.pi*f*4*k)*np.exp(-k*28))*np.minimum(1, k*400)
    def bass(m, d=.42):
        k = np.arange(int(d*sr))/sr; f = hz(m); return (np.sin(2*np.pi*f*k)+.25*np.sin(4*np.pi*f*k))*np.exp(-k*4)*np.minimum(1, k*200)*np.minimum(1, (d-k)*30)
    k = np.arange(int(.18*sr))/sr; kick = np.sin(2*np.pi*(50*k+55*(1-np.exp(-k*35))/35))*np.exp(-k*17)
    q = np.arange(int(.05*sr))/sr; hat = np.diff(rnd.standard_normal(len(q)+1))*np.exp(-q*90)
    chords = [(48,[60,64,67,72]),(45,[57,60,64,69]),(41,[57,60,65,69]),(43,[59,62,67,71])]; pat = [0,2,1,3,2,1,3,2]
    for bar in range(DUR//2):
        root, ch = chords[bar % 4]; t0 = bar*2; last = bar >= DUR//2-1
        for e in range(8):
            if last and e > 0: break
            add(t0+e*.25, mar(ch[pat[e]]+12), .11 if e % 2 else .16)
        if last: [add(t0, mar(m, 1.8), .16) for m in (60,64,67,72)]; add(t0, bass(36, 1.4), .3); continue
        if bar >= 1:
            for b in (0, .75, 1, 1.5): add(t0+b, bass(root-12), .26)
            for b in (0, 1): add(t0+b, kick, .34)
        if bar >= 3:
            for e in range(8): add(t0+e*.25, hat, .012 if e % 2 else .006)
    for at, m in [(3,72),(13.5,76),(16,79),(16.5,84),(17,84),(21.5,76),(30.5,79),(32.5,76),(34,84),(36.5,72),(37,76),(37.5,79),(40.5,84),(48,79),(48.5,84)]:  # soft bells on the beat
        k = np.arange(int(1.2*sr))/sr; add(at, (np.sin(2*np.pi*hz(m)*k)+.4*np.sin(2*np.pi*hz(m+12)*k))*np.exp(-k*5)*np.minimum(1, k*300), .07)
    e = np.arange(n)/sr; mix *= np.minimum(1, e/.05)*np.minimum(1, (DUR-e)/1.0)
    d = int(.013*sr); st = np.stack([mix, .85*np.concatenate([np.zeros(d), mix[:-d]])+.15*mix], 1); st = np.tanh(st*1.3); st *= .7/np.abs(st).max()
    with wave.open(str(path), 'wb') as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((st*32767).astype('<i2').tobytes())
if __name__ == '__main__':
    W.mkdir(exist_ok=True)
    if sys.argv[1:2] == ['--still']:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            pg = page(p); pg.on('pageerror', lambda e: print('ERR', e))
            for t in sys.argv[2:]: pg.evaluate('t=>renderAt(t)', float(t)); pg.screenshot(path=str(W/f's{float(t):05.2f}.png'))
        sys.exit()
    with ProcessPoolExecutor(PARTS) as ex: list(ex.map(part, range(PARTS)))
    (W/'list.txt').write_text(''.join(f"file 'part{k}.mp4'\n" for k in range(PARTS))); sound(W/'music.wav')
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-i',str(W/'list.txt'),'-i',str(W/'music.wav'),'-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(OUT/'explainer.mp4')], check=True)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(OUT/'explainer.mp4'),'-vf','fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',str(OUT/'explainer.gif')], check=True)
    c = int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(OUT/'explainer.mp4')])); assert c == FPS*DUR, c; print(c, 'frames')
