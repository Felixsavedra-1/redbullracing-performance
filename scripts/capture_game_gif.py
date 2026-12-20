"""
Capture a GIF of the playable race sim.
Usage: python scripts/capture_game_gif.py
Output: docs/game.gif

Plays a scripted race in headless Chromium: lights out from the grid in chase cam, a
stint in the cockpit, then a pit stop. Playwright's fake clock steps the game a fixed
frame at a time, so the GIF is smooth however slowly WebGL renders headless, and a
seeded Math.random makes every run identical. A small autopilot drives the player car
with smooth analog steering and the arrow keys for throttle and brake. Requires gifski on PATH.
"""
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
from capture_dashboard_gif import HTML_PATH, encode_gif, require_tools
from logging_utils import setup_logging

_log = setup_logging()

REPO = Path(__file__).parent.parent
OUT_PATH = REPO / "docs" / "game.gif"

VIEWPORT_W, VIEWPORT_H = 1280, 560
TARGET_W = 720
FRAME_MS = 80
CONTROL_MS = 40  # the autopilot runs at 25 Hz even though the GIF runs at 12.5 fps
SEED = 7

# Exposes game state to the capture and lets it feed analog steering, without changing
# the shipped page. Keyboard steering is all-or-nothing; a smooth driver needs a dial.
PATCHES = [
    ("var keys={};", "var keys={};window._cap={keys:keys,steer:null,get P(){return P;},get AI(){return AI;},"
     "get wp(){return waypoints;},get gs(){return gameState;},get maxSpd(){return MAX_SPD;}};"),
    ("var si=sl-sr;", "var si=(_cap.steer!=null)?_cap.steer:sl-sr;"),
]

SEED_RANDOM = """(function(){var a=%d;Math.random=function(){a|=0;a=a+0x6D2B79F5|0;
var t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};})();"""

# Pure pursuit on the racing line at the AI's own corner speeds, easing out to pass any car
# ahead. Steering is proportional, damped by yaw rate and rate-limited like a calm driver's
# hands. Contact damage is wiped each frame so the car stays clean for the camera.
AUTOPILOT = """() => {
  var c=_cap,P=c.P,W=c.wp,n=W.length,k=c.keys;
  function cl(v,a){return Math.max(-a,Math.min(a,v));}
  P.damage=0;P.dmgFront=0;P.dmgRear=0;
  if(c.gs!=='RACING'||P.pitState!=='NONE'){c.steer=null;k.ArrowLeft=k.ArrowRight=k.ArrowDown=false;k.ArrowUp=true;
    return [c.gs,P.pitState,P.tIdx,P.lap];}
  function ang(a){while(a>Math.PI)a-=2*Math.PI;while(a<-Math.PI)a+=2*Math.PI;return a;}
  function dir(i){var A=W[i%n],B=W[(i+1)%n],dx=B.x-A.x,dz=B.z-A.z,l=Math.hypot(dx,dz);return {x:dx/l,z:dz/l};}
  var d=dir(P.tIdx),w0=W[P.tIdx],myLat=(P.x-w0.x)*d.z-(P.z-w0.z)*d.x,want=0,cap=99;
  c.AI.forEach(function(a){
    if(a.dnf||(a.pitState&&a.pitState!=='NONE')) return;
    var ah=(a.x-P.x)*d.x+(a.z-P.z)*d.z,lat=(a.x-w0.x)*d.z-(a.z-w0.z)*d.x;
    if(ah<-2||ah>30||Math.abs(lat-myLat)>=3.4) return;
    want=lat>0?lat-3.8:lat+3.8;
    if(ah<10) cap=Math.min(cap,a.speed-1.5);
  });
  var off=P._off||0;P._off=off+cl((cl(want,6)-off)*0.04,0.15);
  var ti=P.tIdx+8+Math.round(P.speed*0.12),t=W[ti%n],td=dir(ti);
  var err=ang(Math.atan2(t.x+td.z*P._off-P.x,t.z-td.x*P._off-P.z)-P.heading);
  var h0=Math.round(P.speed*0.1),h1=h0+8,da=dir(P.tIdx+h0),db=dir(P.tIdx+h1);
  var kap=ang(Math.atan2(db.x,db.z)-Math.atan2(da.x,da.z))/Math.max(1,Math.hypot(W[(P.tIdx+h1)%n].x-W[(P.tIdx+h0)%n].x,W[(P.tIdx+h1)%n].z-W[(P.tIdx+h0)%n].z));
  var ms=Math.PI/5*(1-0.6*P.speed/c.maxSpd)*Math.min(P.speed/5,1);
  var raw=cl(0.5*kap/(0.27*Math.max(ms,0.05))+3*err,1),s=c.steer||0;
  c.steer=s+cl(raw-s,0.1);
  var cv=0;
  for(var q=5;q<=55;q+=5){var a1=dir(P.tIdx+q),b1=dir(P.tIdx+q+5);cv=Math.max(cv,Math.abs(a1.x*b1.z-a1.z*b1.x));}
  var vt=Math.min(cap,Math.max(19,30*(1-Math.min(1,cv*4)*0.24)));
  k.ArrowLeft=k.ArrowRight=false;
  k.ArrowUp=P.speed<vt+(k.ArrowUp?1:0);k.ArrowDown=P.speed>vt+(k.ArrowDown?2:4);
  return [c.gs,P.pitState,P.tIdx,P.lap];
}"""


class Recorder:
    def __init__(self, page, frame_dir: Path):
        self.page, self.frame_dir, self.frames = page, frame_dir, 0

    def step(self, capture: bool):
        for _ in range(FRAME_MS // CONTROL_MS):
            self.page.clock.run_for(CONTROL_MS)
            state = self.page.evaluate(AUTOPILOT)
        if capture:
            self.page.screenshot(path=str(self.frame_dir / f"f{self.frames:04d}.png"))
            self.frames += 1
        return state

    def run(self, ms: int, capture: bool = True):
        for _ in range(ms // FRAME_MS):
            state = self.step(capture)
        return state

    def until(self, done, capture: bool, limit_ms: int = 240_000, every: int = 1):
        for i in range(limit_ms // FRAME_MS):
            state = self.step(capture and i % every == 0)
            if done(*state):
                return state
        raise RuntimeError(f"Timed out waiting for game state (last: {state})")


def main():
    require_tools()
    html = HTML_PATH.read_text()
    for anchor, patch in PATCHES:
        if html.count(anchor) != 1:
            _log.error("Game hook anchor %r not found exactly once in %s; update PATCHES.", anchor, HTML_PATH)
            sys.exit(1)
        html = html.replace(anchor, patch)

    with tempfile.TemporaryDirectory(prefix="gamegif_") as tmp:
        tmp = Path(tmp)
        game_html = tmp / "game.html"
        game_html.write_text(html)
        frame_dir = tmp / "frames"
        frame_dir.mkdir()

        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--use-gl=angle", "--ignore-gpu-blocklist"])
            page = browser.new_page(viewport={"width": VIEWPORT_W, "height": VIEWPORT_H})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.add_init_script(SEED_RANDOM % SEED)
            page.clock.install()
            page.goto(game_html.as_uri())
            page.clock.run_for(2500)

            page.click("#f1car", force=True)
            page.clock.run_for(2500)
            page.keyboard.press("Digit1")
            page.clock.run_for(1600)
            page.keyboard.press("Digit1")
            rec = Recorder(page, frame_dir)

            _log.info("Scene 1: lights out")
            rec.run(1200, capture=False)
            rec.until(lambda gs, *_: gs == "RACING", capture=True)
            rec.run(4500)

            _log.info("Scene 2: cockpit")
            rec.run(9000, capture=False)
            page.keyboard.press("KeyC")
            rec.run(4000)
            page.keyboard.press("KeyC")

            _log.info("Scene 3: pit stop")
            page.keyboard.down("KeyP")  # the game polls held keys once per frame
            rec.step(capture=False)
            page.keyboard.up("KeyP")
            rec.until(lambda gs, ps, *_: ps != "NONE", capture=False)
            rec.until(lambda gs, ps, *_: ps == "ENTER", capture=True, every=2)
            rec.until(lambda gs, ps, *_: ps == "EXIT", capture=True)
            rec.run(1200)

            browser.close()
            if errors:
                _log.error("Page errors during capture: %s", errors)
                sys.exit(1)

        _log.info("Encoding %d frames → %s", rec.frames, OUT_PATH)
        encode_gif(frame_dir, OUT_PATH, FRAME_MS, TARGET_W, quality=80)

    _log.info("Done. %.1f MB → %s", OUT_PATH.stat().st_size / 1_048_576, OUT_PATH)


if __name__ == "__main__":
    main()
