# Five minutes

```bash
pip install -e .
TRACKCHECK_DEMO=1 TRACKCHECK_COOKIE_SECURE=0 python -m trackcheck.web       # http://127.0.0.1:8163
```

(The first start draws the demo dataset, about 25 seconds.) You are *rita*, a reviewer.

1. **Overview.** Eight clips, one strip each; magenta marks wait for a decision. Open the queue.
2. **An identity switch** (clip c06). The film shows *probe 1* and *probe 2* changing names between two
   frames; E2 says how alike the pictures are if they are exchanged. The chart shows both tracks crossing over
   without the tools doing so. Accept it with a reason.
3. **A gap** (c06, frame 37). Two proposals: optical flow and a straight line, with how well the flow arrives.
   The dashed green box is the proposal on the picture.
4. **A clock offset** (c02). The speed of the tool in the video against the speed of its arm: the same curve,
   half a second apart.
5. **A false alarm.** Queue, state "False alarm": a late frame that looked like a lost one, with the reviewer's
   reason. It stays silent in later versions.
6. Switch role to **steward** (bottom left), Versions: your corrections wait there. Publish. The new version
   shows what changed and which findings are gone. *Rebuild and compare* computes it again from the sources.
   Download it twice: the files are identical.
7. **Logs** (steward): every decision, every picture you were shown, both chains checked. (Your own log starts with your first change.)
8. Switch to **viewer** and open the gap again: the numbers are there, the pictures are not sent.
9. **Detector quality**: the two blind sets, what the detectors find and what they get wrong, next to a simple and a careful script.

On the command line:

```bash
trackcheck synth made --seed 7
trackcheck check made/dataset
trackcheck init store made/dataset
trackcheck user store add rita reviewer
TRACKCHECK_STORE=store TRACKCHECK_COOKIE_SECURE=0 trackcheck-web   # sign in with the token printed above
```
