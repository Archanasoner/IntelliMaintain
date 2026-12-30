"""Alarm sounds for the dashboard, generated in code so no sound file is needed."""
import base64
import io
import wave

import numpy as np

RATE = 22050
# (tone in Hz, beep length in s, silence after it in s, beeps per loop)
PATTERNS = {"CRITICAL": (1000, 0.15, 0.10, 4), "WARNING": (700, 0.30, 1.20, 1)}
LOOP_PAUSE_SEC = 0.4


def alarm_wav(status: str) -> bytes:
    """Returns one loop of the alarm for "CRITICAL" (fast, high) or "WARNING" (slow, low) as WAV data."""
    tone, beep_sec, gap_sec, count = PATTERNS[status]
    t = np.arange(int(beep_sec * RATE)) / RATE
    fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01)  # avoids clicks at the start and end
    beep = 0.5 * fade * np.sin(2 * np.pi * tone * t)
    loop = np.concatenate([np.tile(np.r_[beep, np.zeros(int(gap_sec * RATE))], count), np.zeros(int(LOOP_PAUSE_SEC * RATE))])
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((loop * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def alarm_html(status: str) -> str:
    """
    The alarm bar with one button to pause and resume. Browsers may refuse to start sound on their
    own; the button then says so, and one click starts it.
    """
    sound = base64.b64encode(alarm_wav(status)).decode("ascii")
    return f"""
<div id="im-alarm" style="display:flex; align-items:center; justify-content:space-between; gap:16px; padding:14px 18px;
     border-radius:6px; background:#B91C1C; color:#FFFFFF; font-size:1.05rem; font-weight:700;">
  <span>ALARM: {status}. Fault detected.</span>
  <button id="im-alarm-button" type="button" style="padding:10px 18px; border:0; border-radius:6px; background:#FFFFFF;
          color:#991B1B; font-size:1rem; font-weight:700; cursor:pointer;">Starting sound...</button>
</div>
<script>
(() => {{
  const bar = document.getElementById("im-alarm");
  const button = document.getElementById("im-alarm-button");
  const sound = new Audio("data:audio/wav;base64,{sound}");
  sound.loop = true;
  bar.appendChild(sound);  // removing the bar from the page also stops the sound
  let blocked = false;
  const show = () => {{
    button.textContent = !sound.paused ? "Pause alarm" : blocked ? "Sound blocked: click to turn on" : "Resume alarm";
  }};
  const start = () => sound.play().then(() => {{ blocked = false; show(); }}, () => {{ blocked = true; show(); }});
  button.addEventListener("click", () => {{ if (sound.paused) start(); else {{ sound.pause(); show(); }} }});
  start();
}})();
</script>
"""
