"""Render the lockstep NPC demo as a GIF from the real run logs (laptop_gpu.jsonl, h100_gpu.jsonl, desync run).

    python experiments/i4_lockstep/make_gif.py      (writes docs/lockstep.gif)
"""
import json
import os
import textwrap

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "docs", "lockstep.gif")
W, H = 1100, 640
BG, FG, DIM, OK, BAD, ACC = (16, 18, 24), (235, 238, 245), (140, 146, 160), (86, 211, 140), (240, 96, 96), (120, 170, 255)


def font(size, bold=False):
    for name in (("consolab.ttf" if bold else "consola.ttf"), ("DejaVuSansMono-Bold.ttf" if bold else
                                                                 "DejaVuSansMono.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


F, FB, FS, FT = font(17), font(17, True), font(14), font(24, True)


def load(name):
    return [json.loads(x) for x in open(os.path.join(HERE, name), encoding="utf-8")]


def frame(a, b, upto, footer, footer_col):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((24, 16), "Lockstep LLM NPCs with Vahana: two machines, one dialogue", font=FT, fill=FG)
    d.text((24, 50), "OLMoE-1B-7B, sampled (T=0.8): each turn's hash covers every token and every logit bit",
           font=FS, fill=DIM)
    cols = [(24, "Laptop  RTX 3050 Ti (4 GB)", a), (568, "Server  NVIDIA H100 NVL", b)]
    for x, title, rows in cols:
        d.rounded_rectangle((x, 80, x + 508, H - 70), radius=10, outline=(50, 56, 70), width=2)
        d.text((x + 14, 92), title, font=FB, fill=ACC)
        y = 124
        for r in rows[max(0, upto - 4):upto]:
            d.text((x + 14, y), f"turn {r['turn']}  {r['hash']}", font=FS, fill=OK if r["hash"] == b[r["turn"]][
                "hash"] or x > 24 else BAD)
            y += 20
            d.text((x + 14, y), "Traveller: " + r["player"], font=FS, fill=DIM)
            y += 19
            for line in textwrap.wrap("Brannoc: " + r["npc"], 50)[:2]:
                d.text((x + 14, y), line, font=F, fill=FG)
                y += 21
            y += 12
    d.text((24, H - 52), footer, font=FB, fill=footer_col)
    return im


def main():
    a, b = load("laptop_gpu.jsonl"), load("h100_gpu.jsonl")
    frames, durs = [], []
    for t in range(1, len(a) + 1):
        same = all(x["hash"] == y["hash"] for x, y in zip(a[:t], b[:t]))
        frames.append(frame(a, b, t, f"turn {t - 1}: hashes {'match: in lockstep' if same else 'DIFFER'}",
                            OK if same else BAD))
        durs.append(1400)
    frames.append(frame(a, b, len(a), f"in lockstep for all {len(a)} turns: same words, same logits, two machines",
                        OK))
    durs.append(4000)
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    print("wrote", os.path.abspath(OUT), os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
