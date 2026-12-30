"""Does one figure per tile explain the measured times of the old picture programs? Fit on one size, checked on the others."""
seen = {108: .35, 300: .42, 1000: 1.26, 2280: 4.5}   # seconds, tokens a picture; the last from the service, may include the disk
CLOCK, UNITS = 1.78e9, 28
def tiles(tokens): return (-(-tokens * 4 // 64)) ** 2 * 16 * 27
fixed = .33
each = (seen[1000] - fixed) * CLOCK * UNITS / tiles(1000)
print(f"old: {each:.0f} clocks a tile of 64 x 64 from the 1,000 token picture")
for t, s in seen.items(): print(f"  {t} tokens: worked out {fixed + tiles(t) * each / CLOCK / UNITS:.2f} s, measured {s} s")
