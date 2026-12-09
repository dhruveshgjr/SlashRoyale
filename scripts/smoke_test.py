"""RoyaleGym smoke test: run one random-vs-random battle and save the replay."""

from pathlib import Path

from royalegym import make_env, play_battle

OUT = Path("artifacts/first_battle.msgpack")
OUT.parent.mkdir(parents=True, exist_ok=True)

battle = play_battle(
    make_env(),
    blue="random",
    red="random",
    save_to=str(OUT),
)

print("winner:", battle.winner, "crowns:", battle.crowns)
print("replay bytes:", OUT.stat().st_size)
