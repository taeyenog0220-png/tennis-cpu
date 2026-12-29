# Heavy computation outside this computer

GitHub lends 20 computers with 4 CPU cores each to a **public** repository for building the project in it, free of charge. No GPU is used.

| Actions -> | what it does | result |
|---|---|---|
| `film4k` | one computer simulates cloth, hair and water of the two 4K films; every other one traces 30 pictures (3840x2160) and cleans them with their neighbours in time | artifacts `piece-*`, put together with `python src/highlight.py build/match.npz out.mp4 --film reel --size 3840x2160 --join` |
| `light` | three computers measure the light of the stadium, one window size each: how it travels between sky, sun, lamps, court, stands and trees | release `light`: `light_*.bin` |

The light holds for every hour and every weather, so the game never waits for the network: it multiplies it with the sky of the moment.
Write `owner/name` into `cloud/source.txt` and the game fetches the light once at its next start and keeps it in `build/`.
Without that file, or offline, or if the download is broken, the game measures the light itself at its first start (fewer samples).

The recorded match, the two finished players and the exposure lie in the release `data`, so that every computer films the same thing.
Live pictures are not sent over the network.
