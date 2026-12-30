# Known Fix

Car makers write to their dealers about faults they have already seen, and how to repair them. Owners rarely hear about these letters, although [the US road safety agency publishes them](https://catalog.data.gov/dataset/nhtsas-office-of-defects-investigation-odi-technical-service-bulletins-system-tsbs-downloa). Known Fix lets an owner describe a fault in their own words and shows the bulletin that matches, with the sentence that proves it, or says that nothing was found.

![A question and its answer](docs/screenshot.jpg)

It holds 98,920 bulletins from 2020 to 2026 for 43,462 combinations of make, model and year.

## How it works

1. **Search.** Only bulletins for your car are looked at, usually about 230. An embedding model compares the meaning, and shared words count a little.
2. **Read.** A language model reads the best eight and points at those about the same fault. It has to copy the words that show it.
3. **Check.** Code looks for those words in the bulletin. If they are not there, the match is thrown away.
4. **Look again.** Each match the model is sure of is read a second time, alone. If it does not hold up, "yes" becomes "maybe".
5. **Or say no.** When none describes the fault, the page says so and shows the closest ones only as "have a look yourself".

Nothing leaves your computer: both models run locally with [Ollama](https://ollama.com). Vectors are made the first time somebody asks about a car, so there is no long build.

## Does it work?

The test uses real complaints to the safety agency in which the owner named a bulletin number. The number and every sentence about a bulletin are removed, so only the fault is left. Each bulletin counts once. Settings were chosen on one half of the bulletins and measured on the other.

250 complaints that were not used for any choice, a median of 215 bulletins per car:

| The right bulletin is | shared words only | meaning only | both |
|---|---|---|---|
| first | 26.4% | 36.4% | **40.8%** |
| in the first 3 | 44.8% | 60.0% | **64.0%** |
| in the first 5 | 51.6% | 69.2% | **70.8%** |
| in the first 8 | 57.6% | 74.4% | **77.2%** |
| in the first 10 | 62.8% | 78.4% | **80.4%** |

Then the whole way, with the reading model (`qwen3.5:4b`), on 100 complaints of that same half:

| | of 100 |
|---|---|
| The bulletin the owner named is among the eight the model reads | 79 |
| It is the first one the page shows | 47 |
| It is one of the up to three the page shows | 63 |
| The page says "Yes, this looks like a known fault" | 77 |

Of those 77, 43 show the named bulletin first. The other 34 were read one by one: 27 describe the same fault in another bulletin, because makers often send several about one problem, and 7 are wrong or unclear. So **70 of 77** clear answers were about the owner's fault. That reading was done once, by Claude, the AI that helped to build this. It was not done by a mechanic.

The second look was added because of 30 sure answers from the other half: it turned 6 of the 9 wrong ones into "maybe", and 5 of the 21 right ones too.

## Use it

```
pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b
python build.py               # downloads the bulletins, 46 MB
python -m known_fix.server    # http://localhost:8781
```

Tests: `python -m pytest -q`. Measurements: download the complaint files first (see the top of `evaluate.py`), run `python evaluate.py pairs FILE.zip ...`, then `python evaluate.py search test` and `python evaluate.py read test 100`.

For another reading model set `KNOWN_FIX_MODEL` to a `claude-...` name (`pip install anthropic`), or to `NAME@https://host/v1` for an OpenAI-style API with its key in `MODEL_API_KEY`. Your description then leaves your computer. These two routes are written from the documentation and have not been run.

## Limits

- **It is not a diagnosis.** It tells you what to ask the service desk. If the car is not safe to drive, do not wait for a bulletin.
- **It says "nothing found" too rarely.** With the right bulletin taken out of the list, it still said "yes" for 64 of 100 complaints. Many of those are sister bulletins about the same fault, but not all.
- Only bulletins that makers sent to the US agency from 2020 to 2026, for cars sold in the USA. The agency's file does not hold every bulletin.
- It searches the agency's short summaries, not the full documents. Some summaries say little.
- The test complaints come from owners who already knew a bulletin number, so they may be better described than most.

## Related work

Assistants for mechanics search a maker's own manuals, for example [at Tata Motors](https://www.mathworks.com/company/user_stories/enhancing-vehicle-troubleshooting-with-ai-at-tata-motors.html). I found none that lets an owner search the public bulletins of all makers and shows the sentence that proves the match.
