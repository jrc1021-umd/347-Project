# AI log

Source material for the AI Workflow Appendix. Add an entry whenever AI affects code, analysis, or writing.

## Template

**Date / person / tool:**
**Task and prompt summary:**
**What AI produced:**
**How we checked it:**
**What we changed or rejected:**

## Entries

**Nov 1, 2026 / Jacob / Claude:** Brainstormed project ideas and drafted the proposal. Team to confirm it reviewed the final version.

**Nov 2, 2026 / Jacob / Claude:** Built the starter repository: meeting calendar, data downloads, benchmark signals, LLM scorer, dataset builder, and tests. Checked meeting dates against the Fed's calendar pages and tested the code on synthetic data with known answers. No real market data or LLM scores had been run at this point, so the team still needs to review the code and run it.

**Nov 2, 2026 / Jacob / Claude:** Replaced the paid Claude API scorer with a free local model through Ollama because the team did not want to pay for API use. The scorer was tested with simulated Ollama responses, not a real model.

**Nov 2, 2026 / Jacob / Claude:** Found a bug in the AI-written dataset builder during a dry run. The 2023 prototype returned 9 rows instead of 8, because the December 2022 statement (kept only to compute the first change in tone) stayed in the output. Claude fixed the year filter and added a test.

**Nov 2, 2026 / Jacob / Claude and gemma3:4b:** Ran the 2023 prototype on real data. Checked the computed federal funds target changes against the Fed's actual 2023 decisions (+25 bp in February, March, May, and July; 0 otherwise), and they matched. The LLM scored every hike +1 and every hold 0, an early sign that the score might only repeat the rate decision.

**Nov 9, 2026 / Jacob / gemma3:4b:** Ran the full scoring pass (tone_v1, run 1) on all 121 statements, about 50 minutes on Jacob's laptop. A check against rate changes showed the model almost never scores dovish: across all 121 statements, 86 scored 0, 34 scored +1, 1 scored -1, and none scored -2. None of the 9 rate cuts scored dovish, and 3 of them (September, October, and December 2025) scored +1, hawkish. All 6 hikes of 50 bp or more scored +1.

**Nov 10, 2026 / Jacob / Claude and gemma3:4b:** The repeat run (tone_v1, run 2) stopped with an Ollama 500 error. Testing the request directly showed the model got stuck repeating itself on the August 1, 2018 statement with run 2's seed, and Ollama aborted it ("token repeat limit reached"); the same statement worked with run 1's seed. Claude changed the scorer to treat that error like any other unusable answer and retry with the next fixed seed, and added a test. Two statements needed a second attempt; the attempts column records this.

**Nov 10, 2026 / Jacob / gemma3:4b:** Run 2 matched run 1 on all 121 statements. The model is fully consistent with a fixed prompt, but consistency does not show that its scores are correct.

**Dec 2, 2026 / Jacob, Shan / gemma3:4b:** Compared run 1 with Shan's independent hand-scores (19 of 20 statements scored; June 2015 left blank). The LLM matched Shan exactly on 6 of 19 statements (32%) and within one point on 14 of 19 (74%), with a correlation of -0.22. The biggest misses: Shan scored January 2011, August 2012, and March 2013 as dovish, while the LLM scored them +1; Shan scored July 2020 and April 2021 as -2, while the LLM scored them 0. Pat's hand-scores were added later the same day (see below).

**Dec 2, 2026 / Jacob / gemma3:4b:** Ran the reworded prompt (tone_v2) on all 121 statements. It used more of the scale but leaned hawkish (88 of 121 scored +1 or +2). It agreed with tone_v1 on only 17% of statements (correlation 0.30), so the scores depend heavily on prompt wording. Against Shan it was worse than v1: 21% exact, 63% within one point, correlation -0.12. It scored the July 2020 statement, issued with rates near zero, +2 (very hawkish), and scored 7 of 9 rate cuts as hawkish.

**Dec 2, 2026 / Jacob, Pat, Shan / gemma3:4b:** Added Pat's independent hand-scores (all 20 statements). The two people agreed closely with each other: 58% exact matches, 95% within one point, correlation 0.79 (19 statements both scored). The LLM did not agree with either person. Against Pat, v1 matched 10% exactly and 65% within one point (correlation -0.14), and v2 matched 40% exactly and 50% within one point (correlation -0.17). Against the average of the two people, v1's correlation was -0.20 and v2's was -0.15. Both people scored the 2011-2013 statements as dovish and the July 2020 and April 2021 statements as -2, where the LLM gave 0 to +2. Because the people agree with each other, the scale is usable and the problem lies with the model's scores.

**Dec 2, 2026 / Jacob / Claude:** Claude drafted the Dec 2 log entries from the score files and the validation output. Jacob to review.

**Dec 2, 2026 / Jacob / Claude:** Claude wrote the analysis scripts (validation, staged regressions, event comparison, placebo test, out-of-sample test, SPY backtest, figures, and src/run_analysis.py) because the team was short on time before the Dec 10 presentation. Claude ran them on our real data and added tests for the timing rules: the backtest trades at the meeting-day close and holds cash only on the next 5 trading days, and the placebo uses the day before the meeting. Pat, Max, and Shan still need to review and explain the parts they own.

## Examples of incorrect AI output

1. **Main example (research measure):** gemma3:4b scored the July 2020 statement +2 under tone_v2 and 0 under tone_v1, while Shan and Pat both scored it -2. It also scored rate cuts as hawkish (3 of 9 under v1, 7 of 9 under v2). We caught this by comparing scores with rate decisions and with independent hand-scoring.
2. **Proposal:** The AI-drafted proposal said "about 120 events," but the Fed's calendar gives 119 scheduled meetings because the March 2020 meeting was cancelled.
3. **Code:** The AI-written dataset builder returned 9 rows instead of 8 for the 2023 prototype until a dry run exposed it.
