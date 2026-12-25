# AI reference

AI used: Gemini (Google).

# How AI was used

- We asked Gemini to help troubleshoot Git branch syncing, pulling, staging, and pushing updates to GitHub.
- We asked Gemini to verify our benchmark CSVs (`benchmark.csv`, and `cuda.csv`), explain `--limit` and difficulty settings.
- We asked Gemini to explain C/C++ formatting specifiers (`%08x`) and why the updated OpenMP early-stopping code was needed for `analyze.py`.

## Prompts

1. "if i remove the limit 5milllion and let it scan all 4.2bilion, does it will rewrite the data on the result?
2. "git push origin main seem failed to push some refs non-fast-forward"
3. "is it correct this command to run the OpenMP mining since the result keep stuck?"

AI reference

AI used: Claude (Anthropic), model Claude Sonnet 5.5.

How AI was used
-asked what the hardware info needed to be check before compiling and running the CUDA mining .
-We asked how to combine the benchmark.csv that only contain OpenMP result with the CUDA.csv result
