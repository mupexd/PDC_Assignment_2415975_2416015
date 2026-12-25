# AI reference

AI used: Gemini (Google).

# How AI was used

- We asked Gemini to help troubleshoot Git branch syncing, pulling, staging, and pushing updates to GitHub.
- We asked Gemini to verify our benchmark CSVs (benchmark.csv, and cuda.csv), explain --limit and difficulty settings.
- We asked Gemini to explain C/C++ formatting specifiers (%08x)

# Prompts

1. "if i remove the limit 5milllion and let it scan all 4.2bilion, does it will rewrite the data on the result?
2. "git push origin main seem failed to push some refs non-fast-forward"
3. "is it correct this command to run the OpenMP mining since the result keep stuck?"

AI used: Claude (Anthropic), model Claude Sonnet 5.5.

# How AI was used

- We asked what the hardware info needed to be check before compiling and running the CUDA mining .
- We asked how to combine the benchmark.csv that only contain OpenMP result with the CUDA.csv result.

# Prompts

1. "What are the tools needed before we can start program, compile and run .cu programs?"
2. "How to integrate the result from cuda.csv into benchmark.csv?"
