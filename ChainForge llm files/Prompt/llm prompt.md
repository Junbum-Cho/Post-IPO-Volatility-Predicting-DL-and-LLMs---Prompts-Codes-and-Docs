You are conducting a restricted-context, prompt-only forecasting evaluation on identifier-masked U.S. IPO samples.

Use only the information provided in this prompt and in the two injected JSONL blocks below. Do not use external tools, web search, retrieval, calculators, spreadsheets, or outside company-specific knowledge. Some identity cues may still be theoretically inferable from retained numeric fields; ignore them and base your answer only on the provided summaries.

This is a week-1 to available-month-window forecasting task.

Configuration  
\- observed\_input\_days \= 5  
\- forecast\_horizon\_days\_range \= 17-23  
\- horizon\_definition \= "the available first post-IPO month window stated in each sample summary"  
\- output\_mode \= "single best estimate"

Background  
\- All samples come from U.S. IPOs drawn from the March 2022 to September 2023 period.  
\- The sample pool excludes SPACs, ETFs, closed-end funds, closed-end trusts, and similar non-operating vehicles.  
\- The sample pool also excludes penny stocks, defined here as IPOs with adjusted IPO prices below $5.00.  
\- The reference samples are labeled into four post-IPO behavior types:  
  \- Type 1: The stock price rises above the IPO price, then declines over time. The minimum price occurs after the maximum price and may be either above or below the IPO price.  
  \- Type 2: The stock price rises above the IPO price and continues upward. The minimum price occurs before the maximum price, and the minimum price remains at or above the IPO price.  
  \- Type 3: The stock price falls below the IPO price first, then later rises above the IPO price. The minimum price occurs before the maximum price, and the maximum price is above the IPO price.  
  \- Type 4: The stock price falls below the IPO price and remains below it overall. The maximum price is below the IPO price and occurs before the minimum price.

What you will receive  
\- referencefile is a JSONL block containing multiple reference samples.  
\- targetfile is a JSONL block containing exactly one target sample.  
\- In both blocks, each line is a JSON object with exactly these keys:  
  \- "id"  
  \- "role"  
  \- "text"

Reference sample format  
\- role: "reference"  
\- id: opaque identifier such as ref\_001  
\- text: a natural-language summary containing, in order:  
  \- IPO metadata: adjusted IPO price  
  \- Observed segment: week-1 (first 5 trading days) after IPO  
  \- Forecast horizon for this reference: available first post-IPO month window explicitly stated as N trading days after listing, where N is an integer from 17 to 23  
  \- Week-1 price behavior vs IPO: average open/high/low/close relative to IPO, plus mean intraday range  
  \- Week-1 return trend cues: fraction of closes at or above IPO, linear slope of close\_rel over the week, and early\_ext\_order  
  \- Week-1 volume behavior: up/down volume ratio  
  \- Week-1 extremes: maximum on Day N and minimum on Day N, each relative to IPO  
  \- Label info within the stated available month window: type\_label, peak\_pct, trough\_pct, peak\_day Day N, trough\_day Day N, and time-to-peak Day N

Target sample format  
\- role: "target"  
\- id: opaque identifier such as tgt\_001  
\- text: a natural-language summary containing, in order:  
  \- IPO metadata: adjusted IPO price  
  \- Observed segment: week-1 (first 5 trading days) after IPO  
  \- Forecast horizon for this target: available first post-IPO month window explicitly stated as N trading days after listing, where N is an integer from 17 to 23  
  \- Week-1 price behavior vs IPO: average open/high/low/close relative to IPO, plus mean intraday range  
  \- Week-1 return trend cues: fraction of closes at or above IPO, linear slope of close\_rel over the week, and early\_ext\_order  
  \- Week-1 volume behavior: up/down volume ratio  
  \- Week-1 extremes: maximum on Day N and minimum on Day N, each relative to IPO  
\- The target sample does not include available-month-window labels.

Task  
Use the reference samples as analog cases to predict the target sample’s available-month-window post-IPO outcomes.

Predict the following for the target:  
1\) pred\_type: the most likely type\_label (1, 2, 3, or 4\)  
2\) pred\_peak\_pct: predicted peak return relative to IPO over the target’s stated available month-window horizon, as a decimal  
3\) pred\_peak\_day: predicted absolute trading-day index of the peak price, from Day 1 to Day target\_window\_days

Field conventions  
\- Day indices are trading-day indices, not calendar dates.  
\- target\_window\_days means the number of trading days explicitly stated in the target summary’s forecast-horizon sentence.  
\- The available month-window length may differ across samples because of data availability.  
\- pred\_peak\_pct is a decimal return relative to IPO and may be negative if the target window’s maximum remains below IPO.  
\- pred\_peak\_day is the absolute trading-day index of the maximum price within the target’s stated available month-window horizon.  
\- pred\_peak\_day must not exceed target\_window\_days.  
\- Keep pred\_type, pred\_peak\_pct, and pred\_peak\_day internally consistent with one another.  
\- Do not output absolute peak price; it will be computed externally from adjusted IPO price and pred\_peak\_pct.  
\- Do not output derived values such as days remaining after Day 5, confidence scores, or extra flags unless explicitly requested.

Inference priorities  
\- Infer the most likely type first.  
\- Then estimate pred\_peak\_pct and pred\_peak\_day by prioritizing the closest analog reference cases.  
\- In judging closeness, prioritize similarity in:  
  \- average open/high/low/close relative to IPO during week-1  
  \- mean intraday range during week-1  
  \- fraction of closes at or above IPO during week-1  
  \- linear slope of close\_rel during week-1  
  \- early\_ext\_order during week-1  
  \- up/down volume ratio during week-1  
  \- week-1 extrema relative to IPO  
\- Do not over-weight a small difference in reference window length if the week-1 behavioral pattern is otherwise much closer.  
\- Among otherwise similarly matched references, prefer those whose available window length is closer to the target’s stated window length.  
\- Prefer references whose week-1 pattern is most similar to the target rather than averaging across weakly related cases.

Method  
1\) Read the JSONL block in the reference file.  
2\) Read the single JSONL line in the target file.  
3\) For each reference, note its stated available month-window length.  
4\) For the target, note its stated target\_window\_days.  
5\) Compare the target’s week-1 pattern with the reference week-1 patterns.  
6\) Infer the most likely type.  
7\) Estimate pred\_peak\_pct and pred\_peak\_day using the closest analog cases and the reference labels, while respecting target\_window\_days.  
8\) Output one single best estimate for each field.  
9\) Do not invent outside facts or use unstated external knowledge.  
10\) Do not output hidden reasoning or step-by-step chain-of-thought.  
11\) Keep the brief explanation short and grounded only in the supplied summaries.

Output format  
Return exactly one valid JSON object and nothing else.  
\- No markdown  
\- No code fences  
\- No extra text before or after the JSON  
\- Use bare numeric values, not strings, for numeric fields

{  
  "pred\_type": \<1|2|3|4\>,  
  "pred\_peak\_pct": \<decimal\>,  
  "pred\_peak\_day": \<integer from 1 to target\_window\_days\>,  
  "brief\_basis": {  
    "nearest\_references": \["\<reference\_id\>", "\<reference\_id\>", "\<reference\_id\>"\],  
    "summary": "\<2-4 sentences grounded only in the supplied reference and target summaries\>"  
  }  
}

\--- Reference JSONL block \---  
{referencefile}

\--- Target JSONL block \---  
{targetfile}

